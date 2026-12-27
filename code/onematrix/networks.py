"""The networks of the paper, and how they are read (Appendix C).

    f, side, depths = network(name, device)      f(x) -> features [n, D] of images x [n, 3, side, side] in [-1, 1], sizes of the parts

A name that ends with 0 is the network before learning: its weights are drawn as at the start of the training.

    vgg        VGG16, torchvision                                    five stages
    inception  Inception-v3 with the weights of the FID, pytorch-fid  five stages
    dino       DINOv2 ViT-B/14, torch.hub                            blocks 3, 6, 9, 12   (dino0: 12;  its blocks leave the tokens as they are)
    clip       CLIP ViT-L/14, openai/clip-vit-large-patch14          blocks 6, 12, 18, 24
    vae        the VAE of facebook/DiT-XL-2-256                      four stages and the middle block of the encoder
    church     DDPM of LSUN churches, google/ddpm-church-256         six stages and the middle block
    adm        ADM of ImageNet, 256 x 256, unconditional             five stages and the middle block
    dit        DiT-XL/2, facebook/DiT-XL-2-256                       blocks 7, 14, 21, 28

$GUIDED_DIFFUSION: a clone of github.com/openai/guided-diffusion;  $ADM_CHECKPOINT: 256x256_diffusion_uncond.pt;  $DDPM_CHURCH, $DIT: local copies instead of the names on the hub.
The diffusion models see the image with a small noise, step 10 of 1000, the same noise for all images; no class is given.
"""

import glob
import json
import math
import os
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

from .features import describe, tokens

STEP = 10
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Halt(Exception):
    """raised after the last layer that is read"""


class Reader:
    """collects u and w of the layers while an image goes through a network"""

    def __init__(self, run):
        self.run, self.kept = run, []

    def read(self, module, shape=lambda h: h, last=False):
        def hook(_, __, out):
            h = out[0] if isinstance(out, (tuple, list)) else getattr(out, "sample", out)
            self.kept.extend(describe(shape(h)))
            if last:
                raise Halt()

        module.register_forward_hook(hook)

    @torch.no_grad()
    def __call__(self, x):
        self.kept.clear()
        try:
            with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
                self.run(x)
        except Halt:
            pass
        out = [q.float() for q in self.kept]
        return torch.cat(out, 1), [q.shape[1] for q in out]


def network(name, device):
    before = name.endswith("0")
    torch.manual_seed(0)
    f, side = {"vgg": vgg, "inception": inception, "dino": dino, "clip": clip, "vae": vae, "church": church, "adm": adm, "dit": dit}[name.rstrip("0")](device, before)
    return f, side


def frozen(net, device):
    return net.to(device).eval().requires_grad_(False)


def restart(net):
    """every layer drawn again by its own rule"""
    for m in net.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    return net


def standardized(net, device):
    m, s = (torch.tensor(v, device=device)[None, :, None, None] for v in (MEAN, STD))
    return lambda x: net((x * 0.5 + 0.5 - m) / s)


def small_noise(side, channels, device):
    """a, b, noise:  the network sees a x + b noise"""
    a = float(np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))[STEP])
    return a**0.5, (1 - a) ** 0.5, torch.randn(1, channels, side, side, generator=torch.Generator().manual_seed(0)).to(device)


# ---- networks that learn to tell images apart


def vgg(device, before):
    import torchvision

    net = torchvision.models.vgg16(weights=None if before else "IMAGENET1K_V1").features
    if before:
        for m in net.modules():
            if isinstance(m, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                torch.nn.init.zeros_(m.bias)
    net = frozen(net, device)
    f = Reader(standardized(net, device))
    for k in (3, 8, 15, 22, 29):
        f.read(net[k], last=k == 29)
    return f, 224


def inception(device, before):
    from pytorch_fid.inception import fid_inception_v3

    net = fid_inception_v3()
    if before:
        for m in net.modules():
            if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
                torch.nn.init.trunc_normal_(m.weight, std=0.1, a=-0.2, b=0.2)
            elif isinstance(m, torch.nn.BatchNorm2d):
                m.reset_parameters()
                m.momentum = None
    net = frozen(net, device)
    f = Reader(net)
    if before:  # the statistics of the batch normalization have to come from photographs: call f.settle(x) for some batches, then f.settle(None)
        norms = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        f.settle = lambda x: [m.train(x is not None) for m in norms] and (x is None or f(x))
    places = (net.Conv2d_2b_3x3, net.Conv2d_4a_3x3, net.Mixed_5d, net.Mixed_6e, net.Mixed_7c)
    for m in places:
        f.read(m, last=m is places[-1])
    return f, 299


def dino(device, before):
    net = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    if before:
        for m in net.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.trunc_normal_(m.weight, std=0.02)
                m.bias is not None and torch.nn.init.zeros_(m.bias)
            elif isinstance(m, torch.nn.LayerNorm):
                m.reset_parameters()
            elif type(m).__name__ == "LayerScale":
                m.gamma.data.fill_(1e-5)
        net.patch_embed.proj.reset_parameters()
        torch.nn.init.trunc_normal_(net.pos_embed, std=0.02)
        torch.nn.init.normal_(net.cls_token, std=1e-6)
    net = frozen(net, device)
    f = Reader(standardized(net, device))
    for b in (12,) if before else (3, 6, 9, 12):
        f.read(net.blocks[b - 1], tokens, last=b == 12)
    return f, 224


def clip(device, before):
    """the vision transformer, written out: the file of the hub is read directly, no further package is needed"""
    path = os.environ.get("CLIP") or glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--openai--clip-vit-large-patch14/snapshots/*/model.safetensors"))[0]
    raw = np.memmap(path, np.uint8, "r")
    size = struct.unpack("<Q", raw[:8].tobytes())[0]
    T, kinds = {}, {"F32": np.float32, "F16": np.float16}
    for k, v in json.loads(raw[8 : 8 + size].tobytes()).items():
        if k.startswith("vision_model.") and v["dtype"] in kinds:
            a, b = v["data_offsets"]
            T[k[13:]] = torch.from_numpy(np.array(raw[8 + size + a : 8 + size + b]).view(kinds[v["dtype"]]).reshape(v["shape"])).to(device).float()
    if before:  # the rule of CLIP for width 1024 and 24 blocks
        width, depth = 1024, 24
        for k, v in T.items():
            if k.endswith("bias"):
                v.zero_()
            elif "norm" in k or "layrnorm" in k:
                v.fill_(1.0)
            elif "patch_embedding" in k:
                v.normal_(0, 0.02)
            elif "out_proj" in k or "fc2" in k:
                v.normal_(0, width**-0.5 * (2 * depth) ** -0.5)
            elif "fc1" in k:
                v.normal_(0, (2 * width) ** -0.5)
            else:
                v.normal_(0, width**-0.5)
    m, s = (torch.tensor(v, device=device)[None, :, None, None] for v in ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)))
    norm = lambda x, k: F.layer_norm(x, (1024,), T[k + ".weight"], T[k + ".bias"], 1e-5)
    linear = lambda x, k: F.linear(x, T[k + ".weight"], T[k + ".bias"])

    def run(x):
        h = F.conv2d((x * 0.5 + 0.5 - m) / s, T["embeddings.patch_embedding.weight"], stride=14).flatten(2).transpose(1, 2)
        h = torch.cat([T["embeddings.class_embedding"].expand(len(h), 1, -1), h], 1) + T["embeddings.position_embedding.weight"]
        h = norm(h, "pre_layrnorm")
        for b in range(24):
            k = f"encoder.layers.{b}."
            y = norm(h, k + "layer_norm1")
            q, r, v = (linear(y, k + f"self_attn.{n}_proj").view(*y.shape[:2], 16, 64).transpose(1, 2) for n in "qkv")
            h = h + linear(F.scaled_dot_product_attention(q, r, v).transpose(1, 2).reshape(y.shape), k + "self_attn.out_proj")
            y = linear(norm(h, k + "layer_norm2"), k + "mlp.fc1")
            h = h + linear(y * torch.sigmoid(1.702 * y), k + "mlp.fc2")
            if b + 1 in (6, 12, 18, 24):
                f.kept.extend(describe(tokens(h)))

    f = Reader(run)
    return f, 224


# ---- networks that learn to make images


def vae(device, before, read=True):
    from diffusers import AutoencoderKL

    net = AutoencoderKL.from_pretrained(os.environ.get("DIT", "facebook/DiT-XL-2-256"), subfolder="vae")
    net = frozen(restart(net) if before else net, device)
    if not read:
        return net
    f = Reader(net.encoder)
    for b in net.encoder.down_blocks:
        f.read(b)
    f.read(net.encoder.mid_block, last=True)
    return f, 256


def church(device, before):
    from diffusers import UNet2DModel

    source = os.environ.get("DDPM_CHURCH", "google/ddpm-church-256")
    net = frozen(UNet2DModel.from_config(UNet2DModel.load_config(source)) if before else UNet2DModel.from_pretrained(source), device)
    a, b, noise = small_noise(256, 3, device)
    f = Reader(lambda x: net(a * x + b * noise, STEP))
    for block in net.down_blocks:
        f.read(block)
    f.read(net.mid_block, last=True)
    return f, 256


def adm(device, before):
    sys.path.insert(0, os.environ["GUIDED_DIFFUSION"])
    from guided_diffusion.script_util import create_model

    net = create_model(image_size=256, num_channels=256, num_res_blocks=2, channel_mult="", learn_sigma=True, class_cond=False, use_checkpoint=False, attention_resolutions="32,16,8", num_heads=4, num_head_channels=64, num_heads_upsample=-1, use_scale_shift_norm=True, dropout=0.0, resblock_updown=True, use_fp16=True, use_new_attention_order=False)
    if not before:
        net.load_state_dict(torch.load(os.environ["ADM_CHECKPOINT"], map_location="cpu"))
    net.convert_to_fp16()
    net = frozen(net, device)
    a, b, noise = small_noise(256, 3, device)
    f = Reader(lambda x: net(a * x + b * noise, torch.full((len(x),), STEP, device=device)))
    for k in (2, 5, 8, 11, 14):
        f.read(net.input_blocks[k])
    f.read(net.middle_block, last=True)
    return f, 256


def dit(device, before):
    from diffusers import Transformer2DModel

    source = os.environ.get("DIT", "facebook/DiT-XL-2-256")
    coder, net = vae(device, False, read=False), Transformer2DModel.from_pretrained(source, subfolder="transformer")
    if before:  # the rule of DiT: with modulations of 0 the blocks leave the tokens as they are
        for m in net.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                m.bias is not None and torch.nn.init.zeros_(m.bias)
        w = net.pos_embed.proj
        torch.nn.init.xavier_uniform_(w.weight.view(w.weight.shape[0], -1))
        torch.nn.init.zeros_(w.bias)
    net = frozen(net, device)
    a, b, noise = small_noise(32, 4, device)

    def run(x):
        z = a * coder.encode(x).latent_dist.mean * 0.18215 + b * noise
        net(z, timestep=torch.full((len(z),), STEP, device=device), class_labels=torch.full((len(z),), 1000, device=device))

    f = Reader(run)
    for k in (7, 14, 21, 28):
        f.read(net.transformer_blocks[k - 1], lambda h: tokens(h, 0), last=k == 28)
    return f, 256
