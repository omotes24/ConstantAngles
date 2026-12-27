"""The table of relations of a network (Section 3), for all layers together and for every depth.  Needs a GPU and the images.

    python scripts/measure.py --network vae [--images 1000] [--all_channels] [--even]   -> measured/<network>.npz: names, depths, R [depths, n, n], noise

--all_channels: also the channels that are 0 everywhere for some image (Appendix B.2; the paper does this for vgg and inception)
--even: every image is halved and enlarged again before it is read, so that the traces of image processing are the same in all sets (Section 4.6)
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from onematrix.features import Axes
from onematrix.networks import network
from onematrix.relation import disorder, inverse_root, relations
from onematrix.sets import AXES, SETS, array, drawn, to_tensor

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--network", required=True)
p.add_argument("--images", type=int, default=1000, help="images of every set (the paper: 2000 for the first seven networks, 1000 for the later ones)")
p.add_argument("--for_axes", type=int, default=1500, help="photographs for the principal components; of every set, and of its disorder, one fifteenth of it")
p.add_argument("--directions", type=int, default=150)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--all_channels", action="store_true")
p.add_argument("--even", action="store_true")
p.add_argument("--out", default="measured")
a = p.parse_args()
start, device = time.time(), torch.device("cuda")
f, side = network(a.network, device)
G = torch.Generator(device).manual_seed(3)
size = lambda x, s: F.interpolate(x, size=s, mode="bicubic", antialias=True)


@torch.no_grad()
def features(name, chosen, in_disorder=False, channels=None):
    images, out = array(name), []
    for i in np.array_split(chosen, max(1, len(chosen) // a.batch)):
        x = to_tensor(np.stack([images[int(j)] for j in i]), device)
        x = size(size(x, side // 2) if a.even else x, side)
        v = f(disorder(x, G) if in_disorder else x)[0]
        out.append(v if channels is None else v[:, channels])
    return torch.cat(out)


if hasattr(f, "settle"):  # Inception-v3 before learning: the statistics of its batch normalization
    for i in np.array_split(drawn(len(array(AXES)), 1000, 2), 20):
        f.settle(size(to_tensor(np.stack([array(AXES)[int(j)] for j in i]), device), side))
    f.settle(None)

# the coordinates: principal components that stand out from noise, covariance 1 for the average disorder, random directions
v, lost = [features(AXES, drawn(len(array(AXES)), a.for_axes, 1)).half().cpu()], []
parts = f(torch.zeros(2, 3, side, side, device=device))[1]
for s in SETS:
    i = drawn(len(array(s)), max(1, a.for_axes // 15), 11)
    d = features(s, i, True).half().cpu()
    v += [features(s, i).half().cpu(), d]
    lost.append(d)
v, ends, channels = torch.cat(v), np.cumsum([0, *parts]), None
if not a.all_channels:  # channels that answer to every image
    keep, left = [], []
    for k in range(0, len(parts), 2):
        i = (v[:, ends[k + 1] : ends[k + 2]].amin(0) > -13).nonzero()[:, 0]
        keep += [ends[k] + i, ends[k + 1] + i]
        left += [len(i)] * 2
    channels = torch.cat(keep)
    v, lost, parts, ends = v[:, channels], [d[:, channels] for d in lost], left, np.cumsum([0, *left])
    channels = channels.to(device)
depths = {"all": range(len(parts)), **{str(k // 2 + 1): (k, k + 1) for k in range(0, len(parts), 2)}} if len(parts) > 2 else {"all": range(len(parts))}
look = {}
for name, g in depths.items():
    cut = slice(int(ends[g[0]]), int(ends[g[-1] + 1]))
    axes = Axes(v[:, cut], [parts[k] for k in g], device)
    if axes.K < 20:
        print("too few components, left out:", name)
        continue
    C0 = sum(torch.cov(axes(d[:, cut]).double().T) for d in lost) / len(lost)
    W = inverse_root(C0 + 1e-6 * torch.eye(axes.K, device=device, dtype=torch.float64) * C0.diagonal().mean())
    q, _ = torch.linalg.qr(torch.randn(axes.K, min(a.directions, axes.K), generator=torch.Generator().manual_seed(0), dtype=torch.float64))
    look[name] = cut, axes, (W @ q.to(device)).float()
print(a.network, "components", {n: l[1].K for n, l in look.items()}, f"{time.time() - start:.0f}s", flush=True)

C = {n: torch.zeros(len(SETS), 2, 2, l[2].shape[1], l[2].shape[1], dtype=torch.float64) for n, l in look.items()}
for k, s in enumerate(SETS):
    chosen = drawn(len(array(s)), a.images, 4)
    half = torch.from_numpy(np.random.RandomState(5).permutation(len(chosen)) % 2).to(device)
    for state in (0, 1):
        x = features(s, chosen, state == 1, channels)
        for n, (cut, axes, W) in look.items():
            y = (axes(x[:, cut]) @ W).double()
            for h in (0, 1):
                C[n][k, state, h] = torch.cov(y[half == h].T).cpu()
    print(a.network, s, len(chosen), f"{time.time() - start:.0f}s", flush=True)
R = {n: relations(c) for n, c in C.items()}
os.makedirs(a.out, exist_ok=True)
np.savez(f"{a.out}/{a.network}{'_even' if a.even else ''}.npz", names=np.array(SETS), depths=np.array(list(R)), R=np.array([r[0] for r in R.values()]), noise=np.array([r[1] for r in R.values()]))
