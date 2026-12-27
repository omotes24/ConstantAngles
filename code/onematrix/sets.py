"""The sets of images (Appendix D).  $IMAGES/<name>.npy: uint8 [N, 256, 256, 3], made by data_prep/prepare.py"""

import os

import numpy as np
import torch

SETS = ["imagenet", "inaturalist", "ninco", "openimage_o", "places365", "textures", "aircraft", "caltech101", "flowers102", "food101", "pets", "lsun_bedroom", "lsun_bridge", "lsun_church", "lsun_tower", "celeba", "ssb_hard"]
AXES = "imagenet_train"  # photographs for the principal components


def array(name):
    return np.load(f"{os.environ.get('IMAGES', 'images')}/{name}.npy", mmap_mode="r")


def drawn(n, most, seed):
    """`most` of n images at random"""
    return np.sort(np.random.RandomState(seed).permutation(n)[:most]) if most < n else np.arange(n)


def to_tensor(images, device):
    """uint8 [n, H, W, 3] -> float [n, 3, H, W] in [-1, 1]"""
    return torch.from_numpy(np.array(images)).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1.0
