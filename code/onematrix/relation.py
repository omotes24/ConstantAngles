"""From the features of sets of images to the table of relations (Section 3)."""

import torch


def disorder(x, generator):
    """the disorder of a set: all pixels of every image in another random order;  x [n, C, H, W]"""
    n, C, H, W = x.shape
    order = torch.rand(n, H * W, generator=generator, device=x.device).argsort(1)
    return x.flatten(2).gather(2, order[:, None].expand(-1, C, -1)).view(n, C, H, W)


def inverse_root(C):
    w, v = torch.linalg.eigh(C)
    return (v * w.clamp_min(1e-9).rsqrt()) @ v.transpose(-1, -2)


def logarithm(C):
    """log C without the mean of its diagonal: a factor common to all directions is only the strength of the images"""
    w, v = torch.linalg.eigh(C)
    w = w.clamp_min(1e-12).log()
    return (v * (w - w.mean(-1, keepdim=True))[..., None, :]) @ v.transpose(-1, -2)


def relations(C):
    """C [sets, 2, 2, K, K]: covariance matrices of every set, as it is (0) and in disorder (1), from two halves of its images
    -> the table of relations [sets, sets], and its noise

    position of a set:  G = log C(disorder) - log C(set), in coordinates in which the disorder of all sets has covariance 1 on average
    relation:           <X, Y> / sqrt(<X, X> <Y, Y>),  <X, Y> = tr(G_X G_Y), the two factors from different halves"""
    C = C.double()
    W = inverse_root(C[:, 1].mean((0, 1)))
    L = logarithm(W @ C @ W)
    G = (L[:, 1] - L[:, 0]).flatten(2)
    B = G[:, 0] @ G[:, 1].T
    S = (B + B.T) / 2
    d = S.diagonal().sqrt()
    return (S / d[:, None] / d[None]).cpu().numpy(), ((B - B.T).abs() / 2 / d[:, None] / d[None]).cpu().numpy()
