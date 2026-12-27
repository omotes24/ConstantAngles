"""What a network tells about an image (Section 3.1, Appendix B): two numbers for every channel, then principal components."""

import math

import numpy as np
import torch


def describe(h):
    """h [n, C, H, W], the maps of a layer -> u = arsinh(mean / std) and w = log sqrt(mean^2 + std^2), [n, C] each"""
    h = h.float()
    m, square = h.mean((2, 3)), (h * h).mean((2, 3))
    s = (square - m * m).clamp_min(1e-20).sqrt()
    return torch.asinh(m / s), 0.5 * square.clamp_min(1e-12).log()


def tokens(h, first=1):
    """the tokens of the image [n, tokens, C] as a map"""
    return h[:, first:].transpose(1, 2)[..., None]


def threshold(beta):
    """Gavish and Donoho (2014): threshold for the singular values of a matrix with an unknown noise level, in units of their median;
    beta: the shorter side of the matrix over the longer one"""
    low, high = (1 - math.sqrt(beta)) ** 2, (1 + math.sqrt(beta)) ** 2
    angle = np.linspace(0, math.pi, 200001)
    x = (low + high) / 2 - (high - low) / 2 * np.cos(angle)
    density = np.sqrt(np.maximum((high - x) * (x - low), 0)) / np.maximum(x, 1e-300) * np.sin(angle)
    below = np.concatenate([[0], np.cumsum(density[1:] + density[:-1])])
    median = np.interp(below[-1] / 2, below, x)  # of the Marchenko-Pastur distribution
    return math.sqrt((2 * (beta + 1) + 8 * beta / (beta + 1 + math.sqrt(beta**2 + 14 * beta + 1))) / median)


class Axes:
    """the principal components of every part of the features (u and w of every layer) that stand out from noise

    v [N, D]: features of many images, on the CPU;  parts: the sizes of the parts;  axes(v) [n, K]"""

    def __init__(self, v, parts, device, chunk=5000):
        N, ends = len(v), np.cumsum([0, *parts])
        self.device, self.sides = device, [slice(int(a), int(b)) for a, b in zip(ends, ends[1:])]
        self.mean, self.axes = (sum(c.to(device).double().sum(0) for c in v.split(chunk)) / N).float(), []
        for part in self.sides:
            S = sum(x.T @ x for c in v.split(chunk) for x in [c[:, part].to(device).float() - self.mean[part]])
            w, q = torch.linalg.eigh(S)
            w, q, sides = w.flip(0).clamp_min(0).sqrt(), q.flip(1), sorted((N, part.stop - part.start))
            self.axes.append(q[:, : int((w[: sides[0]] > threshold(sides[0] / sides[1]) * w[: sides[0]].median()).sum())].clone())
        self.K = sum(a.shape[1] for a in self.axes)

    def __call__(self, v):
        return torch.cat([(v[:, part].to(self.device).float() - self.mean[part]) @ a for part, a in zip(self.sides, self.axes)], 1)
