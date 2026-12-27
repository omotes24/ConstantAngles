"""The law of powers (Section 4, Appendix F).

R: the table of relations of n sets of images seen by one network [n, n], symmetric, 1 on the diagonal.  The law:

    R  =  [ M^t ]          [ . ]: rows and columns scaled so that the diagonal is 1

with one matrix M for all networks and one number t, the exponent, for each network.  M is handled by its logarithm L, M^t = exp(t L).
"""

import itertools

import numpy as np
from scipy.optimize import minimize_scalar


def scaled(P):
    """rows and columns scaled so that the diagonal is 1"""
    d = np.sqrt(np.diag(P))
    return P / d[:, None] / d[None]


def off_diagonal(n):
    return ~np.eye(n, dtype=bool)


def upper(R):
    """the relations of all pairs of different sets"""
    return R[np.triu_indices(len(R), 1)]


def power(R, p, floor=1e-6):
    """[R^p] of a table R;  floor: smallest eigenvalue (an estimated table can have one just below 0)"""
    w, v = np.linalg.eigh((R + R.T) / 2)
    return scaled((v * np.maximum(w, floor) ** p) @ v.T)


def best_power(R, target):
    """the p for which [R^p] comes closest to another table"""
    o = off_diagonal(len(R))
    return float(minimize_scalar(lambda p: ((power(R, p) - target)[o] ** 2).sum(), bounds=(0.05, 3), method="bounded").x)


def table(L, t):
    """[exp(t L)]"""
    return _forward(L, t)[0]


def exponent(L, R, pairs=None):
    """the exponent of a network with the table R, from the pairs of sets where the mask `pairs` is true (default: all)"""
    pairs = off_diagonal(len(R)) if pairs is None else pairs
    loss = lambda q: ((table(L, np.exp(q)) - R)[pairs] ** 2).sum()
    return float(np.exp(minimize_scalar(loss, bounds=(-4, 4), method="bounded").x))


def one_matrix(tables, steps=600, rate=0.02):
    """L = log M and the exponents, from the tables of many networks: least squares, every table with the same weight.

    The scale of L (t -> c t, L -> L / c) is free; here every row of L has a root mean square of 1.  L is symmetric with trace 0, nothing else is assumed."""
    n, m = len(tables[0]), len(tables)
    o = off_diagonal(n)
    weight = [1 / ((1 - R)[o] ** 2).sum() for R in tables]
    L = np.mean([(lambda X: X / np.linalg.norm(X))(_centred(_log(R))) for R in tables], 0)
    L *= np.sqrt(n) / np.linalg.norm(L)
    q = np.log([exponent(L, R) for R in tables])
    m1 = m2 = v1 = v2 = 0.0
    for s in range(1, steps + 1):  # Adam
        g1, g2 = np.zeros_like(L), np.zeros(m)
        for i, R in enumerate(tables):
            P, cache = _forward(L, np.exp(q[i]))
            a, b = _gradient(L, (P - R) * o * weight[i], cache)
            g1 += a
            g2[i] = b * np.exp(q[i])
        g1 = _centred(g1)
        m1, v1, m2, v2 = 0.9 * m1 + 0.1 * g1, 0.999 * v1 + 0.001 * g1**2, 0.9 * m2 + 0.1 * g2, 0.999 * v2 + 0.001 * g2**2
        b1, b2, h = 1 - 0.9**s, 1 - 0.999**s, rate * min(1, 3 * (1 - s / steps) + 0.02)
        L = _centred(L - 0.3 * h * (m1 / b1) / (np.sqrt(v1 / b2) + 1e-9))
        q = q - h * (m2 / b1) / (np.sqrt(v2 / b2) + 1e-9)
        k = np.linalg.norm(L) / np.sqrt(n)
        L, q = L / k, q + np.log(k)
    return L, np.exp(q)


def predict(L, R):
    """every relation of a network from L and one exponent;  for the pair X, Y the exponent comes from the pairs that contain neither X nor Y"""
    n = len(R)
    P, o = np.eye(n), off_diagonal(n)
    for x, y in itertools.combinations(range(n), 2):
        pairs = o.copy()
        pairs[[x, y]] = pairs[:, [x, y]] = False
        P[x, y] = P[y, x] = table(L, exponent(L, R, pairs))[x, y]
    return P


def score(R, P):
    """r: correlation;  explained: share of the differences between the pairs that the prediction explains;  error: relative to 1 - R (root mean squares)"""
    r, p = upper(R), upper(P)
    return dict(
        r=float(np.corrcoef(p, r)[0, 1]),
        explained=float(1 - ((p - r) ** 2).sum() / ((r - r.mean()) ** 2).sum()),
        error=float(np.sqrt(((p - r) ** 2).mean() / ((1 - r) ** 2).mean())),
    )


def along_the_axes(L, R):
    """log variance of a network along the axes of M, against log M itself: a straight line with the slope t (Section 4.4)
    -> x, y: one value for every axis;  c: median absolute correlation between two axes (0 if the axes are shared)"""
    w, v = np.linalg.eigh(L)
    d = np.sqrt(np.diag((v * np.exp(exponent(L, R) * w)) @ v.T))
    B = v.T @ (R * d[:, None] * d[None]) @ v
    s = np.diag(B)
    g = s > 0
    c = np.abs(B / np.sqrt(np.outer(np.abs(s), np.abs(s))))[np.ix_(g, g)]
    return w[g], np.log(s[g]), float(np.median(upper(c)))


# ---- inside


def _centred(L):
    L = (L + L.T) / 2
    return L - np.trace(L) / len(L) * np.eye(len(L))


def _log(R, floor=1e-4):
    w, v = np.linalg.eigh((R + R.T) / 2)
    return (v * np.log(np.maximum(w, floor * w.max()))) @ v.T


def _forward(L, t):
    w, v = np.linalg.eigh(L)
    e, D = np.exp(t * w), w[:, None] - w[None]
    same = np.abs(D) < 1e-9
    K = np.where(same, t * e[:, None], (e[:, None] - e[None]) / np.where(same, 1, D))  # divided differences of exp(t x)
    E = (v * e) @ v.T
    d = np.sqrt(np.diag(E))
    return E / d[:, None] / d[None], (v, K, E, d)


def _gradient(L, S, cache):
    """of sum(S * [exp(t L)]) with respect to L and t;  S: symmetric, 0 on the diagonal"""
    v, K, E, d = cache
    P = E / d[:, None] / d[None]
    G = S / d[:, None] / d[None]
    G = G - np.diag((S * P).sum(1) / d**2)
    return v @ ((v.T @ G @ v) * K) @ v.T, float((G * (L @ E)).sum())
