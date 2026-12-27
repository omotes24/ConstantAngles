"""The main numbers of the paper from the tables of relations in results/.  No GPU, no images; about ten minutes on one core.

    python scripts/recompute.py [--quick]        --quick: only the prediction of every network (Section 4.3), about one minute
"""

import argparse
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from onematrix.law import along_the_axes, best_power, exponent, one_matrix, power, predict, score, table, upper

FIRST = ("vgg", "inception", "dino", "clip", "vgg0", "dino0", "clip0")  # the networks from which the law was found
median = lambda x: float(np.median(list(x)))


def load(name):
    z = np.load(f"{HERE}/results/{name}.npz")
    return {k: z[k] for k in z.files if k != "names"}, [str(s) for s in z["names"]]


net = lambda k: k.split("|")[0]
family = lambda k: net(k).rstrip("0")  # a network before and after learning
before = lambda k: net(k).endswith("0")

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--quick", action="store_true")
a = p.parse_args()
T, names = load("tables_large")
K, out = list(T), {}
print(len({net(k) for k in K}), "networks,", len(K), "tables,", len(names), "sets")

# 4.3  every network from the matrix of the other families
matrix, held = {}, {}
for f in sorted({family(k) for k in K}):
    rest = [k for k in K if family(k) != f]
    L, t = one_matrix([T[k] for k in rest])
    matrix[f] = L * np.mean([x for k, x in zip(rest, t) if before(k) and k.endswith("|all")])
    for k in K:
        if family(k) == f:
            held[k] = score(T[k], predict(matrix[f], T[k])) | {"exponent": exponent(matrix[f], T[k])}
for k in K:
    print(f"  {k:14s} exponent {held[k]['exponent']:.2f}  r {held[k]['r']:.2f}  explained {100 * held[k]['explained']:3.0f} %  error {100 * held[k]['error']:3.0f} %")
print(f"explained, median of the tables: {100 * median(v['explained'] for v in held.values()):.0f} %;  error {100 * median(v['error'] for v in held.values()):.0f} %")
out["held"] = held
if a.quick:
    sys.exit()

# 4.4  the axes are shared, the variance along them is a power
lines = {k: along_the_axes(matrix[family(k)], T[k]) for k in K}
print(f"log variance along the axes against that of the matrix: r {median(np.corrcoef(x, y)[0, 1] for x, y, _ in lines.values()):.3f};  between two axes {median(c for *_, c in lines.values()):.2f}")

# 4.5  the exponent does not depend on the sets
r, agree = np.random.RandomState(0), []
for _ in range(5):
    o = r.permutation(len(names))
    q = [np.log(one_matrix([T[k][np.ix_(s, s)] for k in K], 400)[1]) for s in (np.sort(o[: len(o) // 2]), np.sort(o[len(o) // 2 :]))]
    agree.append(float(np.corrcoef(*q)[0, 1]))
print(f"exponents from two halves of the sets: r {median(agree):.3f}")

# 4.7  the networks that were measured after the law had been found
for n in sorted({net(k) for k in K} - set(FIRST)):
    L, _ = one_matrix([T[k] for k in K if net(k) in FIRST and family(k) != family(n)])
    s = score(T[f"{n}|all"], predict(L, T[f"{n}|all"]))
    print(f"  measured later: {n:11s} explained {100 * s['explained']:.0f} %")

# 5.3, 7.1  from network to network
L, t = one_matrix([T[k] for k in K])
t, ratio, apart = dict(zip(K, t)), [], []
for x, y in itertools.permutations(K, 2):
    if family(x) != family(y):
        ratio.append((np.log(best_power(T[x], T[y])), np.log(t[y] / t[x])))
        apart.append((abs(ratio[-1][1]), np.sqrt(((upper(T[x]) - upper(T[y])) ** 2).mean())))
print(f"{len(ratio)} ordered pairs: best power against the ratio of the exponents r {np.corrcoef(np.transpose(ratio))[0, 1]:.4f};  difference of two tables against the difference of the exponents r {np.corrcoef(np.transpose(apart))[0, 1]:.3f}")

# 6.2  the square root of CLIP before learning
s = [score(T["clip|all"], P)["error"] for P in (T["clip0|all"], power(T["clip0|all"], 0.5))]
print(f"CLIP after learning, from CLIP before learning: error {100 * s[0]:.0f} % as it is, {100 * s[1]:.0f} % after a square root (best power {best_power(T['clip0|all'], T['clip|all']):.2f})")

# 4.8  small pictures
for name in ("tables_64", "tables_32"):
    S, _ = load(name)
    kind = lambda k: "small" if k.startswith("small") and k != "small_transformer" else k.rstrip("0")  # the small networks share an architecture
    e = []
    for k in S:
        L, _ = one_matrix([S[q] for q in S if kind(q) != kind(k)], 400)
        e.append(score(S[k], predict(L, S[k]))["explained"])
    print(f"{name}: explained {100 * median(e):.0f} %")
json.dump(out, open(f"{HERE}/results/recomputed.json", "w"), indent=1)
