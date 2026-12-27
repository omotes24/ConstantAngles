"""A network of your own: its exponent, and how well the law predicts its relations.

    python scripts/predict.py measured/vae.npz [--without vae]

The matrix comes from the tables in results/tables_large.npz; --without leaves out the networks whose name starts so (the same architecture).
The sets have to be those of the paper, in the same order (onematrix/sets.py)."""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from onematrix.law import exponent, one_matrix, predict, score

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("table")
p.add_argument("--without", default="")
a = p.parse_args()
known = np.load(f"{HERE}/results/tables_large.npz")
keys = [k for k in known.files if k != "names" and not (a.without and k.startswith(a.without))]
L, t = one_matrix([known[k] for k in keys])
unit = np.mean([x for k, x in zip(keys, t) if k.split("|")[0].endswith("0") and k.endswith("|all")])  # networks before learning have the exponent 1
new = np.load(a.table)
for depth, R in zip(new["depths"], new["R"]):
    s = score(R, predict(L, R))
    print(f"{str(depth):>4s}  exponent {exponent(L, R) / unit:.2f}   correlation {s['r']:.2f}   explained {100 * s['explained']:.0f} %   error {100 * s['error']:.0f} %")
    same = os.path.basename(a.table)[:-4] + f"|{depth}"
    if same in known.files:
        print(f"      against the table of the paper: largest difference {np.abs(R - known[same]).max():.3f}")
