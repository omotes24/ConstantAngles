"""A folder of pictures -> one array.

    python data_prep/prepare.py <name> <folder> [--most 10000]     -> $IMAGES/<name>.npy, uint8 [N, 256, 256, 3]

The shorter side becomes 256 pixels (box filter and bicubic, as for ADM), then the middle is cut out.  FGVC-Aircraft: --banner 20 cuts the line with the name of the photographer at the bottom.
"""

import argparse
import os

import numpy as np
from PIL import Image

KINDS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def crop(im, side=256):
    while min(im.size) >= 2 * side:
        im = im.resize(tuple(x // 2 for x in im.size), resample=Image.BOX)
    scale = side / min(im.size)
    im = im.resize(tuple(round(x * scale) for x in im.size), resample=Image.BICUBIC)
    w, h = im.size
    return im.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name")
    p.add_argument("folder")
    p.add_argument("--most", type=int, default=10000)
    p.add_argument("--banner", type=int, default=0)
    a = p.parse_args()
    files = sorted(os.path.join(d, f) for d, _, fs in os.walk(a.folder) for f in fs if f.lower().endswith(KINDS))
    files = [files[i] for i in np.sort(np.random.RandomState(0).permutation(len(files))[: a.most])]
    out = np.zeros((len(files), 256, 256, 3), np.uint8)
    for k, f in enumerate(files):
        im = Image.open(f).convert("RGB")
        out[k] = np.array(crop(im.crop((0, 0, im.size[0], im.size[1] - a.banner)) if a.banner else im))
    folder = os.environ.get("IMAGES", "images")
    os.makedirs(folder, exist_ok=True)
    np.save(f"{folder}/{a.name}.npy", out)
    print(a.name, out.shape)
