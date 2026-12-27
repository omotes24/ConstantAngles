# Vision Networks Differ by One Exponent: code and results

R is the table of relations of n sets of images seen by one network: how alike two sets look, for every pair of sets.
For every network, before and after learning, whatever its architecture and its goal,

    R  =  [ M^t ]          [ . ]: rows and columns scaled so that the diagonal is 1

with one matrix M for all networks and one number t for each network. The law is about how a network sees sets of images, not about its weights or the map from its input to its output.

```
onematrix/          the package
  law.py              powers of a matrix, the fit of one matrix, the exponent, the prediction            (4, F)
  relation.py         disorder, positions of the sets, the table of relations                            (3, E)
  features.py         two numbers for every channel, principal components that stand out from noise      (3.1, B)
  networks.py         the networks, before and after learning                                            (3.4, C)
  sets.py             the seventeen sets of images                                                       (3.4, D)
scripts/
  recompute.py        the main numbers of the paper, from results/ alone
  measure.py          images -> the table of relations of a network (GPU)
  predict.py          a network of your own: its exponent, and how well the law predicts its relations
data_prep/
  prepare.py          folders of pictures -> arrays of 256 x 256 pixels
results/            the tables of all networks, the matrix and the numbers of the paper
```

In parentheses: the sections and appendices of the paper.

## The numbers of the paper, without images

```bash
python scripts/recompute.py --quick     # every network predicted from the matrix of the others: about a minute
python scripts/recompute.py             # all main numbers: about a quarter of an hour
```

needs numpy and scipy only.

```python
import numpy as np
from onematrix.law import exponent, one_matrix, power, predict, score

T = np.load("results/tables_large.npz")
others = [T[k] for k in T.files if k != "names" and not k.startswith("clip")]
L, _ = one_matrix(others)                          # log M, without CLIP
R = T["clip|all"]                                  # CLIP after learning
exponent(L, R)                                     # its one number
score(R, predict(L, R))                            # every relation from that number, against the measurement
score(R, power(T["clip0|all"], 0.5))               # the square root of the table before learning
```

| `results/` | |
|:--|:--|
| `tables_large.npz` | `<network>\|<depth>` -> table [17, 17]; `all`: all layers together; a name that ends with 0: before learning |
| `tables_64.npz`, `tables_32.npz` | pictures of 64 x 64 and 32 x 32 pixels |
| `tables_broken.npz` | 107 sets of pictures of 32 x 32 pixels, as they are and broken in eleven ways: `<set>@<way>` |
| `tables_even.npz` | two diffusion models when every picture is halved and enlarged again |
| `matrix.json` | M from all networks, in the scale in which networks before learning have the exponent 1, and all exponents |
| `numbers.json` | every number in the text of the paper |

Ways of breaking a picture in `tables_broken.npz`: `I` as it is; `P100+LO` patches and the pixels inside them in another order; `RA` `RP` `O` pixel values mixed by a random rotation between patches, inside patches, over the whole picture; `F` `FP` random phases, whole picture or patch by patch; `NP` light and dark exchanged in half of the patches; `C` `CP` colours rotated, one rotation for a picture or for a patch; `W` `WS` wavelet coefficients in another order, with other signs.

## A network of your own

1. `python data_prep/prepare.py <name> <folder>` for each of the seventeen sets and for photographs of ImageNet's training set (`imagenet_train`), see `onematrix/sets.py`.
2. Add a loader to `onematrix/networks.py`: a function that returns a `Reader` whose hooks sit on the layers to be read.
3. `IMAGES=<folder of the arrays> python scripts/measure.py --network <name>`
4. `python scripts/predict.py measured/<name>.npz`

One pair of sets is enough to fix the exponent; all other relations follow.

The weights come from their usual places: torchvision (VGG16), pytorch-fid (Inception-v3), torch.hub (DINOv2), and the hub of Hugging Face (`openai/clip-vit-large-patch14`, `facebook/DiT-XL-2-256`, `google/ddpm-church-256`). ADM: a clone of [guided-diffusion](https://github.com/openai/guided-diffusion) and its file `256x256_diffusion_uncond.pt`, given by `$GUIDED_DIFFUSION` and `$ADM_CHECKPOINT`. The small pictures were read by the public checkpoints of EDM (CIFAR-10), EDM2-XS (ImageNet-64), a VP-SDE of SVHN ([dgm_geometry](https://github.com/layer6ai-labs/dgm_geometry)), an iDDPM of CelebA ([DiffPath](https://github.com/clear-nus/diffpath)) and U-ViT-S/2, and by small networks trained by us (Appendix C.2).
