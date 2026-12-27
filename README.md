<h1 align="center">Vision Networks Differ by One Exponent</h1>

<p align="center"><b>ネットワークが違っても、画像の世界の見え方の違いは、1つの数で表せる。</b></p>

<p align="center">
<a href="paper/ja/VisionNetworksDifferByOneExponent_JA.pdf">論文 (PDF)</a>　|　<a href="paper/ja/src">TeX</a>　|　<a href="code">コード</a>　|　<a href="code/results">結果の数値</a>
</p>

<p align="center">Kotaro Omote, Jin Nakazawa　(Keio University)</p>

<p align="center"><img src="assets/fig_teaser.png" width="860" alt="17種類の画像の集合の地図。上段は1つの行列のべき乗から計算したもの、下段は4つのネットワークで実測したもの。上下の絵はほとんど同じ。"></p>

犬と猫の写真の集まりと、教会の写真の集まりは、どれだけ似て見えるか。答えは、ネットワークによって違います。
17種類の画像の集合について、どれだけ似て見えるかを表にすると、**どのネットワークの表も、共通の1つの行列のべき乗**になります。

$$\mathbf{R}_N \approx \left[\mathbf{M}^{t_N}\right]$$

$\mathbf{R}_N$ はネットワーク $N$ の表、 $[\cdot]$ は対角成分を1にそろえる操作です。
$\mathbf{M}$ はすべてのネットワークに共通で、変わるのは指数 $t_N$ という1つの数だけです。
上の図の上段は1つの行列のべき乗から計算した地図、下段は実際のネットワークで測った地図です。

> この法則は、画像の集合の**見え方**についてのものです。ネットワークの重みや、入力から出力への計算が、行列のべき乗になるという主張ではありません。

## 確かめたこと

| | |
|:--|:--|
| 15個のネットワーク、83枚の表 | 指数を1つ合わせるだけで、136通りの関係の違いの **88%** (中央値) を説明 |
| 法則を決めたあとに測った8つ | 学習前と学習後の VAE、DiT などで 88–94%。拡散モデルの2つは低く (教会 70%、ADM 39%)、画像処理の跡をそろえると上がる |
| 指数は、測る画像によらない | 共通の集合がない2つの組で測った指数の相関は 0.99 |
| 行列は、学ぶ前からある | 写真を一度も見ていないネットワークだけから求めた行列でも、91% を説明 (32×32画素) |

行列は、予測したいネットワークと同じ構造のものを除いて求めています。

## 指数は、何を学んだかを表す

<p align="center"><img src="assets/fig_depth.png" width="860" alt="深さごとの指数。見分けることを学ぶネットワークでは深い層ほど下がり0.5に近づく。VAEでは1のまま。"></p>

- 画像を元に戻すことを学ぶ VAE では、学習前と同じ、ほぼ **1** のままです。
- 見分けることを学ぶネットワークでは、深い層ほど下がり、CLIP、DINOv2、Inception-v3 の最後の層で **0.56–0.61** に集まります。

そのため、学習前の CLIP の表の**平方根**をとるだけで、学習後の CLIP の表に近いものが得られます (誤差は 69% から 14% に下がります)。

<p align="center"><img src="assets/fig_root.png" width="860" alt="学習前のCLIPの表、その平方根、学習後のCLIPの表。平方根と学習後の表はよく似ている。"></p>

## すぐに試す

画像も GPU も要りません。

```bash
cd code
pip install numpy scipy
python scripts/recompute.py --quick     # どのネットワークも、ほかのネットワークの行列から予測する (1分ほど)
```

```python
import numpy as np
from onematrix.law import exponent, one_matrix, predict, score

T = np.load("results/tables_large.npz")
others = [T[k] for k in T.files if k != "names" and not k.startswith("clip")]
L, _ = one_matrix(others)                      # CLIP を除いて求めた行列の対数
score(T["clip|all"], predict(L, T["clip|all"]))  # CLIP の関係を、指数1つで予測する
```

自分のネットワークの指数を測る方法は、[code/README.md](code/README.md) にあります。

## 限界

- 1次の近似です。残りの誤差 (中央値 14%) は、測定の雑音 (5%) より大きく、法則からの本物の外れを含みます。
- 1枚ごとの画像どうしの関係では、行列は共有されません。多くの画像をまとめて見たときの法則です。
- 32×32画素の画像では、学習しても指数はほとんど変わりません。
- 確かめたのは、写真を中心とする画像と、視覚のネットワークだけです。

## 引用

```bibtex
@misc{omote2026exponent,
  title  = {Vision Networks Differ by One Exponent},
  author = {Kotaro Omote and Jin Nakazawa},
  year   = {2026},
  url    = {https://github.com/omotes24/ConstantAngles}
}
```
