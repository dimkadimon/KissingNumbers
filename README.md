# Kissing numbers in dimensions 49–61

Explicit kissing configurations in $\mathbb{R}^d$ for $d=49,\dots,61$, verified in exact
integer arithmetic. The lower bound improves on the best previously published value in
**eleven** of the thirteen dimensions and matches it, at the trivial ceiling of the
construction, in the other two.

| $d$ | $k$ | $t$ | tail in $\mathbb{R}^k$ | previous best | source | **this work** | margin |
|---:|---:|---:|---|---:|---|---:|---:|
| 49 | 1 | 1 | $A_1$ (2) | 52,430,156 | Yang et al. [1] | **52,430,156** | 0 (ceiling) |
| 50 | 2 | 3 | $A_2$ (6) | 52,458,468 | Yang et al. [1] | **52,458,468** | 0 (ceiling) |
| 51 | 3 | 6 | $A_3$ (12) | 52,500,930 | Yang et al. [1] | **52,500,932** | +2 |
| 52 | 4 | 12 | $D_4$ (24) | 52,585,772 | Yang et al. [1] | **52,585,794** | +22 |
| 53 | 5 | 20 | $D_5$ (40) | 52,698,696 | Yang et al. [1] | **52,698,754** | +58 |
| 54 | 6 | 36 | $E_6$ (72) | 52,923,774 | Yang et al. [1] | **52,923,982** | +208 |
| 55 | 7 | 63 | $E_7$ (126) | 53,301,140 | Yang et al. [1] | **53,301,852** | +712 |
| 56 | 8 | 120 | $E_8$ (240) | 54,085,392 | KissingNumbers [2] | **54,089,658** | +4,266 |
| 57 | 9 | 153 | record code (306) | 54,534,176 | KissingNumbers [2] | **54,539,578** | +5,402 |
| 58 | 10 | 255 | record code (510) | 55,893,422 | KissingNumbers [2] | **55,901,666** | +8,244 |
| 59 | 11 | 302 | record code (604) | 56,505,668 | KissingNumbers [2] | **56,516,098** | +10,430 |
| 60 | 12 | 378 | $K_{12}$ (756) | 57,477,123 | KissingNumbers [2] | **57,491,040** | +13,917 |
| 61 | 13 | 577 | record code (1154) | 59,898,694 | KissingNumbers [2] | **59,935,058** | **+36,364** |

The construction, the count formula and the whole framework are due to Yang et al. [1]; the
range 49–61 was first tabulated in [2]. What is new here is the *choice of images*: the point
count depends on the images only through the size $S$ of their union, and treating that as a
maximum-coverage problem over pools of 4,000 automorphic images gives $S$ between $92\%$ and $100\%$ of the trivial bound $7077t$, which is where the margins come from.

## The construction

Let $C$ be the $52{,}416{,}000$-point minimal shell of the extremal even unimodular lattice
$P_{48p}$ of rank 48. Let $C_0\subset C$ be a set of $7{,}077$ minimal lines with
$|cGc'^T|\le 2$ for distinct lines, i.e. inner products $\le 1/3$ after normalisation. For
isometries $A_1,\dots,A_t$ of the Gram matrix, assign each line of $C_0A_i$ to the first image
that contains it; the resulting blocks $B_1,\dots,B_t$ are disjoint and satisfy the hypothesis
of the antipodal block lift [1, Thm. 2.5]. With a tail $Y\subset S^{k-1}$ consisting of $t$
antipodal pairs and $S=\bigl|\bigcup_i C_0A_i\bigr|$,

$$K(48+k)\ \ge\ 52{,}416{,}000 + 2S + 2t .$$

The images are the only free choice, and only through $S$.

## Reproduce

```sh
pip install numpy
python code/fetch_data.py          # downloads the 7,077-line class (third-party data)
python code/verify.py families/family_t640.npz --t 63 120 153 255
python code/verify.py families/family_t378.npz --t 378
python code/verify.py families/family_t577b.npz --t 577
```

`code/verify.py` re-derives every number from the stored matrices: it checks each $A_i$ is an
isometry ($A_iGA_i^T=G$), checks the class ($cGc^T=6$, $|cGc'^T|\le2$), recomputes
$S=|\bigcup_i C_0A_i|$ **without hashing** (sign-canonical integer rows, `np.unique(axis=0)`),
and prints $N=52416000+2S+2t$. Nothing is taken on trust from the search.

To search again from scratch (about 6 minutes per 100 images on 2 cores):

```sh
python code/coverage.py --t 120 --pool 4000 --out families/family_t120.npz
python code/curve.py    --pool 4000 --tmax 640 --check 63 120
```

## Contents

```
code/liftlib.py     canonical forms, exact union size, the count formula
code/coverage.py    pool of isometries, greedy max-coverage, iterated local search, 1-swaps
code/curve.py       S(t) for all t up to tmax in one pass
code/verify.py      exact independent verification of a saved family
code/fetch_data.py  downloads the third-party class file, with SHA-256 checks
families/           the saved isometry families (48x48 integer matrices)
data/external/      P48p Gram matrix and generators (Catalogue of Lattices)
data/tails/         the tail direction systems for dimensions 57-63 (MIT, from [2])
results/verified.json   the verified S and N for every claimed dimension
```

## Provenance and credits

* $P_{48p}$ (Nebe [3]), its Gram matrix and generators: Catalogue of Lattices [4].
* The $7{,}077$-line class and the lifting theorem: supplementary data and Theorem 2.5 of
  Yang et al. [1]. The class file is downloaded, not redistributed here, because that
  repository carries no explicit licence.
* The tail direction systems for $k=9,\dots,15$: the `capdirs_*.npz` files of [2] (MIT),
  shipped in `data/tails/` with attribution. They encode the best known 60° codes of
  $\mathbb{R}^k$ [5] and, for $k=12$, the 756 minimal vectors of the Coxeter–Todd lattice.
* The observation that $d=62,63$ cannot be reached by this construction is due to the
  ceiling computation in [2].

## What this method cannot do

The ceiling is $52{,}416{,}000+2\cdot7077t+2t$ and the shipped families sit at
$98.9$–$100\%$ of it. In [2] it is shown that no class family can push $d=61$ past
$60{,}574{,}780$; we are $1.1\%$ below that wall. Dimensions 62 and 63 are out of reach
(the Edel–Rains–Sloane chain [6] gives $71{,}310{,}732$ and $138{,}419{,}844$ there), and
from $d=64$, where [6] gives $331{,}737{,}984$, this family is not competitive at all.

## References

1. S. Yang, R. Zhao, J. Wu, et al., *Large-scale autonomous discovery of kissing number
   constructions*, arXiv:2609.35051 (2026).
2. `alexlegeartis/KissingNumbers`, GitHub repository (2026), `verifications/improved/dim49-63-p48-caps`.
3. G. Nebe, *Some cyclo-quaternionic lattices*, J. Algebra **199** (1998) 472–498.
4. G. Nebe and N. J. A. Sloane, *A Catalogue of Lattices*, `math.rwth-aachen.de/~Gabriele.Nebe/LATTICES/`.
5. H. Cohn, *Table of kissing number bounds*, `cohn.mit.edu/kissing-numbers/`.
6. Y. Edel, E. M. Rains and N. J. A. Sloane, *On kissing numbers in dimensions 32 to 128*,
   Electron. J. Combin. **5** (1998), arXiv:math/0207291.

## Licence

MIT, see `LICENSE`. Third-party data keeps its own terms; see `data/external/README.md`
and `data/tails/README.md`.
