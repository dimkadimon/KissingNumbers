# Kissing numbers in dimensions 49–61

**Paper:** *Improved lower bounds for the kissing number in dimensions 49 to 61*,
[arXiv:2611.01906](https://arxiv.org/abs/2611.01906) [math.MG] —
this repository is the code, data and certificates behind it.

Explicit kissing configurations in $\mathbb{R}^d$ for $d=49,\dots,61$, verified in exact
integer arithmetic. The lower bound improves on the best previously published value in **all
thirteen** dimensions, by a total margin of **506,461 points**.

| $d$ | $k$ | $t$ | tail in $\mathbb{R}^k$ | previous best | source | **this work** | margin |
|---:|---:|---:|---|---:|---|---:|---:|
| 49 | 1 | 1 | $A_1$ (2) | 52,430,156 | Yang et al. [1] | **52,430,388** | +232 |
| 50 | 2 | 3 | $A_2$ (6) | 52,458,468 | Yang et al. [1] | **52,459,164** | +696 |
| 51 | 3 | 6 | $A_3$ (12) | 52,500,930 | Yang et al. [1] | **52,502,324** | +1,394 |
| 52 | 4 | 12 | $D_4$ (24) | 52,585,772 | Yang et al. [1] | **52,588,576** | +2,804 |
| 53 | 5 | 20 | $D_5$ (40) | 52,698,696 | Yang et al. [1] | **52,703,384** | +4,688 |
| 54 | 6 | 36 | $E_6$ (72) | 52,923,774 | Yang et al. [1] | **52,932,310** | +8,536 |
| 55 | 7 | 63 | $E_7$ (126) | 53,301,140 | Yang et al. [1] | **53,316,308** | +15,168 |
| 56 | 8 | 120 | $E_8$ (240) | 54,085,392 | KissingNumbers [2] | **54,117,390** | +31,998 |
| 57 | 9 | 153 | record code (306) | 54,534,176 | KissingNumbers [2] | **54,574,792** | +40,616 |
| 58 | 10 | 255 | record code (510) | 55,893,422 | KissingNumbers [2] | **55,960,474** | +67,052 |
| 59 | 11 | 302 | record code (604) | 56,505,668 | KissingNumbers [2] | **56,583,474** | +77,806 |
| 60 | 12 | 378 | $K_{12}$ (756) | 57,477,123 | KissingNumbers [2] | **57,573,374** | +96,251 |
| 61 | 13 | 577 | record code (1154) | 59,898,694 | KissingNumbers [2] | **60,057,914** | **+159,220** |

Two things are new here. First, the *class*: the published construction uses a set of 7,077
minimal lines of $P_{48p}$ with inner products $\le 1/3$, and we grow it to **7,193** lines
(`data/class_patch.json` always against the fetched 7,077-line class). Second, the *images*: the
point count depends on the images only through the size $S$ of their union, and treating that as
a maximum-coverage problem over pools of 4,000 automorphic images gives $S$ between $92\%$ and
$100\%$ of the trivial bound $7193t$. Every line of the class is worth two points per image, so
the class growth and the coverage search both feed directly into the table.

## The construction

Let $C$ be the $52{,}416{,}000$-point minimal shell of the extremal even unimodular lattice
$P_{48p}$ of rank 48. Let $C_0\subset C$ be a set of minimal lines with
$|cGc'^T|\le 2$ for distinct lines, i.e. inner products $\le 1/3$ after normalisation. For
isometries $A_1,\dots,A_t$ of the Gram matrix, assign each line of $C_0A_i$ to the first image
that contains it; the resulting blocks $B_1,\dots,B_t$ are disjoint and satisfy the hypothesis
of the antipodal block lift [1, Thm. 2.5]. With a tail $Y\subset S^{k-1}$ consisting of $t$
antipodal pairs and $S=\bigl|\bigcup_i C_0A_i\bigr|$,

$$K(48+k)\ \ge\ 52{,}416{,}000 + 2S + 2t .$$

The class and the images are the only free choices, and the images act only through $S$.

## The class

The class problem is to find as many minimal lines of $P_{48p}$ as possible with pairwise
inner products $\le 1/3$; two lines conflict when $|cGc'^T|>2$, so a class is an independent
set in the conflict graph. Two searches are used, in sequence.

* `code/class_search.py` — conflict-filtered exchanges. A pool of random isometric images is
  drawn, the pool lines are kept that conflict with at most five class lines, the class is
  pruned to the lines at risk, and the resulting small independent-set instance is solved by
  iterated drop-and-refill. Six passes: 7,077 → 7,082 lines.
* `code/grow_stream.py` — streamed tightness-based local search. Each batch draws 20 new
  automorphisms, keeps candidates with at most two conflicts against the current class, and
  runs free adds, $(1,2)$-swaps and random $(1,1)$-swaps as plateau moves, with the conflict
  counts maintained incrementally. Fifty batches: 7,082 → 7,108 lines.
* `code/grow_stream2.py` — the same with $(r,r{+}1)$ exchanges for $r\le3$ (candidates blocked
  by the same $r$ class lines, $r+1$ of them mutually compatible), restarted from the best class
  with fresh seeds: 7,108 → **7,193** lines.

The result keeps 7,068 of the published lines, adds 125 and drops 9, and is again checked
exactly: $cGc^T=6$, $|cGc'^T|\le2$ for all pairs, distinct lines. It is stored as
`data/class_patch.json` — the lines added and the indices removed — so the (unlicensed)
third-party class file itself is still not redistributed.

Both searches are hill climbs from a known solution, not certificates: no claim of maximality is
made for 7,193 lines.

## Reproduce

```sh
pip install numpy
python code/fetch_data.py          # downloads the 7,077-line class (third-party data)
for t in 1 3 6 12 20 36 63 120 153 255 302 378 577; do
  python code/verify.py families/family_t$t.npz --grown --t $t
done
```

`code/verify.py` re-derives every number from the stored matrices: it applies
`data/class_patch.json` to the fetched class, checks each $A_i$ is an isometry
($A_iGA_i^T=G$), checks the class ($cGc^T=6$, $|cGc'^T|\le2$, distinct lines), recomputes
$S=|\bigcup_i C_0A_i|$ **without hashing** (sign-canonical integer rows, `np.unique(axis=0)`),
and prints $N=52416000+2S+2t$. Nothing is taken on trust from the search. `code/certificate.py`
runs the same checks over the whole table and writes `results/certificate.txt`, whose last line
asserts that every entry matches `results/verified.json`.

To search again from scratch (about 6 minutes per 100 images on 2 cores):

```sh
python code/coverage.py --grown --t 120 --pool 4000 --out families/family_t120.npz
python code/curve.py    --grown --pool 4000 --tmax 640 --check 63 120
```

`--seed-family families/family_tXXX.npz` starts the search from a known family, which is how the
families here were re-optimised for the enlarged class.

## Contents

```
code/liftlib.py     canonical forms, exact union size, the count formula, the class patch
code/class_search.py  grows the class by conflict-filtered exchanges (7,077 -> 7,082)
code/grow_stream.py   grows it further by streamed local search (7,082 -> 7,108)
code/grow_stream2.py  adds (r,r+1) exchanges, restarted (7,108 -> 7,193)
code/coverage.py    pool of isometries, greedy max-coverage, iterated local search, 1-swaps
code/curve.py       S(t) for all t up to tmax in one pass
code/verify.py      exact independent verification of a saved family
code/certificate.py re-checks every entry of the table and writes results/certificate.txt
code/fetch_data.py  downloads the third-party class file, with SHA-256 checks
code/figure.py      regenerates paper/fig_comparison.png from results/verified.json
families/           the isometry families, one file per tail size t
data/class_patch.json  the lines added to (and removed from) the published class
data/external/      P48p Gram matrix and generators (Catalogue of Lattices)
data/tails/         the tail direction systems for dimensions 57-61 (MIT, from [2])
results/verified.json   the verified S and N for every claimed dimension
results/certificate.txt one-line exact certificate per dimension, plus the SHA-256 of data/class_patch.json (code/certificate.py)
results/pool_stats.json pool size, word length and seed behind each shipped family
paper/              the manuscript: LaTeX source, compiled PDF, Figure 1 (arXiv:2611.01906)
```

## Provenance and credits

* $P_{48p}$ (Nebe [3]), its Gram matrix and generators: Catalogue of Lattices [4].
* The $7{,}077$-line class and the lifting theorem: supplementary data and Theorem 2.5 of
  Yang et al. [1]. The class file is downloaded, not redistributed here, because that
  repository carries no explicit licence.
* The tail direction systems for $k=9,\dots,13$: the `capdirs_*.npz` files of [2] (MIT),
  shipped in `data/tails/` with attribution. They encode the best known 60° codes of
  $\mathbb{R}^k$ [5] and, for $k=12$, the 756 minimal vectors of the Coxeter–Todd lattice.
* The observation that $d=62,63$ cannot be reached by this construction is due to the
  ceiling computation in [2].

## What this method cannot do

The ceiling of the construction is $52{,}416{,}000+2\cdot|C_0|\,t+2t$, which with 7,193 lines
is $60{,}717{,}876$ at $d=61$; the shipped family reaches $98.9\%$ of it, so at most $659{,}962$
further points are available in that dimension from any images. Dimensions 62 and 63 are out of
reach even with the enlarged class (ceiling $66{,}314{,}808$ and $70{,}861{,}416$ against
$71{,}310{,}732$ and $138{,}419{,}844$ from the Edel–Rains–Sloane chain [6]), and from $d=64$,
where [6] gives $331{,}737{,}984$, this family is not competitive at all. Every further class
line is worth $2t$ points: a class of 8,250 lines would put $d=61$ above $62.5$ million. Finding
one is the open "class problem", the same one that [2] describes for the Leech lattice and for
$\Gamma_{72}$.

## References

The paper is D. Kamenetsky, *Improved lower bounds for the kissing number in dimensions 49 to 61*,
[arXiv:2611.01906](https://arxiv.org/abs/2611.01906) (2026), doi:10.48550/arXiv.2611.01906;
the sources are in `paper/`. Works cited above:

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
