# Tail direction systems

Each `capdirs_k.npz` encodes a 60-degree code in R^k: points are `(A + B sqrt(R))/den` with
`A`, `B` integer row arrays and `c` the inner-product coefficient vector, so that for
`P = (A c) A^T + R (B c) B^T` and `Q = (A c) B^T + (B c) A^T` the Gram matrix of the
normalised points is `(P + Q sqrt(R)) / P[0,0]`.

Every file was re-checked here in exact arithmetic: all points have the same norm, the code
is antipodal (`min = -1`), every pairwise inner product is `<= 1/2`, and the numerical rank
equals `k`. Points / antipodal pairs:

| k | 9 | 10 | 11 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|
| points | 306 | 510 | 604 | 1154 | 1932 | 2564 |
| pairs (= t) | 153 | 255 | 302 | 577 | 966 | 1282 |

Source: `github.com/alexlegeartis/KissingNumbers`, `verifications/improved/dim49-63-p48-caps/data/`
(MIT licence), where they encode the best known kissing configurations of R^k (Cohn's table)
and, for k = 12, the 756 minimal vectors of the Coxeter-Todd lattice. Reproduced here with
attribution; see the repository README for the full citation list.

Note that the lift does not require the tail to be a lattice shell: any kissing configuration
of R^k containing t antipodal pairs will do, which is why the record codes above are usable.
