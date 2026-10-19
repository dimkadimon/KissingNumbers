"""Core routines for the P48p line-class lift.

Coordinates, conventions
-----------------------
P48p is the extremal even unimodular lattice of rank 48 (Nebe 1998).  We work in
its published integral Gram basis G, so a lattice vector is a row c of integers
and its squared norm is c G c^T.  The minimal shells of a lattice are antipodal,
so a *line* is a pair {c, -c}; we always store the representative whose first
nonzero coordinate is positive.

The lift (Yang et al. 2026, Theorem 2.5)
---------------------------------------
Let C be a kissing configuration in R^D and B_1..B_t pairwise disjoint subsets of
C with <x,x'> <= 1/3 inside each B_i.  If Y is any kissing configuration in R^k
containing t distinct antipodal pairs, then

    {(x,0)} u {((sqrt3/2) x, (eps/2) u_i)} u {(0,y)}

is a kissing configuration in R^{D+k} with |C| + sum|B_i| + |Y| points.

Here C is the 52,416,000-point minimal shell of P48p, Y is a tail with 2t points,
and the blocks are the images of a 7,077-line class C0 under isometries
A_1..A_t of P48p, made disjoint by assigning each line to the first image that
contains it.  With S = |union_i C0 A_i| the count is

    N(48+k) = 52416000 + 2S + 2t.
"""
import json
import numpy as np
import os

N48 = 52416000

# tail sizes: number of antipodal pairs t and number of points |Y| in R^k
# (see data/external/README.md for provenance of each direction system)
TAILS = {
    1: dict(t=1,    Y=2,    name="A1 (root system A1)"),
    2: dict(t=3,    Y=6,    name="A2 (root system A2)"),
    3: dict(t=6,    Y=12,   name="A3 (root system A3)"),
    4: dict(t=12,   Y=24,   name="D4 (root system D4)"),
    5: dict(t=20,   Y=40,   name="D5 (root system D5)"),
    6: dict(t=36,   Y=72,   name="E6 (root system E6)"),
    7: dict(t=63,   Y=126,  name="E7 (root system E7)"),
    8: dict(t=120,  Y=240,  name="E8 (root system E8)"),
    9: dict(t=153,  Y=306,  name="P9a record code (Cohn)"),
    10: dict(t=255, Y=510,  name="P10b record code (Cohn)"),
    11: dict(t=302, Y=604,  name="P11c record code (Cohn)"),
    12: dict(t=378, Y=756,  name="K12 (Coxeter-Todd lattice, 756)"),
    13: dict(t=577, Y=1154, name="P13 record code (Cohn)"),
    14: dict(t=966, Y=1932, name="P14 record code (Cohn)"),
    15: dict(t=1282, Y=2564, name="P15 record code (Cohn)"),
}

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXT = os.path.join(ROOT, "data", "external")


def load_gram():
    return np.load(os.path.join(EXT, "p48p_gram.npy")).astype(np.int64)


def load_gens():
    return np.load(os.path.join(EXT, "p48p_gens.npy")).astype(np.int64)


def load_class(grown=False):
    """The 7,077-line class of P48p.

    It belongs to the supplementary data of Yang et al. (arXiv:2609.35051) and is
    not redistributed in this repository; fetch it once with

        python code/fetch_data.py

    grown=True applies data/class_patch.json on top of it: the lines we delete
    from the published class and the lines we add, which together give a larger
    class of this paper.  Without the patch the published class is returned.
    """
    path = os.path.join(EXT, "class_p48_7077.npy")
    if not os.path.exists(path):
        import fetch_data
        fetch_data.main()
    cls = np.load(path).astype(np.int64)
    patch = os.path.join(ROOT, "data", "class_patch.json")
    if grown and os.path.exists(patch):
        cls = apply_patch(cls, patch)
    return cls


def apply_patch(cls, path):
    with open(path) as f:
        p = json.load(f)
    drop = set(p["remove_indices"])
    keep = [row for i, row in enumerate(cls.tolist()) if i not in drop]
    add = [list(map(int, row)) for row in p["add_lines"]]
    out = np.array(keep + add, dtype=np.int64)
    assert len(out) == p["lines"], f"patch expects {p['lines']} lines, got {len(out)}"
    return out


def canon_rows(V):
    """Sign-canonical representatives of the lines spanned by the rows of V."""
    V = np.asarray(V, dtype=np.int64)
    f = np.argmax(V != 0, axis=1)
    s = np.sign(V[np.arange(len(V)), f]).astype(np.int64)
    return (V * s[:, None]).astype(np.int8)


def isometry_ok(M, G=None):
    """M G M^T == G, i.e. M is an automorphism of the Gram matrix."""
    G = load_gram() if G is None else G
    return bool(np.array_equal(M @ G @ M.T, G))


def union_size(mats, cls=None, exact=True):
    """|union of C0 M| over the given isometries, with no hashing.

    exact=True stacks the sign-canonical integer rows and de-duplicates them with
    np.unique(axis=0).  Nothing is hashed, so the value is exact by construction.
    """
    cls = load_class() if cls is None else cls
    if not exact:
        raise NotImplementedError
    A = np.empty((len(mats) * len(cls), 48), dtype=np.int8)
    for i, M in enumerate(mats):
        A[i * len(cls):(i + 1) * len(cls)] = canon_rows(cls @ M)
    U = np.unique(A, axis=0)
    return len(U)


def count(t, S):
    """N = 52416000 + 2S + 2t  (Theorem 2.5 with |Y| = 2t)."""
    return N48 + 2 * S + 2 * t


def load_family(path):
    """Load a family saved by code/coverage.py (.npz with key 'isometries')."""
    with np.load(path) as d:
        return d["isometries"].astype(np.int64)
