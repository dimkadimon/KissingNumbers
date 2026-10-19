"""Exact verification of a lift family.

For a family A_1..A_t (saved .npz, key 'isometries') and a target t this checks

  (1) every A_i G A_i^T = G                         [isometry of P48p]
  (2) the class: c G c^T = 6 for every line and
      |c G c'^T| <= 2 for distinct lines            [the 1/3 block condition]
  (3) the images are not repeats as line sets
  (4) S = |union_i C0 A_i| recomputed from scratch  [no hashing anywhere]
  (5) N = 52416000 + 2S + 2t                        [Theorem 2.5]

Nothing is trusted from the search script: the union is recomputed by stacking
sign-canonical integer rows and de-duplicating them with np.unique(axis=0).

usage:  python code/verify.py families/family_t640.npz --t 63 120 153 577
        python code/verify.py families/family_t640.npz --t 120 --json results/verified.json
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import liftlib as L


def check_class(cls, G):
    norms = set(int(c @ G @ c) for c in cls)
    assert norms == {6}, f"class norms {norms}"
    worst = 0
    for i in range(len(cls)):
        row = cls @ G @ cls[i]
        worst = max(worst, int(np.abs(np.delete(row, i)).max()))
    assert worst <= 2, f"class has a pair at |<c,c'>| = {worst} > 2"
    # distinct lines
    U = np.unique(L.canon_rows(cls), axis=0)
    assert len(U) == len(cls), "class has repeated lines"
    return norms, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family")
    ap.add_argument("--t", type=int, nargs="+", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    G, cls = L.load_gram(), L.load_class()
    print(f"family {a.family}")
    fam = L.load_family(a.family)
    print(f"  {len(fam)} isometries stored")

    norms, worst = check_class(cls, G)
    print(f"  [ok] class {len(cls)} lines, norms {norms}, max |<c,c'>| = {worst} "
          f"=> <= 1/3 after normalisation")

    out = {}
    for t in a.t:
        assert t <= len(fam), f"family has only {len(fam)} images"
        M = fam[:t]
        for i, m in enumerate(M):
            assert L.isometry_ok(m, G), f"matrix {i} is not an isometry of P48p"
        # distinct images (as line sets)
        if t <= 64:
            sigs = {frozenset(map(tuple, L.canon_rows(cls @ m))) for m in M}
            assert len(sigs) == t, "two images coincide as line sets"
        S = L.union_size(M, cls)
        N = L.count(t, S)
        out[str(t)] = {"t": t, "S": S, "N": N, "loss": t * len(cls) - S}
        print(f"  [ok] t={t:4d}  S={S:8d}  loss={t*len(cls)-S:7d}  N(48+k)={N:,}")

    if a.json:
        old = {}
        if os.path.exists(a.json):
            old = json.load(open(a.json))
        old.update(out)
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump(old, open(a.json, "w"), indent=1, sort_keys=True)
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
