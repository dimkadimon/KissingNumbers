"""The whole family in one pass: S(t) for every t up to tmax.

Images are added one at a time by greedy max-coverage and S is recorded after each
addition, so a single run gives the lift in every dimension 49..48+log2(tmax).
S is then re-verified exactly for the requested checkpoints.

usage: python code/curve.py --pool 4000 --tmax 640 --out families/family_t640.npz \
                            --json results/S_curve.json --check 63 120 577
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import liftlib as L
from coverage import build_pool, incidence, greedy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grown", action="store_true",
                    help="use the enlarged class (data/class_patch.json)")
    ap.add_argument("--pool", type=int, default=4000)
    ap.add_argument("--tmax", type=int, default=640)
    ap.add_argument("--seed", type=int, default=909)
    ap.add_argument("--out", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--check", type=int, nargs="*", default=[])
    a = ap.parse_args()

    t0 = time.time()
    G, gens, cls = L.load_gram(), L.load_gens(), L.load_class(a.grown)
    rng = np.random.default_rng(a.seed + 1)
    proj = rng.integers(-2 ** 29, 2 ** 29, size=(48, 2)).astype(np.int64)
    mats = build_pool(a.pool, G, gens, seed=a.seed)
    print(f"pool {len(mats)} [{time.time()-t0:.0f}s]", flush=True)
    ids, n_ids = incidence(mats, cls, proj)
    print(f"distinct lines {n_ids} [{time.time()-t0:.0f}s]", flush=True)

    sel, cov = greedy(ids, n_ids, a.tmax)
    S = {}
    c = np.zeros(n_ids, dtype=np.int16)
    for i, j in enumerate(sel):
        np.add.at(c, ids[j], 1)
        S[i + 1] = int(np.count_nonzero(c))
    print(f"S(tmax={a.tmax}) = {S[a.tmax]} [{time.time()-t0:.0f}s]", flush=True)

    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump(S, open(a.json, "w"))
        print(f"wrote {a.json}")

    fam = np.array([mats[i] for i in sel], dtype=np.int64)
    for t in a.check:
        Sx = L.union_size(fam[:t], cls)
        flag = "ok" if Sx == S[t] else "MISMATCH"
        print(f"  t={t:4d} S={Sx:8d} ({flag})  N={L.count(t, Sx):,}")
        assert Sx == S[t], "exact recount disagrees with the greedy bookkeeping"

    if a.out:
        np.savez_compressed(a.out, isometries=fam)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
