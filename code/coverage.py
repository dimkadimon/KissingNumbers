"""Choose t isometric images of the 7,077-line class to maximise the union size S.

The point count depends on the images only through S = |union_i C0 A_i|, so the
selection problem is a maximum-coverage instance: ground set = the minimal lines
of P48p, sets = the images C0 A_i, and we must choose exactly t of them.

Pipeline
--------
1. pool     -- distinct isometries A_i, drawn as random words in the three
               published generators of P48p.
2. join     -- every line of every image is reduced to a sign-canonical 64-bit key
               so that identical lines collide; this yields the incidence matrix.
3. greedy   -- repeatedly add the image covering the most still-uncovered lines.
4. ILS      -- drop k images at random, refill greedily, polish with exact 1-swaps
               (evaluate the true change in |union| for a swap (i,j)), keep if better.
5. recount  -- the final S is recomputed exactly, with no hashing at all
               (code/liftlib.union_size), and the isometries are re-checked.

usage
-----
  python code/coverage.py --t 577 --pool 4000 --perturb 20 --out families/family_t577.npz
  python code/coverage.py --t 120 --pool 4000                    # report only
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import liftlib as L

M1 = np.uint64(0x9E3779B97F4A7C15)


def build_pool(n, G, gens, words=170, seed=909):
    rng = np.random.default_rng(seed)
    mats = [np.eye(48, dtype=np.int64)]
    seen = {mats[0].tobytes()}
    while len(mats) < n:
        M = np.eye(48, dtype=np.int64)
        for _ in range(words):
            M = M @ gens[rng.integers(len(gens))]
        b = M.tobytes()
        if b in seen or not np.array_equal(M @ G @ M.T, G):
            continue
        seen.add(b)
        mats.append(M)
    return mats


def keys(V, proj):
    a = L.canon_rows(V).astype(np.int64) @ proj
    u = (a[:, 0].astype(np.uint64) * M1) ^ a[:, 1].astype(np.uint64)
    u ^= u >> np.uint64(31)
    return u.astype(np.int64)


def incidence(mats, cls, proj):
    P, n = len(mats), len(cls)
    K = np.empty(P * n, dtype=np.int64)
    for s, M in enumerate(mats):
        K[s * n:(s + 1) * n] = keys(cls @ M, proj)
    K.sort()
    keep = np.empty(len(K), dtype=bool)
    keep[0] = True
    np.not_equal(K[1:], K[:-1], out=keep[1:])
    U = K[keep]
    del K, keep
    ids = np.empty((P, n), dtype=np.int32)
    for s, M in enumerate(mats):
        ids[s] = np.searchsorted(U, keys(cls @ M, proj)).astype(np.int32)
    return ids, len(U)


def coverage(ids, n_ids, sel):
    c = np.zeros(n_ids, dtype=np.int16)
    for i in sel:
        np.add.at(c, ids[i], 1)
    return c


def greedy(ids, n_ids, t, seed=()):
    sel = list(seed)
    cov = coverage(ids, n_ids, sel) if sel else np.zeros(n_ids, dtype=np.int16)
    while len(sel) < t:
        g = (cov == 0)[ids].sum(axis=1)
        g[sel] = -1
        j = int(np.argmax(g))
        sel.append(j)
        np.add.at(cov, ids[j], 1)
    return sel, cov


def swaps(ids, sel, cov, rounds=40, cand_j=26, cand_i=8):
    """Exact best-improvement 1-swap local search."""
    for _ in range(rounds):
        g = (cov == 0)[ids].sum(axis=1)
        g[sel] = -1
        one = (cov == 1)
        loss = one[ids[np.array(sel)]].sum(axis=1)
        cj = [j for j in np.argsort(-g)[:cand_j] if j not in sel]
        ci = list(np.argsort(loss)[:cand_i])
        best, pair = 0, None
        for j in cj:
            Bj = ids[j]
            for k in ci:
                Ai = ids[sel[k]]
                na = len(Ai)
                u, inv = np.unique(np.concatenate([Ai, Bj]), return_inverse=True)
                da = np.bincount(inv[:na], minlength=len(u)).astype(np.int16)
                db = np.bincount(inv[na:], minlength=len(u)).astype(np.int16)
                oc = cov[u]
                d = int(np.count_nonzero(oc - da + db > 0)) - int(np.count_nonzero(oc > 0))
                if d > best:
                    best, pair = d, (k, j)
        if pair is None:
            break
        k, j = pair
        np.add.at(cov, ids[sel[k]], -1)
        np.add.at(cov, ids[j], 1)
        sel[k] = j
    return sel, cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grown", action="store_true",
                    help="use the enlarged class (data/class_patch.json)")
    ap.add_argument("--t", type=int, required=True)
    ap.add_argument("--pool", type=int, default=4000)
    ap.add_argument("--words", type=int, default=170)
    ap.add_argument("--seed", type=int, default=909)
    ap.add_argument("--perturb", type=int, default=20)
    ap.add_argument("--seed-family", default=None,
                    help="start from the images of an existing family (.npz)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    t0 = time.time()
    G, gens, cls = L.load_gram(), L.load_gens(), L.load_class(a.grown)
    rng = np.random.default_rng(a.seed + 1)
    proj = rng.integers(-2 ** 29, 2 ** 29, size=(48, 2)).astype(np.int64)
    n = len(cls)

    mats = build_pool(a.pool, G, gens, a.words, a.seed)
    seed_sel = []
    if a.seed_family:
        for m in L.load_family(a.seed_family)[:a.t]:
            assert L.isometry_ok(m, G)
            mats.insert(len(seed_sel), m)
            seed_sel.append(len(seed_sel))
        print(f"seeded with {len(seed_sel)} images of {a.seed_family}", flush=True)
    print(f"pool {len(mats)} [{time.time()-t0:.0f}s]", flush=True)
    ids, n_ids = incidence(mats, cls, proj)
    print(f"distinct lines in pool {n_ids} [{time.time()-t0:.0f}s]", flush=True)

    sel, cov = greedy(ids, n_ids, a.t, seed=seed_sel)
    sel, cov = swaps(ids, sel, cov)
    best = int(np.count_nonzero(cov))
    print(f"greedy+swaps S={best} (loss {a.t*n-best}) [{time.time()-t0:.0f}s]", flush=True)

    bsel, bcov = sel[:], cov.copy()
    for r in range(a.perturb):
        s2, c2 = list(bsel), bcov.copy()
        for i in rng.choice(a.t, size=max(3, a.t // 40), replace=False):
            np.add.at(c2, ids[s2[i]], -1)
            s2[i] = -1
        s2 = [i for i in s2 if i >= 0]
        s2, c2 = greedy(ids, n_ids, a.t, seed=s2)
        s2, c2 = swaps(ids, s2, c2, rounds=25)
        u = int(np.count_nonzero(c2))
        if u > best:
            best, bsel, bcov = u, s2[:], c2.copy()
            print(f"  perturb {r}: S={best} [{time.time()-t0:.0f}s]", flush=True)

    fam = np.array([mats[i] for i in bsel], dtype=np.int64)
    # exact recount, no hashing
    S = L.union_size(fam, cls)
    N = L.count(a.t, S)
    print(f"t={a.t} S={S} (exact)  N={N:,}  [{time.time()-t0:.0f}s]", flush=True)
    if a.out:
        np.savez_compressed(a.out, isometries=fam)
        # provenance of the pool, so a family can be traced back to its run
        json.dump({"t": a.t, "pool": len(mats), "words": a.words, "seed": a.seed,
                   "perturb": a.perturb, "grown_class": bool(a.grown),
                   "seed_family": a.seed_family, "S": int(S), "N": int(N),
                   "distinct_lines_in_pool": int(n_ids)},
                  open(os.path.splitext(a.out)[0] + ".pool.json", "w"), indent=1)
        print(f"wrote {a.out} (+ .pool.json)")


if __name__ == "__main__":
    main()
