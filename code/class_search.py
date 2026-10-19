"""Grow the class beyond the published 7,077 lines.

A class is a set of minimal lines of P48p with |c G c'^T| <= 2 for distinct lines
(equivalently inner products <= 1/3 after normalisation).  Its size is the base of
the whole lift: every extra line is worth 2 points per class image, that is 2t
points in dimension 48+k.

The search
----------
Let C be the current class.  A pool of random isometric images of C is drawn; a
pool line with at most ``maxconf`` conflicts against C can only enter a class if
those conflicting class lines leave.  So restricting to those candidates turns an
augmentation into a small maximum-independent-set problem:

    find R subset of C and A subset of the pool with
        every conflict of every a in A inside R,  A independent,  |A| > |R|,

which is solved by iterated drop-and-refill on the induced graph.  When the class
grows, the pool, the conflict counts and the graph are rebuilt around the new
class and the search continues.

This is how the 7,082-line class shipped in data/class_patch.json was found, in
six passes from the published 7,077-line class.  Each run is a hill climb from a
random pool, so a re-run will produce a class of similar but not identical size;
--save never replaces a larger class that is already stored.

usage
-----
  python code/class_search.py --iterations 6            # report only
  python code/class_search.py --iterations 6 --save     # write data/class_patch.json
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import liftlib as L


def one_iter(base, G, gens, nimg, rounds, maxconf, seed):
    rng = np.random.default_rng(seed)
    imgs, seen = [], set()
    while len(imgs) < nimg:
        M = np.eye(48, dtype=np.int64)
        for _ in range(170):
            M = M @ gens[rng.integers(len(gens))]
        if M.tobytes() in seen or not np.array_equal(M @ G @ M.T, G):
            continue
        seen.add(M.tobytes())
        imgs.append(L.canon_rows(base @ M).astype(np.int64))
    pool = np.unique(np.concatenate(imgs, axis=0).astype(np.int8), axis=0).astype(np.int64)

    nC = len(base)
    keep, conf = [], []
    for s in range(0, len(pool), 400):
        Mk = np.abs((pool[s:s + 400] @ G) @ base.T) > 2
        c = Mk.sum(axis=1)
        for k in np.nonzero(c <= maxconf)[0]:
            keep.append(s + k)
            conf.append(np.nonzero(Mk[k])[0])
    if not keep:
        return base, 0
    keep = np.array(keep)
    S = pool[keep]
    used = np.unique(np.concatenate(conf))
    print(f"  pool {len(pool)}, candidates {len(S)}, class lines at risk {len(used)}",
          flush=True)

    V = np.concatenate([base[used], S])
    n = len(V)
    A = np.zeros((n, n), dtype=bool)
    for s in range(0, n, 800):
        A[s:s + 800] = np.abs((V[s:s + 800] @ G) @ V.T) > 2
    np.fill_diagonal(A, False)
    nU = len(used)

    sel = np.zeros(n, dtype=bool)
    sel[:nU] = True
    cnt = A[:, sel].sum(axis=1).astype(np.int32)
    cur = int(sel.sum())
    best, bsel = cur, sel.copy()
    for r in range(rounds):
        k = int(rng.integers(1, maxconf + 2))
        chosen = np.nonzero(sel)[0]
        R = rng.choice(chosen, size=min(k, len(chosen)), replace=False)
        sel[R] = False
        cnt -= A[:, R].sum(axis=1).astype(np.int32)
        for _ in range(3):
            free = np.nonzero((~sel) & (cnt == 0))[0]
            free = free[free >= nU]
            if len(free) == 0:
                break
            rng.shuffle(free)
            g = 0
            for v in free:
                if not sel[v] and cnt[v] == 0:
                    sel[v] = True
                    cnt += A[:, v].astype(np.int32)
                    g += 1
            if g == 0:
                break
        new = int(sel.sum())
        if new >= cur:
            cur = new
            if new > best:
                best, bsel = new, sel.copy()
        else:
            sel = bsel.copy()
            cnt = A[:, sel].sum(axis=1).astype(np.int32)

    sel = bsel.copy()
    removed = np.nonzero(~sel[:nU])[0]
    newc = V[np.nonzero(sel[nU:])[0] + nU]
    if len(newc) == 0:
        return base, 0
    mask = np.ones(nC, dtype=bool)
    mask[used[removed]] = False
    cls = np.concatenate([base[mask], newc])
    return cls, len(cls) - nC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=6)
    ap.add_argument("--images", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=1500)
    ap.add_argument("--maxconf", type=int, default=5)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()

    G, gens = L.load_gram(), L.load_gens()
    base = L.load_class()
    start = base.copy()
    print(f"start {len(base)} lines", flush=True)
    t0 = time.time()
    maxconf = a.maxconf
    for it in range(a.iterations):
        cls, gain = one_iter(base, G, gens, a.images, a.rounds, maxconf, seed=100 + it)
        worst = 0
        for s in range(0, len(cls), 400):
            X = np.abs((cls[s:s + 400] @ G) @ cls.T)
            for k in range(len(X)):
                X[k, s + k] = 0
            worst = max(worst, int(X.max()))
        norms = set(np.einsum('ij,ij->i', cls @ G, cls).tolist())
        ok = norms == {6} and worst <= 2 and len(np.unique(cls.astype(np.int8), axis=0)) == len(cls)
        print(f"iteration {it}: {len(base)} -> {len(cls)} lines, valid={ok}, "
              f"max |<c,c'>| = {worst} [{time.time()-t0:.0f}s]", flush=True)
        if ok and len(cls) > len(base):
            base = cls
            maxconf = a.maxconf
        else:
            maxconf = min(maxconf + 1, 6)
    print(f"final {len(base)} lines ({len(base)-len(start)} more than the base class)",
          flush=True)

    if a.save and len(base) > len(start):
        path = os.path.join(L.ROOT, "data", "class_patch.json")
        if os.path.exists(path):
            old = json.load(open(path))
            if old.get("lines", 0) >= len(base):
                print(f"{path} already holds a class of {old.get('lines')} lines; "
                      f"not overwriting it with {len(base)}")
                return
        # store only what we contributed: the base indices we delete and the lines we add
        key = set(map(tuple, start.astype(np.int64).tolist()))
        keep, add = [], []
        for row in base.tolist():
            if tuple(row) in key:
                keep.append(row)
            else:
                add.append(row)
        kept = set(map(tuple, keep))
        remove = [i for i, row in enumerate(start.tolist()) if tuple(row) not in kept]
        out = {"base_lines": int(len(start)), "lines": int(len(base)),
               "remove_indices": remove, "add_lines": add}
        json.dump(out, open(path, "w"))
        print(f"wrote {path}: remove {len(remove)}, add {len(add)} "
              f"-> {len(keep) + len(add)} lines")


if __name__ == "__main__":
    main()
