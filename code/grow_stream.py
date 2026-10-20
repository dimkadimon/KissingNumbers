"""Streamed local search for a larger admissible set of P48p lines.

A class is a set of sign-canonical norm-6 lines S with |<c,c'>| <= 2 for distinct c,c' in S
(tightness = number of conflicts of a candidate against S).  This is the search that found the
7,108-line class of this repository: starting from the 7,082-line class it adds 31 lines in 50
batches, deleting none.

Each batch draws `--batch` random automorphisms of P48p, forms all images of the current class
lines (candidates), and keeps only the candidates with at most `--maxtight` conflicts against
the current solution.  A local search restricted to the kept candidates then runs free adds
(tightness 0), (1,2)-swaps and random (1,1)-swaps as plateau moves.  Keeping only
low-tightness candidates is what makes the batch fit in memory: the conflict counts are
maintained incrementally as lines enter and leave the solution.

usage:
  python code/grow_stream.py --batches 50 --batch 20 --out /tmp/class_grown.npy
  python code/grow_stream.py --batches 50 --patch data/class_patch.json

Without --start the search begins from the class that data/class_patch.json currently
describes (i.e. the fetched class plus the patch); --start takes a .npy of integer rows
instead.  --patch writes the difference to the fetched class, which is the form in which the
repository stores it.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import liftlib as L
import coverage as C

ap = argparse.ArgumentParser()
ap.add_argument('--start', default=None,
                help='start class (.npy); default: the current grown class')
ap.add_argument('--batches', type=int, default=20)
ap.add_argument('--batch', type=int, default=20, help='images per batch')
ap.add_argument('--maxtight', type=int, default=2)
ap.add_argument('--ls_iters', type=int, default=400)
ap.add_argument('--seed', type=int, default=11)
ap.add_argument('--out', default=None)
ap.add_argument('--patch', default=None,
                help='write the difference to the fetched class as a patch (.json)')
a = ap.parse_args()

G = L.load_gram()
gens = L.load_gens()
rng = np.random.default_rng(a.seed)


def conf_mask(V, vec):
    """|<v,vec>_G| > 2 for rows v of V (int64)."""
    return np.abs(V @ (G @ vec)) > 2


def run_batch(S, seed):
    """S: (n,48) admissible int64. Returns improved S (admissible)."""
    mats = C.build_pool(a.batch, G, gens, words=170, seed=seed)
    raw = np.vstack([L.canon_rows(S @ M).astype(np.int64) for M in mats])
    raw = np.unique(raw, axis=0)
    base = set(map(bytes, S.astype(np.int8)))
    raw = np.array([r for r in raw if bytes(r.astype(np.int8)) not in base], dtype=np.int64)
    # tightness vs S, chunked
    GS = G @ S.T
    keep, kt = [], []
    for i in range(0, len(raw), 1000):
        ip = raw[i:i + 1000] @ GS
        t = (np.abs(ip) > 2).sum(1)
        m = t <= a.maxtight
        keep.append(raw[i:i + 1000][m]); kt.append(t[m])
    U = np.vstack(keep); del raw
    print('  batch seed', seed, 'kept candidates', len(U), flush=True)
    if len(U) == 0:
        return S
    # local search on (S, U)
    slots = [r for r in S]                 # current solution as list of vectors
    uidx = [-1] * len(S)                   # universe index of each slot (-1 base)
    alive = [True] * len(S)
    inU = np.zeros(len(U), bool)
    tight = np.zeros(len(U), np.int64)
    sumid = np.zeros(len(U), np.int64)
    for s in range(len(S)):
        m = conf_mask(U, S[s])
        tight += m; sumid += m * (s + 1)

    def add(u):
        s = len(slots)
        slots.append(U[u].copy()); uidx.append(u); alive.append(True)
        m = conf_mask(U, U[u])
        tight[:] += m; sumid[:] += m * (s + 1)
        inU[u] = True

    def rem(s):
        alive[s] = False
        m = conf_mask(U, slots[s])
        tight[:] -= m; sumid[:] -= m * (s + 1)
        if uidx[s] >= 0:
            inU[uidx[s]] = False

    def free_adds():
        k = 0
        while True:
            idx = np.flatnonzero((tight == 0) & (~inU))
            if len(idx) == 0:
                return k
            add(idx[0]); k += 1

    def two_improve():
        one = np.flatnonzero((tight == 1) & (~inU))
        if len(one) < 2:
            return False
        sl = sumid[one] - 1
        order = np.argsort(sl, kind='stable')
        one, sl = one[order], sl[order]
        cuts = np.flatnonzero(np.diff(sl)) + 1
        for grp in np.split(np.arange(len(one)), cuts):
            if len(grp) < 2:
                continue
            s = int(sl[grp[0]])
            ids = one[grp]
            if len(ids) > 300:
                ids = ids[rng.permutation(len(ids))[:300]]
            V = U[ids]
            ipm = np.abs(V @ G @ V.T)
            np.fill_diagonal(ipm, 99)
            pr = np.argwhere(ipm <= 2)
            if len(pr):
                i, j = pr[0]
                rem(s); add(ids[i]); add(ids[j])
                return True
        return False

    def plateau_swap():
        one = np.flatnonzero((tight == 1) & (~inU))
        if len(one) == 0:
            return False
        u = one[rng.integers(len(one))]
        rem(int(sumid[u] - 1)); add(u)
        return True

    best = sum(alive)
    best_slots = [slots[s] for s in range(len(slots)) if alive[s]]
    stall = 0
    for it in range(a.ls_iters):
        if free_adds() or two_improve():
            stall = 0
            cur = sum(alive)
            if cur > best:
                best = cur
                best_slots = [slots[s] for s in range(len(slots)) if alive[s]]
            continue
        stall += 1
        if stall > 30:
            for _ in range(2):
                if not plateau_swap():
                    break
            stall = 0
    out = np.array(best_slots, dtype=np.int64)
    return out


def verify(S):
    ipm = np.abs(S.astype(np.float64) @ G.astype(np.float64) @ S.T.astype(np.float64))
    np.fill_diagonal(ipm, 0)
    return bool((ipm <= 2 + 1e-9).all()) and bool((np.einsum('ij,jk,ik->i', S, G, S) == 6).all()) \
        and len(np.unique(S, axis=0)) == len(S)


if a.start:
    S0 = np.load(a.start).astype(np.int64)
else:
    S0 = L.load_class(grown=True)
S = L.canon_rows(S0).astype(np.int64)
assert verify(S), 'start class is not admissible'
print('start', len(S), flush=True)
t0 = time.time()
for b in range(a.batches):
    seed = a.seed * 1000 + b
    S_new = run_batch(S, seed)
    if len(S_new) > len(S):
        assert verify(S_new), 'verification failed'
        S = S_new
        if a.out:
            np.save(a.out, S.astype(np.int8))
        print('batch', b, 'NEW SIZE', len(S), 'time', round(time.time() - t0), flush=True)
    else:
        print('batch', b, 'size', len(S), 'time', round(time.time() - t0), flush=True)
print('final', len(S), 'verified', verify(S), flush=True)
if a.out:
    np.save(a.out, S.astype(np.int8))

if a.patch:
    # store only the difference to the fetched class: added lines, removed indices
    base = L.canon_rows(L.load_class(False)).astype(np.int16)
    key = set(map(tuple, base.tolist()))
    grow = L.canon_rows(S).astype(np.int16)
    keep = [r for r in grow.tolist() if tuple(r) in key]
    add = [r for r in grow.tolist() if tuple(r) not in key]
    kept = set(map(tuple, keep))
    drop = [i for i, r in enumerate(base.tolist()) if tuple(r) not in kept]
    assert len(keep) + len(add) == len(S)
    json.dump({"base_lines": int(len(base)), "lines": int(len(S)),
               "remove_indices": drop, "add_lines": add}, open(a.patch, 'w'))
    print(f'wrote {a.patch}: {len(base)} + {len(add)} - {len(drop)} = {len(S)} lines')
