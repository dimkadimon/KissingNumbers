"""Stage 3 of the class search: (r, r+1) exchanges on top of grow_stream.py.

grow_stream.py can only add a candidate whose tightness is 0, or exchange one class line for
two candidates of tightness 1.  This variant adds the moves it cannot make: candidates that
share the *same* set of r <= 3 blocking class lines can be exchanged for that set whenever r+1
of them are mutually compatible.  Blocker sets are recomputed from scratch for each attempt, so
the move does not depend on the incremental tightness counters.  Run it many times from the
current best class with fresh seeds (--seed), which makes it a randomised hill climb with
restarts; that is how the 7,193-line class of this repository was found.

usage:
  python code/grow_stream2.py --start /tmp/best.npy --batches 12 --batch 20 --multi 3 \
         --ls_iters 300 --seed 400000 --out /tmp/cand.npy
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
ap.add_argument('--multi', type=int, default=3,
                help='largest blocker-set size r for (r,r+1) exchanges (0 disables)')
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


    def alive_slots():
        return [s for s in range(len(slots)) if alive[s]]

    def multi_improve(rmax):
        """One (r, r+1) exchange for r <= rmax.

        Candidates that share the *same* set of r blocking solution lines can be exchanged
        for that set, provided r+1 of them are mutually compatible.  The blocker sets are
        recomputed from scratch here (the cheap moves above do not maintain them), which also
        makes this independent of any drift in the incremental tightness bookkeeping.
        """
        sol = alive_slots()
        if len(sol) == 0:
            return False
        Ssol = np.array([slots[s] for s in sol], dtype=np.int64)
        cand = np.flatnonzero(~inU)
        if len(cand) == 0:
            return False
        C = U[cand]
        sig = []
        for i in range(0, len(C), 200):
            ip = np.abs(C[i:i + 200] @ G @ Ssol.T) > 2
            for row in ip:
                idx = np.flatnonzero(row)
                sig.append(tuple(idx.tolist()) if len(idx) <= rmax else None)
        groups = {}
        for k, g in enumerate(sig):
            if g is not None:
                groups.setdefault(g, []).append(k)
        # try larger r first: (2,3) and (3,4) are the moves the cheap steps cannot make
        for g in sorted(groups, key=lambda t: (-len(t), t)):
            ids = groups[g]
            need = len(g) + 1
            if len(ids) < need:
                continue
            if len(ids) > 200:
                ids = ids[rng.permutation(len(ids))[:200]]
            V = C[ids]
            ipm = np.abs(V @ G @ V.T) <= 2
            np.fill_diagonal(ipm, True)
            pick = [0]
            for j in range(1, len(ids)):
                if all(ipm[j, p] for p in pick):
                    pick.append(j)
                    if len(pick) == need:
                        break
            if len(pick) < need:
                continue
            for s in g:
                rem(sol[s])
            for j in pick:
                add(cand[ids[j]])
            return True
        return False

    best = sum(alive)
    best_slots = [slots[s] for s in range(len(slots)) if alive[s]]
    stall = 0
    for it in range(a.ls_iters):
        if free_adds() or two_improve() or (a.multi and multi_improve(a.multi)):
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
