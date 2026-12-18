"""Exact integer reconstruction; a short decomposition is not a proof of minimality."""
from dataclasses import dataclass
from itertools import permutations
import json
import math
from pathlib import Path
import re
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp

PILOT = ('B4_16_1', 'B6_36_1', 'B8_64_1', 'B10_100_1', 'B12_144_1', 'B16_256_1',
         'B24_576_1', 'B32_1024_1', 'B64_4096_1', 'B16_16_6', 'B32_32_1', 'B64_64_1')
SIZES = (*range(3, 17), 24, 32, 48, 64, 100)


@dataclass(frozen=True)
class Instance:
    name: str
    M: np.ndarray
    scale: int


def read_instances(root, ids=None):
    """Select matrix fields only. Follow the Rust checker's row*n+col convention."""
    expected = {f'B{n}_{k}_{i}' for n in SIZES for k in (n, n*n)
                for i in range(1, 6 if k == 10000 else 11)}
    wanted = expected if ids is None else set(ids)
    if not wanted or wanted - expected:
        raise ValueError(f'Invalid selection: {wanted - expected}')
    found = {}
    for n in SIZES:
        for k, kind in ((n, 'sparse'), (n*n, 'dense')):
            prefix = f'B{n}_{k}_'
            if not any(x.startswith(prefix) for x in wanted):
                continue
            path = Path(root)/'03-birkhoff'/'instances'/f'qbench_{n:02d}_{kind}.json'
            for key, row in json.loads(path.read_bytes()).items():
                if key == '_license':
                    continue
                name, scale = row['id'], row['scale']
                if name != prefix + str(int(key)) or row['n'] != n or name in found:
                    raise ValueError(f'Inconsistent ID or size: {name}')
                if name not in wanted:
                    continue
                flat = row['scaled_doubly_stochastic_matrix']
                if (type(scale) is not int or not 0 < scale < 2**32 or len(flat) != n*n
                        or any(type(x) is not int or not 0 <= x <= scale for x in flat)):
                    raise ValueError(name)
                M = np.array(flat, dtype=np.int64).reshape(n, n)
                if not all(np.all(M.sum(axis=a) == scale) for a in (0, 1)):
                    raise ValueError(f'Invalid line sums for {name}')
                M.flags.writeable = False
                found[name] = Instance(name, M, scale)
    if missing := wanted - found.keys():
        raise ValueError(f'Missing matrices: {missing}')
    return dict(sorted(found.items(), key=lambda item: tuple(map(int,item[0][1:].split('_')))))


def reference(root):
    text = (Path(root)/'03-birkhoff/solutions/README.md').read_text()
    return {i: (int(v), status) for i, v, status in re.findall(
        r'^\| (B\d+_\d+_\d+) \| (\d+) \| (.+?) \|', text, re.M)}


def lower_bound(M):
    """Every permutation contributes at most one positive per row/column."""
    return max(int(np.count_nonzero(M, axis=a).max()) for a in (0, 1))


def merge(terms):
    weights = {}
    for w, p in terms:
        key = tuple(map(int, p))
        weights[key] = weights.get(key, 0) + int(w)
    return [(w, p) for p, w in weights.items()]


def reconstruct(n, terms):
    out = np.zeros((n, n), dtype=np.int64)
    rows = np.arange(n)
    for w, p in terms:
        out[rows, p] += w
    return out


def verify(instance, terms):
    n = len(instance.M)
    if not terms or len(terms) != len({tuple(p) for _, p in terms}):
        raise ValueError('Empty support or repeated permutation')
    for w, p in terms:
        if (type(w) is not int or not 0 < w <= instance.scale or
                any(type(c) is not int for c in p) or sorted(p) != list(range(n))):
            raise ValueError('Invalid integer term')
    if sum(w for w, _ in terms) != instance.scale or not np.array_equal(
            reconstruct(n, terms), instance.M):
        raise ValueError(f'{instance.name}: reconstruction failed')
    return len(terms)


def solution(instance, terms):
    return {instance.name.split('_')[-1]: {
        'id': instance.name, 'n': len(instance.M), 'scale': instance.scale,
        'k': verify(instance, terms), 'optimal': False,
        'scaled_doubly_stochastic_matrix': instance.M.ravel().tolist(),
        'weights': [w for w, _ in terms], 'permutations': [c+1 for _, p in terms for c in p]}}


def assignment(mask, score):
    return linear_sum_assignment(np.where(mask, -score.astype(float), np.inf))[1]


def bottleneck(R):
    """Largest threshold supporting a perfect matching, via feasibility bisection."""
    upper = min(R.max(0).min(), R.max(1).min())
    vals = np.unique(R[(R > 0) & (R <= upper)])
    lo, hi = 0, len(vals)
    while lo < hi:
        mid = (lo + hi)//2
        try:
            linear_sum_assignment(np.where(R >= vals[mid], 0., np.inf))
        except ValueError:
            hi = mid
        else:
            lo = mid + 1
    if not lo:
        raise ValueError('No positive perfect matching')
    return int(vals[lo-1])


def recover(R):
    """Infer repeated weights from matrix entries, never from a planted witness."""
    n = len(R)
    vals, counts = np.unique(R[R > 0], return_counts=True)
    modes = np.argsort(-counts, kind='stable')
    common = vals[counts >= max(2, n//10)]
    for i in modes[:6]:
        if counts[i] < max(2, n//6):
            break
        t = int(vals[i])
        # Preserve existing frequent entries. Prefer splits exposing another one.
        score = (n+1)*3*(R == t) + 2*np.isin(R-t, common) - np.isin(R, common).astype(int)
        try:
            return t, assignment(R >= t, score)
        except ValueError:
            continue
    return None


def zero_step(R, high=False):
    """One bottleneck peel; one additional zero dominates any weight tie break."""
    n = len(R)
    t = bottleneck(R)
    sign = 1 if high else -1
    score = (R == t)*(n+1.) + sign*R/float(R[0].sum())
    return t, assignment(R >= t, score)


def peel(M, policy='zero'):
    R = M.copy()
    n = len(R)
    rows = np.arange(n)
    terms = []
    remaining = int(R[0].sum())
    while remaining:
        choice = recover(R) if policy == 'recover' else None
        if choice is None:
            choice = zero_step(R, high=policy == 'high')
        w, p = choice
        R[rows, p] -= w
        remaining -= w
        terms.append((w, p))
    return merge(terms)


def small_milp(M):
    """Exhaustive integer-weight support MILP for n<=4 only."""
    n = len(M)
    if n > 4:
        raise ValueError('MILP restricted to n<=4')
    ps = list(permutations(range(n)))
    m = len(ps)
    A = np.eye(n)[np.array(ps)].reshape(m, -1).T
    ub = np.array([M[np.arange(n), p].min() for p in ps])
    res = milp(np.r_[np.zeros(m),np.ones(m)], integrality=np.ones(2*m),
               bounds=Bounds(0,np.r_[ub,np.ones(m)]), constraints=[
                   LinearConstraint(np.c_[A,np.zeros_like(A)],M.ravel(),M.ravel()),
                   LinearConstraint(np.c_[np.eye(m),-np.diag(ub)],-np.inf,0)],
               options={'mip_rel_gap':0.0})
    if not res.success:
        raise RuntimeError(res.message)
    return [(round(float(w)), p) for w,p in zip(res.x[:m],ps) if w > .5]


def windows(terms, n):
    """Overlapping low-weight neighbourhoods where a shorter support is not ruled out."""
    ordered = sorted(terms)
    for size in (8, 14, 24, 36):
        if size >= len(terms):
            break
        for start in (0, size//2):
            if start+size > len(terms):
                continue
            sub = reconstruct(n, ordered[start:start+size])
            if lower_bound(sub) < size:
                yield sub, ordered[:start]+ordered[start+size:]
    if lower_bound(reconstruct(n, terms)) < len(terms):
        yield reconstruct(n, terms), []


def refine(M, incumbent):
    """Deterministic bounded neighbourhood search with two matching tie-breaks."""
    best = incumbent
    for sub, rest in windows(incumbent, len(M)):
        if not rest:
            break
        for policy in ('zero', 'high'):
            alt = merge(rest + peel(sub, policy))
            if len(alt) < len(best):
                best = alt
    return best


def frequency_cover(M):
    """Guess a weight dictionary, then resolve collisions using row/column availability.

    Heuristic only: a false guess is discarded, never emitted as a witness.
    """
    n = len(M)
    # With exactly n terms every full line must be a permutation of the same
    # weights. Two incompatible full lines rule out this heuristic's target.
    full = np.vstack((M, M.T))
    full = full[np.all(full > 0, axis=1)]
    if len(full) >= 2 and np.any(np.sort(full, axis=1) != np.sort(full[0])):
        return None
    vals, counts = np.unique(M[M > 0], return_counts=True)
    if len(vals) < n or np.sum(counts >= 2) < n//2:
        return None
    ranked = sorted(zip(map(int,vals),map(int,counts)), key=lambda z: (-z[1],z[0]))
    scale = int(M[0].sum())
    # Drop composite values that occur more often than a true singleton.
    candidates = []
    for skip_sums in (False, True):
        guesses, sums = [], set()
        for v, _ in ranked:
            if skip_sums and v in sums:
                continue
            sums.update(v+w for w in guesses)
            guesses.append(v)
            if len(guesses) == n:
                break
        if len(guesses) == n:
            candidates.append(guesses)
            for i in range(n-1, max(-1,n-6), -1):
                candidates.append(guesses[:i]+guesses[i+1:]+[scale-sum(guesses)+guesses[i]])
    seen = set()
    for guess in candidates:
        weights = tuple(sorted(guess))
        if weights in seen or weights[0] <= 0 or sum(weights) != scale or len(set(weights)) != n:
            continue
        seen.add(weights)
        if min(int(vals[0]), weights[0]) != weights[0]:
            continue
        placement = place_weights(M, weights)
        if placement:
            return placement
    return None


def place_weights(M, weights):
    from itertools import combinations
    n = len(M)
    rows, cols = [set(weights) for _ in range(n)], [set(weights) for _ in range(n)]
    perms = {w: [-1]*n for w in weights}
    pending = sorted((int(M[r,c]), int(r), int(c)) for r,c in zip(*np.nonzero(M)))
    # Resolve easy cells first; revisit ambiguous sums as their domains shrink.
    for size in (1,2,2,3,3,4,5,6,7,8):
        unresolved = []
        for v,r,c in pending:
            free = rows[r] & cols[c]
            if not free or sum(free) < v:
                return None
            if sum(free) == v:
                choice = free
            elif size == 1:
                choice = (v,) if (v in free and np.count_nonzero(M[r] == v) == 1
                                   and np.count_nonzero(M[:,c] == v) == 1) else None
            else:
                pool = sorted(w for w in free if w <= v)
                def candidates():
                    for length in range(1, min(size+1,len(pool))+1):
                        if math.comb(len(pool), length-1) > 25000:
                            return
                        for p in combinations(pool,length-1):
                            last = v-sum(p)
                            if (not p or last>p[-1]) and last in free:
                                yield (*p,last)
                possible = candidates()
                choice = next(possible, None)
                if choice and (len(choice)>size or next(possible, None) is not None):
                    choice = None
            if not choice:
                unresolved.append((v,r,c))
                continue
            for w in choice:
                rows[r].remove(w)
                cols[c].remove(w)
                perms[w][r] = c
        pending = unresolved
        if not pending and not any(rows):
            return [(w, tuple(p)) for w,p in perms.items()]
    return None


def beam_tail(M, incumbent, limit=14, width=4):
    """Search the lightest terms. Prune by degree, rank by nonzeros and remaining mass."""
    n = len(M)
    ordered = sorted(incumbent)
    tail, keep = ordered[:limit], ordered[limit:]
    start = reconstruct(n, tail)
    beam = [(start, [])]
    rows = np.arange(n)
    for step in range(1, len(tail)):
        children = {}
        for R, path in beam:
            threshold = bottleneck(R)
            choices = np.unique(R[(R > 0) & (R <= threshold)])
            for t in choices[-4:]:
                p = assignment(R >= t, (R == t)*(n+1.) - R/float(R[0].sum()))
                S = R.copy()
                S[rows, p] -= t
                terms = path + [(int(t), tuple(map(int,p)))]
                if not S.any():
                    return merge(terms+keep)
                if step + lower_bound(S) < len(tail):
                    children[S.tobytes()] = (S, terms)
        beam = sorted(children.values(), key=lambda pair: (
            np.count_nonzero(pair[0]), pair[0][0].sum()))[:width]
        if not beam:
            break
    return incumbent


def classical(inst):
    start, cpu = time.perf_counter(), time.process_time()
    M, history = inst.M, []
    n, lb = len(M), lower_bound(M)
    best = None
    stages = {}
    def consider(method, terms):
        nonlocal best
        k = verify(inst, terms)
        stages[method] = k
        if best is None or k < len(best):
            best = terms
            history.append({'Time': time.perf_counter()-start, 'Incumbent':k})
    if n <= 4:
        consider('integer-milp', small_milp(M))
    else:
        cover = frequency_cover(M)
        if cover:
            consider('frequency-cover', cover)
        else:
            consider('recover', peel(M, 'recover'))
            if len(best) > lb:
                consider('maxmin-low', peel(M))
            if len(best) > lb:
                consider('maxmin-high', peel(M, 'high'))
            if len(best) > lb:
                consider('lns', refine(M, best))
            if len(best) > lb and n <= 24:
                consider('beam-tail', beam_tail(M, best))
    return dict(id=inst.name, terms=best, k=len(best), bound=lb, stages=stages,
                history=history, wall=time.perf_counter()-start, cpu=time.process_time()-cpu)
