"""Second classical portfolio. Requires only the matrix; comparisons live outside this module."""
from collections import Counter
from itertools import combinations, combinations_with_replacement
from math import comb
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from mbd import assignment, bottleneck, classical, lower_bound, merge, reconstruct, verify


def dictionaries(M):
    """Hypothesize an n-element multiset without assuming observed values are all singletons."""
    n = len(M)
    total = int(M[0].sum())
    freq = Counter(map(int, M[M > 0]))
    ranked = sorted(freq, key=lambda v: (-freq[v], v))
    # Include duplicate weights: a highly frequent value may be used more than once.
    seen = set()
    for drop in range(1, 4 if n <= 12 else 2):
        pool = ranked[:n + (3 if n <= 12 else 0)]
        if len(pool) < n - drop:
            continue
        for prefix in combinations(pool, n-drop):
            left = total - sum(prefix)
            if left < drop:
                continue
            # Two weights can each occur only inside collisions. Try splitting a
            # composite entry against one known weight before inferring the last.
            pool_extra = ranked[:n+3]
            if drop == 2 and n <= 12:
                pool_extra = sorted({v-w for v in ranked for w in (0, *prefix) if 0 < v-w < left})
            for extra in combinations_with_replacement(pool_extra, drop-1):
                last = left-sum(extra)
                if last <= 0:
                    continue
                weights = tuple(sorted((*prefix, *extra, last)))
                if weights in seen:
                    continue
                seen.add(weights)
                if n<=12:
                    # Every positive value needs a subset-sum representation.
                    attainable = {0}
                    for w in weights:
                        attainable |= {s+w for s in attainable}
                    if not freq.keys() <= attainable:
                        continue
                yield weights
                if n>12 and len(seen)>2*n:
                    return


def allocate(M, weights, safe_size):
    """Resolve unambiguous entries, solve the remaining exact multicover, then edge-color.

    Equal weights share a multiplicity constraint rather than being forced into distinct
    values. Candidate pruning can miss a solution; correctness does not depend on it.
    """
    n = len(M)
    if n>12 and min(weights) != M[M>0].min():
        return None
    multiplicities = Counter(weights)
    unique = sorted(multiplicities)
    if n>12 and any(np.count_nonzero(M==w)<2 for w in unique):
        return None
    rows = [multiplicities.copy() for _ in range(n)]
    cols = [multiplicities.copy() for _ in range(n)]
    fixed = {w: np.zeros_like(M) for w in unique}
    ambiguous = {sum(ws) for k in range(2,safe_size+1) for ws in combinations(weights,k)}
    unresolved = []
    for i,j in zip(*np.nonzero(M)):
        v = int(M[i,j])
        if (n>12 and v in fixed and v not in ambiguous and
                np.count_nonzero(M[i]==v)<=multiplicities[v] and
                np.count_nonzero(M[:,j]==v)<=multiplicities[v]):
            rows[i][v] -= 1
            cols[j][v] -= 1
            fixed[v][i,j] = 1
        else:
            unresolved.append((v,int(i),int(j)))

    def decompositions(v, i, j, depth):
        free = rows[i] & cols[j]
        eligible = sorted(w for w in free.elements() if w<=v)
        if sum(eligible) == v:
            return [tuple(eligible)]
        opts=set()
        for k in range(1,min(depth,len(eligible))+1):
            if comb(len(eligible),k-1)>30000:
                break
            for prefix in combinations(eligible,k-1):
                last=v-sum(prefix)
                if last in free and (not prefix or last>=prefix[-1]) and prefix.count(last)<free[last]:
                    opts.add((*prefix,last))
        return sorted(opts)

    if n>12:
        for size in (2,2,3,3,4):
            left=[]
            for v,i,j in sorted(unresolved):
                opts=decompositions(v,i,j,size+1)
                if len(opts)==1 and len(opts[0])<=size:
                    for w in opts[0]:
                        rows[i][w]-=1
                        cols[j][w]-=1
                        fixed[w][i,j]+=1
                else:
                    left.append((v,i,j))
            unresolved=left
    if unresolved:
        # One choice per cell, with matching row and column counts per weight.
        rhs=[1]*len(unresolved)
        constraints={}
        for side, lines in enumerate((rows,cols)):
            for index,free in enumerate(lines):
                for w in unique:
                    if free[w]:
                        constraints[side,index,w]=len(rhs)
                        rhs.append(free[w])
        options=[]
        ri,ci=[],[]
        for idx,(v,i,j) in enumerate(unresolved):
            opts=decompositions(v,i,j,n if n<=12 else 8)
            if not opts:
                return None
            for opt in opts:
                eq=[idx]+[constraints[side,line,w] for w in opt for side,line in enumerate((i,j))]
                ri.extend(eq)
                ci.extend([len(options)]*len(eq))
                options.append((i,j,opt))
        A=csc_matrix((np.ones(len(ri)),(ri,ci)),shape=(len(rhs),len(options)))
        result=milp(np.zeros(len(options)),integrality=1,bounds=Bounds(0,1),
                    constraints=LinearConstraint(A,rhs,rhs),options={'node_limit':500})
        if result.x is None:
            return None
        for use,(i,j,opt) in zip(result.x,options):
            if use>.5:
                for w in opt:
                    fixed[w][i,j]+=1
    terms=[]
    for w,A in fixed.items():
        if not all(np.all(A.sum(axis=a)==multiplicities[w]) for a in (0,1)):
            return None
        for _ in range(multiplicities[w]):
            p=assignment(A>0,A)
            terms.append((w,p))
            A[np.arange(n),p]-=1
    terms=merge(terms)
    return terms if np.array_equal(reconstruct(n,terms),M) else None


def sparse_refit(M):
    for weights in dictionaries(M):
        for depth in ((0,) if len(M)<=12 else (2,3)):
            alt=allocate(M,weights,depth)
            if alt:
                return alt
    return None


def beam_refit(terms, n, width=7):
    """Rework a suffix chosen by weight. Prefer balanced residual degrees and low mass."""
    ordered=sorted(terms)
    size=min(len(ordered),max(20,n+4))
    sub=reconstruct(n,ordered[:size])
    if lower_bound(sub)>=size:
        return terms
    beam=[(sub,[])]
    rows=np.arange(n)
    for step in range(1,size):
        next_states={}
        for R,path in beam:
            bn=bottleneck(R)
            levels,counts=np.unique(R[(R>0)&(R<=bn)],return_counts=True)
            frequent=levels[np.argsort(-counts,kind='stable')[:2]]
            for t in np.unique(np.r_[levels[-3:],frequent]):
                for sign in ((-1,1) if t==bn else (-1,)):
                    score=(R==t)*(n+1.) + .25*(R==2*t)+sign*R/float(R[0].sum())
                    p=assignment(R>=t,score)
                    values=R[rows,p]
                    if values.min()!=t:
                        continue
                    child=R.copy()
                    child[rows,p]-=t
                    new_path=path+[(int(t),tuple(map(int,p)))]
                    if not child.any():
                        return merge(ordered[size:]+new_path)
                    lb=lower_bound(child)
                    if step+lb>=size:
                        continue
                    # Remove exact duplicates before truncating the beam.
                    key=child.tobytes()
                    rank=(lb+np.count_nonzero(child)/n+np.log2(child[0].sum()+1),lb)
                    next_states[key]=(rank,child,new_path)
        if not next_states:
            break
        beam=[(R,p) for _,R,p in sorted(next_states.values(),key=lambda x:x[0])[:width]]
    return terms


def enhanced(inst):
    start,cpu=perf_counter(),process_time()
    r=classical(inst)
    n=len(inst.M)
    def consider(label,terms):
        if not terms:
            return
        k=verify(inst,terms)
        r['stages'][label]=k
        if k<r['k']:
            r.update(k=k,terms=terms)
            r['history'].append({'Time':perf_counter()-start,'Incumbent':k})
    if n>4 and r['k']>n:
        _,freq=np.unique(inst.M[inst.M>0],return_counts=True)
        if freq[freq>1].sum()>=.45*freq.sum():
            consider('multicover',sparse_refit(inst.M))
        if r['k']>n:
            consider('refit-beam',beam_refit(r['terms'],n,width=7 if n<=24 else 3))
    r.update(wall=perf_counter()-start,cpu=process_time()-cpu)
    return r
