"""One local sampling round. Qiskit Aer only. All objectives are minimized."""
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter, process_time
import zlib

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from mbd import assignment, bottleneck, classical, lower_bound, merge, peel, verify, windows


@dataclass
class Move:
    kind: str
    sub: np.ndarray
    rest: list
    anchor: np.ndarray
    threshold: int
    groups: list
    Q: np.ndarray


def trial_seed(name, trial, seed):
    return zlib.crc32(f'{name}/{trial}/{seed}'.encode()) & 0x7fffffff


def window(inst, incumbent, seed):
    """Select a potentially compressible neighbourhood independently of the sampler."""
    rng = np.random.default_rng(seed)
    opts = list(windows(incumbent, len(inst.M)))
    if not opts:
        return None
    sub, rest = opts[int(rng.integers(min(4,len(opts))))]
    n = len(sub)
    top = bottleneck(sub)
    levels = np.unique(sub[(sub>0) & (sub<=top)])
    # Prefer a high threshold but allow enough supported swaps for a useful search.
    for t in levels[np.unique([0,len(levels)//2, int(rng.integers(len(levels))), len(levels)-1])[::-1]]:
        score = 2.*(sub==t) + rng.random(sub.shape)
        anchor = assignment(sub>=t, score)
        ok = sub[:,anchor]>=t
        pairs = np.transpose(np.nonzero(np.triu(ok & ok.T,1)))
        if len(pairs) >= min(10,n) or t==levels[0]:
            break
    if not len(pairs):
        return None
    rng.shuffle(pairs)
    return sub, rest, anchor, int(t), pairs


def _cycle_cost(sub, anchor, pairs, threshold):
    """Fit single and pair differences of a two-step residual score around the anchor."""
    n = len(sub)
    rows = np.arange(n)
    def score(indices):
        p = anchor.copy()
        for i in indices:
            a,b = pairs[i]
            p[a],p[b] = p[b],p[a]
        R = sub.copy()
        R[rows,p] -= threshold
        if not R.any():
            return 0.
        t = bottleneck(R)
        alt = assignment(R>=t,(R==t)*(n+1.)-R/float(R[0].sum()))
        R[rows,alt] -= t
        return np.count_nonzero(R)/n + lower_bound(R) + R[0].sum()/float(sub[0].sum())
    Q = np.zeros((len(pairs),len(pairs)))
    base = score([])
    for i in range(len(pairs)):
        Q[i,i] = score([i])-base
    for i,j in combinations(range(len(pairs)),2):
        Q[i,j] = score([i,j])-base-Q[i,i]-Q[j,j]
    Q[np.abs(Q)<1e-12] = 0
    return Q / max(1e-12,float(np.max(np.abs(Q))))


def make_move(context, kind):
    sub, rest, anchor, t, pairs = context
    used = set()
    selected = []
    for a,b in pairs:
        if a not in used and b not in used:
            selected.append((int(a),int(b)))
            used.update((a,b))
        if len(selected)==(3 if kind=='xy' else 8):
            break
    if kind=='cycle':
        Q = _cycle_cost(sub,anchor,selected,t)
        return Move(kind,sub,rest,anchor,t,selected,Q)
    if kind!='xy':
        raise ValueError(kind)
    # Each selected row keeps its original column, so a perfect matching survives.
    rows = sorted(used)
    columns = anchor[rows]
    groups, edges = [], []
    for r in rows:
        allowed = [int(c) for c in columns if sub[r,c]>=t and c!=anchor[r]]
        allowed.sort(key=lambda c:(sub[r,c]!=t,sub[r,c]))
        group = [(int(r),int(anchor[r]))]+[(int(r),c) for c in allowed[:2]]
        groups.append(group)
        edges.extend(group)
    # The diagonal rewards zero-outs. Collision cost dominates the entire reward range.
    Q = np.zeros((len(edges),len(edges)))
    for i,(r,c) in enumerate(edges):
        Q[i,i] = -float(sub[r,c]==t)+.15*sub[r,c]/sub.max()
        for j in range(i):
            if c==edges[j][1]:
                Q[j,i] = len(groups)*1.15+1
    Q /= max(1.,float(Q.max()))
    return Move(kind,sub,rest,anchor,t,groups,Q)


def circuit(move, beta=None, gamma=None):
    """One layer, fixed angles in radians; use a path rather than a routed XY ring."""
    Q = move.Q
    qc = QuantumCircuit(len(Q))
    xy = move.kind=='xy'
    beta = (.32 if xy else .45) if beta is None else beta
    gamma = -1.1 if gamma is None else gamma
    if xy:
        start = 0
        for g in move.groups:
            qc.x(start)
            for j in range(len(g)-1):
                q = start+j
                qc.cry(2*np.arccos(1/np.sqrt(len(g)-j)),q,q+1)
                qc.cx(q+1,q)
            start += len(g)
    else:
        qc.h(range(len(Q)))
    # x=(1-Z)/2; omit the global phase, count upper triangular interactions once.
    for i,v in enumerate(-.5*(Q.sum(axis=0)+Q.sum(axis=1))):
        if v:
            qc.rz(gamma*v,i)
    for i,j in zip(*np.nonzero(np.triu(Q,1))):
        qc.rzz(gamma*Q[i,j]/2,int(i),int(j))
    if xy:
        start=0
        for g in move.groups:
            for q in range(start,start+len(g)-1):
                qc.rxx(2*beta,q,q+1)
                qc.ryy(2*beta,q,q+1)
            start+=len(g)
    else:
        qc.rx(2*beta,range(len(Q)))
    qc.measure_all()
    return qc


def classical_draws(move, source, shots, seed):
    rng=np.random.default_rng(seed)
    Q=move.Q
    x=np.zeros((shots,len(Q)),dtype=np.int8)
    if move.kind=='cycle':
        x[:]=rng.integers(2,size=x.shape)
        groups=[[i] for i in range(len(Q))]
    else:
        groups=[]
        start=0
        for group in move.groups:
            g=np.arange(start,start+len(group))
            x[np.arange(shots),rng.choice(g,size=shots)] = 1
            groups.append(g)
            start+=len(g)
    if source=='sa':
        energy=np.einsum('bi,ij,bj->b',x,Q,x)
        for T in np.geomspace(1.,.01,20):
            for idx in rng.permutation(len(groups)):
                g=groups[idx]
                y=x.copy()
                if move.kind=='cycle':
                    y[:,g]=1-x[:,g]
                else:
                    y[:,g]=0
                    y[np.arange(shots),rng.choice(g,size=shots)]=1
                e=np.einsum('bi,ij,bj->b',y,Q,y)
                accept=np.log(rng.random(shots)) < (energy-e)/T
                x[accept]=y[accept]
                energy[accept]=e[accept]
    elif source!='uniform':
        raise ValueError(source)
    return x


def decode(move, x):
    p=move.anchor.copy()
    if move.kind=='cycle':
        for flag,(a,b) in zip(x,move.groups,strict=True):
            if flag:
                p[a],p[b]=p[b],p[a]
        return tuple(map(int,p)), True
    rows=[group[0][0] for group in move.groups]
    cols=p[rows]
    pos={c:i for i,c in enumerate(cols)}
    allowed=move.sub[np.ix_(rows,cols)]>=move.threshold
    score=np.zeros(allowed.shape)
    start=0
    for i,g in enumerate(move.groups):
        for j,(_,c) in enumerate(g):
            score[i,pos[c]]=x[start+j]
        start+=len(g)
    valid=bool(np.all(score.sum(0)==1) and np.all(score.sum(1)==1))
    p[rows]=cols[assignment(allowed,score)]
    return tuple(map(int,p)),valid


def improve(move, counts, incumbent, limit=6):
    """Full exact completion for up to `limit` distinct decoded candidates."""
    rows=np.arange(len(move.sub))
    pool={}
    n_valid=0
    for bits,freq in counts.items():
        if len(bits)!=len(move.Q) or not set(bits)<=set('01'):
            raise ValueError('Bitstring width or encoding mismatch')
        x=np.fromiter(map(int,bits[::-1]),dtype=np.int8)
        perm,valid=decode(move,x)
        n_valid+=freq*valid
        pool[perm]=pool.get(perm,0)+freq
    def rank(p):
        v=move.sub[rows,p]
        return (-int(np.sum(v==v.min())),-int(v.min()),-pool[p],p)
    best=incumbent
    candidates=sorted(pool,key=rank)[:limit]
    for p in candidates:
        R=move.sub.copy()
        w=int(R[rows,p].min())
        if w<=0:
            raise ValueError('Unsupported permutation')
        R[rows,p]-=w
        alt=merge(move.rest+[(w,p)]+peel(R))
        if len(alt)<len(best):
            best=alt
    return best,dict(valid_rate=n_valid/sum(counts.values()),unique=len(pool),evaluated=len(candidates))


def histogram(x):
    words,counts=np.unique(x,axis=0,return_counts=True)
    return {''.join(map(str,row[::-1])):int(c) for row,c in zip(words,counts)}


def compare(inst,trial,shots,base_seed):
    seed=trial_seed(inst.name,trial,base_seed)
    for kind in ('xy','cycle'):
        for source in ('uniform','sa','qaoa'):
            start,cpu=perf_counter(),process_time()
            base=classical(inst)
            context=window(inst,base['terms'],seed)
            if context is None:
                return
            move=make_move(context,kind)
            compile_s=compile_cpu=0.
            if source=='qaoa':
                from qiskit import transpile
                sim=AerSimulator(method='statevector',max_parallel_threads=1)
                qc=circuit(move)
                tc,cc=perf_counter(),process_time()
                bound=transpile(qc,sim,optimization_level=0,seed_transpiler=seed)
                compile_s,compile_cpu=perf_counter()-tc,process_time()-cc
                counts=sim.run(bound,shots=shots,seed_simulator=seed).result().get_counts()
            else:
                counts=histogram(classical_draws(move,source,shots,seed))
            if sum(counts.values())!=shots:
                raise ValueError('Incomplete sample')
            best,stats=improve(move,counts,base['terms'])
            k=verify(inst,best)
            if k<base['k']:
                base['history'].append({'Time':perf_counter()-start-compile_s,'Incumbent':k})
            nonzero=move.Q[move.Q!=0]
            yield dict(id=inst.name,method=f'{kind}-{source}',trial=trial,seed=seed,
                       width=len(move.Q),nnz=len(nonzero),couplers=int(np.count_nonzero(np.triu(move.Q,1))),
                       range=[float(nonzero.min()),float(nonzero.max())] if len(nonzero) else [0,0],
                       shots=shots,k=k,terms=best,delta=base['k']-k,history=base['history'],
                       bound=base['bound'],wall=perf_counter()-start-compile_s,
                       cpu=process_time()-cpu-compile_cpu,compile_s=compile_s,**stats)
