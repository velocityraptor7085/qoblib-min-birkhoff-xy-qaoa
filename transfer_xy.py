"""Frozen 8–12 row transfer test: exact reduced XY dynamics and classical controls."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_coupled import compare,marginals_product,sweep
from coupled_xy import SEED,REPS,SHOTS,phase_data,phase_energy,reduced,classical,save,trial_seed
from large_cores import IDS,connected
from layer_study import prepare
from mbd import read_instances,solution
from row_cores import Core,propagate


def gauge(J):
    """Minimize pair phase count within the family of reference-label gauges."""
    best = None
    m,n = J.shape
    for a in range(1 if m==2 else m):
        for b in range(1 if n==2 else n):
            row,col = J[:,b],J[a,:]-J[a,b]
            new = J-row[:,None]-col[None,:]
            weight = np.count_nonzero(new)
            if best is None or weight<best[0]:
                best = weight,new,row,col
    return best[1:]


def tree_edges(core):
    """Maximum spanning tree by uniform mean-square centered interaction."""
    ranked = []
    for edge,J in core.pairs.items():
        centered = J-J.mean(0)-J.mean(1)[:,None]+J.mean()
        ranked.append((-np.mean(centered**2),edge))
    group = list(range(len(core.sizes)))
    keep = set()
    for _,(i,j) in sorted(ranked):
        if group[i]!=group[j]:
            keep.add((i,j))
            group = [group[i] if v==group[j] else v for v in group]
    return keep


def sparse_phase(core,tree):
    """Exact gauge if tree=False; otherwise drop only non-tree centered interactions."""
    local,pairs,scale = phase_data(core,True)
    fields = [x.astype(float) for x in local]
    keep = tree_edges(core) if tree else set(pairs)
    new = {}
    for (i,j),J in pairs.items():
        if (i,j) in keep:
            new[i,j],row,col = gauge(J)
        else:
            row,col = J.mean(1),J.mean(0)-J.mean()
        fields[i] += row
        fields[j] += col
    return fields,new,scale


def frozen(study):
    md = json.loads((study/'design.json').read_text())
    file = study/'domains.jsonl'
    if hashlib.sha256(file.read_bytes()).hexdigest()!=md['domains_sha256'] or md['ids']!=IDS:
        raise ValueError('Wrong transfer cohort')
    for rec in map(json.loads,file.read_text().splitlines()):
        core = Core([np.asarray(row) for row in rec['rows']],rec['counts'])
        if not connected(len(core.sizes),core.pairs):
            raise ValueError('Disconnected problem')
        yield rec['id'],rec['core'],core,md['fits']


# The simulator audit and the optional hardware study must use identical
# cases. Keep the audit independent of any IBM job or recovery code.
STUDY = Path(__file__).resolve().parent/'results/large_xy'
DESIGN = 'df7e8cc892481ac5776f9e9cb89dd0139c0bb104f92ed68c2a8a057e5fbfbf2b'


def xy_cases():
    from coupled_xy import widths
    if hashlib.sha256((STUDY/'design.json').read_bytes()).hexdigest()!=DESIGN:
        raise ValueError('Changed XY design or fitted parameters')
    return [(name,uid,core,fits) for name,uid,core,fits in frozen(STUDY)
            if sum(widths(core.sizes,True))<=16]


def depth_first(rows,counts):
    """Exact feasibility, no table of words or precomputed energies needed."""
    pending = [rows]
    nodes = 0
    while pending:
        rows = pending.pop()
        nodes += 1
        while True:
            nxt = propagate(rows,counts)
            if nxt is None:
                break
            sizes = list(map(len,nxt))
            if max(sizes)==1:
                return np.array([row[0] for row in nxt]),nodes
            if sizes==list(map(len,rows)):
                i = min((i for i,x in enumerate(sizes) if x>1),key=sizes.__getitem__)
                for opt in reversed(nxt[i]):
                    pending.append(nxt[:i]+[opt[None]]+nxt[i+1:])
                break
            rows = nxt
    return None,nodes


def run(root,prior,study,out):
    md = json.loads((study/'design.json').read_text())
    if hashlib.sha256((prior/'runs.jsonl').read_bytes()).hexdigest()!=md['source_sha256']:
        raise ValueError('Wrong source')
    records = {r['id']:r for r in map(json.loads,(prior/'runs.jsonl').read_text().splitlines())}
    data = read_instances(root,IDS)
    checker = root/'03-birkhoff/check/target/release/check_birkhoff'
    out.mkdir(parents=True,exist_ok=False)
    results,details = [],[]
    with TemporaryDirectory() as tmp,(out/'rust.log').open('x') as f:
        for name,uid,c,fits in frozen(study):
            inst = data[name]
            box,rest,_,counts,_,_ = prepare(inst,records[name])
            x = counts[int(uid.split('/')[1])]
            if not np.array_equal(c.counts,np.r_[box.scale-box.C[0]@x,x]):
                raise ValueError('Wrong multiplicities')
            for i,row in enumerate(c.rows):
                if (np.any(row<0) or not np.all(row.sum(1)==c.counts)
                        or not np.all(row@np.arange(1,box.W+1)==box.R[i])):
                    raise ValueError('Invalid frozen choices')
            t = perf_counter()
            assignment,nodes = depth_first(c.rows,c.counts)
            dfs_s = perf_counter()-t
            t = perf_counter()
            energy = c.energy(c.words)
            good = energy==0
            enum_s = perf_counter()-t
            if not np.array_equal(energy,c.direct()) or (assignment is not None)!=good.any():
                raise ValueError('Disagreeing exact controls')
            if assignment is not None and not np.all(assignment.sum(0)==c.counts):
                raise ValueError('Invalid DFS placement')
            for idx in np.flatnonzero(good):
                k,terms = c.witness(inst,box.R,rest,c.words[idx])
                if k>=records[name]['k']:
                    raise ValueError('No strict gain over input')
                file = Path(tmp)/f'{name}_solution.json'
                file.write_text(json.dumps(solution(inst,terms)))
                res = subprocess.run([checker,root/f'03-birkhoff/instances/qbench_{len(inst.M):02d}_dense.json',file],
                                     check=True,capture_output=True,text=True)
                if 'VALID: All 1 instances verified successfully' not in res.stdout:
                    raise ValueError('Failed witness check')
                print(uid,idx,k,'VALID',file=f)
            exact = sparse_phase(c,False)
            if not np.array_equal(phase_energy(c.words,exact)+c.const,energy):
                raise ValueError('Gauge transformation changed cost')
            after = good[sweep(c)]
            info = dict(id=name,core=uid,n=len(inst.M),registers=len(c.sizes),states=len(good),solutions=int(sum(good)),
                        min_cost=int(energy.min()),dfs_nodes=nodes,dfs_s=dfs_s,enum_s=enum_s)
            dist = {'uniform':np.ones(len(good))/len(good)}
            for policy,phase in [('xy1',phase_data(c,True)),('local2',phase_data(c,False)),
                                 ('xy2',exact),('tree2',sparse_phase(c,True))]:
                angles = fits['xy2' if policy=='tree2' else policy]['angles']
                start = perf_counter()
                psi = reduced(c,angles,phase=phase)
                info[policy+'_s'] = perf_counter()-start
                dist[policy] = np.abs(psi.ravel())**2
                if policy=='xy2':
                    dist['independent-marginals'] = marginals_product(np.abs(psi)**2).ravel()
            for policy in ('anneal','descent'):
                start = perf_counter()
                trials = [classical(c,policy,trial_seed(uid+'/'+policy,i,SEED)) for i in range(REPS)]
                info[policy+'_s'] = (perf_counter()-start)/REPS
                dist[policy] = np.bincount(np.concatenate(trials),minlength=len(good))/(REPS*SHOTS)
            details.append(info)
            for policy,p in dist.items():
                if not np.isclose(p.sum(),1,atol=1e-10,rtol=0):
                    raise ValueError('Invalid distribution')
                results.append(dict(id=name,core=uid,n=len(inst.M),policy=policy,raw=float(p@good),sweep=float(p@after)))
    save(out/'details.csv',details)
    save(out/'by_core.csv',results)
    matrix = []
    for name in IDS:
        for policy in dist:
            vals = [r for r in results if (r['id'],r['policy'])==(name,policy)]
            if vals:
                matrix.append(dict(id=name,n=len(data[name].M),policy=policy,cores=len(vals),
                                   raw=np.mean([r['raw'] for r in vals]),sweep=np.mean([r['sweep'] for r in vals])))
    save(out/'by_matrix.csv',matrix)
    save(out/'paired.csv',compare(matrix))
    print(len(details),'cores;',sum(r['solutions']>0 for r in details),'solvable;',sum(r['solutions'] for r in details),'solutions')
    for policy in dist:
        vals = [r for r in matrix if r['policy']==policy]
        print(policy,len(vals),'matrices',np.mean([r['raw'] for r in vals]),np.mean([r['sweep'] for r in vals]))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('root','prior','study','out'):
        ap.add_argument(key,type=Path)
    run(**vars(ap.parse_args()))
