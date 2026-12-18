"""Replay all small-core measurements and test correlations with fixed marginals."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from coupled_xy import IDS,POLICIES,REPS,SEED,SHOTS,build,reduced,save,trial_seed
from mbd import read_instances,solution,verify


def marginals_product(prob):
    """Keep single-register marginals; discard all correlations."""
    joint = np.ones_like(prob)
    for i in range(prob.ndim):
        joint *= prob.sum(axis=tuple(j for j in range(prob.ndim) if i!=j),keepdims=True)
    return joint


def entanglement(psi):
    """Schmidt ranks across individual register versus remaining register cuts."""
    ranks,entropies = [],[]
    for axis,size in enumerate(psi.shape):
        cut = np.moveaxis(psi,axis,0).reshape(size,-1)
        singular = np.linalg.svd(cut,compute_uv=False)
        q = singular[singular>1e-10]**2
        ranks.append(len(q))
        entropies.append(-float(q@np.log2(q)))
    return dict(max_rank=max(ranks),max_single_entropy=max(entropies),active_cuts=sum(x>1 for x in ranks))


def sweep(core):
    """One fixed forward best-response sweep from every word, retaining ties."""
    words = core.words.copy()
    val = core.energy(words)
    for i,size in enumerate(core.sizes):
        for j in range(size):
            alt = words.copy()
            alt[:,i] = j
            new = core.energy(alt)
            take = new<val
            val[take] = new[take]
            words[take] = alt[take]
    return np.ravel_multi_index(words.T,core.sizes)


def compare(values):
    rows = []
    for label in ('raw','sweep'):
        for other in sorted({r['policy'] for r in values}-{'xy2'}):
            diff = []
            for name in sorted({r['id'] for r in values if r['n']!=10}):
                d = {r['policy']:r[label] for r in values if r['id']==name}
                diff.append(d['xy2']-d[other])
            x = np.asarray(diff)
            ci = np.quantile(np.random.default_rng(SEED).choice(x,size=(20000,len(x))).mean(axis=1),[.025,.975])
            rows.append(dict(stage=label,contrast='xy2 minus '+other,matrices=len(x),delta=float(x.mean()),
                             low=ci[0],high=ci[1],wins=int(sum(x>1e-10)),ties=int(sum(abs(x)<=1e-10)),losses=int(sum(x< -1e-10))))
    return rows


def run(root,prior,run,out):
    design = json.loads((run/'design.json').read_text())
    if (design['source']!=hashlib.sha256((prior/'runs.jsonl').read_bytes()).hexdigest()
            or design['ids']!=IDS or (design['shots'],design['reps'],design['seed'])!=(SHOTS,REPS,SEED)):
        raise ValueError('Wrong study input')
    data = read_instances(root,IDS)
    problems,_ = build(data,prior)
    fits = json.loads((run/'fits.json').read_text())['policies']
    logs = defaultdict(dict)
    for r in map(json.loads,(run/'draws.jsonl').read_text().splitlines()):
        key = (r['core'],r['method'])
        if (r['rep'] in logs[key] or len(r['words'])!=SHOTS
                or r['seed']!=trial_seed(r['core']+'/'+r['method'],r['rep'],SEED)):
            raise ValueError('Incorrect shot record')
        logs[key][r['rep']] = r['words']
    with (run/'rates.csv').open() as stream:
        reported = {(r['core'],r['method']):r for r in csv.DictReader(stream)}
    witness = {}
    for r in map(json.loads,(run/'witnesses.jsonl').read_text().splitlines()):
        key = r['core'],r['index']
        if key in witness:
            raise ValueError('Duplicate witness index')
        witness[key] = r
    out.mkdir(parents=True,exist_ok=False)
    prob_rows,states = [],[]
    problem = root/'03-birkhoff'
    with TemporaryDirectory() as tmp,(out/'rust.log').open('x') as log:
        for name,j,k,core,R,rest,base in problems:
            uid = f'{name}/{j}/{k}'
            inst = data[name]
            cost = core.direct()
            if not np.array_equal(core.energy(core.words),cost):
                raise ValueError('Energy mismatch')
            hit = cost==0
            for idx in np.flatnonzero(hit):
                w = witness.pop((uid,int(idx)))
                value,terms = core.witness(inst,R,rest,core.words[idx])
                if (w['id']!=name or value>=base or w['k']!=value or verify(inst,w['terms'])!=value
                        or json.loads(json.dumps(terms))!=w['terms']):
                    raise ValueError('Wrong witness')
                file = Path(tmp)/f'{name}_solution.json'
                file.write_text(json.dumps(solution(inst,w['terms'])))
                res = subprocess.run([problem/'check/target/release/check_birkhoff',
                       problem/f'instances/qbench_{len(inst.M):02d}_dense.json',file],
                       capture_output=True,text=True,check=True)
                if 'VALID: All 1 instances verified successfully' not in res.stdout:
                    raise ValueError(res.stdout)
                print(uid,int(idx),value,'VALID',file=log)
            expected = {'uniform':np.ones(len(hit))/len(hit)}
            for method,(_,coupled) in POLICIES.items():
                psi = reduced(core,fits[method]['angles'],coupled)
                expected[method] = np.abs(psi.ravel())**2
                if method=='xy2':
                    states.append(dict(core=uid,n=len(inst.M),**entanglement(psi)))
                    expected['independent-marginals'] = marginals_product(np.abs(psi)**2).ravel()
                    expected['matched-local'] = np.abs(reduced(core,fits[method]['angles'],False).ravel())**2
            after = hit[sweep(core)]
            for method in (*POLICIES,'uniform','anneal','descent'):
                history = logs.pop((uid,method))
                if sorted(history)!=list(range(REPS)):
                    raise ValueError('Missing repeat')
                draws = np.array(list(history.values())).ravel()
                if np.any(draws<0) or np.any(draws>=len(hit)):
                    raise ValueError('Bad product index')
                row = reported.pop((uid,method))
                if not np.isclose(hit[draws].mean(),float(row['observed']),rtol=0,atol=1e-12):
                    raise ValueError('Cannot replay shot labels')
                expected['sample-'+method] = np.bincount(draws,minlength=len(hit))/len(draws)
            for method,p in expected.items():
                if not np.isclose(p.sum(),1,rtol=0,atol=1e-10):
                    raise ValueError('Probability normalization error')
                prob_rows.append(dict(id=name,n=len(inst.M),core=uid,policy=method,raw=float(p@hit),sweep=float(p@after)))
    if logs or witness or reported:
        raise ValueError('Unmatched records')
    save(out/'entanglement.csv',states)
    save(out/'by_core.csv',prob_rows)
    matrix = []
    for name in IDS:
        group = [r for r in prob_rows if r['id']==name]
        for policy in sorted({r['policy'] for r in group}):
            a = [r for r in group if r['policy']==policy]
            matrix.append(dict(id=name,n=len(data[name].M),policy=policy,cores=len(a),
                               raw=float(np.mean([r['raw'] for r in a])),sweep=float(np.mean([r['sweep'] for r in a]))))
    save(out/'by_matrix.csv',matrix)
    save(out/'paired.csv',compare(matrix))
    for policy in sorted({r['policy'] for r in matrix}):
        test = [r for r in matrix if r['policy']==policy and r['n']!=10]
        print(policy,len(test),np.mean([r['raw'] for r in test]),np.mean([r['sweep'] for r in test]))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('root','prior','run','out'):
        ap.add_argument(key,type=Path)
    run(**vars(ap.parse_args()))
