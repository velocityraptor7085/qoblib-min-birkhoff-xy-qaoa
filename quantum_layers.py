"""XY sampling over screened multiplicity vectors. CPU Aer only, no live backend."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

sys.path.insert(0,str(Path(__file__).resolve().parent))
from layer_study import ANGLES, IDS, SEED, SHOTS, TRIALS, prepare
from mbd import read_instances, verify
from proposals import trial_seed

METHODS = ('uniform','gain-first','cost-first','gibbs','xy-linear','xy-aer')


def edges(m):
    for parity in (0,1):
        yield from range(parity,m-1,2)


def exchange(qc,j,theta):
    qc.rxx(theta,j,j+1)
    qc.ryy(theta,j,j+1)


def circuit(cost):
    """One qubit per candidate count vector, exactly one excitation on a path."""
    m = len(cost)
    if m<2:
        raise ValueError('No sampling needed')
    qc = QuantumCircuit(m)
    qc.x(0)
    for j in range(m-1):
        exchange(qc,j,math.acos(1/math.sqrt(m-j)))
        qc.s(j+1)  # undo the -i on the forwarded amplitude
    for gamma,beta in ANGLES:
        for j,x in enumerate(cost):
            qc.p(-gamma*float(x),j)
        for j in edges(m):
            exchange(qc,j,beta)
    return qc


def linear_prob(cost):
    """Exact classical control using only m complex numbers, not 2**m amplitudes."""
    m = len(cost)
    state = np.ones(m,dtype=complex)/np.sqrt(m)
    for gamma,beta in ANGLES:
        state *= np.exp(-1j*gamma*np.asarray(cost))
        c,s = math.cos(beta),-1j*math.sin(beta)
        for j in edges(m):
            a,b = state[j:j+2]
            state[j],state[j+1] = c*a+s*b,s*a+c*b
    return np.abs(state)**2


def aer_draws(sim,compiled,seed):
    result = sim.run(compiled,shots=SHOTS,seed_simulator=seed,memory=True).result()
    words = result.get_memory()
    if (not result.success or len(words)!=SHOTS or any(len(s)!=compiled.num_clbits
            or s.count('1')!=1 or set(s)-{'0','1'} for s in words)):
        raise RuntimeError('Expected one-hot logical shots')
    return np.array([s[::-1].index('1') for s in words])


def draw(method,cost,gain,seed,sim,compiled):
    rng = np.random.default_rng(seed)
    if method=='gain-first':
        return np.argsort(-gain,kind='stable')
    if method=='cost-first':
        return np.argsort(cost,kind='stable')
    if method=='uniform':
        return rng.integers(len(cost),size=SHOTS)
    if method=='gibbs':
        weights = np.exp(-3*cost)
        return rng.choice(len(cost),SHOTS,p=weights/weights.sum())
    if method=='xy-linear':
        return rng.choice(len(cost),SHOTS,p=linear_prob(cost))
    if method=='xy-aer':
        return aer_draws(sim,compiled,seed)
    raise ValueError('Unknown sampler')


def save(path,rows):
    with path.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    summary = []
    for scope in ('all-sampled','resolved'):
        for limit in (1,3):
            subset = [r for r in rows if r['budget']==limit and (r['resolved'] or scope=='all-sampled')]
            names = sorted({r['id'] for r in subset})
            if not names:
                continue
            gains = {}
            for method in METHODS:
                sample = [r for r in subset if r['method']==method]
                def means(key):
                    return np.array([np.mean([r[key] for r in sample if r['id']==name]) for name in names])
                gains[method] = means('gain')
                compare = gains[method]-gains['uniform']
                rng = np.random.default_rng(SEED)
                boot = compare[rng.integers(len(names),size=(20000,len(names)))].mean(axis=1)
                lo,hi = np.quantile(boot,[.025,.975])
                summary.append(dict(scope=scope,budget=limit,method=method,matrices=len(names),
                                    wins=int(sum(compare>0)),ties=int(sum(compare==0)),losses=int(sum(compare<0)),
                                    mean_gain=gains[method].mean(),mean_hit=means('hit').mean(),
                                    mean_best_observed=means('ceiling').mean(),delta_vs_uniform=compare.mean(),lo=lo,hi=hi,
                                    mean_calls=means('calls').mean(),mean_lookup_s=means('lookup_s').mean(),
                                    median_policy_ms=1000*np.median([r['policy_s'] for r in sample])))
    return summary


def run(root,prior,study,out,preview=False):
    design = json.loads((study/'design.json').read_text())
    if (design['prior_sha256']!=hashlib.sha256((prior/'runs.jsonl').read_bytes()).hexdigest()
            or (design['ids'],design['seed'],design['trials'],design['shots'])!=(IDS,SEED,TRIALS,SHOTS)
            or design['angles']!=[list(a) for a in ANGLES]):
        raise ValueError('Study protocol mismatch')
    data = read_instances(root,IDS)
    rows = {r['id']:r for r in map(json.loads,(prior/'runs.jsonl').read_text().splitlines())}
    cases = list(map(json.loads,(study/'cases.jsonl').read_text().splitlines()))
    if [r['id'] for r in cases]!=IDS:
        raise ValueError('Incomplete study')
    witnesses = {}
    for r in map(json.loads,(study/'witnesses.jsonl').read_text().splitlines()):
        key = r['id'],r['index']
        if key in witnesses:
            raise ValueError('Duplicate witness')
        witnesses[key] = verify(data[r['id']],r['terms'])
    sim = AerSimulator(method='matrix_product_state',max_parallel_threads=1)
    if preview:
        from qiskit_ibm_runtime.fake_provider import FakeFez
        fake = FakeFez()
    out.mkdir(parents=True,exist_ok=False)
    scored,details = [],[]
    seeds = set()
    with (out/'samples.jsonl').open('x') as stream:
        for r in cases:
            name = r['id']
            _,_,_,x,g,c = prepare(data[name],rows[name])
            if (r['counts']!=x.tolist() or r['nominal']!=g.tolist() or r['cost']!=c.tolist()
                    or r['baseline']!=rows[name]['k'] or len(r['attempts'])!=len(x)):
                raise ValueError('Cannot reproduce domain')
            for j,a in enumerate(r['attempts']):
                if a['gain']:
                    if witnesses.pop((name,j))!=r['baseline']-a['gain'] or a['gain']<g[j]:
                        raise ValueError('Bad attempt')
            resolved = all(a['status']!='unknown' for a in r['attempts'])
            best = max([a['gain'] for a in r['attempts']],default=0)
            spec = dict(id=name,width=len(x),resolved=resolved,best=best,compile_s=0.,depth=None,gates=None,tv=None)
            details.append(spec)
            if len(x)<2:
                continue
            # Randomize path placement once per matrix, independent of feasibility.
            sd = trial_seed(name+'/layout',0,SEED)
            layout = np.random.default_rng(sd).permutation(len(x))
            cost,gain = c[layout],g[layout]
            t = perf_counter()
            qc = circuit(cost)
            qc.measure_all()
            isa = transpile(qc,sim,optimization_level=0,seed_transpiler=sd)
            spec['compile_s'] = perf_counter()-t
            if preview:
                routed = transpile(qc,backend=fake,optimization_level=3,seed_transpiler=sd)
                spec.update(depth=routed.depth(lambda op:len(op.qubits)==2),
                            gates=sum(len(op.qubits)==2 for op in routed.data))
            hist = np.zeros(len(x),dtype=int)
            for method in METHODS:
                for rep in range(1 if method.endswith('first') else TRIALS):
                    seed = trial_seed(name+'/'+method,rep,SEED)
                    if seed in seeds:
                        raise ValueError('Seed collision')
                    seeds.add(seed)
                    t = perf_counter()
                    indices = draw(method,cost,gain,seed,sim,isa)
                    ordered = layout[indices].tolist()
                    order = list(dict.fromkeys(ordered))
                    elapsed = perf_counter()-t
                    if method=='xy-aer':
                        hist += np.bincount(indices,minlength=len(x))
                    stream.write(json.dumps(dict(id=name,method=method,trial=rep,seed=seed,draws=ordered),separators=(',',':'))+'\n')
                    # The sampler never sees attempt labels. Reuse each fixed MILP outcome after drawing.
                    for b in (1,3):
                        tests = [r['attempts'][i] for i in order[:b]]
                        win = max(a['gain'] for a in tests)
                        scored.append(dict(id=name,method=method,trial=rep,budget=b,gain=win,hit=int(win>0),
                                           calls=len(tests),policy_s=elapsed,lookup_s=sum(a['seconds'] for a in tests),
                                           ceiling=best,resolved=resolved,unknown=sum(a['status']=='unknown' for a in tests)))
            spec['tv'] = float(np.abs(hist/hist.sum()-linear_prob(cost)).sum()/2)
    if witnesses:
        raise ValueError('Unattributed witness')
    save(out/'profiles.csv',details)
    save(out/'prefixes.csv',scored)
    summary = summarize(scored)
    save(out/'summary.csv',summary)
    print('Sampled:',sum(d['width']>=2 for d in details),'of',len(details),'resolved:',sum(d['resolved'] for d in details))
    for r in summary:
        if r['scope']=='all-sampled' and r['budget']==3:
            print(r['method'],r['mean_gain'],r['mean_hit'],r['delta_vs_uniform'],r['lo'],r['hi'])


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('root','prior','study','out'):
        ap.add_argument(key,type=Path)
    ap.add_argument('--preview',action='store_true')
    run(**vars(ap.parse_args()))
