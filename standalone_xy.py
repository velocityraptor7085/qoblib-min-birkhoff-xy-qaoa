"""Standalone compact gauge XY on the nine pilot matrices. Simulator and controls only."""
import argparse
from datetime import date
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from time import perf_counter,process_time

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator

sys.path.insert(0,str(Path(__file__).resolve().parent))
from benchmark import machine,report
from coupled_xy import classical,circuit,trial_seed,widths
from enhanced import enhanced
from fetch import REV
from large_cores import select
from layer_study import prepare
from mbd import read_instances,reference,verify
from noise_coupled import decode_noisy
from row_cores import row_patterns
from transfer_xy import sparse_phase

# Eligibility and angles frozen before this standalone run. No solved rows or outcome labels as inputs.
IDS = ('B13_169_3','B13_169_4','B13_169_5','B14_196_5','B14_196_8','B14_196_9',
       'B14_196_10','B15_225_4','B15_225_9')
ANGLES = ((.25,-.50),(.50,-.25))
TRIALS,SHOTS,SEED = 10,128,89123
METHODS = ('row-xy','row-uniform','row-anneal')


def solve(inst,trial,method,sim):
    start,cpu = perf_counter(),process_time()
    compile_s = compile_cpu = 0.
    baseline = enhanced(inst)
    box,rest,_,xs,_,_ = prepare(inst,baseline)
    history = baseline['history']
    terms = baseline['terms']
    seed = trial_seed(inst.name+'/'+method,trial,SEED)
    samples = []
    for j,x in enumerate(xs):
        counts = np.r_[box.scale-box.C[0]@x,x]
        choices,_,_,_ = select(row_patterns(box.R,counts),counts)
        for k,c in enumerate(choices):
            nq = sum(widths(c.sizes,True))
            if nq>16:
                continue
            uid = f'{inst.name}/{j}/{k}'
            sd = trial_seed(uid+'/'+method,trial,SEED)
            if method=='row-xy':
                qc = circuit(c,ANGLES,compact=True,phase=sparse_phase(c,False))
                qc.measure_all()
                t,u = perf_counter(),process_time()
                isa = transpile(qc,sim,optimization_level=0,seed_transpiler=sd)
                compile_s += perf_counter()-t
                compile_cpu += process_time()-u
                result = sim.run(isa,shots=SHOTS,memory=True,seed_simulator=sd).result()
                if not result.success:
                    raise RuntimeError('Incomplete Aer job')
                draws = [decode_noisy(s,c.sizes,True) for s in result.get_memory()]
            else:
                draws = classical(c,{'row-uniform':'uniform','row-anneal':'anneal'}[method],sd).tolist()
            if len(draws)!=SHOTS or any(i is None for i in draws):
                raise ValueError('Missing or invalid ideal assignment')
            # No enumeration oracle: score only the sampled indices. Use the first valid one per core.
            words = c.words[draws]
            good = np.flatnonzero(c.energy(words)==0)
            candidate = None
            if len(good):
                candidate,alt = c.witness(inst,box.R,rest,words[good[0]])
                if candidate<len(terms):
                    terms = alt
                    history.append(dict(Time=perf_counter()-start-compile_s,Incumbent=candidate))
            coeff = np.concatenate([a.ravel() for a in (*c.local,*c.pairs.values())])
            nz = coeff[coeff!=0].tolist()+[1]*sum(c.sizes)  # include one-hot equalities
            samples.append(dict(core=uid,seed=sd,width=nq,draws=draws,hits=len(good),candidate=candidate,
                                variables=sum(c.sizes),nnz=len(nz),bounds=[min(nz),max(nz)]))
    if not samples:
        raise ValueError('No structural core: do not report the baseline as a quantum run')
    value = verify(inst,terms)
    return dict(id=inst.name,method=method,trial=trial,seed=seed,baseline=baseline['k'],k=value,
                terms=terms,bound=baseline['bound'],history=history,shots=SHOTS,cores=samples,
                width=max(a['width'] for a in samples),wall=perf_counter()-start-compile_s,
                cpu=process_time()-cpu-compile_cpu,compile_s=compile_s)


def audit(meta,rows,data):
    """Post-run only: cross-check every draw against frozen exhaustive placement labels."""
    from transfer_xy import xy_cases
    if (tuple(meta['ids'])!=IDS or meta['shots']!=SHOTS or meta['trials']!=TRIALS
            or meta['angles']!=[list(a) for a in ANGLES] or meta['seed']!=SEED):
        raise ValueError('Wrong XY settings')
    cases = xy_cases()
    for name in IDS:
        base = enhanced(data[name])
        packing,rest,_,_,_,_ = prepare(data[name],base)
        labels = [(uid,c,c.direct()==0) for key,uid,c,_ in cases if key==name]
        for r in rows[name]:
            best,terms = base['k'],base['terms']
            if r['baseline']!=best or r['seed']!=trial_seed(name+'/row-xy',r['trial'],SEED):
                raise ValueError('Changed incumbent or seed')
            for s,(uid,c,good) in zip(r['cores'],labels,strict=True):
                indices = s['draws']
                if (uid!=s['core'] or s['seed']!=trial_seed(uid+'/row-xy',r['trial'],SEED)
                        or s['width']!=sum(widths(c.sizes,True)) or len(indices)!=SHOTS
                        or any(type(i) is not int or not 0<=i<len(good) for i in indices)):
                    raise ValueError('Wrong sampled core, seed, width or shot record')
                hits = [i for i in indices if good[i]]
                candidate = None
                if hits:
                    candidate,alt = c.witness(data[name],packing.R,rest,c.words[hits[0]])
                    if candidate<best:
                        best,terms = candidate,alt
                if len(hits)!=s['hits'] or candidate!=s['candidate']:
                    raise ValueError('Invalid placement label')
            if r['k']!=best or r['terms']!=json.loads(json.dumps(terms)):
                raise ValueError('Cannot replay final result')


def run(root,out):
    data = read_instances(root,IDS)
    sim = AerSimulator(method='statevector',max_parallel_threads=1)
    out.mkdir(parents=True,exist_ok=False)
    meta = dict(upstream=REV,ids=IDS,hardware=machine(),date=str(date.today()),python=platform.python_version(),
                packages={name:version(name) for name in ('qiskit','qiskit-aer','numpy','scipy')},
                enhanced=True,trials=TRIALS,shots=SHOTS,seed=SEED,angles=ANGLES,training_n=10,
                cohort='All nine matrices with connected transfer cores of compact width <=16. Previously inspected benchmark cases.')
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    records,seen = [],set()
    with (out/'runs.jsonl').open('x') as stream:
        for name in IDS:
            ids = None
            for trial in range(TRIALS):
                j = trial%len(METHODS)
                for method in METHODS[j:]+METHODS[:j]:
                    r = solve(data[name],trial,method,sim)
                    current = [s['core'] for s in r['cores']]
                    if ids is not None and ids!=current:
                        raise ValueError('Unpaired cores')
                    ids = current
                    for s in r['cores']:
                        if s['seed'] in seen:
                            raise ValueError('Repeated draw seed')
                        seen.add(s['seed'])
                    stream.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
                    records.append(r)
            print(name,len(ids),'cores',flush=True)
            stream.flush()
    report(out,records,reference(root))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('out',type=Path)
    run(**vars(ap.parse_args()))
