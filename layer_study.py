"""Freeze an exhaustive count-box control before testing quantum layer proposals."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fetch import REV
from layers import Packing
from mbd import merge,read_instances,reconstruct,verify

SIZES = (10,12,16,24,32,48,64,100)
IDS = [f'B{n}_{n*n}_{i}' for n in SIZES for i in range(1,6 if n==100 else 11)]
SHOTS,TRIALS,SEED = 128,10,24731
ANGLES = ((1.15,-.50),(1.9,-.32))
NODES = 64


def domain(packing,base):
    """Count offsets {-1,0,1,2}, shifted up at zero. No oracle labels used."""
    lo = np.maximum(0,np.asarray(base)-1)
    x = lo+np.array(list(product(range(4),repeat=len(base))))
    slack = packing.u-x@packing.C.T
    gain = (x-base)@packing.savings
    keep = np.all(slack>=0,axis=1)&(gain>0)
    # Compete on predicted savings, avoiding tightly saturated necessary cuts
    # and large deviations from counts for which we already have a witness.
    cost = (-gain[keep]+.25*np.abs(x[keep]-base).sum(axis=1)
            +.5*(1/(1+slack[keep,1:])).sum(axis=1))
    if len(cost):
        cost = (cost-cost.min())/max(float(np.ptp(cost)),1e-12)
    return x[keep],gain[keep],cost


def prepare(inst,r):
    W = 5 if len(inst.M)<=16 else 4
    terms = [(w,tuple(p)) for w,p in r['terms']]
    if verify(inst,terms)!=r['k']:
        raise ValueError('Invalid input decomposition')
    tail = [t for t in terms if t[0]<=W]
    rest = [t for t in terms if t[0]>W]
    base = np.array([sum(w==d for w,_ in tail) for d in range(2,W+1)])
    packing = Packing(reconstruct(len(inst.M),tail),W)
    counts,gain,cost = domain(packing,base)
    return packing,rest,base,counts,gain,cost


def run(root,prior,out):
    if json.loads((prior/'metadata.json').read_text())['upstream']!=REV:
        raise ValueError('Wrong benchmark')
    data = read_instances(root,IDS)
    rows = {r['id']:r for r in map(json.loads,(prior/'runs.jsonl').read_text().splitlines())}
    out.mkdir(parents=True,exist_ok=False)
    design = dict(ids=IDS,upstream=REV,prior_sha256=hashlib.sha256((prior/'runs.jsonl').read_bytes()).hexdigest(),
                  trials=TRIALS,shots=SHOTS,seed=SEED,angles=ANGLES,nodes=NODES,
                  domain='W=5 at n<=16 else 4; four adjacent counts per weight starting at max(0,base-1); floor cuts and strict unmerged gain.',
                  score='-unmerged gain + .25 L1 offset + .5 sum reciprocal(1+slack_d), d=2..W; scale to [0,1].',
                  controls=['uniform','gain-first','cost-first','Gibbs exp(-3 cost)','linear XY emulator','Aer XY'],
                  primary='Mean exact retained K gain, first three distinct proposals per sampled matrix. One proposal secondary. No fill.',
                  oracle='All screened vectors, one bounded feasibility MILP per vector. Unknown is not infeasible. No global optimality inference.')
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    with (out/'cases.jsonl').open('x') as f,(out/'witnesses.jsonl').open('x') as wf:
        for name in IDS:
            inst,r = data[name],rows[name]
            start = perf_counter()
            packing,rest,base,counts,gains,costs = prepare(inst,r)
            setup = perf_counter()-start
            attempts = []
            for idx,x in enumerate(counts):
                start = perf_counter()
                status,ts,_ = packing.solve(r['k']-len(rest)-1,fixed=x,nodes=NODES)
                gain = 0
                if ts is not None:
                    alt = merge(rest+ts)
                    gain = r['k']-verify(inst,alt)
                    if gain<gains[idx]:
                        raise ValueError('Inconsistent gain')
                attempts.append(dict(status=status,gain=gain,seconds=perf_counter()-start))
                if ts is not None:
                    wf.write(json.dumps(dict(id=name,index=idx,terms=alt),separators=(',',':'))+'\n')
            case = dict(id=name,W=packing.W,baseline=r['k'],base=base.tolist(),counts=counts.tolist(),
                        nominal=gains.tolist(),cost=costs.tolist(),setup_s=setup,attempts=attempts)
            f.write(json.dumps(case,separators=(',',':'),allow_nan=False)+'\n')
            wf.flush();f.flush()
            print(name,len(counts),'examined',sum(t['status']=='unknown' for t in attempts),'unknown',flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('root','prior','out'):
        ap.add_argument(key,type=Path)
    run(**vars(ap.parse_args()))
