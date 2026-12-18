"""Local FakeFez sensitivity and ideal equivalence for compressed two-label rows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from qiskit.quantum_info import Statevector
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeFez

sys.path.insert(0,str(Path(__file__).resolve().parent))
from coupled_xy import IDS,SEED,build,circuit,reduced,widths,trial_seed,save
from mbd import read_instances

SHOTS = 64


def check_ideal(core,qc,angles,coupled,compact):
    mask = np.zeros(len(core.words),dtype=np.int64)
    off = 0
    for j,m in enumerate(widths(core.sizes,compact)):
        if m==1:
            mask |= core.words[:,j]<<off
        else:
            mask |= 1<<(off+core.words[:,j])
        off += m
    psi = Statevector.from_instruction(qc).data[mask]
    target = reduced(core,angles,coupled).ravel()
    if not np.isclose(abs(np.vdot(psi,target)),1.,atol=1e-10,rtol=0):
        raise ValueError('State mismatch')


def decode_noisy(s,sizes,compact):
    bits = s[::-1]
    width = widths(sizes,compact)
    if len(bits)!=sum(width) or set(bits)-{'0','1'}:
        raise ValueError('Missing or malformed measurement')
    off = idx = 0
    for m,d in zip(width,sizes):
        part = bits[off:off+m]
        if m!=1 and part.count('1')!=1:
            return None
        idx = idx*d+(int(part) if m==1 else part.index('1'))
        off += m
    return idx


@lru_cache(maxsize=1)
def local_backend():
    fake = FakeFez()
    sim = AerSimulator.from_backend(fake,method='statevector',enable_truncation=True,
                                    max_parallel_threads=3,max_parallel_shots=3,max_memory_mb=2048)
    return fake,sim


def simulate(args):
    name,uid,core,label,angles,compact = args
    fake,sim = local_backend()
    coupled = label!='compact-local'
    qc = circuit(core,angles,coupled,compact)
    check_ideal(core,qc,angles,coupled,compact)
    qc.measure_all()
    isa = transpile(qc,backend=fake,optimization_level=3,seed_transpiler=trial_seed(uid,0,SEED))
    active = len({q for op in isa.data if op.name!='barrier' for q in op.qubits})
    if active>20:
        raise ValueError(f'Review statevector size: {active} active wires')
    seed = trial_seed(uid+'/'+label+'/noise',0,SEED)
    t = perf_counter()
    result = sim.run(isa,shots=SHOTS,memory=True,seed_simulator=seed).result()
    seconds = perf_counter()-t
    words = result.get_memory()
    if not result.success or len(words)!=SHOTS:
        raise RuntimeError('Incomplete local simulation')
    indices = [decode_noisy(s,core.sizes,compact) for s in words]
    good = core.direct()==0
    valid = sum(i is not None for i in indices)
    wins = sum(int(good[i]) for i in indices if i is not None)
    row = dict(id=name,core=uid,method=label,qubits=qc.num_qubits,active=active,shots=SHOTS,
               simulation='statevector',valid=valid,wins=wins,depth=isa.depth(lambda op:len(op.qubits)==2),
               gates=sum(len(op.qubits)==2 for op in isa.data),seconds=seconds)
    return row,seed,words


def run(root,prior,run,out,workers=1):
    design = json.loads((run/'design.json').read_text())
    if design['source']!=hashlib.sha256((prior/'runs.jsonl').read_bytes()).hexdigest():
        raise ValueError('Wrong baseline')
    fits = json.loads((run/'fits.json').read_text())['policies']
    data = read_instances(root,IDS)
    problems,_ = build(data,prior)
    out.mkdir(parents=True,exist_ok=False)
    rows = []
    tasks = [(name,f'{name}/{j}/{k}',core,label,fits[policy]['angles'],compact)
             for name,j,k,core,*_ in problems if len(data[name].M)!=10
             for label,policy,compact in [('original','xy2',False),('compact','xy2',True),('compact-local','local2',True)]]
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context('spawn')) as pool, (out/'samples.jsonl').open('x') as f:
        for row,seed,words in pool.map(simulate,tasks):
            rows.append(row)
            f.write(json.dumps(dict(row,seed=seed,memory=words),separators=(',',':'))+'\n')
            f.flush()
    save(out/'profiles.csv',rows)
    for method in ('original','compact','compact-local'):
        sample = [r for r in rows if r['method']==method]
        names = sorted({r['id'] for r in sample})
        print(method,len(sample),len(names),'matrices')
        for key in ('wins','valid'):
            rates = [np.mean([r[key]/SHOTS for r in sample if r['id']==name]) for name in names]
            print(key,np.mean(rates),'total',sum(r[key] for r in sample))
        for key in ('qubits','depth','gates'):
            v = [r[key] for r in sample]
            print(key,min(v),np.median(v),max(v))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('root','prior','run','out'):
        ap.add_argument(key,type=Path)
    ap.add_argument('--workers',type=int,choices=range(1,5),default=1)
    run(**vars(ap.parse_args()))
