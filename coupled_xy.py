"""Local multi-register XY experiment. One excitation per unresolved row."""
import argparse
from collections import Counter,defaultdict
from itertools import product
from importlib.metadata import version
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from qiskit import QuantumCircuit,transpile
from qiskit_aer import AerSimulator

sys.path.insert(0,str(Path(__file__).resolve().parent))
from benchmark import machine
from fetch import REV
from layer_study import prepare
from mbd import read_instances
from proposals import trial_seed
from quantum_layers import edges,exchange,save
from row_cores import Core,cores,row_patterns,MAX_ROWS,MAX_QUBITS,MAX_VISITS,MAX_CORES

SIZES = (10,12,16)
IDS = [f'B{n}_{n*n}_{i}' for n in SIZES for i in range(1,11)]
SEED,REPS,SHOTS = 55139,5,128
GRID = list(product((.25,.5,1.,1.5,2.),(-.25,-.5,-.75,-1.)))
POLICIES = {'xy1':(1,True),'xy2':(2,True),'local2':(2,False)}


def phase_data(core,coupled):
    """Use the same scale in both arms, dropping only centered pair interactions."""
    fields = [x.astype(float) for x in core.local]
    for (i,j),J in core.pairs.items():
        fields[i] += J.mean(axis=1)
        fields[j] += J.mean(axis=0)
    scale = np.mean([np.mean(np.sum((row-row.mean(axis=0))**2,axis=(1,2)))
                     for row in (core.rows[i] for i in core.active)])
    return (core.local if coupled else fields), (core.pairs if coupled else {}), float(scale)


def widths(sizes,compact):
    return [1 if compact and m==2 else m for m in sizes]


def circuit(core,angles,coupled=True,compact=False,*,phase=None):
    fields,pairs,scale = phase_data(core,coupled) if phase is None else phase
    width = widths(core.sizes,compact)
    qc = QuantumCircuit(sum(width))
    offset = np.cumsum([0,*width[:-1]]).tolist()
    for off,m in zip(offset,width):
        if m==1:
            qc.h(off)
            continue
        qc.x(off)
        for j in range(m-1):
            exchange(qc,off+j,math.acos(1/math.sqrt(m-j)))
            qc.s(off+j+1)
    for gamma,beta in angles:
        for off,m,u in zip(offset,width,fields):
            if m==1:
                qc.p(-gamma*float(u[1]-u[0])/scale,off)
                continue
            for a,value in enumerate(u):
                if value:
                    qc.p(-gamma*float(value)/scale,off+a)
        # Compressed binary registers can apply a phase only to label 1.
        for (i,j),J in pairs.items():
            if (width[i]==1 and J[0,:].any()) or (width[j]==1 and J[:,0].any()):
                raise ValueError('Nonzero interaction on a compressed reference label')
            for a,b in zip(*np.nonzero(J)):
                qa = offset[i]+(0 if width[i]==1 else int(a))
                qb = offset[j]+(0 if width[j]==1 else int(b))
                qc.cp(-gamma*float(J[a,b])/scale,qa,qb)
        for off,m in zip(offset,width):
            if m==1:
                qc.rx(2*beta,off)
                continue
            for j in edges(m):
                exchange(qc,off+j,beta)
    return qc


def phase_energy(words,phase):
    fields,pairs,_ = phase
    energy = sum(u[words[:,i]] for i,u in enumerate(fields))
    for (i,j),J in pairs.items():
        energy = energy+J[words[:,i],words[:,j]]
    return energy


def reduced(core,angles,coupled=True,*,phase=None):
    """Exact state on the register product, not the full qubit state space."""
    native = phase is None and coupled
    if phase is None:
        phase = phase_data(core,coupled)
    scale = phase[2]
    energy = core.energy(core.words) if native else phase_energy(core.words,phase)
    psi = np.ones(core.sizes,dtype=complex)/math.sqrt(len(energy))
    for gamma,beta in angles:
        psi *= np.exp(-1j*gamma*energy.reshape(core.sizes)/scale)
        c,s = math.cos(beta),-1j*math.sin(beta)
        for i,m in enumerate(core.sizes):
            view = np.moveaxis(psi,i,0)
            for j in edges(m):
                a,b = view[j].copy(),view[j+1].copy()
                view[j],view[j+1] = c*a+s*b,s*a+c*b
    return psi


def decode(memory,sizes):
    """Qiskit displays the highest qubit first. Never repair or fill missed outcomes."""
    indices = []
    for word in memory:
        if len(word)!=sum(sizes) or set(word)-{'0','1'}:
            raise ValueError('Bad measurement')
        bits = word[::-1]
        off = index = 0
        for m in sizes:
            local = bits[off:off+m]
            if local.count('1')!=1:
                raise ValueError('Register excitation changed')
            index = index*m+local.index('1')
            off += m
        indices.append(index)
    return np.asarray(indices)


def classical(core,method,seed):
    rng = np.random.default_rng(seed)
    state = rng.integers(core.sizes,size=(SHOTS,len(core.sizes)))
    if method=='uniform':
        return np.ravel_multi_index(state.T,core.sizes)
    energy = core.energy(state)
    if method=='descent':
        # Two full coordinate sweeps. Keep the current option on ties.
        for _ in range(2):
            for j in rng.permutation(len(core.sizes)):
                for label in range(core.sizes[j]):
                    alt = state.copy()
                    alt[:,j] = label
                    score = core.energy(alt)
                    take = score<energy
                    state[take],energy[take] = alt[take],score[take]
    elif method=='anneal':
        for T in np.geomspace(6.,.1,8):
            for j in rng.permutation(len(core.sizes)):
                alt = state.copy()
                alt[:,j] = (alt[:,j]+rng.integers(1,core.sizes[j],size=SHOTS))%core.sizes[j]
                score = core.energy(alt)
                accept = rng.random(SHOTS)<np.exp(-np.maximum(0,score-energy)/T)
                state[accept],energy[accept] = alt[accept],score[accept]
    else:
        raise ValueError(method)
    return np.ravel_multi_index(state.T,core.sizes)


def train(training):
    """Equal matrix weights, then equal core weights. Fit each ablation separately."""
    groups = defaultdict(list)
    for name,core in training:
        groups[name].append((core,core.direct()==0))
    def evaluate(angles,coupled):
        return float(np.mean([np.mean([np.sum(np.abs(reduced(c,angles,coupled).ravel()[good])**2)
                                        for c,good in cases]) for cases in groups.values()]))
    out = {}
    for label,(p,coupled) in POLICIES.items():
        options = product(GRID,repeat=p)
        top = max(((evaluate(a,coupled),a) for a in options),key=lambda item:item[0])
        out[label] = dict(score=top[0],angles=top[1])
    return out


def build(data,prior):
    rows = {r['id']:r for r in map(json.loads,(prior/'runs.jsonl').read_text().splitlines())}
    problems,coverage = [],[]
    for name,inst in data.items():
        start = perf_counter()
        box,rest,_,counts,_,_ = prepare(inst,rows[name])
        nfound = visits = truncated = 0
        for j,x in enumerate(counts):
            degrees = np.r_[box.scale-box.C[0]@x,x]
            branches,used,stop = cores(row_patterns(box.R,degrees),degrees)
            visits += used
            truncated += stop
            for k,branch in enumerate(branches):
                core = Core(branch,degrees)
                problems.append((name,j,k,core,box.R,rest,rows[name]['k']))
                nfound += 1
        coverage.append(dict(id=name,screened=len(counts),cores=nfound,visits=visits,
                             truncated=truncated,setup_s=perf_counter()-start))
    return problems,coverage


def run(root,prior,out,preview=False):
    data = read_instances(root,IDS)
    if json.loads((prior/'metadata.json').read_text())['upstream']!=REV:
        raise ValueError('Wrong revision')
    out.mkdir(parents=True,exist_ok=False)
    design = dict(ids=IDS,upstream=REV,source=hashlib.sha256((prior/'runs.jsonl').read_bytes()).hexdigest(),
                  train_n=10,test_n=[12,16],max_rows=MAX_ROWS,max_qubits=MAX_QUBITS,visits=MAX_VISITS,cores=MAX_CORES,
                  grid=GRID,reps=REPS,shots=SHOTS,seed=SEED,hardware=machine(),
                  packages={p:version(p) for p in ('qiskit','qiskit-aer','numpy','scipy','qiskit-ibm-runtime')},
                  primary='One-shot probability of exact joint placement: XY p2 versus uniform and local-only p2. Matrix then core weights. Exploratory; include infeasible cores.',
                  timing='Preprocessing, training, compilation, sampling+decode and vectorized total enumeration separate. Not a standalone K benchmark.')
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    problems,coverage = build(data,prior)
    save(out/'coverage.csv',coverage)
    t = perf_counter()
    fits = train([(name,c) for name,_,_,c,*_ in problems if len(data[name].M)==10])
    (out/'fits.json').write_text(json.dumps(dict(policies=fits,seconds=perf_counter()-t),indent=2)+'\n')
    print('cores',len(problems),'fits',fits,flush=True)
    sim = AerSimulator(method='statevector',max_parallel_threads=1)
    if preview:
        from qiskit_ibm_runtime.fake_provider import FakeFez
        fake = FakeFez()
    records,results,routing = [],[],[]
    seeds = set()
    with (out/'witnesses.jsonl').open('x') as wf,(out/'draws.jsonl').open('x') as draws:
        for name,j,k,core,R,rest,base in problems:
            uid = f'{name}/{j}/{k}'
            inst = data[name]
            t = perf_counter()
            energies = core.energy(core.words)
            good = energies==0
            enum_s = perf_counter()-t
            if not np.array_equal(energies,core.direct()):
                raise ValueError('Phase expansion error')
            for idx in np.flatnonzero(good):
                value,terms = core.witness(inst,R,rest,core.words[idx])
                if value>=base:
                    raise ValueError('Witness did not improve pre-layer incumbent')
                wf.write(json.dumps(dict(id=name,core=uid,index=int(idx),k=value,terms=terms),separators=(',',':'))+'\n')
            records.append(dict(id=name,core=uid,n=len(inst.M),sizes='x'.join(map(str,core.sizes)),
                                qubits=sum(core.sizes),links=len(core.pairs),states=len(good),solutions=int(good.sum()),
                                min_cost=int(energies.min()),enum_s=enum_s))
            for method in ('uniform','descent','anneal',*POLICIES):
                compile_s = reduced_s = 0.
                prob = None
                if method in POLICIES:
                    angles = fits[method]['angles']
                    coupled = POLICIES[method][1]
                    t = perf_counter()
                    psi = reduced(core,angles,coupled)
                    prob = np.abs(psi.ravel())**2
                    reduced_s = perf_counter()-t
                    if not np.isclose(prob.sum(),1):
                        raise ValueError('State norm')
                    t = perf_counter()
                    qc = circuit(core,angles,coupled)
                    qc.measure_all()
                    sd = trial_seed(uid,0,SEED)
                    isa = transpile(qc,sim,seed_transpiler=sd,optimization_level=0)
                    compile_s = perf_counter()-t
                    if preview and method=='xy2':
                        hw = transpile(qc,backend=fake,seed_transpiler=sd,optimization_level=3)
                        routing.append(dict(core=uid,qubits=qc.num_qubits,depth=hw.depth(lambda op:len(op.qubits)==2),
                                            gates=sum(len(op.qubits)==2 for op in hw.data)))
                hist = np.zeros(len(good),dtype=int)
                elapsed = []
                for rep in range(REPS):
                    seed = trial_seed(uid+'/'+method,rep,SEED)
                    if seed in seeds:
                        raise ValueError('Seed collision')
                    seeds.add(seed)
                    t = perf_counter()
                    if prob is not None:
                        res = sim.run(isa,shots=SHOTS,seed_simulator=seed,memory=True).result()
                        idx = decode(res.get_memory(),core.sizes)
                        if not res.success or len(idx)!=SHOTS:
                            raise ValueError('Incomplete Aer execution')
                    else:
                        idx = classical(core,method,seed)
                    elapsed.append(perf_counter()-t)
                    hist += np.bincount(idx,minlength=len(good))
                    draws.write(json.dumps(dict(core=uid,method=method,rep=rep,seed=seed,words=idx.tolist()),separators=(',',':'))+'\n')
                obs = hist/(SHOTS*REPS)
                if method=='uniform':
                    prob = np.ones(len(obs))/len(obs)
                results.append(dict(core=uid,id=name,n=len(inst.M),method=method,observed=float(obs[good].sum()),
                                    exact=float(prob[good].sum()) if prob is not None else None,
                                    tv=float(.5*np.abs(prob-obs).sum()) if prob is not None else None,
                                    sample_s=float(np.mean(elapsed)),compile_s=compile_s,reduced_s=reduced_s))
    save(out/'cores.csv',records)
    save(out/'rates.csv',results)
    if routing:
        save(out/'fake_fez.csv',routing)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('root','prior','out'):
        ap.add_argument(key,type=Path)
    ap.add_argument('--preview',action='store_true')
    run(**vars(ap.parse_args()))
