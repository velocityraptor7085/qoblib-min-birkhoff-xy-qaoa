"""Compare gate costs on FakeFez and check ideal amplitudes for compact widths <=18."""
import argparse
from pathlib import Path
import sys

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeFez

sys.path.insert(0,str(Path(__file__).resolve().parent))
from coupled_xy import SEED,circuit,phase_data,reduced,save,trial_seed,widths
from transfer_xy import frozen,sparse_phase


def amplitude_check(sim,qc,core,phase,angles):
    mask = np.zeros(len(core.words),dtype=np.int64)
    offset = 0
    for i,m in enumerate(widths(core.sizes,True)):
        mask |= (core.words[:,i]<<offset) if m==1 else (1<<(core.words[:,i]+offset))
        offset += m
    if len(set(mask.tolist()))!=len(mask) or offset!=qc.num_qubits:
        raise ValueError('Encoding is not injective')
    test = qc.copy()
    test.save_amplitudes(mask.tolist())
    result = sim.run(test,shots=1).result()
    state = reduced(core,angles,phase=phase).ravel()
    overlap = abs(np.vdot(state,np.asarray(result.data(0)['amplitudes'])))
    if not np.isclose(overlap,1.,atol=1e-9,rtol=0):
        raise ValueError('Reduced and qubit simulations disagree')
    return float(overlap)


def run(study,out):
    fake = FakeFez()
    sim = AerSimulator(method='statevector',max_parallel_threads=2)
    profiles = []
    for name,uid,core,fits in frozen(study):
        angles = fits['xy2']['angles']
        for label,phase in [('compact',phase_data(core,True)),('gauge',sparse_phase(core,False)),('tree',sparse_phase(core,True))]:
            qc = circuit(core,angles,compact=True,phase=phase)
            overlap = amplitude_check(sim,qc,core,phase,angles) if qc.num_qubits<=18 else None
            qc.measure_all()
            isa = transpile(qc,backend=fake,seed_transpiler=trial_seed(uid,0,SEED),optimization_level=3)
            profiles.append(dict(id=name,core=uid,method=label,qubits=qc.num_qubits,cp=qc.count_ops().get('cp',0),
                                 depth=isa.depth(lambda op:len(op.qubits)==2),gates=sum(len(op.qubits)==2 for op in isa.data),overlap=overlap))
    save(out,profiles)
    for method in ('compact','gauge','tree'):
        subset = [r for r in profiles if r['method']==method]
        print(method,len(subset),'routed',sum(r['overlap'] is not None for r in subset),'Aer checks',
              sum(r['depth']>100 or r['gates']>300 for r in subset),'over threshold')
        for k in ('qubits','cp','depth','gates'):
            vals = [r[k] for r in subset]
            print(k,min(vals),np.median(vals),max(vals),sum(vals))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('study',type=Path)
    ap.add_argument('out',type=Path)
    run(**vars(ap.parse_args()))
