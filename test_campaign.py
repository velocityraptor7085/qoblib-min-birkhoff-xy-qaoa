import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from qiskit.quantum_info import Statevector
sys.path.insert(0,str(Path(__file__).resolve().parent))
from mbd import Instance, classical, lower_bound, merge, read_instances, solution, verify, peel
from proposals import circuit, classical_draws, decode, histogram, improve, make_move, window


class ExactTests(unittest.TestCase):
    def setUp(self):
        self.a=Instance('B3_9_1',np.array([[3,2,1],[1,3,2],[2,1,3]]),6)

    def test_known_minimum(self):
        r=classical(self.a)
        self.assertEqual(verify(self.a,r['terms']),3)
        self.assertEqual(lower_bound(self.a.M),3)
        self.assertEqual(solution(self.a,r['terms'])['1']['k'],3)

    def test_invalid_terms(self):
        for terms in ([],[(6,(0,0,1))],[(6,(0,1,2))],[(0,(0,1,2))],[(6.0,(0,1,2))]):
            with self.assertRaises(ValueError):
                verify(self.a,terms)
        self.assertEqual(merge([(2,(1,0)),(4,(1,0))]),[(6,(1,0))])

    def test_non_symmetric_and_no_witness(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'03-birkhoff/instances'
            folder.mkdir(parents=True)
            row={'id':self.a.name,'n':3,'scaled_doubly_stochastic_matrix':self.a.M.flatten().tolist(),
                 'scale':6,'weights':'invalid witness','permutations':None}
            file=folder/'qbench_03_dense.json'
            file.write_text(json.dumps({'1':row}))
            inst=read_instances(tmp,[self.a.name])[self.a.name]
            result=solution(inst,peel(inst.M))['1']
            recon=np.zeros_like(self.a.M)
            for w,p in zip(result['weights'],np.array(result['permutations']).reshape(-1,3)):
                recon[np.arange(3),p-1]+=w
            np.testing.assert_array_equal(recon,self.a.M)
            row['scale']=5
            file.write_text(json.dumps({'1':row}))
            with self.assertRaises(ValueError):
                read_instances(tmp,[self.a.name])

    def test_bound_stops_search(self):
        self.assertIsNone(window(self.a,classical(self.a)['terms'],123))

    def test_quantum_decoding_and_no_regression(self):
        M=np.array([[5,4,2,1],[3,3,2,4],[3,1,5,3],[1,4,3,4]])
        inst=Instance('test',M,12)
        base=peel(M)
        ctx=window(inst,base,43)
        self.assertIsNotNone(ctx)
        for kind in ('cycle','xy'):
            move=make_move(ctx,kind)
            qc=circuit(move).remove_final_measurements(inplace=False)
            prob=Statevector.from_instruction(qc).probabilities()
            self.assertAlmostEqual(sum(prob),1.)
            for word in range(2**len(move.Q)):
                bits=np.array([word>>i & 1 for i in range(len(move.Q))])
                p,valid=decode(move,bits)
                self.assertEqual(sorted(p),list(range(4)))
                self.assertTrue(np.all(move.sub[np.arange(4),p]>=move.threshold))
                if kind=='cycle':
                    self.assertTrue(valid)
                elif prob[word]>1e-10:
                    self.assertEqual(sum(bits),len(move.groups))
                    offset=0
                    for g in move.groups:
                        self.assertEqual(sum(bits[offset:offset+len(g)]),1)
                        offset+=len(g)
            for source in ('sa','uniform'):
                draws=classical_draws(move,source,128,77)
                counts=histogram(draws)
                self.assertEqual(sum(counts.values()),128)
                improved,_=improve(move,counts,base)
                self.assertLessEqual(verify(inst,improved),len(base))


if __name__=='__main__':
    unittest.main()
