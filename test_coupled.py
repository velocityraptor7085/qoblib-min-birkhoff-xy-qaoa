from pathlib import Path
import sys
import unittest

import numpy as np
from qiskit.quantum_info import Statevector

sys.path.insert(0,str(Path(__file__).resolve().parent))
from coupled_xy import circuit,decode,reduced
from noise_coupled import check_ideal,decode_noisy
from audit_coupled import marginals_product,sweep
from mbd import Instance,verify
from row_cores import row_patterns,cores,Core,propagate


class CoupledTests(unittest.TestCase):
    def setUp(self):
        self.R = np.full((3,3),2,dtype=np.int64)
        self.counts = np.array([2,2])
        self.rows = row_patterns(self.R,self.counts)
        self.core = Core(self.rows,self.counts)

    def test_three_row_latin_problem(self):
        # Each row puts its pair of unit edges into one of three columns.
        # Column balance is equivalent to a permutation of those three labels.
        c = self.core
        self.assertEqual(c.sizes,(3,3,3))
        self.assertEqual(len(c.pairs),3)
        self.assertEqual(len(c.words),27)
        cost = c.energy(c.words)
        np.testing.assert_array_equal(cost,c.direct())
        self.assertEqual(np.count_nonzero(cost==0),6)
        inst = Instance('B3_9_1',self.R,6)
        for word,score in zip(c.words,cost):
            if score==0:
                k,terms = c.witness(inst,self.R,[],word)
                self.assertEqual(k,verify(inst,terms))
            else:
                with self.assertRaises(ValueError):
                    c.witness(inst,self.R,[],word)

    def test_propagation_keeps_exact_choices(self):
        partial = [self.rows[0][:1],*self.rows[1:]]
        filtered = propagate(partial,self.counts)
        self.assertEqual(list(map(len,filtered)),[1,2,2])
        self.assertIsNone(propagate([self.rows[0][:1]]*3,self.counts))
        full,visits,truncated = cores(self.rows,self.counts)
        self.assertEqual((len(full),visits,truncated),(1,1,False))

    def test_nonuniform_registers_and_interactions(self):
        c = Core([self.rows[0][:2],*self.rows[1:]],self.counts)
        angles = ((.42,-.54),(.78,-.23))
        for coupled in (False,True):
            psi = reduced(c,angles,coupled)
            qc = circuit(c,angles,coupled)
            sv = Statevector.from_instruction(qc)
            offsets = np.cumsum([0,*c.sizes[:-1]])
            indices = np.sum(1<<(c.words+offsets),axis=1)
            a = sv.data[indices]
            self.assertAlmostEqual(abs(np.vdot(psi.ravel(),a)),1.)
            rank = np.linalg.matrix_rank(psi.reshape(c.sizes[0],-1),tol=1e-10)
            self.assertEqual(rank>1,coupled)
            words = [format(i,f'0{sum(c.sizes)}b') for i in indices]
            np.testing.assert_array_equal(decode(words,c.sizes),np.arange(len(c.words)))
        for s in ['00000000','00100111','0010010z','000']:
            with self.assertRaises(ValueError):
                decode([s],c.sizes)

    def test_binary_compression_and_invalid_measurements(self):
        angles = ((.25,-.50),(.50,-.25))
        for sizes in [(2,2,2),(3,2,3),(2,3,2)]:
            c = Core([r[:s] for r,s in zip(self.rows,sizes)],self.counts)
            for coupled in (True,False):
                qc = circuit(c,angles,coupled,True)
                check_ideal(c,qc,angles,coupled,True)
            for idx,word in enumerate(c.words):
                bits = ''.join(str(h) if m==2 else '0'*h+'1'+'0'*(m-h-1) for h,m in zip(word,sizes))
                self.assertEqual(decode_noisy(bits[::-1],sizes,True),idx)
        self.assertEqual(decode_noisy('0011',(2,3),True),3)
        self.assertIsNone(decode_noisy('0111',(2,3),True))
        self.assertIsNone(decode_noisy('0000',(2,3),True))
        with self.assertRaises(ValueError):
            decode_noisy('000',(2,3),True)

    def test_correlations_and_cleanup(self):
        c = self.core
        prob = np.abs(reduced(c,((.25,-.5),)))**2
        joint = marginals_product(prob)
        for i in range(3):
            axes = tuple(j for j in range(3) if i!=j)
            np.testing.assert_allclose(joint.sum(axis=axes),prob.sum(axis=axes))
        self.assertGreater(np.max(np.abs(joint-prob)),1e-6)
        energies = c.direct()
        self.assertTrue(np.all(energies[sweep(c)]<=energies))

    def test_randomized_cost_expansion(self):
        rng = np.random.default_rng(13)
        for _ in range(20):
            rows = [r[rng.permutation(len(r))[:rng.integers(1,4)]] for r in self.rows]
            if max(map(len,rows))<2:
                continue
            c = Core(rows,self.counts)
            np.testing.assert_array_equal(c.energy(c.words),c.direct())


if __name__=='__main__':
    unittest.main()
