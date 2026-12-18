from pathlib import Path
import sys
import unittest

import numpy as np
from qiskit_aer import AerSimulator

sys.path.insert(0,str(Path(__file__).resolve().parent))
from coupled_xy import circuit,phase_energy,reduced
from large_cores import connected
from route_transfer import amplitude_check
from row_cores import row_patterns,Core
from transfer_xy import depth_first,gauge,sparse_phase,tree_edges


class TransferTests(unittest.TestCase):
    def test_reference_gauge_and_compression(self):
        rng = np.random.default_rng(7)
        for m in (2,3,4):
            for n in (2,3,4):
                for _ in range(10):
                    J = rng.integers(-5,6,size=(m,n))
                    J[0,:] = J[:,0] = 0
                    new,row,col = gauge(J)
                    np.testing.assert_array_equal(J,new+row[:,None]+col[None,:])
                    self.assertLessEqual(np.count_nonzero(new),np.count_nonzero(J))
                    if m==2:
                        self.assertFalse(new[0].any())
                    if n==2:
                        self.assertFalse(new[:,0].any())

    def test_ideal_circuits_and_tree(self):
        counts = np.array([2,2])
        rows = row_patterns(np.full((3,3),2,dtype=int),counts)
        c = Core([rows[0][:2],*rows[1:]],counts)
        tree = tree_edges(c)
        self.assertEqual(len(tree),len(c.sizes)-1)
        self.assertTrue(connected(len(c.sizes),tree))
        self.assertFalse(connected(3,{(0,1)}))
        exact = sparse_phase(c,False)
        np.testing.assert_array_equal(phase_energy(c.words,exact)+c.const,c.direct())
        # Removing centered terms cannot change the single-register conditional
        # means when all other labels are drawn uniformly.
        sparse = sparse_phase(c,True)
        error = (phase_energy(c.words,exact)-phase_energy(c.words,sparse)).reshape(c.sizes)
        for i in range(len(c.sizes)):
            np.testing.assert_allclose(np.moveaxis(error,i,0).reshape(c.sizes[i],-1).mean(1),0,atol=1e-10)
        angles = ((.25,-.5),(.5,-.25))
        sim = AerSimulator(method='statevector',max_parallel_threads=1)
        for phase in (exact,sparse):
            qc = circuit(c,angles,compact=True,phase=phase)
            self.assertAlmostEqual(amplitude_check(sim,qc,c,phase,angles),1.)
        self.assertAlmostEqual(abs(np.vdot(reduced(c,angles,phase=exact),reduced(c,angles))),1.)

    def test_search_matches_direct_enumeration(self):
        rng = np.random.default_rng(521)
        counts = np.array([2,3])
        choices = row_patterns(np.full((4,4),2,dtype=int),counts)
        for _ in range(50):
            rows = [row[rng.permutation(4)[:rng.integers(1,5)]] for row in choices]
            rows[0] = choices[0][:2]
            c = Core(rows,counts)
            assignment,nodes = depth_first(rows,counts)
            self.assertGreater(nodes,0)
            self.assertEqual(assignment is not None,bool((c.direct()==0).any()))
            if assignment is not None:
                self.assertTrue(np.all(assignment.sum(0)==counts))


if __name__=='__main__':
    unittest.main()
