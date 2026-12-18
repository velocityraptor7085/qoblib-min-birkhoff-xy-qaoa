"""Replace an entire low-weight tail by packing integer regular bipartite layers."""
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, vstack

from enhanced import enhanced
from mbd import assignment, lower_bound, merge, reconstruct, verify


def capacities(R,W):
    """Necessary constraints C a <= u on the counts of weights 2..W.

    Floor is superadditive. For each d, sum floor(R_ij/d) along any line
    must cover the contribution sum_w floor(w/d)*a_w from all its matchings.
    """
    C = np.arange(2,W+1)[None,:] // np.arange(1,W+1)[:,None]
    u = np.array([min((R//d).sum(0).min(),(R//d).sum(1).min()) for d in range(1,W+1)])
    return C,u


def factor(R,layers,counts):
    """Check integer feasibility, then edge-color each regular multigraph."""
    n = len(R)
    left = R.copy()
    terms = []
    for w,A,count in zip(range(2,len(counts)+2),layers,counts,strict=True):
        if (A.shape!=R.shape or A.dtype.kind not in 'iu' or np.any(A<0) or count<0
                or not all(np.all(A.sum(axis)==count) for axis in (0,1))):
            raise ValueError('Not an integer regular layer')
        left -= w*A
    if np.any(left<0):
        raise ValueError('Negative unit layer')
    for w,layer in enumerate([left,*layers],1):
        A = layer.copy()
        for _ in range(int(A[0].sum())):
            p = assignment(A>0,A)
            A[np.arange(n),p] -= 1
            terms.append((w,tuple(map(int,p))))
        if A.any():
            raise ValueError('Residual layer is not regular')
    if not np.array_equal(reconstruct(n,terms),R):
        raise ValueError('Incorrect tail reconstruction')
    return terms


class Packing:
    """X[w,i,j] counts edges; a[w] is the common degree. Unit edges are implicit."""
    def __init__(self,R,W):
        n = len(R)
        if (W<2 or R.shape!=(n,n) or R.dtype.kind!='i' or np.any(R<0)
                or not all(np.all(R.sum(axis)==R[0].sum()) for axis in (0,1))):
            raise ValueError('Expected a square, nonnegative, signed-integer regular matrix')
        self.R,self.W = R,W
        self.scale = int(R[0].sum())
        self.C,self.u = capacities(R,W)
        self.savings = np.arange(1,W)
        # Column order: eligible cells at each layer, then the W-1 counts.
        w,i,j = np.nonzero(R[None,:,:]>=np.arange(2,W+1)[:,None,None])
        self.positions = w,i,j
        L = len(w)
        rows = np.r_[i*n+j,n*n+2*n*w+i,n*n+2*n*w+n+j,n*n+np.arange(2*n*(W-1))]
        cols = np.r_[np.tile(np.arange(L),3),L+np.repeat(np.arange(W-1),2*n)]
        values = np.r_[w+2,np.ones(2*L),-np.ones(2*n*(W-1))]
        self.matrix = coo_matrix((values,(rows,cols)),shape=(n*n+2*n*(W-1),L+W-1)).tocsc()
        self.equations = LinearConstraint(self.matrix,np.r_[np.full(n*n,-np.inf),np.zeros(2*n*(W-1))],
                                          np.r_[R.ravel(),np.zeros(2*n*(W-1))])
        self.upper = np.r_[R[i,j]//(w+2),self.u[1:]]
        self.objective = np.r_[np.zeros(L),-self.savings]

    def add_floor_cuts(self):
        """Tighten the LP relaxation without removing any integer allocation.

        For each cell and divisor d, count the whole groups of d supplied by
        each selected edge. The cell must hold at least that many groups.
        Summing on the tightest line gives a second cut on layer degrees.
        """
        w,i,j = self.positions
        rows,cols,values,upper = [],[],[],[]
        for d in range(2,self.W+1):
            nz = np.flatnonzero(w+2>=d)
            cells,index = np.unique(i[nz]*len(self.R)+j[nz],return_inverse=True)
            rows.extend(index+len(upper))
            cols.extend(nz)
            values.extend((w[nz]+2)//d)
            upper.extend(self.R.ravel()[cells]//d)
        for d in range(2,self.W+1):
            rows.extend([len(upper)]*(self.W-1))
            cols.extend(len(i)+np.arange(self.W-1))
            values.extend(self.C[d-1])
            upper.append(self.u[d-1])
        cuts = coo_matrix((values,(rows,cols)),shape=(len(upper),len(self.objective))).tocsc()
        cuts.eliminate_zeros()
        self.equations = LinearConstraint(vstack([self.matrix,cuts]),
            np.r_[self.equations.lb[:self.matrix.shape[0]],np.full(len(upper),-np.inf)],
            np.r_[self.equations.ub[:self.matrix.shape[0]],upper])

    def solve(self,cutoff,*,fixed=None,box=None,nodes=None):
        """Minimize unmerged term count at most cutoff. Never infer a global bound.

        fixed and box constrain the count vector. A stopped solve without a
        verified solution is unknown, not evidence of infeasibility.
        """
        if fixed is not None and box is not None:
            raise ValueError('Choose either fixed counts or a count box')
        s = self.W-1
        lb,ub = np.zeros_like(self.upper),self.upper.copy()
        if fixed is not None:
            box = (fixed,fixed)
        if box is not None:
            lo,hi = map(np.asarray,box)
            if any(x.shape!=(s,) or x.dtype.kind not in 'iu' for x in (lo,hi)):
                raise ValueError('Expected integer count bounds')
            lb[-s:] = np.maximum(0,lo)
            ub[-s:] = np.minimum(ub[-s:],hi)
            if np.any(lb>ub) or np.any(self.C@lb[-s:]>self.u) or self.scale-self.savings@ub[-s:]>cutoff:
                return 'screened',None,None
        objective = self.objective
        constraints = [self.equations]
        if fixed is None:
            constraints.append(LinearConstraint(objective,-np.inf,cutoff-self.scale))
        else:
            objective = np.zeros_like(objective)
        options = {'mip_rel_gap':0.0}
        if nodes is not None:
            options['node_limit'] = nodes
        res = milp(objective,integrality=1,bounds=Bounds(lb,ub),constraints=constraints,options=options)
        if res.status==2:
            return 'infeasible',None,None
        if res.x is None:
            if res.status not in (1,4):
                raise RuntimeError(res.message)
            return 'unknown',None,None
        x = np.rint(res.x).astype(np.int64)
        if (not np.isfinite(res.x).all() or np.any(x<lb) or np.any(x>ub)
                or np.max(np.abs(res.x-x))>1e-5):
            raise ValueError('Non-integral or out-of-range candidate')
        A = np.zeros((s,*self.R.shape),dtype=np.int64)
        A[self.positions] = x[:-s]
        terms = factor(self.R,A,x[-s:])
        if len(terms)>cutoff or len(terms)!=self.scale-self.savings@x[-s:]:
            raise ValueError('Layer count mismatch')
        return ('solved' if res.success else 'incumbent'),terms,x[-s:].tolist()


def layered(inst, *, wide=False):
    start,cpu = perf_counter(),process_time()
    base = enhanced(inst)
    base['before_layers'] = base['k']
    base['layers'] = []
    n = len(inst.M)
    # Based only on n and the verified incumbent, not planted data or scores.
    maximum = 6 if n<=12 else 5 if n<=16 else 4 if (wide or n<=48) else 3
    if n>4 and base['k']>n:
        original = base['terms']
        for W in range(2,maximum+1):
            tail = [(w,p) for w,p in original if w<=W]
            rest = [(w,p) for w,p in original if w>W]
            cutoff = base['k']-len(rest)-1
            if cutoff<1:
                continue
            R = reconstruct(n,tail)
            if lower_bound(R)>cutoff:
                continue
            t = perf_counter()
            packing = Packing(R,W)
            status,terms,counts = packing.solve(cutoff,nodes=64)
            if terms is not None:
                alt = merge(rest+terms)
                k = verify(inst,alt)
                if k>=base['k']:
                    raise ValueError('Not a strict improvement')
                base.update(terms=alt,k=k)
                base['history'].append(dict(Time=perf_counter()-start,Incumbent=k))
            base['layers'].append(dict(W=W,status=status,counts=counts,cutoff=cutoff,
                                       k=base['k'],seconds=perf_counter()-t))
    base.update(wall=perf_counter()-start,cpu=process_time()-cpu)
    return base
