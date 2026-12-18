"""Small coupled row-assignment problems from the W=5 count boxes.

Generation uses no feasibility labels. Costs on the register product are
exact column-sum violations, not a learned objective or a lower bound on K.
"""
from itertools import product
from math import prod

import numpy as np

from layers import factor
from mbd import merge, verify


MAX_QUBITS = 16
MAX_ROWS = 6
MAX_VISITS = 128
MAX_CORES = 3


def row_patterns(R, counts):
    """Enumerate all ways each row can assign the requested layer counts."""
    n,w = len(R),len(counts)
    weights = np.arange(1,w+1)
    if np.any(counts<0) or not np.all(R.sum(axis=1)==counts@weights):
        raise ValueError('Inconsistent multiplicities')
    choices = np.array(list(product(*(range(x+1) for x in counts))),dtype=np.int64)
    mass = choices@weights
    options = {v:choices[mass==v] for v in np.unique(R)}
    def build(row):
        order = np.argsort([len(options[x]) for x in row],kind='stable')
        buf = np.zeros((n,w),dtype=np.int64)
        result = []
        def fill(k,free):
            if k==n:
                result.append(buf.copy())
                return
            col = order[k]
            for x in options[row[col]]:
                if np.all(x<=free):
                    buf[col] = x
                    fill(k+1,free-x)
        fill(0,counts)
        return np.asarray(result,dtype=np.int64).reshape(-1,n,w)
    return [build(row) for row in R]


def propagate(rows,counts):
    """One simultaneous bounds pass; never removes a globally consistent row."""
    lows = [x.min(axis=0) for x in rows]
    highs = [x.max(axis=0) for x in rows]
    upper = counts-np.sum(lows,axis=0)
    lower = counts-np.sum(highs,axis=0)
    if np.any(upper<0) or np.any(lower>0):
        return None
    out = []
    for x,a,b in zip(rows,lows,highs):
        keep = np.all((x<=upper+a)&(x>=lower+b),axis=(1,2))
        if not keep.any():
            return None
        out.append(x[keep])
    return out


def cores(rows,counts):
    """Bounded prefix of a deterministic search, stopping before resolving small leaves."""
    if any(len(x)==0 for x in rows):
        return [],0,False
    pending = [rows]
    found = []
    visits = 0
    while pending and visits<MAX_VISITS and len(found)<MAX_CORES:
        cur = pending.pop()
        visits += 1
        while True:
            sizes = [len(x) for x in cur]
            varied = [i for i,n in enumerate(sizes) if n>1]
            if len(varied)<3:
                break  # not a multi-register test; no infeasibility inference
            if len(varied)<=MAX_ROWS and max(sizes)<=4 and sum(sizes[i] for i in varied)<=MAX_QUBITS:
                found.append(cur)
                break
            nxt = propagate(cur,counts)
            if nxt is None:
                break
            if sizes==[len(x) for x in nxt]:
                # Fix one minimum-domain row at a time, trying all options in order.
                i = min(varied,key=lambda j:sizes[j])
                for x in reversed(cur[i]):
                    pending.append(cur[:i]+[x[None]]+cur[i+1:])
                break
            cur = nxt
    return found,visits,bool(pending)


class Core:
    """Each option is a complete row. Balance each (column,weight) coordinate."""
    def __init__(self,rows,counts):
        self.rows = rows
        self.counts = np.asarray(counts)
        self.active = [i for i,row in enumerate(rows) if len(row)>1]
        self.sizes = tuple(len(rows[i]) for i in self.active)
        if not self.active or not all(len(row)>0 for row in rows):
            raise ValueError('Empty register or core')
        self.words = np.array(list(product(*(range(s) for s in self.sizes))))
        if prod(self.sizes)!=len(self.words):
            raise ValueError('Incomplete product')
        # One-hot gauge: choose label zero as reference to avoid redundant gates.
        ref = (sum(row[0] for row in rows)-self.counts).ravel()
        change = [(rows[i]-rows[i][0]).reshape(len(rows[i]),-1) for i in self.active]
        self.const = int(ref@ref)
        self.local = [(2*x@ref+(x*x).sum(axis=1)) for x in change]
        self.pairs = {}
        for i,x in enumerate(change):
            for j,y in enumerate(change[:i]):
                coeff = 2*y@x.T
                if coeff.any():
                    self.pairs[j,i] = coeff

    def energy(self,words):
        vals = np.full(len(words),self.const,dtype=np.int64)
        for i,y in enumerate(self.local):
            vals += y[words[:,i]]
        for (i,j),p in self.pairs.items():
            vals += p[words[:,i],words[:,j]]
        return vals

    def allocation(self,word):
        idx = dict(zip(self.active,word,strict=True))
        return np.array([row[idx.get(i,0)] for i,row in enumerate(self.rows)])

    def direct(self):
        """Audit every cost by direct integer reconstruction, without using the QUBO."""
        residual = np.zeros((len(self.words),len(self.rows),len(self.counts)),dtype=np.int64)
        residual -= self.counts
        idx = {i:j for j,i in enumerate(self.active)}
        for i,row in enumerate(self.rows):
            residual += row[self.words[:,idx[i]]] if i in idx else row[0]
        return (residual**2).sum(axis=(1,2))

    def witness(self,inst,R,rest,word):
        X = self.allocation(word)
        if (not np.all(X.sum(axis=0)==self.counts) or not np.all(X.sum(axis=1)==self.counts)
                or not np.array_equal(X@np.arange(1,len(self.counts)+1),R)):
            raise ValueError('Invalid allocation')
        ts = factor(R,np.moveaxis(X[:,:,1:],2,0),self.counts[1:])
        terms = merge(rest+ts)
        return verify(inst,terms),terms
