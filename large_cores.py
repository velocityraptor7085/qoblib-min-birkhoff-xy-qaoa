"""Freeze a structurally selected transfer cohort without using sampler outcomes."""
import argparse
import hashlib
import json
from math import prod
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fetch import REV
from layer_study import prepare
from mbd import read_instances
from row_cores import Core,propagate,row_patterns
from quantum_layers import save

SIZES = (11,13,14,15)
IDS = [f'B{n}_{n*n}_{i}' for n in SIZES for i in range(1,11)]
LIMITS = dict(min_rows=8,max_rows=12,max_domain=4,states=65536,visits=128,cores=3)


def connected(n,pairs):
    seen = {0}
    while True:
        more = {v for i,j in pairs if i in seen or j in seen for v in (i,j)}-seen
        if not more:
            return len(seen)==n
        seen.update(more)


def select(rows,counts):
    """Stop only at bounds-consistent connected subproblems. No scores are evaluated."""
    pending = [rows] if all(map(len,rows)) else []
    selected = []
    visited = disconnected = 0
    while pending and visited<LIMITS['visits'] and len(selected)<LIMITS['cores']:
        cur = pending.pop()
        visited += 1
        while True:
            sizes = list(map(len,cur))
            active = [i for i,size in enumerate(sizes) if size>1]
            if len(active)<LIMITS['min_rows']:
                break
            nxt = propagate(cur,counts)
            if nxt is None:
                break
            if sizes!=list(map(len,nxt)):
                cur = nxt
                continue
            if len(active)>LIMITS['max_rows']:
                i = min(active,key=lambda i:sizes[i])
                groups = [x[None] for x in cur[i]]
            elif max(sizes)>LIMITS['max_domain'] or prod(sizes)>LIMITS['states']:
                i = max(active,key=lambda i:sizes[i])
                groups = np.array_split(cur[i],2)
            else:
                c = Core(cur,counts)
                if connected(len(active),c.pairs):
                    selected.append(c)
                else:
                    disconnected += 1
                break
            for group in reversed(groups):
                pending.append(cur[:i]+[group]+cur[i+1:])
            break
    return selected,visited,disconnected,bool(pending)


def freeze(root,prior,fit,out):
    if json.loads((prior/'metadata.json').read_text())['upstream']!=REV:
        raise ValueError('Unexpected prior')
    records = {r['id']:r for r in map(json.loads,(prior/'runs.jsonl').read_text().splitlines())}
    data = read_instances(root,IDS)
    out.mkdir(parents=True,exist_ok=False)
    specs,coverage = [],[]
    with (out/'domains.jsonl').open('x') as f:
        for name in IDS:
            start = perf_counter()
            p,rest,_,xs,_,_ = prepare(data[name],records[name])
            visited = count = disconnected = capped = 0
            for j,x in enumerate(xs):
                counts = np.r_[p.scale-p.C[0]@x,x]
                chosen,visits,disc,stop = select(row_patterns(p.R,counts),counts)
                visited += visits
                disconnected += disc
                capped += stop
                for index,c in enumerate(chosen):
                    uid = f'{name}/{j}/{index}'
                    rec = dict(id=name,core=uid,counts=counts.tolist(),rows=[a.tolist() for a in c.rows])
                    f.write(json.dumps(rec,separators=(',',':'))+'\n')
                    specs.append(dict(id=name,core=uid,registers=len(c.sizes),width=sum(c.sizes),
                                      compact=sum(1 if m==2 else m for m in c.sizes),states=len(c.words),links=len(c.pairs)))
                    count += 1
            coverage.append(dict(id=name,dictionaries=len(xs),cores=count,visits=visited,capped=capped,
                                 disconnected=disconnected,setup_s=perf_counter()-start))
    save(out/'coverage.csv',coverage)
    if specs:
        save(out/'cores.csv',specs)
    design = dict(ids=IDS,upstream=REV,limits=LIMITS,source_sha256=hashlib.sha256((prior/'runs.jsonl').read_bytes()).hexdigest(),
                  domains_sha256=hashlib.sha256((out/'domains.jsonl').read_bytes()).hexdigest(),
                  fits=json.loads(fit.read_text())['policies'],
                  primary='Exact raw placement probability of fixed p2 XY minus tuned local-only p2. Equal weights per matrix after averaging cores. No feasibility filtering.',
                  controls='Uniform, p1 XY, product of p2 marginals, coordinate descent, simulated annealing, exact enumeration. No fresh training.')
    (out/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    print(len(specs),'connected cores on',sum(r['cores']>0 for r in coverage),'of',len(IDS),'matrices')
    print('dictionaries',sum(r['dictionaries'] for r in coverage),'capped',sum(r['capped'] for r in coverage))
    for k in ('registers','width','compact','states','links'):
        a = [r[k] for r in specs]
        if a:
            print(k,min(a),np.median(a),max(a))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('root','prior','fit','out'):
        ap.add_argument(key,type=Path)
    freeze(**vars(ap.parse_args()))
