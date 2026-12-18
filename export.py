"""Export this repository's named QOBLIB candidate from its measured run records."""
import argparse
from collections import defaultdict
import csv
from datetime import date
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import mean
import sys
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fetch import REV
from mbd import read_instances,verify,solution,lower_bound


def require(ok,message):
    if not ok:
        raise ValueError(message)


def model(instance,r,quantum):
    n = len(instance.M)
    if quantum:
        core = max(r['cores'],key=lambda c:c['variables'])
        m = core['variables']
        return ['One-hot row assignment (largest core)',m,m,0,0,core['nnz'],'Integer',str(core['bounds'])]
    if n>4:
        return ['Constructive integer decomposition']+['N/A']*7
    m = math.factorial(n)
    caps = [min(instance.M[i,j] for i,j in enumerate(p)) for p in permutations(range(n))]
    return ['Integer support MILP',2*m,m,m,0,n*m+m+sum(c>0 for c in caps),'Integer',f'[-{max(caps)},1]']


def export(root,run,out,reference=None,submission_date=None):
    identity=json.loads((HERE/'submission.json').read_text())
    meta=json.loads((run/'metadata.json').read_text())
    require(meta['upstream']==REV,'Wrong upstream')
    quantum = identity['solver']=='CoupledXYAer'
    require(quantum or identity['solver']=='FloorCutLayers','Unknown method')
    reference=reference or identity['reference']
    u=urlsplit(reference)
    require(u.scheme=='https' and u.hostname and not u.username and not u.query and not any(c.isspace() for c in reference),'Expected a permanent HTTPS reference')
    submitted=submission_date or date.today()
    names=', '.join(a['name'] for a in identity['authors'])
    affiliations=', '.join(a['affiliation'] for a in identity['authors'])
    require(len(names.split(','))==len(affiliations.split(','))==len(identity['authors']),'One affiliation per author')
    participants='; '.join(a['name']+' ('+a['affiliation']+')' for a in identity['authors'])
    data=read_instances(root,meta['ids'])
    require(len(data)==(9 if quantum else 375),'Expected complete cohort')
    rows=defaultdict(list)
    if not quantum:
        from check_certificates import check_record
        require(meta.get('order4') and meta.get('scaled') and meta.get('certified'),'Expected the integrated proof workflow')
    method='row-xy' if quantum else 'classical'
    certificates={}
    for r in map(json.loads,(run/'runs.jsonl').read_text().splitlines()):
        if r['method']!=method:
            continue
        name=r['id']
        inst=data[name]
        require(verify(inst,r['terms'])==r['k'] and lower_bound(inst.M)<=r['bound']<=r['k'],name+' invalid K or bound')
        require(all(math.isfinite(r[k]) and r[k]>=0 for k in ('wall','cpu')),name+' bad timing')
        h=r['history']
        require(h and h[-1]['Incumbent']==r['k'] and all(0<=a['Time']<=r['wall'] for a in h)
                and all(a['Time']<=b['Time'] and a['Incumbent']>b['Incumbent'] for a,b in zip(h,h[1:])),name+' bad history')
        if quantum:
            require(r['bound']==lower_bound(inst.M) and r['shots']==128 and r['width']>0,name+' bad simulator record')
        else:
            proof=r['certificate']
            cert=dict(proof,format='mbd-bound-v2' if proof['method']=='support-4' else 'mbd-bound-v1',
                      id=name,valid_for='real weights',lower_bound=r['bound'])
            require(check_record(inst.M.tolist(),name,cert,True)==r['bound'],name+' failed proof')
            require(0<=r['proof_s']<=r['wall'] and 0<=r['child_cpu_s']<=r['cpu'],name+' bad proof accounting')
            certificates[name]=cert
        rows[name].append(r)
    require(set(rows)==set(data),'Missing runs')
    for name,g in rows.items():
        require(sorted(r['trial'] for r in g)==list(range(10 if quantum else 1)),name+' incomplete trials')
        if quantum:
            require(len({r['seed'] for r in g})==10,name+' duplicate seeds')
    if quantum:
        from standalone_xy import audit
        audit(meta,rows,data)
    with (root/'misc/submission_template.csv').open(encoding='utf-8-sig') as f:
        header=next(csv.reader(f))
    require(len(header)==30,'Upstream template changed')
    dst=out/'03-birkhoff/submissions'/f"{submitted:%Y%m%d}_{identity['solver']}_{identity['slug']}"
    dst.mkdir(parents=True,exist_ok=False)
    for name,g in rows.items():
        d=dst/name
        d.mkdir()
        best=min(g,key=lambda x:x['k'])
        def dump(suffix,value):
            (d/f'{name}_{suffix}.json').write_text(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n')
        upper=solution(data[name],best['terms'])
        upper[name.split('_')[-1]]['optimal']=best['k']==best['bound']
        dump('solution',upper)
        dump('objective_time_series',[r['history'] for r in g])
        if not quantum:
            dump('certificate',certificates[name])
        remark=('Ideal CPU Aer; exact integer reconstruction; degree lower bound.' if quantum else
                f"Exact integer reconstruction. Real-weight {best['certificate']['method']} bound. Proof stage {best['proof_s']:.9f} s included.")
        row=[name,names,affiliations,submitted.isoformat(),reference,best['k'],best['bound'],*model(data[name],best,quantum),
             identity['workflow'],'Stochastic' if quantum else 'Deterministic','Quantum Simulator' if quantum else 'Classical',
             len(g),len(g),sum(r['k']==best['k'] for r in g),0,meta['hardware'],f"{mean(r['wall'] for r in g):.9f}",
             f"{mean(r['history'][-1]['Time'] for r in g):.9f}",f"{mean(r['cpu'] for r in g):.9f}",0,0,0,remark]
        require(len(row)==len(header),'CSV column mismatch')
        with (d/f'{name}_summary.csv').open('x',newline='') as f:
            csv.writer(f).writerows([header,row])
    opt=sum(min(r['k'] for r in g)==g[0]['bound'] for g in rows.values())
    runinfo=f"{meta['hardware']}; Python {meta['python']}; "+', '.join(f'{k} {v}' for k,v in meta['packages'].items())
    if not quantum:
        runinfo+='; '+meta['compiler']
    text=(f"# {identity['solver']} · Minimum Birkhoff decomposition\n\n**Submitters:** {participants}\n\n"
          f"**Reference:** {reference}\n\n{len(rows)} exact reconstructions; {opt} attained real-weight lower bounds. "
          "No other optimality is claimed.\n\n"+(HERE/'METHOD.md').read_text().strip()+
          f"\n\n## Environment and provenance\n\n{runinfo}. Benchmark date: {meta['date']}. "
          f"[QOBLIB inputs](https://github.com/ZIB-AOPT/QOBLIB/tree/{REV}/03-birkhoff/instances), CC BY 4.0, ZIB-AOPT/QOBLIB contributors. "
          "The optimization uses the matrix, dimensions, scale and identifier, not the stored generating terms. "
          "Timings exclude data download and external audits. K counts distinct positive-weight permutations. "
          "Success threshold zero counts runs attaining the method's best K on that input.\n\n"
          f"## AI disclosure\n\n{identity['disclosure']}\n")
    (dst/'README.md').write_text(text)
    print(dst,'instances',len(rows),'optimal',opt)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('root','run','out'):
        ap.add_argument(key,type=Path)
    ap.add_argument('--reference')
    ap.add_argument('--submission-date',type=date.fromisoformat)
    export(**vars(ap.parse_args()))
