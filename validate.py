"""Check exports with the official Rust binary, then run pinned submission CI in a scratch tree."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def check(root, package):
    hashes = json.loads(Path(__file__).with_name('upstream-blobs.json').read_text())
    for key, expected in hashes.items():
        data=(root/key).read_bytes()
        if hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=expected:
            raise ValueError(f'Upstream version mismatch: {key}')
    problem=root/'03-birkhoff'
    checker=problem/'check/target/release/check_birkhoff'
    if not checker.is_file():
        raise FileNotFoundError('Build official checker first (see README)')
    totals=defaultdict(int)
    for d in sorted(package.iterdir()):
        if not d.is_dir():
            continue
        n,k,idx=map(int,d.name[1:].split('_'))
        density='dense' if k==n*n else 'sparse'
        path=d/(d.name+'_solution.json')
        raw=json.loads(path.read_text())
        sol=raw[str(idx)]
        with (d/(d.name+'_summary.csv')).open() as f:
            summary,=csv.DictReader(f)
        if (len(raw)!=1 or sol['id']!=d.name or summary['Problem']!=d.name or
                len(sol['weights']) != int(summary['Best Objective Value']) or
                not all(type(w) is int and w>0 for w in sol['weights'])):
            raise ValueError(d.name)
        proc=subprocess.run([checker,problem/f'instances/qbench_{n:02d}_{density}.json',path],
                            capture_output=True,text=True)
        if proc.returncode or 'VALID: All 1 instances verified successfully' not in proc.stdout:
            raise ValueError((d.name,proc.stdout,proc.stderr))
        totals[density]+=1
    if not totals:
        raise ValueError('Empty submission')
    print('Official Rust checker (tolerance 0):',dict(totals),flush=True)
    with tempfile.TemporaryDirectory() as work:
        stage=Path(work)/'03-birkhoff'
        target=stage/'submissions'/package.name
        shutil.copytree(package,target)
        for sub in ('instances','check'):
            (stage/sub).symlink_to(problem/sub,target_is_directory=True)
        subprocess.run([sys.executable,'-I',root/'misc/ci/check_submission.py',target,
                        '--strict-problem-match'],check=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('package',type=Path)
    args=ap.parse_args()
    check(args.root.resolve(),args.package.resolve())
