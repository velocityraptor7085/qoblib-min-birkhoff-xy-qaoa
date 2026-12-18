"""Local machine identification and post-solve reporting. CLI: standalone_xy.py."""
import csv
import os
import platform
import subprocess


def machine():
    def info(key):
        return subprocess.check_output(['sysctl','-n',key], text=True).strip()
    if platform.system() == 'Darwin':
        desc = f"{info('machdep.cpu.brand_string')} {int(info('hw.memsize'))/2**30:g} GiB"
    else:
        desc = platform.processor()
    return f'{platform.platform()} {desc} {os.cpu_count()} logical CPUs'


def report(out, rows, refs):
    with (out/'scores.csv').open('x',newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['id','method','trial','k','degree_bound','ref_k','ref_status','k_minus_ref','wall_s','cpu_s','time_to_best_s'])
        for r in rows:
            v,status = refs[r['id']]
            wr.writerow([r['id'],r['method'],r['trial'],r['k'],r['bound'],v,status,r['k']-v,r['wall'],r['cpu'],r['history'][-1]['Time']])
