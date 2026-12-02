"""Generate declared FEM training/development/confirmation partitions."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import argparse,concurrent.futures,time,json,platform
from pathlib import Path
import numpy as np
from thermal_core import make_one,write_dataset,hash_file,atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--workers',type=int,default=16);p.add_argument('--stage',choices=['fit','confirm'],default='fit');a=p.parse_args()
    specs=[('train','id',48,640,100001,7919),('val','id',48,96,270001,7919)]
    if a.stage=='fit':
        specs += [(f'dev_{r}',r,48,32,600000001+i*20000000,104729) for i,r in enumerate(['id','material','source','weak','strong','spatial','barrier'])]
    else:
        specs=[(f'test_{r}',r,48,256,1000000001+i*100000000,138191) for i,r in enumerate(['id','material','source','weak','strong','spatial','barrier'])]
        specs += [('test_id96','id',96,64,1000000001,138191),('test_material96','material',96,32,1100000001,138191),('test_id192','id',192,16,1000000001,138191)]
    out=a.root/'data';out.mkdir(parents=True,exist_ok=True)
    manifest=dict(stage=a.stage,created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),specs=specs,workers=a.workers,blas_threads=1,source_sha256=hash_file(Path(__file__).with_name('thermal_core.py')),reference='FP64 Q1 constrained fluctuation solve; analytical mean stored separately')
    atomic_json(a.root/f'protocol_{a.stage}.json',manifest)
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for name,regime,n,count,base,stride in specs:
            dest=out/f'{name}.npz'
            if dest.exists():print('Retained',name,flush=True);continue
            start=time.perf_counter();seeds=[base+i*stride for i in range(count)]
            records=list(pool.map(make_one,[(s,regime,n) for s in seeds],chunksize=4));write_dataset(dest,records)
            print(json.dumps(dict(dataset=name,cases=count,n=n,seconds=time.perf_counter()-start,max_residual=max(r['residual'] for r in records),sha256=hash_file(dest))),flush=True)
    atomic_json(a.root/f'data_{a.stage}_complete.json',dict(completed=True,datasets=[s[0] for s in specs]))
if __name__=='__main__':main()
