"""Evaluate the matched architecture controls and measure single-thread solver costs."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import sys,time,json,subprocess,shutil,hashlib
import pandas as pd

base=Path(sys.argv[1]);root=base/'experiments'
required=[root/'models'/f'{arch}_factored_energy_seed{seed}'/'complete.json'
          for arch in ['UNet','DeepONet'] for seed in [11,23,47]]
missing = [p for p in required if not p.is_file()]
if missing:
    raise FileNotFoundError('Six matched architecture checkpoint records are required.')
print('All architecture controls complete. Beginning separate evaluation.',flush=True)
def run(script,*args):
    print('RUN',script,flush=True)
    subprocess.run([sys.executable,str(base/'src'/script),*map(str,args)],check=True)
run('evaluate_thermal.py','--root',root,'--stage','test','--variants','UNet_factored_energy','DeepONet_factored_energy',
    '--seeds',11,23,47,'--workers',16,'--output',root/'evaluation_architectures')
primary=root/'evaluation_test';extra=root/'evaluation_architectures'
for name in ['per_case.csv','summary.csv']:
    old=primary/(Path(name).stem+'_primary.csv')
    if not old.exists():shutil.copy2(primary/name,old)
    p=pd.read_csv(old);e=pd.read_csv(extra/name)
    e=e[e.method.str.startswith(('UNet_factored_energy','DeepONet_factored_energy'))]
    combined=pd.concat([p,e],ignore_index=True)
    key=['dataset','method']+(['parameter_seed'] if name=='per_case.csv' else [])
    assert not combined.duplicated(key).any()
    combined.to_csv(primary/name,index=False)
records=dict(primary_record=str(primary/'complete.json'),extra_record=str(extra/'complete.json'),
             description='Preserved primary CSVs plus additional architecture controls; no primary outputs changed',
             per_case_sha256=hashlib.sha256((primary/'per_case.csv').read_bytes()).hexdigest())
(primary/'complete_combined.json').write_text(json.dumps(records,indent=2))
print('Additional controls merged; starting isolated one-thread measurements.',flush=True)
run('classical_benchmarks.py','--root',root,'--cases',12,'--repeats',3)
run('neural_timing.py','--root',root,'--cases',12,'--repeats',3)
run('make_quantitative_figures.py','--root',root,'--selected','factored_energy','--cycle',12)
print('ALL_MEASUREMENTS_COMPLETE',flush=True)
