"""Independent quadrature verification of new coefficient regimes and split solves."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,bmat
from scipy.sparse.linalg import spsolve
from thermal_core import parameters,fields,assemble,solve_case,atomic_json
from independent_fem import assemble_skfem
from adaptive_solver import selective_refine

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();rows=[]
    for n in (48,96):
        for j,regime in enumerate(['id','material','source','weak','strong','spatial','barrier']):
            seed=777777001+j*104729;par=parameters(seed,regime);k,q,beta=fields(par,n)
            K,f,A,B,M=assemble(k,q,beta);w,mu,res=solve_case(k,q,beta);s=assemble_skfem(k,q,beta)
            diff=s.K-K;b=np.asarray(s.R.sum(axis=1)).ravel();H=b.sum();mi=s.f.sum()/H;f0=s.f-mi*b
            bb=csr_matrix(b[:,None]);aug=bmat([[s.K,bb],[bb.T,None]],format='csc')
            wi=spsolve(aug,np.r_[f0,0])[:-1];wi-=b@wi/H
            rel=float(np.linalg.norm(wi-w.ravel())/np.linalg.norm(w.ravel()))
            row=dict(n=n,regime=regime,seed=seed,matrix_relative=np.linalg.norm(diff.data)/np.linalg.norm(K.data),load_relative=np.linalg.norm(s.f-f)/np.linalg.norm(f),fluctuation_relative=rel,level_relative=abs(mi-mu)/abs(mu),split_residual=res)
            row['passed']=bool(row['matrix_relative']<1e-12 and row['load_relative']<1e-12 and rel<1e-8)
            rows.append(row)
    # Exercise the installed AMG branch on an actual hard case without labels in decisions.
    par=parameters(812345671,'barrier');k,q,beta=fields(par,48);K,f,A,B,M=assemble(k,q,beta);b=np.asarray(B.sum(axis=1)).ravel();mu=f.sum()/b.sum();f0=f-mu*b
    result=selective_refine(K,f0,k,beta,None,nc=6,tau=.00001,max_cycles=0)
    reduced={key:value for key,value in result.items() if key!='w'}
    report=dict(independent_checks=rows,max_matrix_relative=max(r['matrix_relative'] for r in rows),max_fluctuation_relative=max(r['fluctuation_relative'] for r in rows),all_checks_passed=all(r['passed'] for r in rows),amg_smoke=reduced)
    atomic_json(a.root/'extension_verification.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('independent_checks','amg_smoke')}),flush=True)
    print(json.dumps(dict(amg_stage=result['stage'],certified=result['certified'])),flush=True)
    if not report['all_checks_passed'] or not result['certified']:raise SystemExit(2)
if __name__=='__main__':main()
