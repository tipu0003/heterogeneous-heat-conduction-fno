"""Common-case evaluation of neural representations and numerical controls."""
from __future__ import annotations
import os
for _s in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_s]='1'
import argparse,concurrent.futures,csv,json,sys,time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import splu,cg,LinearOperator
from thermal_core import assemble,errors,interpolation,jacobi,balance,load_dataset,atomic_json,hash_file
from certificates import residual_energy_bounds,relative_energy_bounds
from contrast_modes import harmonic_region_modes,setup_augmented_galerkin,augmented_cycle

def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def infer_new(root,path,variant,seeds,device='cpu'):
    import torch
    from learn_thermal import make_model,Resident,predict_model
    first=torch.load(root/'models'/f'{variant}_seed{seeds[0]}'/'model.pth',map_location='cpu',weights_only=False)
    representation=first['config']['variant']
    out=[];data=Resident(path,representation,device)
    for seed in seeds:
        fp=root/'models'/f'{variant}_seed{seed}'/'model.pth'
        ck=torch.load(fp,map_location='cpu',weights_only=False);cfg=ck['config']
        model=make_model(cfg.get('architecture','FNO'),cfg['width'],cfg['modes']).to(device);model.load_state_dict(ck['state']);model.eval()
        out.append(predict_model(model,data,representation,cfg['scale'],24));del model
    del data;torch.cuda.empty_cache();return np.stack(out)

def torch_action(u,k,beta):
    from learn_thermal import corners
    a=u[:,:-1,:-1];b=u[:,:-1,1:];c=u[:,1:,1:];d=u[:,1:,:-1]
    kb=k/6;mb=beta/(36*k.shape[-1]**2)
    aa=kb*((a-b)+2*(a-c)+(a-d))+mb*(4*a+2*b+c+2*d)
    bb=kb*((b-a)+(b-c)+2*(b-d))+mb*(2*a+4*b+2*c+d)
    cc=kb*(2*(c-a)+(c-b)+(c-d))+mb*(a+2*b+4*c+2*d)
    dd=kb*((d-a)+2*(d-b)+(d-c))+mb*(2*a+b+2*c+4*d)
    return corners(aa,bb,cc,dd)

def infer_legacy(evidence,path,name,seeds,device='cpu'):
    import torch
    from learn_thermal import Resident,corners
    sys.path.insert(0,str(evidence/'source'));import fecono as core
    data=Resident(path,'raw',device);results=[]
    for seed in seeds:
        ck=torch.load(evidence/'models/chip'/f'{name}_seed{seed}'/'model.pth',map_location='cpu',weights_only=True)
        model=core.model_for(ck['name']).to(device);model.load_state_dict(ck['model']);model.eval();out=[]
        with torch.inference_mode():
            for i in range(0,data.n,24):
                ids=slice(i,i+24);u=model(data.x[ids]).float()*ck['scale']
                k=data.k[ids];q=data.q[ids];beta=data.beta[ids]
                st=ck.get('projection_steps',0)
                if st:
                    e=q/(4*k.shape[-1]**2);rhs=corners(e,e,e,e);de=(2/3)*k+beta/(9*k.shape[-1]**2);diag=corners(de,de,de,de)
                    for _ in range(st):u=u-ck.get('project_damping',.55)*(torch_action(u,k,beta)-rhs)/diag
                out.append(u.cpu().numpy().astype(np.float64)-data.mu64[ids])
        results.append(np.concatenate(out));del model
    del data;torch.cuda.empty_cache();return np.stack(results)

def eval_case(task):
    dataset,index,seed,k,q,beta,w,mu,preds,full,selected=task
    n=k.shape[0]+1;K,f,A,B,M=assemble(k,q,beta);b=np.asarray(B.sum(axis=1)).ravel();H=b.sum();f0=f-mu*b
    W=w.ravel();fields={};records=[];diagnostics=[];coarse={}
    def bal(z):return z-float(b@z/H)
    for nc in (6,8,12,24):
        P=interpolation(n,nc);LU=splu((P.T@K@P).tocsc());coarse[nc]=(P,LU)
    def cor(z,nc):
        P,LU=coarse[nc];return bal(z+P@LU.solve(P.T@(f0-K@z)))
    def cycle(z,nc=12,J=3):return bal(jacobi(K,f0,cor(jacobi(K,f0,z,J),nc),J))
    fields['Mean']=np.zeros_like(W);fields['G12']=cor(fields['Mean'],12);fields['G24']=cor(fields['Mean'],24)
    fields['Classical_cycle12']=cycle(fields['Mean'])
    fields['Classical_cycle24']=cycle(fields['Mean'],24)
    fields['Classical_cycle6']=cycle(fields['Mean'],6)
    fields['Classical_cycle8']=cycle(fields['Mean'],8)
    fields['Classical_cycle12x2']=cycle(fields['Classical_cycle12'])
    raw_modes,mode_info=harmonic_region_modes(k,A,polynomial_degree=1)
    augmented=setup_augmented_galerkin(K,n,raw_modes,nc=12)
    def contrast_cycle(z):return bal(augmented_cycle(K,f0,z,b,augmented,J=3,damp=.55))
    fields['Classical_contrast_cycle12']=contrast_cycle(fields['Mean'])
    fields['Classical_contrast_cycle12x2']=contrast_cycle(fields['Classical_contrast_cycle12'])
    for name,z in preds.items():
        z=np.asarray(z,dtype=float).ravel()
        if name.endswith('_raw'):fields[name]=z;continue
        fields[name]=bal(z)
        if name in ('factored','factored_energy','UNet_factored_energy','DeepONet_factored_energy',selected) or name.startswith(selected+'_seed') or (full and name=='Legacy_FE-CoNO'):
            fields[name+'_J3']=bal(jacobi(K,f0,fields[name],3))
            fields[name+'_J30']=bal(jacobi(K,f0,fields[name],30))
            fields[name+'_cycle12']=cycle(fields[name])
            if name in ('factored','factored_energy',selected):
                fields[name+'_cycle6']=cycle(fields[name],6)
                fields[name+'_cycle8']=cycle(fields[name],8)
            fields[name+'_cycle24']=cycle(fields[name],24)
            fields[name+'_cycle12x2']=cycle(fields[name+'_cycle12'])
        if name in (selected,'UNet_factored_energy','DeepONet_factored_energy','Legacy_FE-CoNO') or name.startswith(selected+'_seed'):
            fields[name+'_contrast_cycle12']=contrast_cycle(fields[name])
            fields[name+'_contrast_cycle12x2']=contrast_cycle(fields[name+'_contrast_cycle12'])
    cert_names={'G24','Classical_cycle12','Classical_cycle12x2','Classical_contrast_cycle12','Classical_contrast_cycle12x2',selected,selected+'_cycle12',selected+'_cycle12x2',selected+'_contrast_cycle12',selected+'_contrast_cycle12x2','Legacy_FE-CoNO','Legacy_FE-CoNO_cycle12x2','Legacy_FE-CoNO_contrast_cycle12x2','UNet_factored_energy_contrast_cycle12x2','DeepONet_factored_energy_contrast_cycle12x2'}
    for name,z in fields.items():
        er=errors(z+mu,w,mu,K,f,A,B,M,k)
        er.update(dataset=dataset,index=index,parameter_seed=int(seed),method=name,n=n,contrast_mode_count=augmented['extra_modes'])
        # Stable spatial energy uses the fluctuation directly, avoiding large offsets.
        ed=bal(z)-W;sp_sq=float(ed@(K@ed));true_sq=float(W@(K@W));er['spatial_energy']=float(np.sqrt(max(sp_sq,0)/max(true_sq,1e-30)))
        if name in cert_names:
            t=time.perf_counter();bounds=residual_energy_bounds(K@z-f0,k,beta,n)
            L=float(2*f0@z-z@(K@z));lo,hi=relative_energy_bounds(bounds['energy_lo_sq'],bounds['energy_hi_sq'],L)
            er.update(certificate_hi=hi,certificate_lo=lo,certificate_seconds=time.perf_counter()-t,
                effectivity=bounds['eta_hi']/max(np.sqrt(max(sp_sq,0)),1e-30),bound_violation=float(bounds['eta_hi']+1e-9*np.sqrt(max(true_sq,0))<np.sqrt(max(sp_sq,0))))
        records.append(er)
    if index==0:
        selected_fields=dict(k=k,q=q,beta=beta,reference=w+mu,reference_fluctuation=w,mu=np.array(mu),seed=np.array(seed),n=np.array(n))
        for name,z in fields.items():selected_fields[name]=z.reshape(n,n)+mu
        selected_fields['contrast_mode_count']=np.array(augmented['extra_modes'])
        selected_fields['contrast_raw_mode_count']=np.array(raw_modes.shape[1])
        for j in range(raw_modes.shape[1]):selected_fields[f'contrast_mode_{j+1}']=raw_modes[:,j].reshape(n,n)
    else:selected_fields=None
    return records,selected_fields

def summarize(rows):
    groups={}
    for r in rows:groups.setdefault((r['dataset'],r['method']),[]).append(r)
    out=[]
    exclude={'dataset','method','index','parameter_seed','n'}
    for (ds,m),rr in groups.items():
        s=dict(dataset=ds,method=m,n=rr[0]['n'],cases=len(rr))
        for key in rr[0]:
            if key in exclude:continue
            v=np.array([r[key] for r in rr if key in r],float)
            if np.isfinite(v).all():
                s[key]=float(np.mean(v));s[key+'_median']=float(np.median(v));s[key+'_p95']=float(np.quantile(v,.95))
            else:
                finite=v[np.isfinite(v)];s[key+'_finite_fraction']=float(len(finite)/len(v))
                s[key]=float(np.mean(finite)) if len(finite) else None
                s[key+'_median']=float(np.median(finite)) if len(finite) else None
                s[key+'_p95']=float(np.quantile(finite,.95)) if len(finite) else None
        out.append(s)
    return out

def contrasts(rows,proposed,bootstrap=3000):
    lookup={}
    for r in rows:lookup.setdefault(r['dataset'],{}).setdefault(r['method'],[]).append(r)
    out=[];rng=np.random.default_rng(20261202)
    for ds,models in lookup.items():
        for prop in [proposed,proposed+'_cycle12',proposed+'_cycle12x2',proposed+'_contrast_cycle12',proposed+'_contrast_cycle12x2']:
            if prop not in models:continue
            for competitor in ['raw','normalized','centered','factored','UNet_normalized','DeepONet_normalized','Legacy_FE-CoNO','Legacy_FE-CoNO_cycle12x2','Legacy_FE-CoNO_contrast_cycle12x2','G24','Classical_cycle12','Classical_cycle12x2','Classical_contrast_cycle12','Classical_contrast_cycle12x2',proposed+'_cycle12x2']:
                if competitor not in models or competitor==prop:continue
                for metric in ['fluct','diffusion','flux','spatial_energy']:
                    aa=sorted(models[prop],key=lambda r:r['index']);bb=sorted(models[competitor],key=lambda r:r['index'])
                    a=np.array([r[metric] for r in aa]);b=np.array([r[metric] for r in bb]);d=a-b
                    ids=rng.integers(len(d),size=(bootstrap,len(d)));boot=d[ids].mean(1)
                    out.append(dict(dataset=ds,proposed=prop,competitor=competitor,metric=metric,proposed_mean=a.mean(),competitor_mean=b.mean(),reduction_pct=100*(1-a.mean()/b.mean()),difference=d.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),win_fraction=float(np.mean(a<b)),cases=len(d)))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--evidence',type=Path);p.add_argument('--stage',choices=['dev','test'],default='dev');p.add_argument('--variants',nargs='+',default=['raw','normalized','centered','factored','factored_energy']);p.add_argument('--seeds',nargs='+',type=int,default=[11]);p.add_argument('--legacy',nargs='*',default=[]);p.add_argument('--workers',type=int,default=16);p.add_argument('--selected',default='factored_energy');p.add_argument('--output',type=Path);a=p.parse_args()
    import psutil
    active_threads=0
    for process in psutil.process_iter(['name','cmdline','memory_info']):
        try:
            args=process.info['cmdline'] or []
            if 'learn_thermal.py' in ' '.join(args) and '--device' in args and args[args.index('--device')+1]=='cpu' and process.info['memory_info'].rss>100*2**20:
                active_threads+=int(args[args.index('--threads')+1]) if '--threads' in args else 2
        except (psutil.Error,ValueError,IndexError):pass
    available=max(1,(psutil.cpu_count(logical=False) or 20)-active_threads-2)
    a.workers=min(a.workers,available)
    print(json.dumps(dict(evaluation_workers=a.workers,active_training_threads=active_threads)),flush=True)
    import torch
    torch.set_num_threads(min(2,available));torch.set_num_interop_threads(1)
    root=a.root;out=a.output or root/f'evaluation_{a.stage}';(out/'predictions').mkdir(parents=True,exist_ok=True);(out/'fields').mkdir(exist_ok=True)
    all_rows=[]
    for path in sorted((root/'data').glob(a.stage+'_*.npz')):
        ds=path.stem;data=load_dataset(path);preds={};start=time.perf_counter()
        for variant in a.variants:
            dest=out/'predictions'/f'{ds}_{variant}.npz'
            if dest.exists():zz=np.load(dest);arr=zz['w'];assert np.array_equal(zz['model_seeds'],a.seeds)
            else:
                arr=infer_new(root,path,variant,a.seeds);np.savez_compressed(dest,w=arr,parameter_seeds=data['seed'],model_seeds=np.array(a.seeds))
            preds[variant]=arr.mean(0)
            for j,seed in enumerate(a.seeds):preds[f'{variant}_seed{seed}']=arr[j]
            if variant in ('raw','normalized'):preds[variant+'_raw']=arr.mean(0)
        for name in a.legacy:
            dest=out/'predictions'/f'{ds}_Legacy_{name}.npz'
            if dest.exists():arr=np.load(dest)['w']
            else:
                arr=infer_legacy(a.evidence,path,name,[11,23,47]);np.savez_compressed(dest,w=arr,parameter_seeds=data['seed'],model_seeds=np.array([11,23,47]))
            preds['Legacy_'+name]=arr.mean(0)
            for j,seed in enumerate([11,23,47]):preds[f'Legacy_{name}_seed{seed}']=arr[j]
        print(json.dumps(dict(dataset=ds,stage='predictions',seconds=time.perf_counter()-start)),flush=True)
        tasks=[(ds,i,data['seed'][i],data['k'][i],data['q'][i],data['beta'][i],data['w'][i],float(data['mu'][i]),{m:p[i] for m,p in preds.items()},True,a.selected) for i in range(len(data['seed']))]
        with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
            for rows,fields in pool.map(eval_case,tasks,chunksize=2):
                all_rows.extend(rows)
                if fields is not None:np.savez_compressed(out/'fields'/f'{ds}_first_case.npz',**fields)
        write_csv(out/'per_case.csv',all_rows);write_csv(out/'summary.csv',summarize(all_rows))
        print(json.dumps(dict(dataset=ds,stage='complete',seconds=time.perf_counter()-start)),flush=True)
    write_csv(out/'contrasts.csv',contrasts(all_rows,a.selected))
    atomic_json(out/'complete.json',dict(completed=True,cases=len(set((r['dataset'],r['index']) for r in all_rows)),metric_rows=len(all_rows),variants=a.variants,seeds=a.seeds,legacy=a.legacy,selected=a.selected,source_sha256=hash_file(Path(__file__)),bound_violations=sum(r.get('bound_violation',0) for r in all_rows)))
if __name__=='__main__':main()
