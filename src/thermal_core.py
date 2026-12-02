"""Finite-element reference, paired thermal cases, and physical diagnostics."""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'
import json, hashlib, time
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, bmat, csr_matrix
from scipy.sparse.linalg import spsolve

KE=np.array([[4,-1,-2,-1],[-1,4,-1,-2],[-2,-1,4,-1],[-1,-2,-1,4]],float)/6
ME=np.array([[4,2,1,2],[2,4,2,1],[1,2,4,2],[2,1,2,4]],float)/36

@lru_cache(maxsize=12)
def topology(n):
    y,x=np.mgrid[:n-1,:n-1];a=(y*n+x).ravel()
    c=np.column_stack([a,a+1,a+n+1,a+n])
    return c,np.repeat(c,4,axis=1).ravel(),np.tile(c,(1,4)).ravel()

def assemble(k,q,beta):
    k=np.asarray(k,dtype=np.float64);q=np.asarray(q,dtype=np.float64)
    beta=np.broadcast_to(np.asarray(beta,dtype=np.float64),k.shape)
    if np.any(k<=0) or np.any(beta<=0): raise ValueError('Positive coefficients required')
    n=k.shape[0]+1;h2=1/(n-1)**2;c,rr,cc=topology(n)
    av=k.ravel()[:,None,None]*KE
    bv=beta.ravel()[:,None,None]*h2*ME
    A=coo_matrix((av.ravel(),(rr,cc)),shape=(n*n,n*n)).tocsr()
    B=coo_matrix((bv.ravel(),(rr,cc)),shape=A.shape).tocsr()
    M=coo_matrix((np.broadcast_to(h2*ME,av.shape).ravel(),(rr,cc)),shape=A.shape).tocsr()
    f=np.bincount(c.ravel(),weights=np.repeat(q.ravel()*h2/4,4),minlength=n*n)
    return A+B,f,A,B,M

def solve_case(k,q,beta):
    """Solve the bounded fluctuation in FP64; add the exact mean separately."""
    K,f,A,B,M=assemble(k,q,beta);b=np.asarray(B.sum(axis=1)).ravel()
    Q=float(f.sum());H=float(b.sum());mu=Q/H;f0=f-mu*b
    # The augmented constraint avoids the weak-reaction constant singularity.
    bb=csr_matrix(b[:,None]);aug=bmat([[K,bb],[bb.T,None]],format='csc')
    z=spsolve(aug,np.r_[f0,0.]);w=z[:-1];w-=float(b@w/H)
    r=K@w-f0
    res=float(np.linalg.norm(r)/max(np.linalg.norm(f0),1e-30))
    if not np.isfinite(w).all() or res>1e-8:raise ArithmeticError(f'Reference residual {res}')
    return w.reshape(k.shape[0]+1,k.shape[0]+1),mu,res

def parameters(seed,regime):
    rng=np.random.default_rng(seed);count=int(rng.integers(2,6))
    if regime=='source':count=int(rng.integers(6,10))
    src=[]
    for _ in range(count):
        x,y=rng.uniform(.12,.88,2)
        width=rng.uniform(.035,.095) if regime=='source' else rng.uniform(.06,.17)
        amp=rng.uniform(3.5,6.5) if regime=='source' else rng.uniform(.9,3.6)
        src.append((x,y,width,amp))
    count=int(rng.integers(2,6))
    if regime=='material':count=int(rng.integers(7,12))
    patches=[]
    for _ in range(count):
        x,y=rng.uniform(.02,.80,2);wx,wy=rng.uniform(.06,.24,2)
        val=float(rng.choice([rng.uniform(.08,.35),rng.uniform(4,7)])) if regime=='material' else float(rng.uniform(.5,2.7))
        patches.append((x,y,wx,wy,val))
    beta=float(rng.uniform(.55,1.5));kb=float(rng.uniform(.72,1.55))
    # The ordinary generator matches the archived parameter sequence.
    extra={}
    if regime=='weak':beta=float(10**rng.uniform(-4,-1))
    if regime=='strong':beta=float(rng.uniform(2.1,10))
    if regime=='spatial':extra['phase']=rng.uniform(0,2*np.pi,2).tolist()
    if regime=='barrier':extra={'center':float(rng.uniform(.35,.65)),'width':float(rng.uniform(.035,.08)),'barrier_k':float(10**rng.uniform(np.log10(.005),np.log10(.05)))}
    return dict(seed=int(seed),regime=regime,sources=src,patches=patches,beta=beta,k_background=kb,extra=extra)

def fields(p,n):
    z=(np.arange(n-1)+.5)/(n-1);x,y=np.meshgrid(z,z)
    k=np.full_like(x,p['k_background'])
    for x0,y0,wx,wy,v in p['patches']:
        k[(x>=x0)&(x<=x0+wx)&(y>=y0)&(y<=y0+wy)]=v
    q=np.zeros_like(x)
    for x0,y0,w,a in p['sources']:q+=a*np.exp(-((x-x0)**2+(y-y0)**2)/(2*w*w))
    beta=np.full_like(k,p['beta']);extra=p['extra']
    if p['regime']=='spatial':
        a,b=extra['phase'];beta*=np.exp(1.2*np.sin(2*np.pi*x+a)*np.cos(2*np.pi*y+b))
    if p['regime']=='barrier':k[np.abs(x-extra['center'])<extra['width']/2]=extra['barrier_k']
    return k,q,beta

def make_one(task):
    seed,regime,n=task;p=parameters(seed,regime);k,q,b=fields(p,n);w,mu,res=solve_case(k,q,b)
    return dict(k=k,q=q,beta=b,w=w,mu=mu,residual=res,seed=int(seed))

def write_dataset(path,records):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    arrays={key:np.stack([r[key] for r in records]) for key in records[0]}
    np.savez_compressed(path,**arrays)

def load_dataset(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def hash_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def atomic_json(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(data,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist())+'\n',encoding='utf-8');t.replace(p)

def errors(v,w,mu,K,f,A,B,M,k):
    v=np.asarray(v,dtype=np.float64).ravel();w=np.asarray(w,dtype=np.float64).ravel();u=w+mu
    e=v-u;b=np.asarray(B.sum(axis=1)).ravel();H=b.sum();m=np.asarray(M.sum(axis=1)).ravel()
    vm=v-m@v;wm=w-m@w;em=vm-wm
    c,_,_=topology(k.shape[0]+1);el=e[c];wl=w[c]
    el=el-el[:,:1];wl=wl-wl[:,:1]
    graderr=np.einsum('ei,ij,ej->e',el,KE,el);gradref=np.einsum('ei,ij,ej->e',wl,KE,wl)
    ea=max(float(k.ravel()@graderr),0.);ua=max(float(k.ravel()@gradref),1e-30)
    ek=ea+max(float(e@(B@e)),0.);uk=ua+max(float(u@(B@u)),0.)
    qerr=max(float((k.ravel()**2)@graderr),0.);qref=max(float((k.ravel()**2)@gradref),1e-30)
    residual=K@v-f
    return dict(nodal=float(np.linalg.norm(e)/np.linalg.norm(u)),mass=float(np.sqrt(max(e@(M@e),0)/(u@(M@u)))),
        fluct=float(np.sqrt(max(em@(M@em),0)/max(wm@(M@wm),1e-30))),diffusion=float(np.sqrt(ea/ua)),flux=float(np.sqrt(qerr/qref)),
        energy=float(np.sqrt(ek/uk)),energy_abs=float(np.sqrt(ek)),hotspot=float(abs(v.max()-u.max())),
        spatial_hotspot=float(abs(vm.max()-wm.max())/max(np.ptp(w),1e-30)),
        residual=float(np.linalg.norm(residual)/max(np.linalg.norm(f),1e-30)),balance=float(abs(b@v-f.sum())/max(abs(f.sum()),1e-30)))

@lru_cache(maxsize=12)
def interpolation(n,nc):
    x=np.linspace(0,1,n)*(nc-1);ii=np.minimum(x.astype(int),nc-2);t=x-ii
    from scipy.sparse import kron
    P1=coo_matrix((np.column_stack([1-t,t]).ravel(),(np.repeat(np.arange(n),2),np.column_stack([ii,ii+1]).ravel())),shape=(n,nc)).tocsr()
    return kron(P1,P1,format='csr')

def coarse_correct(K,f,v,nc):
    n=int(round(np.sqrt(len(f))));P=interpolation(n,nc);R=P.T@K@P
    return v+P@spsolve(R.tocsc(),P.T@(f-K@v))

def jacobi(K,f,v,steps=3,damp=.55):
    z=np.asarray(v,dtype=float).copy();d=K.diagonal()
    for _ in range(steps):z+=damp*(f-K@z)/d
    return z

def balance(v,B,f):
    b=np.asarray(B.sum(axis=1)).ravel();return v+(f.sum()-b@v)/b.sum()
