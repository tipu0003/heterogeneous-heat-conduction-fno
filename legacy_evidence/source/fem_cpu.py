"""Lightweight CPU-only FEM workers. No PyTorch/CUDA imports in the process pool."""
from __future__ import annotations
import os, math, json, time
from pathlib import Path
from functools import lru_cache
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
# Local bilinear quadrilateral element integration: node order BL, BR, TR, TL.
_LOCAL_K=np.array([[4.,-1.,-2.,-1.],[-1.,4.,-1.,-2.],
                   [-2.,-1.,4.,-1.],[-1.,-2.,-1.,4.]])/6.
_LOCAL_M=np.array([[4.,2.,1.,2.],[2.,4.,2.,1.],
                   [1.,2.,4.,2.],[2.,1.,2.,4.]])/36.

@lru_cache(maxsize=8)
def element_topology(n):
    ij=np.arange((n-1)*(n-1),dtype=np.int64).reshape(n-1,n-1)
    rr,cc=np.divmod(ij.reshape(-1),n-1)
    bl=rr*n+cc
    conn=np.stack([bl,bl+1,bl+n+1,bl+n],axis=-1)
    rows=np.repeat(conn,4,axis=1).reshape(-1)
    cols=np.tile(conn,(1,4)).reshape(-1)
    return conn,rows,cols

def assemble(k,q,beta,bc='neumann'):
    """-div(k grad u)+beta*u=q, with homogeneous Neumann or Dirichlet.
    Each k,q is constant within an element and coefficients are nondimensional.
    """
    n=k.shape[0]+1
    if k.shape!=(n-1,n-1) or q.shape!=k.shape:raise ValueError('FEM cell-field shape mismatch')
    if (k<=0).any() or beta<0:raise ValueError('Non-elliptic coefficients')
    con,rows,cols=element_topology(n)
    h=1./(n-1); ne=len(con)
    local=(k.reshape(-1,1,1)*_LOCAL_K[None,:,:] + (beta*h*h)*_LOCAL_M[None,:,:])
    a=coo_matrix((local.reshape(-1),(rows,cols)),shape=(n*n,n*n)).tocsr()
    b=np.zeros(n*n,dtype=np.float64)
    np.add.at(b,con,(q.reshape(-1,1)*(h*h/4.)).repeat(4,axis=1))
    if bc=='dirichlet':
        ids=np.arange(n*n).reshape(n,n);fixed=np.unique(np.concatenate([ids[0],ids[-1],ids[:,0],ids[:,-1]]))
        mask=np.ones(n*n,bool);mask[fixed]=False
        return a,b,mask
    if bc!='neumann':raise ValueError(bc)
    return a,b,np.ones(n*n,bool)

def solve_fem(k,q,beta,bc='neumann'):
    a,b,active=assemble(k.astype(np.float64),q.astype(np.float64),float(beta),bc)
    u=np.zeros(len(b),dtype=np.float64)
    if active.sum()==len(b):u=spsolve(a,b)
    else:u[active]=spsolve(a[active][:,active],b[active])
    residual=np.linalg.norm((a@u-b)[active])/(np.linalg.norm(b[active])+1e-12)
    if not np.isfinite(residual) or residual>1e-7:raise ArithmeticError(f'FEM residual {residual}')
    return u.reshape(k.shape[0]+1,k.shape[0]+1).astype(np.float32),float(residual)

def sample_parameters(seed,regime):
    rng=np.random.default_rng(seed)
    count=int(rng.integers(2,6))
    if regime=='ood_hotspot':count=int(rng.integers(6,10))
    sources=[]
    for _ in range(count):
        cx,cy=rng.uniform(.12,.88,2)
        width=rng.uniform(.035,.095) if regime=='ood_hotspot' else rng.uniform(.06,.17)
        amplitude=rng.uniform(3.5,6.5) if regime=='ood_hotspot' else rng.uniform(.9,3.6)
        sources.append((float(cx),float(cy),float(width),float(amplitude)))
    inc=int(rng.integers(2,6))
    if regime=='ood_material':inc=int(rng.integers(7,12))
    patches=[]
    for _ in range(inc):
        x0,y0=rng.uniform(.02,.80,2)
        wx,wy=rng.uniform(.06,.24,2)
        if regime=='ood_material':fac=float(rng.choice([rng.uniform(.08,.35),rng.uniform(4.,7.)]))
        else:fac=float(rng.uniform(.5,2.7))
        patches.append((float(x0),float(y0),float(wx),float(wy),fac))
    beta=float(rng.uniform(.55,1.50))
    if regime=='ood_cooling':beta=float(rng.choice([rng.uniform(.13,.34),rng.uniform(2.1,3.1)]))
    return {'sources':sources,'patches':patches,'beta':beta,'seed':int(seed),'regime':regime,
            'k_background':float(rng.uniform(.72,1.55))}

def fields_from_parameters(params,n):
    xi=(np.arange(n-1)+.5)/(n-1)
    x,y=np.meshgrid(xi,xi)
    k=np.full((n-1,n-1),params['k_background'],np.float64)
    for x0,y0,wx,wy,fac in params['patches']:
        inside=(x>=x0)&(x<=x0+wx)&(y>=y0)&(y<=y0+wy)
        k[inside]=fac
    q=np.zeros_like(k)
    for cx,cy,w,amp in params['sources']:
        q+=amp*np.exp(-((x-cx)**2+(y-cy)**2)/(2*w*w))
    return k.astype(np.float32),q.astype(np.float32),np.float32(params['beta'])

def make_one(args):
    seed,regime,n=args
    p=sample_parameters(seed,regime)
    k,q,beta=fields_from_parameters(p,n)
    u,res=solve_fem(k,q,beta)
    return k,q,beta,u,res,seed


def solve_chunk(task):
    """Each durable chunk contains actual FEM solves; cached chunks are identity checked."""
    path, seeds, regime, n = task
    path=Path(path)
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            if (np.array_equal(z['seed'],seeds) and z['u'].shape==(len(seeds),n,n)
                and str(z['regime'])==regime):
                return str(path)
        raise RuntimeError(f'Incompatible FEM shard: {path}')
    started=time.perf_counter()
    records=[make_one((int(s),regime,n)) for s in seeds]
    worker_seconds=time.perf_counter()-started
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.writing')
    with open(temp,'wb') as f:
        np.savez(f,k=np.stack([v[0] for v in records]),q=np.stack([v[1] for v in records]),
                 beta=np.array([v[2] for v in records]),u=np.stack([v[3] for v in records]),
                 rel_residual=np.array([v[4] for v in records]),seed=np.array(seeds,dtype=np.int64),
                 regime=np.array(regime),worker_seconds=np.array(worker_seconds))
        f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
    return str(path)
