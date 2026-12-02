"""Matched FNO representation experiments; validation-only checkpoint selection."""
from __future__ import annotations
import os
for _n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_n]='1'
import argparse,json,time,random,platform,copy,subprocess,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from thermal_core import load_dataset,atomic_json,hash_file

class SpectralConv2d(nn.Module):
    def __init__(self,width,modes):
        super().__init__();self.modes=modes
        self.wp=nn.Parameter(torch.randn(width,width,modes,modes,2)/(width*width))
        self.wn=nn.Parameter(torch.randn(width,width,modes,modes,2)/(width*width))
    def forward(self,x):
        B,C,H,W=x.shape;ft=torch.fft.rfft2(x.float(),norm='ortho')
        out=torch.zeros((B,C,H,W//2+1),device=x.device,dtype=torch.cfloat)
        m=min(self.modes,H//2);n=min(self.modes,W//2+1)
        out[:,:,:m,:n]=torch.einsum('bcxy,cdxy->bdxy',ft[:,:,:m,:n],torch.view_as_complex(self.wp[:,:,:m,:n].contiguous()))
        out[:,:,-m:,:n]=torch.einsum('bcxy,cdxy->bdxy',ft[:,:,-m:,:n],torch.view_as_complex(self.wn[:,:,:m,:n].contiguous()))
        return torch.fft.irfft2(out,s=(H,W),norm='ortho')

class FNO2D(nn.Module):
    def __init__(self,width=30,modes=10):
        super().__init__();self.lift=nn.Conv2d(5,width,1)
        self.spectral=nn.ModuleList([SpectralConv2d(width,modes) for _ in range(4)])
        self.pointwise=nn.ModuleList([nn.Conv2d(width,width,1) for _ in range(4)])
        self.out=nn.Sequential(nn.Conv2d(width,64,1),nn.GELU(),nn.Conv2d(64,1,1))
    def forward(self,x):
        z=self.lift(x)
        for i,(s,p) in enumerate(zip(self.spectral,self.pointwise)):
            z=s(z)+p(z)
            if i<3:z=F.gelu(z)
        return self.out(z)[:,0]

class DoubleConv(nn.Module):
    def __init__(self,a,b):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GELU(),nn.Conv2d(b,b,3,padding=1),nn.GELU())
    def forward(self,x):return self.net(x)

class UNet2D(nn.Module):
    def __init__(self):
        super().__init__();self.c1=DoubleConv(5,24);self.c2=DoubleConv(24,48);self.c3=DoubleConv(48,72)
        self.d2=DoubleConv(120,48);self.d1=DoubleConv(72,24);self.last=nn.Conv2d(24,1,1)
    def forward(self,x):
        a=self.c1(x);b=self.c2(F.avg_pool2d(a,2));c=self.c3(F.avg_pool2d(b,2))
        d=self.d2(torch.cat((F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b),1))
        y=self.d1(torch.cat((F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a),1))
        return self.last(y)[:,0]

class DeepONet2D(nn.Module):
    def __init__(self):
        super().__init__();self.branch=nn.Sequential(nn.Conv2d(5,24,3,padding=1),nn.GELU(),nn.Conv2d(24,48,3,padding=1,stride=2),nn.GELU(),nn.Conv2d(48,64,3,padding=1,stride=2),nn.GELU(),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(1024,256),nn.GELU(),nn.Linear(256,128))
        self.trunk=nn.Sequential(nn.Linear(2,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,128));self.bias=nn.Parameter(torch.zeros(1))
    def forward(self,x):
        b=self.branch(x);n=x.shape[-1];axis=torch.linspace(0,1,n,device=x.device);yy,xx=torch.meshgrid(axis,axis,indexing='ij')
        t=self.trunk(torch.stack((xx,yy),-1).reshape(-1,2));return (b@t.T/math.sqrt(128)+self.bias).reshape(x.shape[0],n,n)

def make_model(architecture='FNO',width=30,modes=10):
    if architecture=='FNO':return FNO2D(width,modes)
    if architecture=='UNet':return UNet2D()
    if architecture=='DeepONet':return DeepONet2D()
    raise ValueError(architecture)

def corners(a,b,c,d):
    return F.pad(a,(0,1,0,1))+F.pad(b,(1,0,0,1))+F.pad(c,(1,0,1,0))+F.pad(d,(0,1,1,0))

def average(a):
    return corners(a,a,a,a)/corners(torch.ones_like(a),torch.ones_like(a),torch.ones_like(a),torch.ones_like(a))

def meanweights(beta):
    return corners(beta,beta,beta,beta)/(4*(beta.shape[-1]**2))

def project(v,beta):
    b=meanweights(beta);return v-(v*b).sum((-2,-1),keepdim=True)/b.sum((-2,-1),keepdim=True)

def diffusion_quad(e,k):
    # Integrate |grad Q1|^2 at the 2x2 Gauss points, stably by differences.
    a=e[:,:-1,:-1];b=e[:,:-1,1:];c=e[:,1:,1:];d=e[:,1:,:-1]
    out=torch.zeros(e.shape[0],device=e.device)
    for z in ((1-1/np.sqrt(3))/2,(1+1/np.sqrt(3))/2):
        for t in ((1-1/np.sqrt(3))/2,(1+1/np.sqrt(3))/2):
            gx=(1-t)*(b-a)+t*(c-d);gy=(1-z)*(d-a)+z*(c-b)
            out+=(.25*k*(gx*gx+gy*gy)).sum((-2,-1))
    return out

def inputs(k,q,beta,variant):
    B,ny,nx=k.shape;n=ny+1;Q=q.mean((-2,-1),keepdim=True);H=beta.mean((-2,-1),keepdim=True)
    k0=torch.exp(torch.log(k).mean((-2,-1),keepdim=True))
    if variant in ('normalized','factored','factored_energy'):
        kp=average(k/k0);bp=average(beta/k0)
        forcing=q/Q if variant=='normalized' else q/Q-beta/H
        qp=average(forcing)
        ch=[torch.log(kp),qp,bp]
    else:ch=[torch.log(average(k)),average(q)/6,average(beta)/2]
    axis=torch.linspace(0,1,n,device=k.device);yy,xx=torch.meshgrid(axis,axis,indexing='ij')
    return torch.stack(ch+[xx.expand(B,-1,-1),yy.expand(B,-1,-1)],1),Q/H,Q/k0

class Resident:
    def __init__(self,path,variant,device):
        d=load_dataset(path);self.n=len(d['seed']);self.mu64=d['mu'][:,None,None]
        self.amp64=d['q'].mean((-2,-1),keepdims=True)/np.exp(np.log(d['k']).mean((-2,-1),keepdims=True))
        self.k=torch.tensor(d['k'],device=device,dtype=torch.float32)
        self.q=torch.tensor(d['q'],device=device,dtype=torch.float32)
        self.beta=torch.tensor(d['beta'],device=device,dtype=torch.float32)
        self.w=torch.tensor(d['w'],device=device,dtype=torch.float32)
        self.x,self.mu,self.amp=inputs(self.k,self.q,self.beta,variant)
        if variant=='raw':self.y=self.w+self.mu
        elif variant=='normalized':self.y=(self.w+self.mu)/self.amp
        elif variant=='centered':self.y=self.w
        else:self.y=self.w/self.amp

def decode(raw,data,variant,scale,ids=None):
    beta=data.beta if ids is None else data.beta[ids];p=raw.float()*scale
    if variant in ('centered','factored','factored_energy'):p=project(p,beta)
    return p

def relative_l2(p,y):
    return torch.linalg.vector_norm((p-y).flatten(1),dim=1)/torch.linalg.vector_norm(y.flatten(1),dim=1).clamp_min(1e-9)

def predict_model(model,data,variant,scale,batch=32):
    model.eval();out=[]
    with torch.inference_mode():
        for i in range(0,data.n,batch):
            ids=slice(i,i+batch);p=decode(model(data.x[ids]),data,variant,scale,ids)
            pn=p.cpu().numpy().astype(np.float64)
            if variant=='raw':w=pn-data.mu64[ids]
            elif variant=='normalized':w=pn*data.amp64[ids]-data.mu64[ids]
            elif variant=='centered':w=pn
            else:w=pn*data.amp64[ids]
            out.append(w)
    return np.concatenate(out)

def atomic_torch(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(p)

def thermal_pause():
    """Wait only while this workstation is above its declared operating target."""
    def temperature():
        s=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True)
        return int(s.strip().splitlines()[0])
    current=temperature()
    if current<88:return
    print(json.dumps(dict(thermal_pause=True,temperature=current,resume_below=82)),flush=True)
    while current>=82:
        time.sleep(5);current=temperature()
    print(json.dumps(dict(thermal_pause=False,temperature=current)),flush=True)

def train(root,variant,seed,epochs=110,batch=24,width=30,modes=10,device='cuda',architecture='FNO'):
    method=variant if architecture=='FNO' else architecture+'_'+variant
    dest=root/'models'/f'{method}_seed{seed}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():print('Completed model retained',variant,seed,flush=True);return
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    tr=Resident(root/'data/train.npz',variant,device);va=Resident(root/'data/val.npz',variant,device)
    model=make_model(architecture,width,modes).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.001/30)
    scale=float(torch.quantile(tr.y.abs().flatten(),.9).item());scale=max(scale,1e-4)
    history=[];best=float('inf');best_state=None;start_epoch=0;elapsed=0.
    ckpath=dest/'resume.pth'
    if ckpath.exists():
        ck=torch.load(ckpath,map_location=device,weights_only=False);model.load_state_dict(ck['state']);opt.load_state_dict(ck['optimizer']);scheduler.load_state_dict(ck['scheduler']);history=ck['history'];best=ck['best'];best_state=ck['best_state'];start_epoch=ck['epoch'];elapsed=ck['elapsed']
    config=dict(variant=variant,architecture=architecture,method=method,seed=seed,epochs=epochs,batch=batch,width=width if architecture=='FNO' else None,modes=modes if architecture=='FNO' else None,parameters=sum(p.numel() for p in model.parameters()),loss='relative representation L2'+(' + 0.3 relative diffusion energy' if variant=='factored_energy' else ''),precision='FP32 network, FFT, FE loss',scale=scale,
        train_sha256=hash_file(root/'data/train.npz'),val_sha256=hash_file(root/'data/val.npz'),torch=str(torch.__version__),device=device,gpu=torch.cuda.get_device_name(0) if device=='cuda' else 'CPU',thread_count=torch.get_num_threads())
    atomic_json(dest/'config.json',config);start=time.perf_counter()
    for ep in range(start_epoch,epochs):
        if device=='cuda':thermal_pause()
        model.train();order=torch.randperm(tr.n,generator=torch.Generator().manual_seed(seed+ep)).to(device);losses=[]
        for j in range(0,tr.n,batch):
            # A short duty-cycle gap prevents sustained temperature escalation.
            if device=='cuda' and j and (j//batch)%8==0:thermal_pause()
            ids=order[j:j+batch];opt.zero_grad(set_to_none=True)
            p=decode(model(tr.x[ids]),tr,variant,scale,ids);y=tr.y[ids]
            loss=relative_l2(p,y).mean()
            if variant=='factored_energy':
                loss=loss+.3*torch.sqrt(diffusion_quad(p-y,tr.k[ids]).clamp_min(1e-20)/diffusion_quad(y,tr.k[ids]).clamp_min(1e-20)).mean()
            if not torch.isfinite(loss):raise ArithmeticError('Nonfinite training loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
        model.eval();vals=[]
        with torch.inference_mode():
            for j in range(0,va.n,batch):
                ids=slice(j,j+batch);p=decode(model(va.x[ids]),va,variant,scale,ids);y=va.y[ids]
                vl=relative_l2(p,y)
                if variant=='factored_energy':vl=vl+.3*torch.sqrt(diffusion_quad(p-y,va.k[ids]).clamp_min(1e-20)/diffusion_quad(y,va.k[ids]).clamp_min(1e-20))
                vals.extend(vl.cpu().tolist())
        score=float(np.mean(vals));scheduler.step()
        if score<best:best=score;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        history.append(dict(epoch=ep+1,train=float(np.mean(losses)),validation=score,lr=opt.param_groups[0]['lr']))
        if ep==0 or (ep+1)%10==0 or ep+1==epochs:
            elapsed_now=elapsed+time.perf_counter()-start
            atomic_torch(ckpath,dict(state=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),history=history,best=best,best_state=best_state,epoch=ep+1,elapsed=elapsed_now))
            atomic_json(dest/'history.json',history)
            print(json.dumps(dict(variant=variant,seed=seed,epoch=ep+1,best=best,seconds=elapsed_now,device=device,gpu_memory_mb=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0)),flush=True)
    atomic_torch(dest/'model.pth',dict(state=best_state,config=config));atomic_json(dest/'complete.json',dict(completed=True,seconds=elapsed+time.perf_counter()-start,best=best,selected_epoch=min(history,key=lambda r:r['validation'])['epoch']))
    # Retain compact final model and JSON trace; restart optimizer not needed after success.
    ckpath.unlink(missing_ok=True)
    del tr,va,model,opt;torch.cuda.empty_cache()

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--variants',nargs='+',default=['raw','normalized','centered','factored','factored_energy']);p.add_argument('--seeds',nargs='+',type=int,default=[11]);p.add_argument('--epochs',type=int,default=110);p.add_argument('--batch',type=int,default=24);p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--threads',type=int,default=2);p.add_argument('--architecture',choices=['FNO','UNet','DeepONet'],default='FNO');a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for seed in a.seeds:
        for variant in a.variants:train(a.root,variant,seed,a.epochs,a.batch,device=a.device,architecture=a.architecture)
if __name__=='__main__':main()
