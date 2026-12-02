"""Thermal FE-CoNO checkpoint architecture. See ATTRIBUTION.md."""
import torch
from torch import nn
import torch.nn.functional as F

FNO_MODES = 10

class SpectralConv2d(nn.Module):
    def __init__(self,width,modes):
        super().__init__();self.modes=modes
        scale=1/(width*width)
        self.wp=nn.Parameter(scale*torch.randn(width,width,modes,modes,2))
        self.wn=nn.Parameter(scale*torch.randn(width,width,modes,modes,2))
    def _mul(self,a,w):return torch.einsum('bcxy,cdxy->bdxy',a,torch.view_as_complex(w))
    def forward(self,x):
        B,C,H,W=x.shape
        ft=torch.fft.rfft2(x.float(),norm='ortho')
        out=torch.zeros((B,C,H,W//2+1),dtype=torch.cfloat,device=x.device)
        m=min(self.modes,H//2);n=min(self.modes,W//2+1)
        out[:,:,:m,:n]=self._mul(ft[:,:,:m,:n],self.wp[:,:,:m,:n].contiguous())
        out[:,:,-m:,:n]=self._mul(ft[:,:,-m:,:n],self.wn[:,:,:m,:n].contiguous())
        return torch.fft.irfft2(out,s=(H,W),norm='ortho')


class FNO2D(nn.Module):
    def __init__(self,width=30,modes=FNO_MODES):
        super().__init__();self.lift=nn.Conv2d(5,width,1)
        self.spectral=nn.ModuleList([SpectralConv2d(width,modes) for _ in range(4)])
        self.pointwise=nn.ModuleList([nn.Conv2d(width,width,1) for _ in range(4)])
        self.out=nn.Sequential(nn.Conv2d(width,64,1),nn.GELU(),nn.Conv2d(64,1,1))
    def forward(self,x):
        z=self.lift(x)
        for i,(sp,pw) in enumerate(zip(self.spectral,self.pointwise)):
            z=sp(z)+pw(z)
            if i<3:z=F.gelu(z)
        return self.out(z)[:,0]


def model_for(name):
    if name != "FE-CoNO":
        raise ValueError(f"Unknown thermal checkpoint: {name}")
    return FNO2D()
