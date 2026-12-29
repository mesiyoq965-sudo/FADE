"""Independent normal-axis context gates, trained through paired FP32 box-tower logits."""
import torch
from torch import nn

from .inner_model import code
from .patch_features import local,tower,unpack

ARMS=("joint","separate","self","neutral","amplitude","fft","wave","tied","direct","geometry")
PRIMARY=("weighted","separate","self")
SOURCE={"self":1,"neutral":2,"fft":3,"wave":4}
MAX_LOGIT=.25
MAX_FRACTION=.02


def phase_bank(ph):
    # [n,5,groups,2 axes,2 quadratures,5,5]
    if ph.ndim!=7 or ph.shape[1]!=5 or ph.shape[3:]!=(2,2,5,5):
        raise ValueError("Malformed phase cache")
    z=torch.complex(ph[:,:,:,:,0],ph[:,:,:,:,1])
    parts={}
    for k in ARMS:
        if k in ("direct","tied","geometry"):
            parts[k]=parts["joint"]
        else:
            parts[k]=torch.stack(code(z[:,SOURCE.get(k,0)],z[:,1],k),3)
    return parts


def modulate(bank,weights,arms):
    # Each column block owns one axis. Only the tied control mixes axis responses.
    x=torch.stack([bank[k] for k in arms])
    a,n,g,d,m,h,w=x.shape
    y=torch.einsum("agdcf,angdfij->adngcij",weights.reshape(a,g,d,4,m),x)
    y=y.reshape(a,d,n,4*g,h,w)
    if "tied" in arms:
        joint=y.sum(1,keepdim=True)
        selector=torch.tensor([k=="tied" for k in arms],device=x.device).reshape(-1,1,1,1,1,1)
        y=torch.where(selector,joint,y)
    return .5*y.tanh()


def bounded(z0,z1,gamma,stride,size,arms):
    """Bound the odds multiplier, then the displacement. Keep differences in FP32."""
    if z0.shape!=(len(size),4,16) or z1.shape!=(len(arms),*z0.shape) or size.shape!=(len(z0),4):
        raise ValueError("Invalid paired logits")
    diff=z1-z0
    # Removing the mean makes a pure logit offset a null intervention.
    diff=diff-diff.mean(-1,keepdim=True)
    direct=torch.tensor([k=="direct" for k in arms],device=z1.device).reshape(-1,1,1,1)
    divisor=torch.where(direct,torch.ones_like(gamma),gamma)
    shift=MAX_LOGIT*(diff/(divisor*MAX_LOGIT)).tanh()
    # Use identical softmax shapes and centered bins for both terms.
    base=z0.expand_as(z1)
    p=base.softmax(-1)
    q=(base+shift).softmax(-1)
    bins=torch.arange(16,dtype=z0.dtype,device=z0.device)
    delta=((q-p)*(bins-(p*bins).sum(-1,keepdim=True))).sum(-1)
    step=stride*z0.new_tensor([-1.,-1.,1.,1.])
    limit=MAX_FRACTION*size
    return limit*(delta*step/limit).tanh()


def repeat(x,reps):
    return x.unsqueeze(0).expand(reps,*x.shape).flatten(0,1)


class AxisGates(nn.Module):
    def __init__(self,arms=ARMS):
        super().__init__()
        if not arms or len(set(arms))!=len(arms) or not set(arms)<=set(ARMS):
            raise ValueError("Unknown or duplicate mechanism")
        self.arms=tuple(arms)
        self.weights=nn.ParameterList([nn.Parameter(torch.zeros(len(arms),c//4,2,4,8)) for c in (64,128)])

    def forward(self,head,j,z,size):
        if j not in (0,1) or len(z)==0 or size.shape!=(len(z),4):
            raise ValueError("Invalid local batch")
        block=head.adapters[j]
        core,norms,ph,valid,lock=unpack(z,j)
        a,n=len(self.arms),len(z)
        modulation=modulate(phase_bank(ph),self.weights[j],self.arms)
        ctx=core[2]
        # A zero copy and all changed copies use the same tower call, including the same BN state.
        changed=ctx*(1.+modulation.flatten(0,1))
        # Some convolution kernels round identical batch lanes differently. The true
        # paired response is exactly zero when the two local context inputs coincide.
        same=(changed==ctx).flatten(2).all(2).reshape(a,2,n).permute(0,2,1).repeat(1,1,2)
        c=torch.cat((ctx[None],changed),0).flatten(0,1)
        reps=1+2*a
        fixed=[repeat(v,reps) if i!=2 else None for i,v in enumerate(core)]
        mask=repeat(valid,reps)
        y=local(block,fixed,[repeat(v,reps) for v in norms],mask,c)
        logits=tower(head.cv2[j],y,mask).reshape(reps,n,4,16)
        pair=logits[1:].reshape(a,2,n,4,16)
        lr,tb=pair[:,0,:,::2],pair[:,1,:,1::2]
        mixed=torch.stack((lr,tb),3).flatten(2,3)
        delta=bounded(logits[0],mixed,block.gamma,8<<j,size,self.arms)
        # Cancel only numerical residue at an exact identity, preserving its tangent.
        delta=delta-torch.where(same,delta.detach(),0.)
        return torch.where(lock,0.,delta)


def quality(box,truth):
    outside=(torch.minimum(box[...,2:],truth[...,2:])-torch.maximum(box[...,:2],truth[...,:2]))
    overlap=outside.clamp_min(0).prod(-1)
    area=[(b[...,2:]-b[...,:2]).clamp_min(0).prod(-1) for b in (box,truth)]
    return overlap/(area[0]+area[1]-overlap).clamp_min(1.e-7)


def loss(delta,origin,truth,size,rank,arms):
    """Class-balanced geometry and fixed-rank ten-threshold utility, normalized per positive."""
    pred=origin+delta
    iou=quality(pred,truth)
    geom=1.-iou+.25*(((pred-truth)/size).square()+.02**2).sqrt().mean(-1)
    tau=.025
    t=torch.linspace(.50,.95,10,device=delta.device)
    miss=((t-iou[...,None])/tau).sigmoid()
    weights=rank[:,1:]
    margin=.05*(miss*weights).sum(-1)
    joint=.5*(geom*rank[:,0]+margin)
    simple=torch.tensor([a=="geometry" for a in arms],device=delta.device)[:,None]
    return torch.where(simple,geom*rank[:,0],joint).mean(1)
