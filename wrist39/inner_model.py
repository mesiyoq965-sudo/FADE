"""A zero-start, parameter-matched gate on Context, upstream of fusion and the frozen box head."""
import torch
from torch import nn

from .blocks import rms
from .carrier_features import capture
from .localize import GUARD
from .phase_features import riesz

ARMS=("joint","separate","amplitude","neutral","self","fft","wave")
AXES=(0,1)
NFEATURE=16
GROUP=4


def group(z):
    if z.ndim!=4 or z.shape[1]%GROUP:
        raise ValueError("Expected groups of four channels")
    return z.unflatten(1,(-1,GROUP)).mean(2)


def analytic(y):
    """[B,D,3,H,W] to horizontal and vertical soft unit phasors."""
    e=y[:,:,0]
    out=[]
    for j in AXES:
        o=y[:,:,j+1]
        norm=(e.square()+o.square()+.04).sqrt()
        out.append(torch.complex(e/norm,o/norm))
    return out


def code(f,c,arm):
    if arm not in ARMS:
        raise ValueError("Unknown inner gate")
    real=lambda a:(a.real,a.imag)
    if arm=="self":
        return (*real(c),*real(c*c),*real(c*c*c),*real((c*c).square()))
    if arm=="separate":
        tail=(*real(f*f),*real(c*c))
    elif arm=="amplitude":
        a,b=f.abs(),c.abs()
        tail=(a*b,a*a*b,a*b*b,a*a*b*b)
    else:
        tail=(*real(f*c),*real(f*c.conj()))
    return (*real(f),*real(c),*tail)


def channels(fields,arm):
    source={"neutral":"input","fft":"fft","wave":"wave","self":"ctx"}.get(arm,"mix")
    return torch.stack([v for axis in AXES for v in
               code(fields[source][axis],fields["ctx"][axis],arm)],2).flatten(1,2)


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList([nn.Conv2d(c//GROUP*NFEATURE,c,1,groups=c//GROUP,bias=False)
                                   for c in (64,128)])
        for p in self.parameters():
            nn.init.zeros_(p)

    def modulate(self,j,signals):
        return .5*self.layers[j](signals).tanh()

    def forward(self,j,ctx,signals):
        return ctx*(1.+self.modulate(j,signals))


@torch.no_grad()
def frontal(net,images):
    state,hooks=capture(net)
    for j,block in enumerate(net.model[-1].adapters):
        def keep(module,args,out,j=j):
            state[j,"dtype"]=out.dtype
            state[j,"adapter"]=out
        hooks.append(block.register_forward_hook(keep))
    try:
        with torch.autocast(images.device.type,enabled=images.is_cuda):
            decoded,raw=net(images)
    finally:
        for h in hooks:
            h.remove()
    return state,decoded,raw


@torch.no_grad()
def encode(block,state,j):
    x,f,c=state[j]
    wave=state[j,"wave"]
    fourier=block.freq.out(state[j,"field"])
    inputs=dict(mix=f,ctx=c,input=x,fft=fourier,wave=wave)
    z=riesz(torch.cat([group(v) for v in inputs.values()],1))
    return {k:analytic(v) for k,v in zip(inputs,z.chunk(len(inputs),1),strict=True)}


def suffix(block,state,j,ctx):
    """Replay the exact frozen suffix. The context argument is the only intervention."""
    if block.center_residual:
        raise ValueError("Requires the original uncentered geometry adapter")
    x,f,_=state[j]
    g=state[j,"geometry"][0]
    weights=block.fuse(torch.cat((g,f,ctx),1)).softmax(1)
    y=weights[:,:1]*g+weights[:,1:2]*f+weights[:,2:]*ctx
    y=y+.25*state[j,"pyramid"]
    dist=(y-y.mean((2,3),keepdim=True)).square()
    y=y*(.5+dist/(4*(dist.mean((2,3),keepdim=True)+1.e-5))).sigmoid()
    y=block.project(y/rms(y,(1,)))
    px=x.square().mean((2,3),keepdim=True)
    py=y.square().mean((2,3),keepdim=True)
    scale=px/((px+1.e-8)*(px+py+1.e-8)).sqrt()
    return (x+block.gamma*scale*y).to(state[j,"dtype"])


def indices(r,image,j):
    select=((r[:,5]==2)|(r[:,5]==7))&(r[:,10]==3+j)
    ids=torch.where(select)[0]
    loc=r[ids,11].long()-(0 if j==0 else 128**2)
    width=128>>j
    return ids,(image[ids],loc//width,loc%width)


def gather(field,position):
    return field.permute(0,2,3,1)[position]


def distance(logits):
    p=logits.float().reshape(-1,4,16).softmax(-1)
    return (p*torch.arange(16,device=p.device)).sum(-1)


def level(head,state,raw,j,r,image,validate=False):
    ids,pos=indices(r,image,j)
    if not len(ids):
        return None
    block=head.adapters[j]
    fields=encode(block,state,j)
    v=gather(raw[j],pos)
    lock=v[:,64:].index_select(1,head.tail).amax(1,keepdim=True).sigmoid()>=GUARD
    orig=distance(v[:,:64])
    if validate:
        with torch.no_grad():
            x=suffix(block,state,j,state[j][2])
            if not torch.equal(x,state[j,"adapter"]):
                raise ValueError("Frozen fusion suffix changed")
            with torch.autocast(x.device.type,enabled=x.is_cuda):
                check=head.cv2[j](x)
            diff=(gather(check,pos)!=v[:,:64])&~lock
            if diff.any():
                raise ValueError("Box tower mismatch at zero intervention")
    return ids,pos,fields,lock,orig


def displacement(head,state,j,info,gate,arm):
    ids,pos,fields,lock,orig=info
    ctx=state[j][2]
    inputs=channels(fields,arm)
    changed=gate(j,ctx,inputs)
    x=suffix(head.adapters[j],state,j,changed)
    with torch.autocast(x.device.type,enabled=x.is_cuda):
        logits=head.cv2[j](x)
    delta=distance(gather(logits,pos))-orig
    # Map outward DFL distance changes to signed pixel coordinates.
    step=delta.new_tensor([-1.,-1.,1.,1.])*(8<<j)
    return torch.where(lock,0.,delta*step)


def loss_per_box(pred,truth,size):
    """Exact aligned IoU plus a smooth per-axis localization term in box units."""
    left=torch.maximum(pred[:,:2],truth[:,:2])
    right=torch.minimum(pred[:,2:],truth[:,2:])
    inter=(right-left).clamp_min(0).prod(1)
    areas=[(z[:,2:]-z[:,:2]).clamp_min(0).prod(1) for z in (pred,truth)]
    iou=inter/(areas[0]+areas[1]-inter).clamp_min(1.e-6)
    error=(pred-truth)/size
    return 1.-iou+.25*torch.sqrt(error.square()+.02**2).mean(1)
