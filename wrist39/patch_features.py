"""Capture frozen P3/P4 receptive fields in FP32, with fixed global normalization statistics."""
import time
from pathlib import Path
import numpy as np
import torch

from .blocks import rms
from .compare import read
from .data import WristData
from .inner_model import frontal,level,gather,suffix
from .inner_train import check_coords
from .localize import read_local
from .module_report import sha
from .run import check,parser,new_run,positive,record,setup,key_hash
from .task_features import partitions,reference
from .task_study import dataset
from .transport_eval import directories
from .transport_train import verify as verify_parent

BRANCHES=("mix","ctx","input","fft","wave")
CODES=("patch_features.py","inner_model.py","inner_train.py","carrier_features.py","phase_features.py",
       "localize.py","blocks.py","task_features.py","transport_train.py","task_study.py")


def crop(z,pos):
    """True zero padding for a receptive field of radius two, with a first-layer validity mask."""
    n,y,x=pos
    h,w=z.shape[-2:]
    d=torch.arange(-2,3,device=z.device)
    i=y[:,None,None]+d[None,:,None]
    j=x[:,None,None]+d[None,None,:]
    valid=(i>=0)&(i<h)&(j>=0)&(j<w)
    v=z.permute(0,2,3,1)[n[:,None,None],i.clamp(0,h-1),j.clamp(0,w-1)]
    return v.permute(0,3,1,2)*valid[:,None],valid[:,None]


def fields(state,block,j,info):
    _,pos,phasors,lock,_=info
    x,f,c=state[j]
    g=state[j,"geometry"][0]
    p=.25*state[j,"pyramid"]
    a=block.fuse(torch.cat((g,f,c),1)).softmax(1)
    y=a[:,:1]*g+a[:,1:2]*f+a[:,2:]*c+p
    mean=y.mean((2,3),keepdim=True)
    dist=(y-mean).square()
    den=4*(dist.mean((2,3),keepdim=True)+1.e-5)
    t=y*(.5+dist/den).sigmoid()
    t=block.project(t/rms(t,(1,)))
    px=x.square().mean((2,3),keepdim=True)
    py=t.square().mean((2,3),keepdim=True)
    scale=px/((px+1.e-8)*(px+py+1.e-8)).sqrt()
    patch,valid=crop(torch.cat((x,f,c,g,p),1),pos)
    # Retain the per-axis quadratures before forming any mixed products.
    signals=[]
    for key in BRANCHES:
        z=torch.stack(phasors[key],2)
        values=torch.view_as_real(z).permute(0,1,2,5,3,4).flatten(1,3)
        signals.append(crop(values,pos)[0])
    norms=torch.cat((mean,den,scale),1)[pos[0]].flatten(1)
    return torch.cat([patch.flatten(1),*(v.flatten(1) for v in signals),
                      norms,valid.flatten(1).float(),lock.float()],1)


def width(j):
    return (25*10+3)*(64<<j)+26


def unpack(z,j):
    if j not in (0,1) or z.ndim!=2 or z.shape[1]!=width(j) or z.dtype!=torch.float32:
        raise ValueError("Expected FP32 P3/P4 receptive fields")
    c=64<<j
    a,b,n,v,lock=z.split([125*c,125*c,3*c,25,1],dim=1)
    core=a.reshape(-1,5,c,5,5).unbind(1)
    mean,den,scale=n.reshape(-1,3,c,1,1).unbind(1)
    ph=b.reshape(-1,5,c//4,2,2,5,5)
    return core,(mean,den,scale),ph,v.reshape(-1,1,5,5),lock.bool()


def local(block,core,norms,valid,ctx):
    x,f,_,g,p=core
    mean,den,scale=norms
    w=block.fuse(torch.cat((g,f,ctx),1)).softmax(1)
    y=w[:,:1]*g+w[:,1:2]*f+w[:,2:]*ctx+p
    y=y*(.5+(y-mean).square()/den).sigmoid()
    y=block.project(y/rms(y,(1,)))
    return valid*(x+block.gamma*scale*y)


def tower(cv,x,valid):
    # A padded first layer can have nonzero BN offsets. Mask it before the second layer.
    y=cv[0](x)*valid
    h=cv[1](y)
    return cv[2](h[:,:,2:3,2:3]).flatten(1)


def equivalence(head,j,z,state,pos):
    core,norms,_,valid,_=unpack(z,j)
    x=local(head.adapters[j],core,norms,valid,core[2])
    full=suffix(head.adapters[j],{**state,(j,"dtype"):torch.float32},j,state[j][2])
    target=crop(full,pos)[0]
    logits=tower(head.cv2[j],x,valid)
    expected=gather(head.cv2[j](full),pos)
    err=torch.stack(((x-target).abs().max(),(logits-expected).abs().max()))
    if not torch.isfinite(err).all() or err[0]>1.e-4 or err[1]>2.e-4:
        raise ValueError("Local and full unperturbed FP32 outputs disagree: "+str(err.tolist()))
    return err.tolist()


def selection(r,j):
    return np.flatnonzero(np.isin(r[:,5],(2,7))&(r[:,10]==3+j))


def code():
    return {k:sha(Path(__file__).with_name(k)) for k in CODES}


def verify(folder):
    done=read(folder,"completed.json")
    meta=read(folder,"inputs.json")
    s=meta["seed"]
    if (s not in range(3) or meta["code"]!=code() or meta["weight"]!=sha(reference(s)[0])
            or meta["fit_digest"]!=sha(Path(meta["fit"])/"completed.json")
            or set(done)!={"inputs.json","run.json","stats.json","p3.npy","p4.npy"}
            or any(sha(folder/k)!=v for k,v in done.items())):
        raise ValueError("Different receptive fields, source or split")
    return meta


@torch.inference_mode()
def run(a):
    start=time.monotonic()
    manifest,val,device,_=setup(a)
    original,keys,_=partitions(manifest["train"])
    dirs,_,_,_=directories(verify_parent(a.fit))
    split=a.split
    data=dataset(dirs[a.seed],split)
    r,o=data["rows"],data["offsets"]
    weight,digest=reference(a.seed)
    if digest!=key_hash(original):
        raise ValueError("Different geometry training keys")
    net=read_local(weight).to(device).eval()
    head=net.model[-1]
    if split=="train":
        ds=WristData("train",manifest,1024,4,augment=False)
        loc={k:i for i,k in enumerate(ds.keys)}
        batches=torch.utils.data.DataLoader(torch.utils.data.Subset(ds,[loc[k] for k in keys]),
               batch_size=4,num_workers=a.workers,collate_fn=ds.collate_fn,pin_memory=True)
    else:
        batches=val
        keys=val.dataset.keys
    if len(keys)+1!=len(o):
        raise ValueError("Incorrect split")
    folder=new_run(f"patch-{split}-s{a.seed}",a,val)
    rows=[selection(r,j) for j in range(2)]
    record(folder/"inputs.json",dict(seed=a.seed,split=split,images=len(keys),keys=key_hash(keys),
        fit=a.fit,fit_digest=sha(a.fit/"completed.json"),source=dirs[a.seed],
        archive=sha(dirs[a.seed]/(split+".npz")),weight=sha(weight),code=code(),rows=list(map(len,rows))))
    buffers=[np.lib.format.open_memmap(folder/f"p{3+j}.npy",mode="w+",dtype=np.float32,
                 shape=(len(rows[j]),width(j))) for j in range(2)]
    filled=[0,0]
    probes=[[],[]]
    locks=[0,0]
    n=0
    aligned=torch.ones((),device=device,dtype=torch.bool)
    for step,batch in enumerate(batches):
        if time.monotonic()-start>=60*a.minutes or (folder/"STOP").exists():
            raise RuntimeError("Stopped at batch boundary")
        images=batch["img"].to(device,non_blocking=True).float()/255.
        end=n+len(images)
        points=torch.as_tensor(r[o[n]:o[end],:12],device=device)
        image=torch.as_tensor(np.repeat(np.arange(len(images)),np.diff(o[n:end+1])),device=device)
        state,decoded,raw=frontal(net,images)
        for j in range(2):
            test=not probes[j] or step%250==0
            u=level(head,state,raw,j,points,image,test)
            if u is None:
                continue
            ids=u[0]
            aligned&=check_coords(points[ids],image[ids],decoded)
            z=fields(state,head.adapters[j],j,u)
            if test:
                old=torch.backends.cudnn.allow_tf32
                try:
                    torch.backends.cudnn.allow_tf32=False
                    probes[j].append(equivalence(head,j,z,state,u[1]))
                finally:
                    torch.backends.cudnn.allow_tf32=old
            left,right=filled[j],filled[j]+len(ids)
            v=z.cpu().numpy()
            if not np.isfinite(v).all() or not np.array_equal(ids.cpu().numpy()+o[n],rows[j][left:right]):
                raise ValueError("Changed position or nonfinite patch")
            buffers[j][left:right]=v
            locks[j]+=int(v[:,-1].sum())
            filled[j]=right
        n=end
        if not step or not (step+1)%200:
            if not aligned:
                raise ValueError("Mismatched geometry candidates")
            print(n,"images",filled,"patches",round(time.monotonic()-start,1),"sec",flush=True)
    if not aligned or filled!=list(map(len,rows)) or not all(probes) or n!=len(keys):
        raise ValueError("Incomplete patch pass")
    for f in buffers:
        f.flush()
    record(folder/"stats.json",dict(images=n,rows=filled,locked=locks,zero_errors=probes))
    record(folder/"completed.json",{n:sha(folder/n) for n in ("p3.npy","p4.npy","inputs.json","stats.json","run.json")})
    print("verified",n,"images, locks",locks,flush=True)


def main():
    p=parser(__doc__)
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=25)
    p.add_argument("--split",required=True,choices=("train","val"))
    a=check(p,p.parse_args())
    if a.seed not in range(3) or a.batch!=4 or a.size!=1024 or a.fp32 or a.val_limit or a.device!="cuda" or a.minutes>60:
        p.error("Use CUDA AMP prefix, 1024, batch 4, seed 0-2 and <=60 minutes")
    try:
        run(a)
    except (ValueError,RuntimeError,KeyError,OSError,IndexError,TypeError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
