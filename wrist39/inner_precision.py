"""Paired precision diagnostic on training patients excluded from gate optimization."""
import random
import time
from pathlib import Path

import numpy as np
import torch

from .data import WristData
from .inner_live import gates,verify
from .inner_model import channels,displacement,distance,frontal,gather,level,suffix
from .inner_train import subset,inputs,batch_ids,check_coords
from .localize import read_local
from .module_report import sha
from .run import parser,check,record,setup,positive,key_hash
from .task_features import reference,partitions

MODES=("amp","tower32","suffix32")


def heldout(keys):
    train=subset(len(keys))
    seen={keys[i].split("_")[0] for i in train}
    valid=[i for i in range(0,len(keys)-3,4) if not any(k.split("_")[0] in seen for k in keys[i:i+4])]
    if len(valid)<128:
        raise ValueError("Insufficient held-out patients")
    ids=np.array([i+j for i in random.Random(3932).sample(valid,128) for j in range(4)])
    if seen.intersection(keys[i].split("_")[0] for i in ids):
        raise ValueError("Patient overlap")
    return ids


def stats(matrix):
    if not len(matrix) or matrix.shape[1]!=21 or not np.isfinite(matrix).all():
        raise ValueError("Malformed precision table")
    result={}
    for k in (2,7):
        for axis in (0,1):
            v=matrix[matrix[:,0]==k]
            err=v[:,5:9][:,axis::2].ravel()
            valid=abs(err)>=1.
            pos,neg=err>=1.,err<=-1.
            if not pos.any() or not neg.any():
                raise ValueError("Insufficient directional support")
            ref=v[:,17:21][:,axis::2].ravel()
            block=dict(n=len(v),support=int(valid.sum()),modes={})
            for i,mode in enumerate(MODES):
                d=v[:,9+i*4:13+i*4][:,axis::2].ravel()
                ok=d*err>0
                both=(d!=0)&(ref!=0)
                err2=(d-ref)**2
                block["modes"][mode]=dict(absolute_px=float(abs(d).mean()),
                  rmse_vs_fp32=float(np.sqrt(err2.mean())),zero=float((d==0).mean()),
                  reversed=int((d*ref<0).sum()),both=int(both.sum()),
                  sign_agreement=float((np.sign(d)==np.sign(ref)).mean()),
                  directional=float(ok[valid].mean()),balanced=float(.5*(ok[pos].mean()+ok[neg].mean())),
                  mae_drop_px=float((abs(err)-abs(err-d)).mean()))
            result[f"{k}_{axis}"]=block
    for j in (3,4):
        v=matrix[matrix[:,1]==j]
        result[f"P{j}"]=dict(n=len(v),gate=float(v[:,2].mean()),adapter_ratio=float(v[:,3].mean()),
                              relative_ctx=float(v[:,4].mean()))
    return result


def ratios(x,y):
    return (y-x).flatten(1).norm(dim=1)/x.flatten(1).norm(dim=1).clamp_min(1.e-9)


def compare(head,state,j,info,gate):
    ids,pos,fields,lock,_=info
    block=head.adapters[j]
    ctx=state[j][2]
    feat=channels(fields,"joint")
    mod=gate.modulate(j,feat)
    changed=ctx*(1.+mod)
    amp=displacement(head,state,j,info,gate,"joint")
    step=ctx.new_tensor([-1.,-1.,1.,1.])*(8<<j)
    a,b=[suffix(block,state,j,z).float() for z in (ctx,changed)]
    full={**state,(j,"dtype"):torch.float32}
    u,v=[suffix(block,full,j,z) for z in (ctx,changed)]
    def response(x):
        return distance(gather(head.cv2[j](x),pos))
    # Leave the shared AMP prefix and the adapter computation untouched.
    allow=torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32=False
        t=(response(b)-response(a))*step
        fp=(response(v)-response(u))*step
    finally:
        torch.backends.cudnn.allow_tf32=allow
    values=torch.stack((mod.abs().mean((1,2,3)),ratios(u,v),ratios(ctx,changed)),1)
    return values[pos[0]],amp,t,fp


@torch.inference_mode()
def run(a):
    deadline=time.monotonic()+a.minutes*60
    manifest,_,device,_=setup(a)
    _,keys,_=partitions(manifest["train"])
    ids=heldout(keys)
    ds=WristData("train",manifest,1024,4,augment=False)
    idx={k:i for i,k in enumerate(ds.keys)}
    loader=torch.utils.data.DataLoader(torch.utils.data.Subset(ds,[idx[keys[i]] for i in ids]),
            batch_size=4,num_workers=a.workers,pin_memory=True,collate_fn=ds.collate_fn)
    roots={}
    for path in a.fit:
        meta=verify(path)
        roots[meta["seed"]]=(path,meta)
    if set(roots)!={0,1,2} or len({m["fit_digest"] for _,m in roots.values()})!=1:
        raise ValueError("Expected three paired training runs")
    from .data import ROOT
    folder=ROOT/"outputs/wrist39"/f"inner-precision-{time.time_ns()}"
    folder.mkdir()
    print("Output",folder,flush=True)
    report=dict(args=vars(a),source=sha(Path(__file__)),images=len(ids),order=key_hash([keys[i] for i in ids]),
                patients=len({keys[i].split("_")[0] for i in ids}),seeds={})
    for s in range(3):
        path,meta=roots[s]
        gate=gates(path,s,device)["joint"]
        net=read_local(reference(s)[0]).to(device).eval()
        data,target,xy=inputs(Path(meta["fit"]),s)
        sel=target["ix"]
        images=np.repeat(np.arange(len(keys)),np.diff(data["offsets"]))[sel]
        use=np.isin(images,ids)&np.isin(data["rows"][sel,5],(2,7))
        im=images[use]
        r=data["rows"][sel[use],:12]
        err=target["truth"][use]-xy[sel[use]]
        out=[]
        excluded=0
        for t,batch in enumerate(loader):
            if time.monotonic()>=deadline or (folder/"STOP").exists():
                raise RuntimeError("Stopped between batches")
            ix=ids[4*t]
            take=batch_ids(ix,im)
            if not len(take):
                continue
            image=torch.as_tensor(im[take]-ix,device=device)
            v=torch.as_tensor(r[take],device=device)
            e=torch.as_tensor(err[take],device=device)
            state,decoded,raw=frontal(net,batch["img"].to(device).float()/255.)
            if not check_coords(v,image,decoded):
                raise ValueError("Detector prefix changed the paired candidate")
            for j in (0,1):
                info=level(net.model[-1],state,raw,j,v,image,t==0)
                if info is not None:
                    pos=info[0]
                    lock=info[3].flatten()
                    excluded+=int(lock.sum())
                    info0,amp,tower,fp=compare(net.model[-1],state,j,info,gate)
                    vals=torch.cat((v[pos][:,[5,10]],info0,e[pos],amp,tower,fp),1)
                    out.append(vals[~lock].cpu().numpy())
            if (t+1)%64==0:
                print("seed",s,"images",(t+1)*4,flush=True)
        matrix=np.concatenate(out)
        if len(matrix)+excluded!=len(im):
            raise ValueError("Missing examples")
        np.savez_compressed(folder/f"probe-{s}.npz",matrix=matrix,images=ids)
        report["seeds"][s]=dict(fit=sha(path/"completed.json"),locked=excluded,stats=stats(matrix))
    record(folder/"report.json",report)
    record(folder/"completed.json",{f.name:sha(f) for f in folder.iterdir() if f.is_file()})
    print("verified",len(report["seeds"]),"seeds",report["patients"],"patients",flush=True)


def main():
    p=parser(__doc__)
    p.add_argument("--fit",type=Path,nargs=3,required=True)
    p.add_argument("--minutes",type=positive,default=15)
    a=check(p,p.parse_args())
    if (a.seed!=0 or a.batch!=4 or a.size!=1024 or a.fp32 or a.val_limit or a.minutes>60
            or a.device!="cuda" or len(set(a.fit))!=3):
        p.error("Use three distinct fits, seed 0, 1024 CUDA AMP, batch 4 and <=60 minutes")
    try:
        run(a)
    except (ValueError,RuntimeError,IndexError,OSError,TypeError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
