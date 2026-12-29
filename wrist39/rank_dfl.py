"""Recover the frozen detector's side distributions at the exact cached NMS indices."""
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics.utils.ops import xywh2xyxy

from .compare import read
from .data import WristData
from .model import build,transfer
from .module_report import sha
from .run import check,key_hash,new_run,parser,positive,record,setup
from .task_features import partitions,OLD
from .task_study import check_inputs,dataset


def gather(raw,indices):
    if len(raw)!=3 or len(indices)!=len(raw[0]) or any(t.shape[1]!=72 for t in raw):
        raise ValueError("Expected three raw eight-class levels")
    z=torch.cat([t[:,:64].flatten(2) for t in raw],2).transpose(1,2)
    return torch.cat([v[i.long()] for v,i in zip(z,indices,strict=True)]).float().reshape(-1,4,16)


@torch.inference_mode()
def extract(net,folder,phase,batches,directory,device,deadline):
    data=dataset(directory,phase)
    rows,off=data["rows"],data["offsets"]
    start=0
    saved=[]
    for step,batch in enumerate(batches):
        if time.monotonic()>=deadline or (folder/"STOP").exists():
            raise RuntimeError("Stopped during extraction")
        x=batch["img"].to(device,non_blocking=True).float()/255.
        with torch.autocast(device.type):
            y,raw=net(x)
        end=start+len(x)
        points=torch.as_tensor(rows[off[start]:off[end],:12],device=device)
        parts=points.split(np.diff(off[start:end+1]).tolist())
        ids=[a[:,11].long() for a in parts]
        raw_boxes=torch.cat([b.T[i] for b,i in zip(y,ids,strict=True)]).float()
        if (not torch.equal(xywh2xyxy(raw_boxes[:,:4]),points[:,:4]) or
                not torch.equal(raw_boxes.gather(1,4+points[:,5:6].long()),points[:,4:5])):
            raise ValueError("Mismatched original proposal or score")
        saved.append(gather(raw,ids).cpu())
        start=end
        if not step or not (step+1)%250:
            print(phase,start,flush=True)
    logits=torch.cat(saved).numpy()
    if start+1!=len(off) or logits.shape!=(len(rows),4,16) or not np.isfinite(logits).all():
        raise ValueError("Corrupt distribution capture")
    path=folder/(phase+".npz")
    np.savez(path,logits=logits,identity=rows[:,[0,1,2,3,4,5,10,11]],offsets=off)
    print("saved",phase,start,len(rows),flush=True)
    return dict(images=start,boxes=len(rows),digest=sha(path))


def main():
    p=parser(__doc__)
    p.add_argument("--features",type=Path,nargs=3,required=True)
    p.add_argument("--minutes",type=positive,default=20)
    a=check(p,p.parse_args())
    if a.minutes>60 or a.batch!=4 or a.fp32 or a.device!="cuda" or a.size!=1024 or a.val_limit:
        p.error("Expected CUDA AMP, 1024, full validation, batch 4, 1-60 minutes")
    try:
        deadline=time.monotonic()+60*a.minutes
        dirs,_=check_inputs(a.features)
        manifest,val,device,_=setup(a)
        _,keys,_=partitions(manifest["train"])
        net=build("plain")
        source=transfer(net,"wrist")
        if source["weights_sha256"]!=read(OLD,"report.json")["training"]["weights_sha256"]:
            raise ValueError("Expected frozen detector")
        net.to(device).eval()
        ds=WristData("train",manifest,1024,4,augment=False)
        index={k:i for i,k in enumerate(ds.keys)}
        train=torch.utils.data.DataLoader(torch.utils.data.Subset(ds,[index[k] for k in keys]),
                 batch_size=4,num_workers=a.workers,pin_memory=True,collate_fn=ds.collate_fn)
        root=new_run("rank-dfl",a,val)
        state=dict(source=source["weights_sha256"],calibration=key_hash(keys))
        for phase,batches in (("train",train),("val",val)):
            state[phase]=extract(net,root,phase,batches,dirs[0],device,deadline)
            record(root/"progress.json",state)
        record(root/"completed.json",state)
    except (ValueError,RuntimeError,OSError,KeyError,TypeError,IndexError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
