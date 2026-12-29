"""Protect tail detections after shared top-K truncation, without reading labels."""
from pathlib import Path
import time

import numpy as np
import torch
from ultralytics.utils.ops import non_max_suppression

from .compare import read
from .edge import read_edge
from .localize import read_local
from .model import _load
from .module_report import sha
from .run import check,new_run,parser,positive,record,setup
from .tail_audit import Meter,measure


def select(original,adapted,tail,*,lock_scores=False):
    """Optionally preserve all scores and class order as well as protected boxes."""
    if (not len(tail) or original.ndim!=2 or adapted.ndim!=2 or original.shape[1]!=6
            or adapted.shape[1]!=6 or len(original)>100 or len(adapted)>100):
        raise ValueError("Expected two bounded NMS outputs and a non-empty guard")
    a=original[torch.isin(original[:,5],tail)]
    b=adapted[torch.isin(adapted[:,5],tail)]
    fallback=not torch.equal(a,b) or (lock_scores and not torch.equal(original[:,4:],adapted[:,4:]))
    return (original if fallback else adapted),fallback


def postprocess(decoded):
    return non_max_suppression(decoded.float().clone(),.001,.7,multi_label=True,
                               agnostic=False,max_det=100)


@torch.inference_mode()
def predict(net,images,amp=True,*,lock_scores=False):
    """Return final per-image [x1,y1,x2,y2,confidence,class] tensors plus fallback flags."""
    head=net.model[-1]
    if net.training or not head.protect or head.nl!=3 or images.ndim!=4:
        raise ValueError("Use a protected three-scale model in eval mode and a BCHW input")
    boxes={}
    def save(i):
        def capture(module,args,out):
            if i not in boxes:
                boxes[i]=out
        return capture
    hooks=[m.register_forward_hook(save(i)) for i,m in enumerate(head.cv2)]
    try:
        with torch.autocast(images.device.type,enabled=amp):
            tuned,raw=net(images)
            original=head._inference([torch.cat((boxes[i],v[:,64:]),1) for i,v in enumerate(raw)])
    finally:
        for h in hooks:
            h.remove()
    if not torch.isfinite(tuned).all() or not torch.isfinite(original).all():
        raise ValueError("Non-finite predictions")
    base,new=postprocess(original),postprocess(tuned)
    tail=head.tail.float()
    result=[select(a,b,tail,lock_scores=lock_scores) for a,b in zip(base,new,strict=True)]
    return [p for p,_ in result],[flag for _,flag in result]


def cache(folder,name):
    file=folder/(name+".npz")
    if sha(file)!=read(folder,name+".json")["cache_sha256"]:
        raise ValueError("Stale cached detections")
    with np.load(file,allow_pickle=False) as z:
        return dict(z)


def replay(base,new,tail,*,lock_scores=False):
    """Only box arrays determine selection. Reuse the matching for the chosen whole image."""
    if (not np.array_equal(base["gt"],new["gt"]) or len(base["offsets"])!=len(new["offsets"])
            or any(d["offsets"][0]!=0 or d["offsets"][-1]!=len(d["rows"])
                   or (np.diff(d["offsets"])<0).any() for d in (base,new))):
        raise ValueError("Different image or label sets")
    rows=[]
    hits=[]
    changed=[]
    lengths=[]
    ids=torch.tensor(tail,dtype=torch.float32)
    for i in range(len(base["offsets"])-1):
        a,b=[slice(*d["offsets"][i:i+2]) for d in (base,new)]
        x,y=torch.from_numpy(base["rows"][a]),torch.from_numpy(new["rows"][b])
        choice,use=select(x,y,ids,lock_scores=lock_scores)
        rows.append(choice.numpy())
        lengths.append(len(choice))
        hits.append(base["tp"][a] if use else new["tp"][b])
        if use and lock_scores:
            changed.append(dict(ordinal=i))
        elif use:
            def identify(arr,sl):
                return {tuple(r):bool(t.any()) for r,t in zip(arr["rows"][sl],arr["tp"][sl],strict=True)
                        if r[5] in tail}
            left,right=identify(base,a),identify(new,b)
            changed.append(dict(ordinal=i,original=len(x),adapted=len(y),
                added=[dict(cls=int(k[5]),matched=right[k]) for k in sorted(right.keys()-left.keys())],
                removed=[dict(cls=int(k[5]),matched=left[k]) for k in sorted(left.keys()-right.keys())]))
    result=measure(np.concatenate(rows),np.concatenate(hits),base["gt"],np.cumsum([0,*lengths]))
    return result,changed


def load(path):
    kind=_load(path).get("format")
    if kind=="wrist39-centered-v1":
        from .centered import read_centered
        return read_centered(path)
    if kind=="wrist39-adaptive-v1":
        from .adaptive import read_adaptive
        return read_adaptive(path)
    if kind=="wrist39-output-v1":
        from .output_edge import read_output
        return read_output(path)
    if kind=="wrist39-edge-v1":
        return read_edge(path)
    return read_local(path)


def main():
    p=parser(__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--lock-scores",action="store_true",help="Also preserve every post-NMS class and confidence")
    p.add_argument("--minutes",type=positive,default=20)
    a=check(p,p.parse_args())
    if (a.val_limit or a.fp32 or a.device!="cuda" or a.size!=1024 or a.batch!=4
            or a.minutes>60 or not a.weights.is_file()):
        p.error("Use an existing model, CUDA AMP, batch 4, 1024 and full validation, <=60 minutes")
    try:
        _,batches,device,amp=setup(a)
        net=load(a.weights).to(device).eval()
        folder=new_run("protected-edge",a,batches)
        meter=Meter(net,folder,device)
        fallback=[]
        deadline=time.monotonic()+a.minutes*60
        for i,batch in enumerate(batches):
            if time.monotonic()>deadline or (folder/"STOP").exists():
                raise RuntimeError("Stopped at validation boundary")
            batch=meter.v.preprocess(batch)
            pred,flags=predict(net,batch["img"],amp,lock_scores=a.lock_scores)
            fallback.extend(j+len(meter.sizes) for j,v in enumerate(flags) if v)
            meter.v.update_metrics(pred,batch)
            meter.rows.append(torch.cat(pred,0).cpu())
            meter.sizes.extend(map(len,pred))
            if (i+1)%100==0:
                print("validation",meter.v.seen,flush=True)
        result=meter.save(folder,"ranks")
        record(folder/"metrics.json",dict(metrics=result,sha256=sha(a.weights),fallback=fallback))
        print("AP",result["map50_95"],"fallback",len(fallback),flush=True)
    except (KeyError,AttributeError,OSError,RuntimeError,ValueError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
