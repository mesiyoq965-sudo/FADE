"""Compare local loss derivatives and finite switch-off effects on training images."""
import argparse
import statistics
import time
from pathlib import Path

import torch

from .component_scan import variants
from .data import ROOT,WristData,loader,read_manifest
from .localize import read_local,GUARD
from .module_report import sha
from .run import key_hash,positive,record

PATHS=("fft","haar","g_to_f","f_to_c")


@torch.no_grad()
def interventions(net,img):
    head=net.model[-1]
    inputs=[]
    hook=head.register_forward_hook(lambda mod,args,out: inputs.extend(args[0]))
    try:
        _,raw=net(img)
    finally:
        hook.remove()
    candidates={k:[] for k in ("full",*PATHS)}
    for i in (0,1):
        logits=raw[i][:,64:]
        guard=logits.index_select(1,head.tail).amax(1,keepdim=True).sigmoid()>=GUARD
        for name,y in variants(head.adapters[i],inputs[i],candidates).items():
            box=torch.where(guard,raw[i][:,:64],head.cv2[i](y))
            candidates[name].append(torch.cat((box,logits),1))
    for v in candidates.values():
        v.append(raw[2])
    if not all(torch.equal(a,b) for a,b in zip(candidates["full"],raw)):
        raise ValueError("Unmatched original output")
    return candidates


def fixed_box(criterion,raw,captured):
    # Only one image per call. The unchanged class term cancels with fixed labels.
    if raw[0].shape[0]!=1:
        raise ValueError("The loss probe expects a single image")
    if not captured:
        return raw[0].new_zeros((),dtype=torch.float64)
    if len(captured)!=1:
        raise ValueError("Ambiguous target assignment")
    points,boxes,scores,den,fg=captured[0]
    n=4*criterion.reg_max
    pred=torch.cat([t[:,:n].flatten(2) for t in raw],2).transpose(1,2)
    pred=pred[:,fg[0]].double()
    anchors=points[fg[0]].double()
    decoded=criterion.bbox_decode(anchors,pred)
    iou,dfl=criterion.bbox_loss(pred,decoded,anchors,boxes[:,fg[0]].double(),
                scores[:,fg[0]].double(),float(den),torch.ones_like(pred[:,:,0],dtype=torch.bool))
    return criterion.hyp.box*iou+criterion.hyp.dfl*dfl


def assigned_loss(criterion,raw,batch):
    captured=[]
    hook=criterion.bbox_loss.register_forward_pre_hook(lambda m,args: captured.append(args[2:]))
    try:
        loss,_=criterion(raw,batch)
    finally:
        hook.remove()
    return loss,captured


def total_double(criterion,raw,captured,box_loss):
    # Replay the FP32 assignment with FP64 reductions for the two very weak links.
    n=4*criterion.reg_max
    logits=torch.cat([t[:,n:].flatten(2) for t in raw],2).transpose(1,2).double()
    if captured:
        _,_,scores,den,_=captured[0]
    else:
        scores,den=torch.zeros_like(logits),1
    return box_loss+criterion.hyp.cls*criterion.bce(logits,scores.double()).sum()/float(den)


def response(net,batch):
    batch["img"]=batch["img"].float()/255.
    rows=interventions(net,batch["img"])
    full=[t.detach().requires_grad_() for t in rows.pop("full")]
    criterion=net.init_criterion()
    loss,captured=assigned_loss(criterion,full,batch)
    grads=torch.autograd.grad(loss,full[:2])
    result={}
    with torch.no_grad():
        fixed=fixed_box(criterion,full,captured)
        total=total_double(criterion,full,captured,fixed)
        for k,off in rows.items():
            # Positive means moving towards the full output raises the local loss.
            slope=sum((g*(x-y)).sum() for g,x,y in zip(grads,full,off))
            alternative,other=assigned_loss(criterion,off,batch)
            delta=loss-alternative
            frozen=fixed-fixed_box(criterion,off,captured)
            dynamic=total-total_double(criterion,off,other,fixed_box(criterion,off,other))
            if not torch.isfinite(torch.stack((slope,delta,frozen,dynamic))).all():
                raise ValueError("Nonfinite response")
            result[k]=[float(slope),float(delta),float(frozen),float(dynamic)]
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--weights",type=Path,nargs="+",required=True)
    p.add_argument("--images",type=positive,default=32)
    a=p.parse_args()
    if a.images>128 or len(a.weights)>6:
        p.error("Use at most 128 images and six checkpoints")
    try:
        torch.set_num_threads(3)
        ds=WristData("train",read_manifest(),1024,1,a.images,augment=False)
        out=dict(keys=key_hash(ds.keys),images=a.images,split="train",device="CPU FP32",
                 fields=["local_slope","full_minus_off_loss","fixed_target_box_delta_fp64",
                         "reassigned_delta_fp64"],runs={})
        for path in a.weights:
            digest=sha(path)
            if digest in out["runs"]:
                raise ValueError("Duplicate checkpoint")
            net=read_local(path)
            if not all(m.use_geo and m.use_context for m in net.model[-1].adapters):
                raise ValueError("Use full models")
            raw=[response(net,b) for b in loader(ds,1,0)]
            counts={}
            for k in PATHS:
                a1,a2,a3,a4=zip(*(d[k] for d in raw))
                counts[k]=dict(slope_positive=sum(x>0 for x in a1),lost=sum(x>0 for x in a2),
                               helped=sum(x<0 for x in a2),mean_delta=statistics.mean(a2),
                               fixed_mean=statistics.mean(a3),
                               fixed_sign_flips=sum(x*y<0 for x,y in zip(a1,a3)),
                               reassigned_mean=statistics.mean(a4),
                               reassigned_sign_flips=sum(x*y<0 for x,y in zip(a1,a4)),
                               sign_flips=sum(x*y<0 for x,y in zip(a1,a2)))
            out["runs"][digest]=dict(path=str(path),counts=counts,raw=raw)
            print(path,counts,flush=True)
        dest=ROOT/"outputs/wrist39"/f"local-effect-{time.time_ns()}.json"
        record(dest,out)
        print(dest)
    except (KeyError,ValueError,OSError,RuntimeError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
