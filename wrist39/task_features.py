"""Frozen geometry detector, one NMS and signed context-energy probes per survivor."""
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from ultralytics.utils.ops import non_max_suppression,xywh2xyxy

from .adaptive import split_signal,inject,RHO
from .compare import read
from .data import WristData,ROOT
from .localize import read_local
from .module_report import sha
from .run import check,key_hash,new_run,parser,positive,record,setup
from .tail_audit import Meter

TAIL=(0,1,3,5,6)
HEAD=(2,4,7)
GRID=5
MAPS=("context","spectral","neutral","none","half","all")
OLD=ROOT/"outputs/wrist39/adaptive-report-1798109642225944200"
AUDIT=ROOT/"outputs/wrist39/tail-audit-1798105408314868100"
WIDTH=12+len(MAPS)*GRID**2


def response_maps(x,f,c):
    r,s,_,cf,active=split_signal(x,f,c)
    def energy(a):
        p=a.square().mean(1,keepdim=True)
        return p/p.mean((2,3),keepdim=True).clamp_min(1e-12)
    denominator=c.square().mean((1,2,3),keepdim=True).clamp_min(1e-12)
    def response(alpha):
        delta=inject(c,r,s,cf,active,alpha)-c
        return (c*delta).mean(1,keepdim=True)/(RHO*denominator)
    return torch.cat([energy(c),energy(f),energy(x),*[response(k) for k in (0.,.5,1.)]],1)


def sample(maps,boxes,side):
    if len(boxes)==0:
        return maps.new_empty((0,len(MAPS)*GRID**2))
    # Box center, edges and a small exterior margin in network-pixel coordinates.
    p=torch.linspace(-.6,.6,GRID,device=maps.device)
    y,x=torch.meshgrid(p,p,indexing="ij")
    offsets=torch.stack([x,y],-1).reshape(1,-1,2)
    a,b=boxes[:,:2],boxes[:,2:4]
    coords=(a+b)[:,None]*.5+(b-a)[:,None]*offsets
    val=F.grid_sample(maps[None],coords[None]*(2./side)-1,
                      align_corners=False,padding_mode="border")[0]
    return val.permute(1,0,2).flatten(1)


def survivors(original,tuned,levels,maps,side):
    """Keep original NMS membership. The extra coefficient is the exact anchor index."""
    if (original.shape!=tuned.shape or original.shape[1]!=12 or
            sum(levels)!=original.shape[-1] or len(levels)!=3 or side!=1024):
        raise ValueError("Expected matched 1024 three-level eight-class output")
    if not torch.equal(original[:,4:],tuned[:,4:]):
        raise ValueError("Classification changed")
    indices=torch.arange(sum(levels),device=original.device,dtype=torch.float32)
    pred=non_max_suppression(torch.cat([original.float(),indices[None,None].expand(len(original),1,-1)],1),
                             .001,.7,multi_label=True,max_det=100,nc=8)
    decoded=xywh2xyxy(tuned[:,:4].float().transpose(1,2))
    result=[]
    for i,row in enumerate(pred):
        ix=row[:,6].long()
        level=3+(ix>=levels[0]).long()+(ix>=sum(levels[:2])).long()
        keep=(level<5)&((row[:,5]==2)|(row[:,5]==4)|(row[:,5]==7))
        geom=torch.where(keep[:,None],decoded[i,ix],row[:,:4])
        z=row.new_zeros((len(row),GRID**2*len(MAPS)))
        for j in range(2):
            valid=(level==3+j)&keep
            z[valid]=sample(maps[j][i],geom[valid],side)
        result.append(torch.cat([row[:,:6],geom,level[:,None],row[:,6:],z],dim=1))
    return result


@torch.inference_mode()
def features(net,images):
    head=net.model[-1]
    if (net.training or head.nl!=3 or not head.protect or tuple(head.tail.tolist())!=TAIL
            or any(not a.use_geo or a.use_context for a in head.adapters)
            or images.ndim!=4 or images.shape[1:]!=(3,1024,1024)):
        raise ValueError("Expected protected single-link geometry model and 1024 images")
    originals={}
    states={}
    hooks=[]
    def save(k,what):
        def capture(module,args,out):
            if what=="box":
                if k not in originals:
                    originals[k]=out
            elif what=="freq":
                states[k]=out
            else:
                states[k]=(args[0],states[k],out)
        return capture
    try:
        for k,layer in enumerate(head.cv2):
            hooks.append(layer.register_forward_hook(save(k,"box")))
        for k,block in enumerate(head.adapters):
            hooks.append(block.freq.register_forward_hook(save(k,"freq")))
            hooks.append(block.ctx.register_forward_hook(save(k,"ctx")))
        with torch.autocast(images.device.type,enabled=images.is_cuda):
            tuned,raw=net(images)
            base=head._inference([torch.cat([originals[i],r[:,64:]],1) for i,r in enumerate(raw)])
    finally:
        for h in hooks:
            h.remove()
    if not torch.equal(originals[2],raw[2][:,:64]):
        raise ValueError("P5 changed")
    maps=[response_maps(*states[i]) for i in (0,1)]
    return survivors(base,tuned,[t.shape[2]*t.shape[3] for t in raw],maps,1024)


def partitions(keys):
    keys=sorted(keys)
    random.Random(390).shuffle(keys)
    original=keys[:2048]
    seen={key.split("_")[0] for key in original}
    train=sorted(k for k in keys if k.split("_")[0] not in seen)
    if len(train)!=7209:
        raise ValueError("Unexpected independent calibration set")
    # Fold membership stays inside the training set, grouped by patient.
    people=sorted({k.split("_")[0] for k in train})
    random.Random(39).shuffle(people)
    fold={key:i%4 for i,key in enumerate(people)}
    return original,train,np.array([fold[k.split("_")[0]] for k in train],np.int8)


@torch.inference_mode()
def collect(net,batches,device,folder,deadline,training):
    phase="train" if training else "val"
    meter=None if training else Meter(net,folder,device)
    sizes,rows,targets,info=[],[],[],[]
    for step,batch in enumerate(batches):
        if (folder/"STOP").exists() or time.monotonic()>=deadline:
            raise RuntimeError("Feature extraction stopped at batch boundary")
        img=batch["img"].to(device,non_blocking=True).float()/255.
        values=features(net,img)
        sizes.extend(map(len,values))
        rows.append(torch.cat(values,0).cpu())
        idx=batch["batch_idx"].view(-1,1).float()+len(sizes)-len(values)
        targets.append(torch.cat([idx,batch["cls"].view(-1,1),xywh2xyxy(batch["bboxes"])*1024],1))
        for shape,(ratio,pad) in zip(batch["ori_shape"],batch["ratio_pad"],strict=True):
            info.append([*shape,*ratio,*pad])
        if meter is not None:
            prep=meter.v.preprocess(batch)
            proposal=[u[:,:6].contiguous() for u in values]
            meter.v.update_metrics(proposal,prep)
            meter.rows.append(torch.cat(proposal).cpu())
            meter.sizes.extend(map(len,proposal))
        if step==0 or (step+1)%100==0:
            print(phase,len(sizes),flush=True)
    if meter is not None:
        meter.save(folder,"baseline")
        saved=read(AUDIT,"baseline.json")
        actual=read(folder,"baseline.json")
        if any(actual[k]!=saved[k] for k in ("details","stable","original")):
            raise ValueError("NMS reference or validation metrics differ")
    matrix=torch.cat(rows).numpy()
    if matrix.shape!=(sum(sizes),WIDTH) or not np.isfinite(matrix).all():
        raise ValueError("Malformed or nonfinite probe")
    path=folder/(phase+".npz")
    np.savez(path,rows=matrix,offsets=np.cumsum([0,*sizes]),gt=torch.cat(targets).numpy(),
             info=np.array(info,dtype=np.float64))
    print("saved",phase,len(sizes),len(matrix),flush=True)
    return dict(images=len(sizes),rows=len(matrix),archive=sha(path))


def reference(seed):
    report=read(OLD,"report.json")
    row=report["checks"]["geometry"][str(seed)]
    path=OLD.parent/row["folder"]/"last.pt"
    if (sha(path)!=row["weights"] or read(path.parent,"run.json")["args"]["seed"]!=seed
            or read(path.parent,"completed.json")!=dict(images=2048,epochs=1,updates=512)):
        raise ValueError("Invalid starting geometry checkpoint")
    return path,report["training"]["train_keys_sha256"]


def main():
    p=parser(__doc__)
    p.add_argument("--minutes",type=positive,default=40)
    a=check(p,p.parse_args())
    if (a.seed not in range(3) or a.minutes>90 or a.val_limit or a.size!=1024 or
            a.batch!=4 or a.device!="cuda" or a.fp32):
        p.error("Use seed 0, 1 or 2, 1024 CUDA AMP batch 4, full validation and <=90 minutes")
    try:
        deadline=time.monotonic()+a.minutes*60
        manifest,val,device,_=setup(a)
        path,digest=reference(a.seed)
        original,train,folds=partitions(manifest["train"])
        if key_hash(original)!=digest:
            raise ValueError("Changed source training split")
        net=read_local(path).to(device)
        ds=WristData("train",manifest,1024,4,augment=False)
        index={k:i for i,k in enumerate(ds.keys)}
        idx=[index[k] for k in train]
        batches=torch.utils.data.DataLoader(torch.utils.data.Subset(ds,idx),batch_size=4,
                    collate_fn=ds.collate_fn,num_workers=a.workers,pin_memory=True)
        root=new_run("task-features",a,val)
        record(root/"input.json",dict(source=path.parent.name,sha256=sha(path),train=key_hash(train),
                                      fold_counts=np.bincount(folds).tolist(),rho=RHO,maps=MAPS))
        metrics={"train":collect(net,batches,device,root,deadline,True),
                 "val":collect(net,val,device,root,deadline,False)}
        record(root/"completed.json",metrics)
    except (KeyError,IndexError,OSError,ValueError,RuntimeError,TypeError,FloatingPointError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
