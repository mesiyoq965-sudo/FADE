"""Paired patient bootstrap on a fixed protected model and its unchanged detector."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from ultralytics.models.yolo.detect.val import DetectionValidator

from .data import NAMES
from .localize import GUARD,read_local
from .run import check,new_run,parser,positive,record,setup


def prepare(stats,patient_ids,target_counts):
    tp,conf,classes=[torch.cat(stats[k]).cpu().numpy() for k in ("tp","conf","pred_cls")]
    if len(tp)!=len(patient_ids):
        raise ValueError("Missing patient association")
    order=np.argsort(-conf)
    ranks={}
    for k in NAMES:
        indexes=order[classes[order]==k]
        ranks[k]=(target_counts[:,k],np.asarray(patient_ids)[indexes],tp[indexes])
    return ranks


def compute(ranks,counts):
    aps=[]
    grid=np.linspace(0.,1.,101)
    for k,(target,patient,tp) in ranks.items():
        n=int(target@counts)
        if n==0:
            aps.append(np.nan)
            continue
        rows=np.repeat(tp,counts[patient],axis=0)
        if len(rows)==0:
            aps.append(0.)
            continue
        hits=rows.cumsum(axis=0)
        rec=hits/n
        prec=hits/np.arange(1,len(hits)+1)[:,None]
        sentinel=np.zeros((1,hits.shape[1]))
        r=np.concatenate((sentinel,rec,sentinel+1))
        p=np.concatenate((sentinel+1,prec,sentinel))
        envelope=np.maximum.accumulate(p[::-1],axis=0)[::-1]
        vals=np.array([np.interp(grid,a,b) for a,b in zip(r.T,envelope.T)])
        area=(vals[:,1:]+vals[:,:-1]).sum(axis=1)/200.
        aps.append(float(area.mean()))
    return np.array(aps)


def bootstrap(ranks,n,tail,replicates,seed):
    base,new=ranks
    uniform=np.ones(n,dtype=np.int64)
    a,b=compute(base,uniform),compute(new,uniform)
    if not np.isfinite(a+b).all():
        raise ValueError("All classes must be represented for the full validation comparison")
    rng=np.random.default_rng(seed)
    raw=[]
    for i in range(replicates):
        counts=np.bincount(rng.integers(n,size=n),minlength=n)
        delta=100*(compute(new,counts)-compute(base,counts))
        raw.append([delta.mean(),delta[2],delta[tail].mean()])
        if (i+1)%100==0:
            print("resamples",i+1,flush=True)
    names=["map50_95","fracture","tail_macro"]
    summary={}
    for k,v in zip(names,np.array(raw).T):
        finite=v[np.isfinite(v)]
        if not len(finite):
            raise ValueError("No valid resamples")
        summary[k]=dict(valid=len(finite),percentile95_pp=np.percentile(finite,[2.5,97.5]).tolist(),
                        positive_fraction=float(np.mean(finite>0)))
    return dict(n_patients=n,replicates=replicates,seed=seed,classes=list(NAMES.values()),
                baseline=a.tolist(),tuned=b.tolist(),baseline_map=float(a.mean()),tuned_map=float(b.mean()),
                delta_pp=100*float((b-a).mean()),summary=summary,columns=names,
                paired_pp=[[float(x) if np.isfinite(x) else None for x in row] for row in raw])


@torch.inference_mode()
def extract(model,batches,device,amp,folder):
    model.to(device).eval()
    head=model.model[-1]
    vs=[DetectionValidator(save_dir=folder,args=dict(plots=False,conf=.001,iou=.7,max_det=100,
        imgsz=batches.dataset.imgsz,half=False)) for _ in range(2)]
    for v in vs:
        v.training,v.device,v.data=False,device,{}
        v.init_metrics(model)
    ds=batches.dataset
    groups,people=np.unique([int(k.split("_")[0]) for k in ds.keys],return_inverse=True)
    gt=np.zeros((len(groups),8),dtype=np.int64)
    for pid,label in zip(people,ds.labels,strict=True):
        gt[pid]+=np.bincount(label["cls"].ravel().astype(int),minlength=8)
    indexes=[[],[]]
    start=0
    # Reuse the original box convolutions computed by the adapter before correction.
    plain={}
    hooks=[]
    def save(i):
        def capture(module,args,y):
            if i not in plain:
                plain[i]=y
        return capture
    for i in range(3):
        hooks.append(head.cv2[i].register_forward_hook(save(i)))
    try:
        for step,batch in enumerate(batches):
            plain.clear()
            batch=vs[0].preprocess(batch)
            with torch.autocast(device.type,enabled=amp):
                tuned,raw=model(batch["img"])
                ref=[torch.cat((plain[i],raw[i][:,64:]),1) for i in range(3)]
                original=head._inference(ref)
            mask=original[:,4:].index_select(1,head.tail).amax(1)>=.001
            if (not torch.equal(tuned[:,4:],original[:,4:]) or
                    not torch.equal(tuned[:, :4].transpose(1,2)[mask],original[:, :4].transpose(1,2)[mask]) or
                    not torch.equal(raw[2],ref[2])):
                raise ValueError("Class, protected box or P5 drift")
            for index,(v,dec) in enumerate(zip(vs,(original,tuned))):
                pred=v.postprocess(dec.float())
                v.update_metrics(pred,batch)
                for i,row in enumerate(pred):
                    indexes[index].extend([people[start+i]]*len(row))
            start+=len(pred)
            if (step+1)%200==0:
                print("paired val",start,flush=True)
    finally:
        for h in hooks:
            h.remove()
    if start!=len(ds):
        raise ValueError("Partial validation")
    return [prepare(v.stats,idx,gt) for v,idx in zip(vs,indexes)],len(groups)


def main():
    p=parser(__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--replicates",type=positive,default=500)
    a=check(p,p.parse_args())
    if a.val_limit or a.replicates>5000:
        p.error("Use the full validation split and at most 5000 replicates")
    try:
        _,val,device,amp=setup(a)
        model=read_local(a.weights)
        folder=new_run("paired",a,val)
        ranks,n=extract(model,val,device,amp,folder)
        tail=model.model[-1].tail.tolist()
        del model
        if device.type=="cuda":
            torch.cuda.empty_cache()
        result=bootstrap(ranks,n,tail,a.replicates,a.seed)
        result.update(guard=GUARD,sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest())
        record(folder/"bootstrap.json",result)
        print(result["baseline_map"],result["tuned_map"],result["summary"])
    except (OSError,ValueError,RuntimeError,FloatingPointError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
