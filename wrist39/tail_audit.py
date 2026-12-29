"""Replay the original AP and a stable confidence sort on the exact same detections."""
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from .compare import read
from .component_scan import finish
from .data import DetectionValidator,NAMES
from .localize import read_local
from .model import build,transfer
from .module_report import sha
from .run import check,new_run,parser,positive,record,setup


def ordered_ap(rows,tp,gt,stable):
    # Keep the framework's matching, 10 IoU levels and 101-point integral.
    if (not len(gt) or rows.shape!=(len(tp),6) or tp.shape!=(len(rows),10)
            or not np.isfinite(rows).all() or not np.isfinite(gt).all()):
        raise ValueError("Invalid predictions or ground truth")
    order=np.argsort(-rows[:,4],kind="stable" if stable else "quicksort")
    result={}
    for k,name in NAMES.items():
        n=int((gt==k).sum())
        ix=order[rows[order,5]==k]
        if not n:
            raise ValueError("Missing class")
        if not len(ix):
            result[name]=0.
            continue
        hits=tp[ix].cumsum(0)
        recall=hits/(n+1e-16)
        precision=hits/(np.arange(1,len(ix)+1)[:,None]+1e-16)
        grid=np.linspace(0.,1.,101)
        values=[]
        for r,p in zip(recall.T,precision.T):
            env=np.maximum.accumulate(np.r_[1.,p,0.][::-1])[::-1]
            curve=np.interp(grid,np.r_[0.,r,1.],env)
            values.append(float(np.trapezoid(curve,grid)))
        result[name]=float(np.mean(values))
    return result


def measure(rows,tp,gt,offsets):
    if (offsets[0]!=0 or offsets[-1]!=len(rows) or np.any(np.diff(offsets)<0)
            or np.any(np.diff(offsets)>100)):
        raise ValueError("Invalid image offsets")
    image=np.repeat(np.arange(len(offsets)-1,dtype=np.int32),np.diff(offsets))
    details={}
    for k,name in NAMES.items():
        use=rows[:,5]==k
        data=rows[use]
        # Include the image ordinal. No filenames, patient IDs or images are exported.
        h=hashlib.sha256(image[use].tobytes()+data.tobytes()).hexdigest()
        details[name]=dict(boxes_sha256=h,tp_sha256=hashlib.sha256(tp[use].tobytes()).hexdigest(),
                           boxes=len(data),unique_scores=len(np.unique(data[:,4])))
    return dict(original=ordered_ap(rows,tp,gt,False),stable=ordered_ap(rows,tp,gt,True),
                details=details,reached_cap=int((np.diff(offsets)==100).sum()))


class Meter:
    def __init__(self,net,folder,device):
        v=DetectionValidator(save_dir=folder,args=dict(plots=False,conf=.001,iou=.7,
                             max_det=100,imgsz=1024,half=False))
        v.training,v.device,v.data=False,device,{}
        v.init_metrics(net)
        self.v=v
        self.rows=[]
        self.sizes=[]

    def update(self,decoded,batch):
        if not torch.isfinite(decoded).all():
            raise ValueError("Nonfinite detection")
        pred=self.v.postprocess(decoded.float().clone())
        self.v.update_metrics(pred,batch)
        self.rows.append(torch.cat(pred,0).cpu())
        self.sizes.extend(map(len,pred))

    def save(self,folder,name):
        rows=torch.cat(self.rows).numpy()
        offsets=np.cumsum([0,*self.sizes])
        if len(offsets)!=3987:
            raise ValueError("Incomplete replay")
        tp,gt,conf,cls=[torch.cat(self.v.stats[k]).cpu().numpy() for k in
                        ("tp","target_cls","conf","pred_cls")]
        if not np.array_equal(rows[:,4],conf) or not np.array_equal(rows[:,5],cls):
            raise ValueError("Prediction order changed")
        report=measure(rows,tp,gt,offsets)
        metrics=finish(self.v)
        for k,v in report["original"].items():
            if abs(v-metrics["per_class"][k]["ap50_95"])>1e-12:
                raise ValueError("Failed to reproduce original AP")
        cache=folder/(name+".npz")
        np.savez_compressed(cache,rows=rows,tp=tp,gt=gt,offsets=offsets)
        record(folder/(name+".json"),dict(**report,cache_sha256=sha(cache)))
        return metrics


@torch.inference_mode()
def audit(paths,batches,device,folder,deadline):
    net=build("plain")
    info=transfer(net,"wrist")
    state=net.state_dict()
    heads={}
    for path in paths:
        model=read_local(path)
        saved=model.state_dict()
        if any(not torch.equal(v,saved[k]) for k,v in state.items()):
            raise ValueError("Different frozen detector")
        heads[path.parent.name]=model.model[-1].to(device).eval()
    net.to(device).eval()
    layers=[]
    hook=net.model[-1].register_forward_pre_hook(lambda m,args:layers.extend(args[0]))
    meters={name:Meter(net,folder,device) for name in ("baseline",*heads)}
    try:
        for i,batch in enumerate(batches):
            if time.monotonic()>deadline or (folder/"STOP").exists():
                raise RuntimeError("Stopped at batch boundary")
            layers.clear()
            batch=meters["baseline"].v.preprocess(batch)
            with torch.autocast(device.type):
                out,raw=net(batch["img"])
            meters["baseline"].update(out,batch)
            for name,head in heads.items():
                with torch.autocast(device.type):
                    y,r=head(list(layers))
                lock=out[:,4:].index_select(1,head.tail).amax(1)>.001
                if (not torch.equal(y[:,4:],out[:,4:]) or not torch.equal(r[2],raw[2])
                        or not torch.equal(y[:,:4].transpose(1,2)[lock],out[:,:4].transpose(1,2)[lock])):
                    raise ValueError("Raw tail, classification or P5 changed")
                meters[name].update(y,batch)
            if (i+1)%100==0:
                print("validation",meters["baseline"].v.seen,flush=True)
    finally:
        hook.remove()
    meters["baseline"].save(folder,"baseline")
    weights={}
    for path in paths:
        name=path.parent.name
        result=meters[name].save(folder,name)
        if read(path.parent,"metrics.json")["metrics"]!=result:
            raise ValueError("Replay differs from stored original validation")
        weights[name]=sha(path)
    record(folder/"completed.json",dict(baseline=info["weights_sha256"],weights=weights))


def main():
    p=parser(__doc__)
    p.add_argument("--weights",type=Path,nargs="+",required=True)
    p.add_argument("--minutes",type=positive,default=35)
    a=check(p,p.parse_args())
    if (len(a.weights)>10 or len({f.parent.name for f in a.weights})!=len(a.weights)
            or any(f.name!="last.pt" or not f.is_file() for f in a.weights)
            or a.device!="cuda" or a.fp32 or a.size!=1024 or a.batch!=4 or a.val_limit or a.minutes>90):
        p.error("Use 1-10 distinct last.pt files, full CUDA AMP validation at 1024, batch 4, <=90 minutes")
    try:
        _,batches,device,_=setup(a)
        root=new_run("tail-audit",a,batches)
        audit(a.weights,batches,device,root,time.monotonic()+60*a.minutes)
        print("Verified",root,flush=True)
    except (ValueError,OSError,KeyError,RuntimeError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
