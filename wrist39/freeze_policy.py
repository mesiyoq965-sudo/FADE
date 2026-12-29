"""Replace image-dependent removal by the same checkpoint's training-set channel means."""
import time
from pathlib import Path

import numpy as np
import torch

from .adaptive import AdaptiveContext,read_adaptive,describe,FIELDS,RHO
from .centered import CenteredContext,read_centered
from .compare import read
from .data import WristData,loader
from .edge import evaluate_edge
from .module_report import sha
from .run import check,key_hash,new_run,parser,positive,record,setup
from .signal_report import indexed


class MeanContext(AdaptiveContext):
    def __init__(self,trained,mean):
        super().__init__(mean.numel(),"adaptive")
        self.load_state_dict(trained.state_dict(),strict=True)
        self.register_buffer("mean",mean.reshape(1,-1,1,1),persistent=False)

    def fraction(self,features,strength):
        return self.mean.expand_as(features[...,:1])


class MeanCentered(CenteredContext):
    def __init__(self,trained,mean):
        super().__init__(mean.numel())
        self.load_state_dict(trained.state_dict(),strict=True)
        self.register_buffer("mean",mean.reshape(1,-1,1,1),persistent=False)

    def fraction(self,features,strength):
        return self.mean.expand_as(features[...,:1])


def candidates(root,mode):
    paths=[f for f in indexed(root,mode+"-") if read(f,"run.json")["args"]["mode"]==mode]
    if not paths:
        raise ValueError("The supplied queue has no adaptive models")
    return paths


@torch.inference_mode()
def intervention(path,folder,calibration,val,device,amp,deadline):
    digest=sha(path/"last.pt")
    if (read(path,"policy.json")["checkpoint"]!=digest
            or read(path,"transfer.json")["train_keys_sha256"]!=key_hash(calibration.dataset.keys)
            or read(path,"completed.json")!={"images":2048,"epochs":1,"updates":512}):
        raise ValueError("Changed training subset or candidate weights")
    mode=read(path,"run.json")["args"]["mode"]
    restore,replace=(read_centered,MeanCentered) if mode=="centered" else (read_adaptive,MeanContext)
    net=restore(path/"last.pt").to(device)
    adapters=net.model[-1].adapters
    for m in adapters:
        if m.ctx.mode!=mode:
            raise ValueError("Input-dependent model required")
        m.ctx.trace={"val":[]}
    for step,batch in enumerate(calibration):
        if time.monotonic()>deadline or (folder/"STOP").exists():
            raise RuntimeError("Calibration stopped")
        with torch.autocast(device.type,enabled=amp):
            net(batch["img"].to(device,non_blocking=True).float()/255.)
        if (step+1)%200==0:
            print("calibration",step+1,flush=True)
    arrays={}
    summary={}
    means={}
    for i,m in enumerate(adapters):
        key="P"+str(3+i)
        rows=torch.cat(m.ctx.trace["val"]).cpu().numpy()
        if len(rows)!=2048:
            raise ValueError("Incomplete training-set calibration")
        arrays[key+"_calibration"]=rows
        summary[key+"_calibration"]=describe(rows)
        mean=rows[:,:,0].mean(0,dtype=np.float64).astype(np.float32)
        means[key]=mean.tolist()
        m.ctx=replace(m.ctx,torch.from_numpy(mean)).to(device).eval()
        m.ctx.trace={"val":[]}
    result=evaluate_edge(net,val,folder,device,amp,deadline)
    for i,m in enumerate(adapters):
        key="P"+str(3+i)
        rows=torch.cat(m.ctx.trace["val"]).cpu().numpy()
        if len(rows)!=3986 or not np.all(rows[:,:,0]==np.array(means[key],dtype=np.float32)):
            raise ValueError("A channel did not use the calibrated mean")
        arrays[key+"_val"]=rows
        summary[key+"_val"]=describe(rows)
    archive=folder/"policy.npz"
    np.savez_compressed(archive,**arrays)
    record(folder/"policy.json",dict(fields=FIELDS,rho=RHO,params=means,summary=summary,
           archive=sha(archive),checkpoint=digest,source=path.name,train_keys=key_hash(calibration.dataset.keys)))
    record(folder/"metrics.json",dict(metrics=result))
    record(folder/"completed.json",dict(images=3986,calibration=2048))


def main():
    p=parser(__doc__)
    p.add_argument("--queue",required=True,type=Path)
    p.add_argument("--source",choices=("adaptive","centered"),default="adaptive")
    p.add_argument("--minutes",type=positive,default=35)
    a=check(p,p.parse_args())
    if a.minutes>90 or a.size!=1024 or a.batch!=4 or a.device!="cuda" or a.fp32 or a.val_limit:
        p.error("Expected full CUDA AMP validation at 1024, batch 4 and <=90 minutes")
    try:
        paths=candidates(a.queue,a.source)
        manifest,val,device,amp=setup(a)
        data=WristData("train",manifest,1024,4,2048,augment=False)
        calibration=loader(data,4,a.workers)
        a.mode="frozen" if a.source=="adaptive" else "centered_frozen"
        a.arms=[a.mode]
        a.seeds=[read(d,"run.json")["args"]["seed"] for d in paths]
        root=new_run("frozen-queue",a,val)
        deadline=time.monotonic()+60*a.minutes
        runs=[]
        for seed,d in zip(a.seeds,paths,strict=True):
            if (root/"STOP").exists() or time.monotonic()>deadline:
                raise RuntimeError("Stopped between runs")
            a.seed=seed
            folder=new_run("frozen",a,val)
            intervention(d,folder,calibration,val,device,amp,deadline)
            runs.append(folder.name)
            record(root/"index.json",dict(runs=runs))
        record(root/"completed.json",dict(runs=runs))
    except (KeyError,ValueError,OSError,RuntimeError,FloatingPointError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
