"""Re-evaluate the learned gates with a matched FP32 difference, fixed proposals and classifier."""
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .axis_train import direction
from .carrier_eval import check_prior,old_predictions
from .carrier_model import prior_shift
from .compare import read
from .edge_report import checked_cache
from .inner_live import verify,gates
from .inner_model import ARMS,channels,displacement,distance,frontal,gather,level,suffix
from .inner_study import changes
from .inner_train import check_coords
from .localize import read_local
from .module_report import sha
from .phase_eval import verify_locked
from .phase_model import refine
from .run import parser,check,setup,new_run,record,positive
from .task_eval import Matcher,pairs
from .task_features import AUDIT,reference
from .task_fit import scale
from .task_study import dataset,scores
from .transport_eval import directories
from .transport_train import verify as transport

PROBES=("amp",*ARMS)


def residuals(head,state,j,info,models,arms):
    """Compute a paired difference without rounding the input of the frozen box tower to FP16."""
    _,pos,fields,lock,_=info
    block=head.adapters[j]
    ctx=state[j][2]
    full={**state,(j,"dtype"):torch.float32}
    step=ctx.new_tensor([-1.,-1.,1.,1.])*(8<<j)
    def calc(y):
        x=suffix(block,full,j,y)
        allow=torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32=False
            logits=head.cv2[j](x)
        finally:
            torch.backends.cudnn.allow_tf32=allow
        return distance(gather(logits,pos))
    with torch.autocast(ctx.device.type,enabled=False):
        base=calc(ctx)
        result={}
        for k in arms:
            y=models[k](j,ctx,channels(fields,k))
            result[k]=torch.where(lock,0.,(calc(y)-base)*step)
    return result


@torch.inference_mode()
def measure(net,models,images,r,image,arms=ARMS,validate=False):
    if not arms or not set(arms)<=set(ARMS) or len(set(arms))!=len(arms):
        raise ValueError("Unexpected precision control")
    state,decoded,raw=frontal(net,images)
    head=net.model[-1]
    out={k:r.new_zeros(len(r),4) for k in ("amp",*arms)}
    for j in (0,1):
        info=level(head,state,raw,j,r,image,validate)
        if info is None:
            continue
        ids=info[0]
        if not check_coords(r[ids],image[ids],decoded):
            raise ValueError("Unpaired candidates")
        out["amp"][ids]=displacement(head,state,j,info,models["joint"],"joint")
        for k,v in residuals(head,state,j,info,models,arms).items():
            out[k][ids]=v
    return torch.stack(list(out.values()),-1).cpu().numpy()


@torch.inference_mode()
def run(a):
    deadline=time.monotonic()+60*a.minutes
    _,val,device,_=setup(a)
    live=read(a.live,"completed.json")
    root=Path(read(a.live,"run.json")["args"]["fit"])
    meta=verify(root)
    s=a.seed
    report=read(a.study,"report.json")
    if (s!=meta["seed"] or s!=live["seed"] or live["fit"]!=sha(root/"completed.json")
            or live["study"]!=sha(a.study/"report.json") or live["study"]!=read(a.study,"completed.json")["report.json"]
            or live["source"]!=sha(Path(__file__).with_name("inner_live.py"))
            or meta["fit_digest"]!=report["fit_sha"] or live["run"]!=sha(a.live/"run.json")):
        raise ValueError("Changed model or control")
    fit=transport(Path(meta["fit"]))
    dirs,_,_,_=directories(fit)
    data=dataset(dirs[s],"val")
    r,o=data["rows"],data["offsets"]
    _,ref,h,phase,p=check_prior(Path(report["previous"]),fit)
    axis,old,target=old_predictions(ref,h,phase,p,s)
    name=f"diagnostic-{s}.npz"
    if sha(a.study/name)!=report["archives"][name]:
        raise ValueError("Reference shift changed")
    with np.load(a.study/name,allow_pickle=False) as z:
        start=prior_shift(r,old,axis)+.5*z["weighted"]
    net=read_local(reference(s)[0]).to(device).eval()
    models=gates(root,s,device)
    folder=new_run(f"inner-precise-s{s}",a,val)
    values=np.zeros((len(r),4,len(PROBES)),np.float32)
    n=0
    for j,batch in enumerate(val):
        if time.monotonic()>=deadline or (folder/"STOP").exists():
            raise RuntimeError("Stopped between batches")
        x=batch["img"].to(device,non_blocking=True).float()/255.
        end=n+len(x)
        image=torch.as_tensor(np.repeat(np.arange(len(x)),np.diff(o[n:end+1])),device=device)
        v=torch.as_tensor(r[o[n]:o[end],:12],device=device)
        values[o[n]:o[end]]=measure(net,models,x,v,image,validate=j%200==0)
        n=end
        if not j or not (j+1)%200:
            print("images",n,"seconds",round(time.monotonic()+60*a.minutes-deadline,1),flush=True)
    if n!=3986 or not np.isfinite(values).all():
        raise ValueError("Incomplete precision study")
    np.savez_compressed(folder/"pixels.npz",values=values)
    matcher=Matcher(data)
    fixed,_=checked_cache(AUDIT,"baseline")
    with np.load(AUDIT/"baseline.npz",allow_pickle=False) as z:
        base=z["tp"]
    size=scale(r[:,6:10].astype(float))
    ij=pairs(r,o)
    metrics={}
    for i,k in enumerate(("weighted",*PROBES)):
        if time.monotonic()>=deadline or (folder/"STOP").exists():
            raise RuntimeError("Stopped between ablations")
        shift=start if i==0 else start+values[:,:,i-1]/size
        pred,trace=refine(r,o,dict(single=shift),"single",{2:0.,7:0.},ij)
        raw,hits=matcher.score(pred)
        verify_locked(r,raw,fixed,hits,base)
        result=dict(rows=pred,tp=hits,gt=matcher.gt,offsets=o)
        if k in ("weighted","amp"):
            filename=("joint" if i else "weighted")+".npz"
            if sha(a.live/filename)!=live["archives"][filename]:
                raise ValueError("Changed GPU reference")
            with np.load(a.live/filename,allow_pickle=False) as z:
                if any(not np.array_equal(t,z[key]) for key,t in result.items()):
                    raise ValueError("AMP or weighted replay mismatch")
        if k=="weighted":
            anchor,tp=pred,hits
        metrics[k]=dict(scores=scores(pred,hits,raw,fixed),trace=trace,
             increment=direction(r,target,anchor,pred),changes=changes(r,anchor,pred,hits,tp))
        np.savez_compressed(folder/(k+".npz"),**result)
        print(k,metrics[k]["scores"]["original"]["map50_95"],flush=True)
    record(folder/"report.json",dict(source=sha(Path(__file__)),live=sha(a.live/"completed.json"),
             fit=sha(root/"completed.json"),seed=s,metrics=metrics,order=PROBES))
    record(folder/"completed.json",{f.name:sha(f) for f in folder.iterdir() if f.is_file()})


def main():
    p=parser(__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--live",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=20)
    a=check(p,p.parse_args())
    if a.seed not in range(3) or a.batch!=4 or a.size!=1024 or a.fp32 or a.val_limit or a.minutes>60 or a.device!="cuda":
        p.error("Use seed 0-2, 1024 CUDA AMP, batch 4 and <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            run(a)
    except (ValueError,RuntimeError,IndexError,OSError,TypeError,KeyError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
