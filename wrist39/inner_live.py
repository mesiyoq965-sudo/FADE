"""Run trained context gates through the frozen detector, including a direct in-network equivalence check."""
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import axis_model,phase_model,neighbor_live
from .carrier_features import capture
from .carrier_model import prior_shift
from .compare import read
from .inner_model import ARMS,Gate,level,channels,displacement,distance,gather
from .inner_train import N,CODE,subset,check_coords
from .model import _load
from .module_report import sha
from .rank_live import extract
from .run import check,new_run,parser,positive,record,setup,key_hash
from .tail_audit import Meter
from .task_eval import pairs
from .task_features import reference,partitions
from .task_fit import scale
from .transport_train import verify as verify_transport

OFF=("prior","weighted")
CUT=("no_sum","no_difference")
EXTRA=("joint_novote","lr","tb")
LIVE=(*OFF,*ARMS,*CUT,*EXTRA)


def verify(root):
    done=read(root,"completed.json")
    if set(done)!={"inputs.json","telemetry.json","gates.pt","run.json"} or any(
            sha(root/n)!=v for n,v in done.items()):
        raise ValueError("Incomplete training archive")
    meta=read(root,"inputs.json")
    d=read(root,"telemetry.json")
    if (meta["frames"]!=N or meta["arms"]!=list(ARMS) or meta["seed"] not in range(3)
            or meta["code"]!={k:sha(Path(__file__).with_name(k)) for k in CODE}
            or meta["geometry"]!=sha(reference(meta["seed"])[0])
            or meta["fit_digest"]!=sha(Path(meta["fit"])/"completed.json")
            or set(d["updates"])!=set(ARMS) or len(set(d["updates"].values()))!=1
            or min(d["updates"].values())<=0 or np.any(d["zero_max"])
            or any(not (np.array(d["statistics"][k])[:,1:]>0).all() for k in ARMS)):
        raise ValueError("Training provenance or gate activity changed")
    return meta


def gates(root,seed,device):
    v=_load(root/"gates.pt")
    if v["format"]!="inner-v1" or v["seed"]!=seed or tuple(v["arms"])!=ARMS:
        raise ValueError("Wrong gate weights")
    result={}
    for arm in (*ARMS,*CUT):
        g=Gate().requires_grad_(False).eval()
        g.load_state_dict(v["arms"][arm if arm in ARMS else "joint"],strict=True)
        if arm in CUT:
            start=4 if arm=="no_sum" else 6
            for layer in g.layers:
                for i in (start,start+8):
                    layer.weight[:,i:i+2].zero_()
        result[arm]=g.to(device)
    return result


def load(root,device):
    meta=verify(root)
    s=meta["seed"]
    parent=Path(verify_transport(Path(meta["fit"]))["parent"])
    net,state=neighbor_live.load(parent,s,device)
    return net,state,gates(root,s,device)


def direct(net,images,fields,gate):
    """Use the unmodified full forward, replacing only Context output via a hook."""
    hooks=[]
    try:
        for j,block in enumerate(net.model[-1].adapters):
            if j in fields:
                def apply(module,args,out,j=j):
                    return gate(j,out,channels(fields[j],"joint"))
                hooks.append(block.ctx.register_forward_hook(apply))
        with torch.autocast(images.device.type,enabled=images.is_cuda):
            return net(images)
    finally:
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def intervention(net,gates0,images,arms,validate):
    state,hooks=capture(net)
    def keep(module,args,out):
        state["result"]=out
    hooks.append(net.model[-1].register_forward_hook(keep))
    for j,block in enumerate(net.model[-1].adapters):
        def saved(module,args,out,j=j):
            state[j,"adapter"]=out
            state[j,"dtype"]=out.dtype
        hooks.append(block.register_forward_hook(saved))
    try:
        rows,off,u=extract(net,images)
    finally:
        for hook in hooks:
            hook.remove()
    tuned,raw=state["result"]
    sizes=np.diff(off).tolist()
    r=torch.as_tensor(rows,device=images.device)
    parts=r.split(sizes)
    profiles,votes=neighbor_live.measure(images,parts,tuned,raw)
    image=torch.as_tensor(np.repeat(np.arange(len(sizes)),sizes),device=images.device)
    need={k for k in arms if k in gates0}
    if any(k in EXTRA for k in arms) or validate:
        need.add("joint")
    head=net.model[-1]
    out={k:r.new_zeros(len(r),4) for k in need}
    fields={}
    for j in (0,1):
        info=level(head,state,raw,j,r,image,validate)
        if info is None:
            continue
        ids=info[0]
        if not check_coords(r[ids],image[ids],tuned):
            raise ValueError("Candidate or anchor changed")
        for key in sorted(need):
            out[key][ids]=displacement(head,state,j,info,gates0[key],key if key in ARMS else "joint")
        if validate:
            fields[j]=info
    if validate:
        y,altered=direct(net,images,{j:v[2] for j,v in fields.items()},gates0["joint"])
        if not torch.equal(y[:,4:],tuned[:,4:]) or not torch.equal(raw[2],altered[2]):
            raise ValueError("Direct path changed classification or P5")
        for j,(ids,pos,_,_,orig) in fields.items():
            actual=distance(gather(altered[j][:,:64],pos))-orig
            delta=actual*actual.new_tensor([-1.,-1.,1.,1.])*(8<<j)
            if not torch.equal(delta,out["joint"][ids]):
                raise ValueError("Context hook and frozen suffix disagree")
    return rows,off,u,profiles,votes,{k:v.cpu().numpy() for k,v in out.items()}


@torch.inference_mode()
def predict(net,state,gates0,images,arms=("joint",),validate=False):
    if not arms or len(set(arms))!=len(arms) or not set(arms)<=set(LIVE):
        raise ValueError("Expected known distinct arms")
    if (images.ndim!=4 or not len(images) or images.shape[1:]!=(3,1024,1024) or images.dtype!=torch.float32
            or not torch.isfinite(images).all() or images.min()<0 or images.max()>1):
        raise ValueError("Expected normalized BCHW 1024 RGB float32 images")
    r,o,u,profiles,fields,out=intervention(net,gates0,images,arms,validate)
    ax,ph=state
    axis=axis_model.predict(r,profiles,u,ax,("image",))
    old=phase_model.predict(r,profiles,u,ph,("contrast",))
    prior=prior_shift(r,old,axis)
    weighted=prior+.5*neighbor_live.average(r,fields)
    size=scale(r[:,6:10].astype(float))
    ij=pairs(r,o)
    result={}
    for k in arms:
        step=(prior if k in ("prior","joint_novote") else weighted).copy()
        if k not in OFF:
            change=out["joint" if k in EXTRA else k]/size
            if k in ("lr","tb"):
                a=int(k=="tb")
                step[:,a::2]+=change[:,a::2]
            else:
                step+=change
        pred,_=phase_model.refine(r,o,dict(single=step),"single",{2:0.,7:0.},ij)
        result[k]=list(torch.from_numpy(pred).to(images.device).split(np.diff(o).tolist()))
    return result


@torch.inference_mode()
def run(a):
    deadline=time.monotonic()+60*a.minutes
    manifest,val,device,_=setup(a)
    meta=verify(a.fit)
    _,keys,_=partitions(manifest["train"])
    if meta["seed"]!=a.seed or key_hash([keys[i] for i in subset(len(keys))])!=meta["training_sha"]:
        raise ValueError("Different seed or training selection")
    ref=read(a.study,"report.json")
    if (ref["fit_sha"]!=meta["fit_digest"] or sha(a.study/"report.json")!=read(a.study,"completed.json")["report.json"]
            or sha(Path(__file__).with_name("transport_eval.py"))!=ref["source"]):
        raise ValueError("Different spatial control")
    net,state,models=load(a.fit,device)
    folder=new_run(f"inner-live-s{a.seed}",a,val)
    meters={k:Meter(net,folder,device) for k in LIVE}
    total=0
    checked=0
    for j,batch in enumerate(val):
        if time.monotonic()>=deadline or (folder/"STOP").exists():
            raise RuntimeError("Stopped at batch boundary")
        batch=meters["weighted"].v.preprocess(batch)
        validate=j%200==0 or j==len(val)-1
        result=predict(net,state,models,batch["img"],LIVE,validate)
        checked+=int(validate)
        for key,pred in result.items():
            meter=meters[key]
            meter.v.update_metrics(pred,batch)
            meter.rows.append(torch.cat(pred).cpu())
            meter.sizes.extend(map(len,pred))
        total+=len(result["weighted"])
        if not j or not (j+1)%100:
            print("val",total,"sec",round(time.monotonic()+60*a.minutes-deadline,1),flush=True)
    archives={}
    for key,v in meters.items():
        v.save(folder,key)
        for ext in ("json","npz"):
            archives[key+"."+ext]=sha(folder/(key+"."+ext))
        if key in OFF:
            filename=f"{key}-{a.seed}.npz"
            if sha(a.study/filename)!=ref["archives"][filename]:
                raise ValueError("Stale control")
            with np.load(a.study/filename,allow_pickle=False) as old,np.load(folder/(key+".npz"),allow_pickle=False) as new:
                if any(not np.array_equal(old[n],new[n]) for n in ("rows","tp","gt","offsets")):
                    raise ValueError("Paired reference differs: "+key)
    record(folder/"completed.json",dict(archives=archives,run=sha(folder/"run.json"),seed=a.seed,images=total,
            source=sha(Path(__file__)),fit=sha(a.fit/"completed.json"),study=sha(a.study/"report.json"),
            direct_checked_batches=checked))
    print("verified",len(archives)//2,"arms",total,"images",checked,"direct checks",flush=True)


def main():
    p=parser(__doc__)
    p.add_argument("--fit",type=Path,required=True)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=40)
    a=check(p,p.parse_args())
    if a.seed not in range(3) or a.batch!=4 or a.size!=1024 or a.val_limit or a.fp32 or a.device!="cuda" or a.minutes>60:
        p.error("Use seed 0-2, CUDA 1024 AMP batch 4, <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            run(a)
    except (ValueError,TypeError,KeyError,IndexError,RuntimeError,OSError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
