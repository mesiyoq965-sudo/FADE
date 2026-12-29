"""Compare the two predeclared matched-gain hypotheses without consulting validation."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .data import ROOT,read_manifest
from .edge_report import ORDERS
from .localize import read_local
from .model import _load
from .module_report import sha,compare
from .patch_curve_eval import ORIGINS,checked,patient_impact
from .patch_curves import SPLITS,choose,EPOCHS
from .patch_eval import offsets
from .patch_features import selection
from .patch_lag import ARMS,POLICIES,version,infer
from .patch_train import BS,source
from .phase_eval import verify_locked
from .phase_model import refine
from .run import positive,record
from .task_eval import Matcher,pairs
from .task_features import TAIL,reference,partitions
from .task_fit import scale
from .task_study import scores

BASE=("single","contrast","weighted","voted")
CONTROLS={"joint":("separate","self","amplitude"),"lag":tuple(k for k in ARMS if k!="lag")}
KEYS=("map50_95","fracture")


def curves(fit,meta):
    groups={name:[] for name in SPLITS}
    selected=[]
    above=[]
    for f in range(4):
        fold=meta["folds"][str(f)]
        with np.load(fit/f"curves-{f}.npz",allow_pickle=False) as z:
            rule=choose(z["select"][:,:,:,0])
            if rule!=fold["selection"]:
                raise ValueError("Selection mismatch")
            for name,items in groups.items():
                x=z[name]
                if (not np.isfinite(x).all() or x.mean(0).tolist()!=fold["means"][name]
                        or len(x)!=fold["patients"][name]):
                    raise ValueError("Curve mismatch")
                items.append(x)
        selected.append(rule["epoch"])
        above.append(rule["above_one_se"])
    out={}
    for j,k in enumerate(ARMS):
        train={}
        for n,t in groups.items():
            m=np.concatenate(t)[:,:,j].mean(0)
            train[n]=dict(delta=(m-m[0]).tolist(),late=[float((a[:,-1,j,0]-a[:,2,j,0]).mean()) for a in t])
        out[k]=dict(curves=train,chosen=np.array(selected)[:,j].tolist(),above=int(np.array(above)[:,j].sum()),
            divergence=sum(v<0<w for v,w in zip(train["fit"]["late"],train["outer"]["late"],strict=True)))
    return out


@torch.inference_mode()
def evaluate(a):
    deadline=time.monotonic()+a.minutes*60
    fit=a.fit
    meta=checked(fit)
    s=meta["seed"]
    cache=Path(meta["args"]["cache"])
    if (s not in range(3) or meta["code"]!=version() or meta["arms"]!=list(ARMS)
            or meta["epochs"]!=list(EPOCHS) or meta["policies"]!=list(POLICIES)
            or meta["cache"]!=sha(cache/"completed.json")):
        raise ValueError("Wrong cache, code or policy")
    root=ROOT/"outputs/wrist39"/f"lag-study-s{s}-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    def stop():
        if time.monotonic()>=deadline or (root/"STOP").exists():
            raise RuntimeError("Stopped at trial boundary")
    result=dict(seed=s,source=sha(Path(__file__)),fit=fit,fit_sha=sha(fit/"completed.json"),
                learning=curves(fit,meta),runs={},probes=0)
    data,target,folds,_,anchor,coord=source(cache,s)
    r,o=data["rows"],data["offsets"]
    size=scale(r[:,6:10].astype(float))
    _,keys,_=partitions(read_manifest()["train"])
    _,people=np.unique([k.split("_")[0] for k in keys],return_inverse=True)
    patients=np.repeat(people,np.diff(o))
    with np.load(fit/"oof.npz",allow_pickle=False) as z:
        delta=z["delta"]
        if (not np.array_equal(z["folds"],folds) or delta.shape!=(len(POLICIES),len(ARMS),len(r),4)
                or not np.isfinite(delta).all()):
            raise ValueError("Different patients or missing predictions")
    with np.load(Path(read(cache,"inputs.json")["fit"])/f"oof-{s}.npz",allow_pickle=False) as z:
        coord["voted"]=.5*z["weighted"]
    head=read_local(reference(s)[0]).eval().requires_grad_(False).to("cuda").model[-1]
    for f in range(4):
        gates=_load(fit/f"gates-{f}.pt")
        picked=meta["folds"][str(f)]["selection"]["epoch"]
        for j in (0,1):
            ids=selection(r,j)
            loc=np.flatnonzero(folds[ids]==f)
            arr=np.load(cache/f"p{j+3}.npy",mmap_mode="r",allow_pickle=False)
            for rows in (loc[:BS],loc[(len(loc)-1)//BS*BS:]):
                ix=ids[rows]
                restored=infer(head,j,arr,rows,scale(r[ix,6:10]),gates[j],picked,"cuda",stop)
                if not np.array_equal(restored,delta[:,:,ix]):
                    raise ValueError("Restored gate mismatch")
                result["probes"]+=1
    ij=pairs(r,o)
    matcher=Matcher(data)
    fixed,tp0=matcher.score(r[:,:6].copy())
    locked=np.isin(r[:,5],(*TAIL,4))|(r[:,10]==5)
    archive={}
    def measure(key,shift):
        stop()
        pred,info=refine(r,o,dict(single=shift),"single",{2:0.,7:0.},ij)
        if not np.array_equal(pred[locked],r[locked,:6]) or not np.array_equal(pred[:,4:],r[:,4:6]):
            raise ValueError("Moved protected predictions or scores")
        raw,hits=matcher.score(pred)
        verify_locked(r,raw,fixed,hits,tp0)
        result["runs"][key]=dict(scores=scores(pred,hits,raw,fixed),trace=info)
        archive[key]=np.packbits(hits,axis=0)
        return pred,hits
    bases={k:measure(k,coord[k]) for k in BASE}
    if not np.array_equal(bases["voted"][0],anchor):
        raise ValueError("Changes in vote origin")
    for k in ORIGINS:
        b,h=bases[k]
        for i,p in enumerate(POLICIES):
            for j,name in enumerate(ARMS):
                label=f"{k}_{p}_{name}"
                pred,hits=measure(label,coord[k]+delta[i,j]/size)
                result["runs"][label].update(diagnostics=offsets(r,target,b,pred),
                                             patients=patient_impact(hits,h,r,patients))
            print("scored",s,k,p,flush=True)
    np.savez_compressed(root/"matches.npz",**archive,length=len(r))
    record(root/"report.json",result)
    record(root/"completed.json",{n:sha(root/n) for n in ("matches.npz","report.json")})
    print("complete",s,"probes",result["probes"],flush=True)


def review(scores):
    out={}
    for k in ORIGINS:
        for p in POLICIES:
            for head,controls in CONTROLS.items():
                name=f"{k}_{p}_{head}"
                refs=[*BASE,*(f"{k}_{p}_{t}" for t in controls)]
                pairs0={ref:{order:compare({s:v[order] for s,v in scores[name].items()},
                      {s:v[order] for s,v in scores[ref].items()}) for order in ORDERS} for ref in refs}
                losses=[(ref,o,m) for ref in refs for o in ORDERS for m in KEYS if pairs0[ref][o][m]["wins"]!=3]
                out[name]=dict(eligible=not losses,misses=losses,pairs=pairs0)
    return out


def table(d):
    lines=["# Matched-gain calibration screen","",
           "Training patients only. Means in percent, differences in percentage points.",
           "","|Head|Fitted loss 8|Outer loss 8|8 selected /12|Divergence /12|",
           "|---|---:|---:|---:|---:|"]
    for name in ARMS:
        rows=[v[name] for v in d["learning"].values()]
        vals=[np.mean([v["curves"][k]["delta"][-1][0] for v in rows])*1e6 for k in ("fit","outer")]
        lines.append(f"|{name}|{vals[0]:+.3f}|{vals[1]:+.3f}|{sum(v['chosen'].count(8) for v in rows)}|"
                     f"{sum(v['divergence'] for v in rows)}|")
    lines+=["","Loss changes in millionths against the frozen origin. Divergence counts fit down and outer up from 2 to 8.",
            "","|Origin / arm|mAP|Fracture|Text|Tail|Periosteal|mAP diff|SD|Wins|Fracture diff|SD|Wins|LR|TB|",
            "|---|"+"---:|"*13]
    for name,vals in d["scores"].items():
        row=[name,*[f"{100*np.mean([v['original'][k] for v in vals.values()]):.6f}" for k in
                    (*KEYS,"text","tail_macro","periosteal_reaction")]]
        if name in BASE:
            row+=["-"]*8
        else:
            ref=d["scores"][name.split("_")[0]]
            for k in KEYS:
                v=np.array([100*(t["original"][k]-ref[s]["original"][k]) for s,t in vals.items()])
                row.extend([f"{v.mean():+.6f}",f"{v.std(ddof=1):.6f}",str((v>0).sum())])
            for axis in ("lr","tb"):
                row.append(f"{100*np.mean([z[name][axis]['balanced'] for z in d['direction'].values()]):.4f}")
        lines.append("|"+"|".join(row)+"|")
    return "\n".join(lines)+"\n"


def combine(a):
    d=dict(source=sha(Path(__file__)),runs={},learning={},scores={},direction={},hashes={})
    for path in a.studies:
        src=checked(path)
        s=src["seed"]
        fit=Path(src["fit"])
        if (s in d["runs"] or src["source"]!=d["source"] or src["fit_sha"]!=sha(fit/"completed.json")
                or checked(fit)["code"]!=version() or src["probes"]!=16):
            raise ValueError("Repeated seed or mismatched training run")
        d["runs"][s]=path
        d["hashes"][s]=sha(path/"completed.json")
        d["learning"][s]=src["learning"]
        d["direction"][s]={}
        for k,v in src["runs"].items():
            d["scores"].setdefault(k,{})[s]=v["scores"]
            if k not in BASE:
                d["direction"][s][k]=v["diagnostics"]["axis"]["2"]
    if set(d["runs"])!={0,1,2}:
        raise ValueError("Missing paired geometry seeds")
    d["checks"]=review(d["scores"])
    root=ROOT/"outputs/wrist39"/f"lag-report-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    record(root/"report.json",d)
    (root/"table.md").write_text(table(d),encoding="utf8")
    record(root/"completed.json",{n:sha(root/n) for n in ("report.json","table.md")})
    print("pass",{name:t["eligible"] for name,t in d["checks"].items()},flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit",type=Path)
    group.add_argument("--studies",nargs=3,type=Path)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if a.minutes>60 or (a.studies and len(set(a.studies))!=3) or (a.fit and not torch.cuda.is_available()):
        p.error("Expected distinct studies or a CUDA fit, <=60 minutes")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    try:
        with threadpool_limits(limits=2):
            evaluate(a) if a.fit else combine(a)
    except (RuntimeError,OSError,KeyError,TypeError,ValueError,IndexError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
