"""Follow-up: enforce signed mirror equivariance on residual box updates."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .edge_report import ORDERS,checked_cache
from .module_report import compare,sha
from .run import record,positive
from .task_features import ROOT,HEAD,GRID,AUDIT
from .task_eval import Matcher,pairs,predict_rows
from .task_fit import (CHOICES,design,fit_extra,extra_features,optimum,quality_gain,
                       fit_base,base_predict,samples)
from .task_study import pack,unpack,check_inputs,dataset,scores

ARMS={"mirror":"task","mirror_half":"half","mirror_neutral":"neutral","mirror_quality":"quality"}


def reflect(x,z,e,axis):
    i=np.arange(GRID**2).reshape(GRID,GRID)
    signs=np.ones(4)
    perm=np.arange(4)
    if axis&1:
        i=i[:,::-1]
        perm[[0,2]]=perm[[2,0]]
        signs[[0,2]]=-1
    if axis&2:
        i=i[::-1,:]
        perm[[1,3]]=perm[[3,1]]
        signs[[1,3]]=-1
    cols=i.ravel()
    xx=np.column_stack([x[:,:4],x[:,4+perm]*signs,x[:,8+cols],x[:,8+GRID**2+cols]])
    return xx,z[:,cols],e[:,perm]*signs


def symmetric(x,z,e,w):
    inputs=[reflect(x,z,e,g) for g in range(4)]
    return fit_extra(*(np.concatenate(t) for t in zip(*inputs,strict=True)),np.tile(w,4),True)


def estimate(data,folds,reference,old):
    rows,y,w,g,truth,ix=samples(data,folds)
    if any(not np.array_equal(a,old[k]) for a,k in ((y,"target"),(w,"weight"),(ix,"selected"),(g,"fold"))):
        raise ValueError("Changed training samples")
    x,z=design(rows)
    ids=rows[:,5]
    errors=y-old["base"]
    models=dict(base=reference["base"],models={},plan={})
    d={k:np.zeros_like(y) for k in z}
    error=0.
    for fold in (0,1,2,3,-1):
        train=g!=fold
        test=g==fold
        base,fit=fit_base(x[train],y[train],w[train],ids[train])
        if not np.allclose(base_predict(base,x[test],ids[test]),old["base"][test],rtol=0,atol=1e-12):
            raise ValueError("Different OOF baseline")
        residual=y[train]-fit
        for k in HEAD:
            u=ids[train]==k
            v=test&(ids==k)
            for name,h in z.items():
                extra=symmetric(x[train][u],h[train][u],residual[u],w[train][u])
                if fold!=-1:
                    d[name][v]=extra_features(extra,x[v],h[v])@extra["beta"]
                    continue
                models["models"].setdefault("class_"+name,{})[k]=extra
                a=x[train][u][:30]
                b=h[train][u][:30]
                t=extra_features(extra,a,b)@extra["beta"]
                for j in (1,2,3):
                    tx,tz,te=reflect(a,b,t,j)
                    error=max(error,float(abs(extra_features(extra,tx,tz)@extra["beta"]-te).max()))
    if error>1e-9:
        raise ValueError("Mirror test failed")
    for k in HEAD:
        v=ids==k
        model=models["plan"][k]={}
        loss={q:optimum(errors[v],d[q][v],w[v]) for q in z}
        quality={q:quality_gain(rows[v,6:10],truth[v],old["base"][v],d[q][v],w[v]) for q in CHOICES}
        for arm in ARMS.values():
            metric=quality if arm=="quality" else loss
            options=[arm] if arm in ("neutral","half") else CHOICES
            name=max(options,key=lambda q:metric[q][1])
            model[arm]=dict(key="class_"+name,gain=metric[name][0],improvement=metric[name][1])
    return models,d,error


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Use at most 60 minutes")
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            run(a.study,time.monotonic()+60*a.minutes)
    except (ValueError,RuntimeError,IndexError,KeyError,OSError,TypeError) as e:
        p.error(str(e))


def run(source,deadline):
    if read(source,"completed.json")["report.json"]!=sha(source/"report.json"):
        raise ValueError("Changed original study")
    previous=read(source,"report.json")
    paths,folds=check_inputs([Path(v) for v in previous["inputs"].values()])
    root=ROOT/"outputs/wrist39"/f"task-mirror-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    result=dict(source=source,source_sha=sha(source/"report.json"),code=sha(Path(__file__)),
                training={},diagnostics={},scores={},evidence={})
    def check():
        if (root/"STOP").exists() or time.monotonic()>deadline:
            raise RuntimeError("Interrupted at stage boundary")
    for seed,f in sorted(paths.items()):
        check()
        for file in (f"model-{seed}.json",f"oof-{seed}.npz"):
            if previous["archives"][file]!=sha(source/file):
                raise ValueError("Changed base predictions")
        original=read(source,f"model-{seed}.json")
        with np.load(source/f"oof-{seed}.npz",allow_pickle=False) as old:
            model,d,err=estimate(dataset(f,"train"),folds,unpack(original["model"]),dict(old))
        result["training"][seed]=dict(choices=model["plan"],max_error=err)
        original["model"]=pack(model)
        original["format"]="wrist39-mirror-v1"
        record(root/f"model-{seed}.json",original)
        np.savez_compressed(root/f"oof-{seed}.npz",**d)
        print("fit",seed,err,flush=True)
    fixed,_=checked_cache(AUDIT,"baseline")
    for seed,f in sorted(paths.items()):
        check()
        model=unpack(read(root,f"model-{seed}.json")["model"])
        val=dataset(f,"val")
        match=Matcher(val)
        ij=pairs(val["rows"],val["offsets"])
        for name,arm in ARMS.items():
            pred,diag=predict_rows(val["rows"],val["offsets"],model,arm,ij)
            raw,hits=match.score(pred)
            result["scores"].setdefault(name,{})[seed]=scores(pred,hits,raw,fixed)
            result["diagnostics"].setdefault(name,{})[seed]=diag
            result["evidence"].setdefault(name,{})[seed]=raw["details"]
            np.savez_compressed(root/f"{name}-{seed}.npz",rows=pred,tp=hits,gt=match.gt,offsets=val["offsets"])
    groups={**{k:{int(i):v for i,v in r.items()} for k,r in previous["scores"].items()},**result["scores"]}
    trials=[(k,"single") for k in ARMS]+[("mirror",b) for b in ("geometry","task","mirror_half","mirror_neutral","baseline")]
    result["comparisons"]={}
    lines=["# Mirror follow-up","","Paired mAP50-95, percentage points. Exploratory.",
           "","| Comparison | Order | Mean | Sample SD | Wins | Seed 0 | Seed 1 | Seed 2 |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name,ref in trials:
        key=name+"_minus_"+ref
        for o in ORDERS:
            d=compare({s:v[o] for s,v in groups[name].items()},{s:v[o] for s,v in groups[ref].items()})
            result["comparisons"].setdefault(key,{})[o]=d
            v=d["map50_95"]
            row=[key,o,f"{v['mean_pp']:+.6f}",f"{v['sd_pp']:.6f}",str(v["wins"]),
                 *[f"{q:+.6f}" for q in v["by_seed_pp"].values()]]
            lines.append("| "+" | ".join(row)+" |")
    result["archives"]={f.name:sha(f) for f in sorted(root.iterdir())}
    record(root/"report.json",result)
    (root/"table.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    record(root/"completed.json",{k:sha(root/k) for k in ("report.json","table.md")})


if __name__=="__main__":
    main()
