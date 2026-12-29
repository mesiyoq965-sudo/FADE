"""Exploratory bounded contrast displacement verified by a second edge estimate."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .data import ROOT,NAMES
from .edge_report import ORDERS,checked_cache
from .module_report import compare,sha
from .phase_eval import verify,verify_locked
from .phase_model import ACTIVE,FIXED,refine,diagnostic
from .rank_eval import table
from .run import positive,record
from .tail_audit import ordered_ap
from .task_eval import Matcher,pairs
from .task_features import AUDIT
from .task_study import dataset,scores

VERIFY=("joint","neutral","separate","image","no_contrast")
ARMS=("single","contrast","constant",*VERIFY)


def trust(c,v):
    if (v.shape!=c.shape or c.ndim!=2 or c.shape[1]!=4 or
            not np.isfinite(c).all() or not np.isfinite(v).all()):
        raise ValueError("Expected matching N x 4 displacement arrays")
    disagreement=(v-c)**2/(v*v+c*c+1.e-12)
    return 1./(1.+disagreement)


def constant(rows,out):
    result={}
    for k in ACTIVE:
        keep=(rows[:,5]==k)&(rows[:,10]<5)
        c=out["contrast"][keep]
        gate=trust(c,out["joint"][keep])
        norm=float(np.linalg.norm(c))
        if not len(c) or norm==0.:
            raise ValueError("Missing training displacement")
        result[str(k)]=float(np.linalg.norm(c*gate)/norm)
    return result


def apply(rows,off,out,arm,ratios,ij):
    if arm not in ARMS:
        raise ValueError("Invalid verifier")
    c=out["contrast"]
    if arm=="constant":
        gate=np.ones_like(c)
        for k in ACTIVE:
            gate[rows[:,5]==k]=ratios[str(k)]
    elif arm in VERIFY:
        gate=trust(c,out[arm])
    else:
        gate=np.ones_like(c)
    params=dict(single=out["single"],contrast=gate*c)
    pred,diag=refine(rows,off,params,"single" if arm=="single" else "contrast",
                     {k:FIXED for k in ACTIVE},ij)
    stats={}
    for k in ACTIVE:
        j=(rows[:,5]==k)&(rows[:,10]<5)
        if j.any():
            stats[k]=dict(mean=float(gate[j].mean()),sd=float(gate[j].std()),
                      size=float(np.linalg.norm((gate*c)[j])),n=int(j.sum()))
    diag["gate"]=stats
    return pred,diag


def training(folder,dirs,s,check):
    data=dataset(dirs[s],"train")
    rows,off=data["rows"],data["offsets"]
    with np.load(folder/f"oof-{s}.npz",allow_pickle=False) as z:
        out=dict(z)
    ratios=constant(rows,out)
    ij=pairs(rows,off)
    matcher=Matcher(data)
    result={}
    for arm in ARMS:
        check()
        pred,diag=apply(rows,off,out,arm,ratios,ij)
        if arm=="single":
            single=pred
        ap=ordered_ap(pred,matcher.match(pred),matcher.gt,True)
        result[arm]=dict(ap={k:ap[NAMES[k]] for k in ACTIVE},gate=diag["gate"],
                         sides=diagnostic(rows,out,single,pred))
    return ratios,result


def run(study,deadline):
    if read(study,"completed.json")["report.json"]!=sha(study/"report.json"):
        raise ValueError("Changed main report")
    orig=read(study,"report.json")
    folder=Path(orig["fit"])
    if (orig["fit_sha"]!=sha(folder/"completed.json") or
            orig["source"]!=sha(Path(__file__).with_name("phase_eval.py"))):
        raise ValueError("Changed replay source or fit")
    meta,_=verify(folder)
    dirs={int(k):Path(v) for k,v in read(Path(meta["rank_fit"]),"inputs.json")["features"].items()}
    root=ROOT/"outputs/wrist39"/f"phase-gate-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    def check():
        if time.monotonic()>=deadline or (root/"STOP").exists():
            raise RuntimeError("Stopped between verifier arms")
    fixed,_=checked_cache(AUDIT,"baseline")
    result=dict(study=study,digest=sha(study/"report.json"),scores={},archives={},details={},
                diagnostics={},source=sha(Path(__file__)),training={},ratios={})
    for s in range(3):
        ratios,train=training(folder,dirs,s,check)
        result["training"][s]=train
        result["ratios"][s]=ratios
        print("training",s,ratios,flush=True)
    record(root/"training.json",dict(training=result["training"],ratios=result["ratios"]))
    for s in range(3):
        data=dataset(dirs[s],"val")
        rows,off=data["rows"],data["offsets"]
        matcher=Matcher(data)
        raw,h0=matcher.score(rows[:,:6].copy())
        if raw!=fixed:
            raise ValueError("Different baseline")
        ij=pairs(rows,off)
        name=f"diagnostic-{s}.npz"
        if sha(study/name)!=orig["archives"][name]:
            raise ValueError("Different side predictions")
        with np.load(study/name,allow_pickle=False) as z:
            out=dict(z)
        for arm in ARMS:
            check()
            pred,diag=apply(rows,off,out,arm,result["ratios"][s],ij)
            if arm=="single":
                single=pred
            raw,hits=matcher.score(pred)
            verify_locked(rows,raw,fixed,hits,h0)
            if arm in ("contrast","single"):
                ref=("fixed_contrast" if arm=="contrast" else "single")+f"-{s}.npz"
                if sha(study/ref)!=orig["archives"][ref]:
                    raise ValueError("Stale paired baseline")
                with np.load(study/ref,allow_pickle=False) as z:
                    if not np.array_equal(z["rows"],pred) or not np.array_equal(z["tp"],hits):
                        raise ValueError("Different paired baseline")
            diag["sides"]=diagnostic(rows,out,single,pred)
            diag["moved_from_single"]={k:int(((pred[:,:4]!=single[:,:4]).any(1)&(rows[:,5]==k)).sum())
                                       for k in ACTIVE}
            result["scores"].setdefault(arm,{})[s]=scores(pred,hits,raw,fixed)
            result["details"].setdefault(arm,{})[s]=raw["details"]
            result["diagnostics"].setdefault(arm,{})[s]=diag
            name=f"{arm}-{s}.npz"
            np.savez_compressed(root/name,rows=pred,tp=hits,gt=matcher.gt,offsets=off)
            result["archives"][name]=sha(root/name)
            print(s,arm,result["scores"][arm][s]["original"]["map50_95"],flush=True)
    g=result["scores"]
    tests=[(a,"single") for a in ARMS[1:]]+[("joint",a) for a in ARMS[1:] if a!="joint"]
    result["comparisons"]={a+"_minus_"+b:{o:compare({s:v[o] for s,v in g[a].items()},
             {s:v[o] for s,v in g[b].items()}) for o in ORDERS} for a,b in tests}
    result["beats"]={a:all(result["comparisons"]["joint_minus_"+a][o]["map50_95"]["wins"]==3
                           for o in ORDERS) for a in ARMS if a!="joint"}
    record(root/"report.json",result)
    text=table(dict(result,plan={})).split("Selection from patient")[0].replace(
            "Rank and distribution study","Exploratory bounded contrast study")
    (root/"table.md").write_text(text,encoding="utf8")
    record(root/"completed.json",{n:sha(root/n) for n in ("report.json","table.md","training.json")})
    print("beats",result["beats"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--study",required=True,type=Path)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if a.minutes>60:
        p.error("Expected <=60 minutes")
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            run(a.study,time.monotonic()+60*a.minutes)
    except (KeyError,TypeError,ValueError,RuntimeError,IndexError,OSError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
