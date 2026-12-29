"""Check both numerical paths and measure exact axis interventions against all trained controls."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .axis_train import direction
from .compare import read
from .data import ROOT
from .edge_report import ORDERS,checked_cache
from .inner_model import ARMS
from .inner_study import isolate,changes,source
from .inner_precise import PROBES
from .module_report import sha,compare
from .phase_eval import verify_locked
from .run import positive,record
from .task_eval import Matcher,pairs
from .task_features import AUDIT,TAIL
from .task_study import dataset,scores
from .transport_eval import directories
from .transport_train import verify

PREC=("amp","fp32")
AXES=("full","lr","tb")


def label(precision,axis,arm):
    return f"{precision}_{axis}_{arm}"


def checked(folder):
    checks=read(folder,"completed.json")
    if "report.json" not in checks or any(sha(folder/k)!=v for k,v in checks.items()):
        raise ValueError("Incomplete or changed precision run")
    return read(folder,"report.json")


def locate(roots,study):
    paths={}
    for folder in roots:
        d=checked(folder)
        s=d["seed"]
        run=study["runs"][str(s)]
        if (s in paths or d["live"]!=run["run"] or d["fit"]!=run["training"] or
                d["source"]!=source("inner_precise.py") or d["order"]!=list(PROBES)):
            raise ValueError("Different numerical intervention or seed")
        paths[s]=folder
    if set(paths)!={0,1,2}:
        raise ValueError("Missing precision runs")
    return paths


def review(d):
    g=d["scores"]
    tests=[]
    for prec in PREC:
        for axis in AXES:
            x=label(prec,axis,"joint")
            tests.append((x,"weighted"))
            for arm in ARMS[1:]:
                k=label(prec,axis,arm)
                tests.extend(((x,k),(k,"weighted")))
    tests.extend((label("fp32",axis,"joint"),label("amp",axis,"joint")) for axis in AXES)
    d["comparisons"]={x+"_minus_"+y:{o:compare({s:v[o] for s,v in g[x].items()},
                        {s:v[o] for s,v in g[y].items()}) for o in ORDERS} for x,y in tests}
    d["precision_pass"]=all(d["comparisons"]["fp32_full_joint_minus_"+y][o][key]["wins"]==3
                for y in ["weighted",*(label("fp32","full",k) for k in ARMS[1:])]
                for o in ORDERS for key in ("map50_95","fracture"))


def table(d):
    lines=["# Fixed-coordinate interventions","",
        "AP50-95 in percent. Differences in percentage points from weighted. Wins over three seeds.","",
        "|Setting|mAP|Fracture|Text|mAP diff|Fracture diff|Text diff|mAP wins|Fracture wins|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,v in d["scores"].items():
        keys=("map50_95","fracture","text")
        t=[np.mean([w["original"][a] for w in v.values()])*100 for a in keys]
        row=[k,*[f"{a:.6f}" for a in t]]
        if k!="weighted":
            q=d["comparisons"][k+"_minus_weighted"]["original"]
            row.extend([f"{q[a]['mean_pp']:+.6f}" for a in keys])
            row.extend(str(q[a]["wins"]) for a in keys[:2])
        else:
            row+=["-"]*5
        lines.append("|"+"|".join(row)+"|")
    return "\n".join(lines)+"\n"


def run(a):
    deadline=time.monotonic()+a.minutes*60
    study=checked(a.study)
    if study["source"]!=source("inner_study.py"):
        raise ValueError("Changed attribution code")
    fit=Path(study["fit"])
    base=Path(study["study"])
    if sha(fit/"completed.json")!=study["fit_sha"] or sha(base/"report.json")!=study["study_sha"]:
        raise ValueError("Different underlying geometry")
    paths=locate(a.precise,study)
    dirs,_,_,_=directories(verify(fit))
    fixed,_=checked_cache(AUDIT,"baseline")
    with np.load(AUDIT/"baseline.npz",allow_pickle=False) as z:
        original=dict(z)
    root=ROOT/"outputs/wrist39"/f"inner-attribution-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    d=dict(source=sha(Path(__file__)),fit=fit,fit_sha=study["fit_sha"],study=a.study,study_sha=sha(a.study/"report.json"),
           precise=paths,precise_sha={s:sha(p/"completed.json") for s,p in paths.items()},scores={},archives={},diag={})
    for s in range(3):
        data=dataset(dirs[s],"val")
        r,o=data["rows"],data["offsets"]
        lock=np.isin(r[:,5],(*TAIL,4))|(r[:,10]==5)
        path=base/f"diagnostic-{s}.npz"
        if sha(path)!=read(base,"report.json")["archives"][path.name]:
            raise ValueError("Different positive set")
        with np.load(path,allow_pickle=False) as z:
            target=dict(ix=z["ix"],truth=z["truth"])
        ij=pairs(r,o)
        matcher=Matcher(data)
        metrics=read(paths[s],"report.json")["metrics"]
        def original_path(arm):
            entry=study["archives"][f"{arm}-{s}.npz"]
            file=Path(entry["path"])
            if sha(file)!=entry["digest"]:
                raise ValueError("Different live archive")
            return file
        def save(k,pred,hits=None):
            if time.monotonic()>=deadline or (root/"STOP").exists():
                raise RuntimeError("Stopped at intervention boundary")
            if (not np.array_equal(pred[lock],original["rows"][lock]) or
                    not np.array_equal(pred[:,4:],original["rows"][:,4:])):
                raise ValueError("Protected proposal changed")
            raw,t=matcher.score(pred)
            if hits is not None and not np.array_equal(t,hits):
                raise ValueError("Stored TP changed")
            verify_locked(r,raw,fixed,t,original["tp"])
            scores0=scores(pred,t,raw,fixed)
            d["scores"].setdefault(k,{})[s]=scores0
            name=f"{k}-{s}.npz"
            np.savez_compressed(root/name,rows=pred,tp=t,gt=matcher.gt,offsets=o)
            d["archives"][name]=dict(path=(root/name).resolve(),digest=sha(root/name))
            return t,scores0
        with np.load(original_path("weighted"),allow_pickle=False) as z:
            start=z["rows"]
            tp,old=save("weighted",start,z["tp"])
        if old!=metrics["weighted"]["scores"] or old!=study["scores"]["weighted"][str(s)]:
            raise ValueError("Control differs")
        for prec in PREC:
            for arm in ARMS:
                file=original_path(arm) if prec=="amp" else paths[s]/(arm+".npz")
                with np.load(file,allow_pickle=False) as z:
                    pred,hits=z["rows"],z["tp"]
                for j,axis in enumerate(AXES):
                    k=label(prec,axis,arm)
                    x,count=(pred,0) if j==0 else isolate(r,start,pred,ij,j-1)
                    h,sc=save(k,x,hits if j==0 else None)
                    if j==0:
                        ref=metrics[arm]["scores"] if prec=="fp32" else study["scores"][arm][str(s)]
                        if sc!=ref:
                            raise ValueError("Different AP")
                    elif prec=="amp" and arm=="joint":
                        if sc!=study["strict_axis"][axis][str(s)]["scores"]:
                            raise ValueError("Changed axis counterfactual")
                    d["diag"].setdefault(k,{})[s]=dict(restored=count,changes=changes(r,start,x,h,tp),
                                                       direction=direction(r,target,start,x))
            print(s,prec,"checked",3*len(ARMS),"conditions",flush=True)
    review(d)
    record(root/"report.json",d)
    (root/"table.md").write_text(table(d),encoding="utf8")
    record(root/"completed.json",{f:sha(root/f) for f in ("report.json","table.md")})
    print("verified",len(d["archives"]),"outputs, precision_pass",d["precision_pass"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--precise",type=Path,nargs=3,required=True)
    p.add_argument("--minutes",type=positive,default=15)
    a=p.parse_args()
    if a.minutes>60 or len(set(a.precise))!=3:
        p.error("Use three distinct precision archives and <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            torch.set_num_threads(2)
            run(a)
    except (OSError,ValueError,KeyError,RuntimeError,TypeError,IndexError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
