"""Paired training-fold screening and exact endpoint counterfactuals for the context connection."""
import argparse
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .axis_train import direction
from .axis_eval import axis_stats,table
from .compare import read
from .data import NAMES,ROOT
from .edge_report import ORDERS
from .inner_study import isolate,changes
from .module_report import compare,sha
from .patch_model import ARMS,PRIMARY
from .patch_train import code,source,EPOCHS,BS
from .phase_eval import verify_locked
from .phase_model import refine
from .run import positive,record
from .task_eval import Matcher,pairs
from .task_features import TAIL
from .task_fit import scale,iou
from .task_study import scores

BASE=("single","contrast","prior","weighted")
CUT=("lr","tb")
ALL=(*BASE,*ARMS,*CUT)
TESTS=tuple(("joint",k) for k in ALL if k!="joint")+tuple(
       (arm,"weighted") for arm in (*ARMS[1:],*CUT))


def verify_fit(root):
    done=read(root,"completed.json")
    t=read(root,"telemetry.json")
    m=read(root,"inputs.json")
    s=m["seed"]
    path=Path(m["args"]["cache"])
    if (s not in range(3) or m["code"]!=code() or m["cache"]!=sha(path/"completed.json")
            or m["arms"]!=list(ARMS) or m["batch"]!=BS or m["epochs"]!=EPOCHS
            or set(done)!={"inputs.json","oof.npz","telemetry.json","gates.pt"}
            or any(sha(root/n)!=v for n,v in done.items()) or t["parameters"]!=3072):
        raise ValueError("Stale model, cache or training result")
    for j in (3,4):
        for f in range(4):
            h=t["training"][f"{j}_{f}"]
            for e,v in enumerate(h):
                stats=np.array(v["statistics"])
                if (len(h)!=EPOCHS or v["zero_max"]!=0 or v["epoch"]!=e+1 or not np.isfinite(stats).all()
                        or stats.shape!=(len(ARMS),5) or not (stats[:,2:]>0).all()
                        or not all(x>0 for x in v["norms"])):
                    raise ValueError("Inactive axis or training mismatch")
    return s,path


def offsets(r,target,ref,pred):
    d=direction(r,target,ref,pred)
    result={}
    for k in (2,7):
        ok=r[target["ix"],5]==k
        ix=target["ix"][ok]
        gt=target["truth"][ok]
        delta=iou(pred[ix,:4],gt)-iou(ref[ix,:4],gt)
        result[k]=dict(positive=int((delta>0).sum()),negative=int((delta<0).sum()),
                       mean_iou=float(delta.mean()),weighted_iou=float(np.average(delta,weights=r[ix,4])))
    return dict(increment=d,axis=axis_stats(d),local=result)


def evaluate(a):
    deadline=time.monotonic()+60*a.minutes
    s,cache=verify_fit(a.fit)
    data,target,folds,_,_,coord=source(cache,s)
    r,o=data["rows"],data["offsets"]
    with np.load(a.fit/"oof.npz",allow_pickle=False) as v:
        if (not np.array_equal(folds,v["folds"]) or not np.array_equal(v["ix"],target["ix"])
                or not np.array_equal(v["truth"],target["truth"])):
            raise ValueError("Unpaired training labels")
        delta=v["delta"]
    lock=np.isin(r[:,5],(*TAIL,4))|(r[:,10]==5)
    if (delta.shape!=(len(ARMS),len(r),4) or not np.isfinite(delta).all() or delta[:,lock].any()):
        raise ValueError("Malformed training-fold displacements")
    parent=Path(read(cache,"inputs.json")["fit"])
    saved=read(parent,f"trials-{s}.json")
    size=scale(r[:,6:10].astype(float))
    matcher=Matcher(data)
    ij=pairs(r,o)
    fixed,original=matcher.score(r[:,:6].copy())
    root=ROOT/"outputs/wrist39"/f"patch-study-s{s}-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    d=dict(source=sha(Path(__file__)),seed=s,fit=a.fit,fit_sha=sha(a.fit/"completed.json"),
           images=len(o)-1,rows=len(r),locks=int(lock.sum()),scores={},diagnostics={},archives={})
    start,trace=refine(r,o,dict(single=coord["weighted"]),"single",{2:0.,7:0.},ij)
    reference=matcher.match(start)
    joint=None
    for k in ALL:
        if time.monotonic()>=deadline or (root/"STOP").exists():
            raise RuntimeError("Interrupted at contrast boundary")
        if k in CUT:
            if joint is None:
                raise ValueError("Axis controls require the full joint output first")
            pred,count=isolate(r,start,joint,ij,int(k=="tb"))
            trace=dict(axis_restored=count)
        else:
            shift=coord[k] if k in BASE else coord["weighted"]+delta[ARMS.index(k)]/size
            pred,trace=refine(r,o,dict(single=shift),"single",{2:0.,7:0.},ij)
        if k=="joint":
            joint=pred
        if not np.array_equal(pred[lock],r[lock,:6]) or not np.array_equal(pred[:,4:],r[:,4:6]):
            raise ValueError("Protected classes, confidence order or P5 changed")
        raw,hits=matcher.score(pred)
        verify_locked(r,raw,fixed,hits,original)
        if k in BASE and any(raw["stable"][NAMES[t]]!=saved[k]["ap"][str(t)] for t in (2,7)):
            raise ValueError("Historical control changed "+k)
        d["scores"][k]=scores(pred,hits,raw,fixed)
        diag=offsets(r,target,start,pred)
        diag.update(changes=changes(r,start,pred,hits,reference),trace=trace)
        d["diagnostics"][k]=diag
        np.savez_compressed(root/(k+".npz"),rows=pred,tp=hits,gt=matcher.gt,offsets=o)
        d["archives"][k]=sha(root/(k+".npz"))
        print(k,"mAP",d["scores"][k]["original"]["map50_95"],"fracture",d["scores"][k]["original"]["fracture"],flush=True)
    record(root/"report.json",d)
    record(root/"completed.json",{"report.json":sha(root/"report.json")})


def review(out):
    g=out["scores"]
    out["comparisons"]={x+"_minus_"+y:{o:compare({s:v[o] for s,v in g[x].items()},
            {s:v[o] for s,v in g[y].items()}) for o in ORDERS} for x,y in TESTS}
    out["wins"]={k:{m:all(out["comparisons"]["joint_minus_"+k][o][m]["wins"]==3 for o in ORDERS)
                     for m in ("map50_95","fracture")} for k in ALL if k!="joint"}
    out["eligible"]=all(all(out["wins"][k].values()) for k in PRIMARY)
    out["all_controls"]=all(all(out["wins"][k].values()) for k in ALL if k not in ("joint",*CUT))


def combine(a):
    out=dict(source=sha(Path(__file__)),runs={},reports={},scores={k:{} for k in ALL},diagnostics={k:{} for k in ALL})
    for path in a.studies:
        report=read(path,"report.json")
        s=report["seed"]
        fit=Path(report["fit"])
        if (report["source"]!=out["source"] or s in out["runs"] or s!=verify_fit(fit)[0]
                or report["images"]!=7209 or report["fit_sha"]!=sha(fit/"completed.json")
                or sha(path/"report.json")!=read(path,"completed.json")["report.json"]):
            raise ValueError("Unpaired screening studies")
        out["runs"][s]=path
        out["reports"][s]=sha(path/"report.json")
        for k in ALL:
            if sha(path/(k+".npz"))!=report["archives"][k]:
                raise ValueError("Modified decision archive")
            out["scores"][k][s]=report["scores"][k]
            z=report["diagnostics"][k]
            z["axis"]={int(t):v for t,v in z["axis"].items()}
            out["diagnostics"][k][s]=z
    if set(out["runs"])!={0,1,2}:
        raise ValueError("Missing matched seed")
    review(out)
    root=ROOT/"outputs/wrist39"/f"patch-report-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    record(root/"report.json",out)
    doc=table(out).replace("# Axis study","# Training patients, out-of-fold response").replace(
        "No movement counts","Origin is weighted for all direction scores. No movement counts")
    (root/"table.md").write_text(doc,encoding="utf8")
    record(root/"completed.json",{k:sha(root/k) for k in ("report.json","table.md")})
    print("eligible",out["eligible"],"all_controls",out["all_controls"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit",type=Path)
    mode.add_argument("--studies",nargs=3,type=Path)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if a.minutes>60 or (a.studies and len(set(a.studies))!=3):
        p.error("Use three distinct studies and <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            torch.set_num_threads(2)
            if a.fit:
                evaluate(a)
            else:
                combine(a)
    except (ValueError,IndexError,KeyError,OSError,TypeError,RuntimeError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
