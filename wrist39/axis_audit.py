"""Verify paired outputs, direction errors, protected classes, GPU replay and patient statistics."""
import argparse
from pathlib import Path

import numpy as np

from .axis_bootstrap import summarize
from .axis_eval import ALL
from .axis_residual import ARMS,resolve
from .axis_train import direction
from .compare import read
from .edge_report import checked_cache
from .module_report import sha
from .phase_eval import verify_locked
from .tail_audit import measure
from .task_features import TAIL,AUDIT
from .task_study import dataset,scores

LIVE=("single","contrast","joint","separate","res_joint","res_routed","res_routed_image")


def verify_live(roots,study,residual):
    seen=set()
    for path in roots:
        run=read(path,"run.json")
        args=run["args"]
        s=args["seed"]
        done=read(path,"completed.json")
        if (s in seen or Path(args["study"]).resolve()!=study.resolve()
                or Path(args["residual"]).resolve()!=residual.resolve() or not set(LIVE)<=set(done)
                or run["code"]["axis_live.py"]!=sha(Path(__file__).with_name("axis_live.py"))):
            raise ValueError("Incomplete or different live replay")
        seen.add(s)
        for k in LIVE:
            base,arm=(residual,k[4:]) if k.startswith("res_") else (study,k)
            if not done[k]["identical"] or read(path,k+".json")["cache_sha256"]!=sha(path/(k+".npz")):
                raise ValueError("Changed GPU archive")
            with np.load(path/(k+".npz"),allow_pickle=False) as x,np.load(base/f"{arm}-{s}.npz",allow_pickle=False) as y:
                if any(not np.array_equal(x[n],y[n]) for n in ("rows","tp","offsets","gt")):
                    raise ValueError("Stale GPU result")
    if seen!={0,1,2}:
        raise ValueError("Expected seeds 0, 1 and 2")


def audit(root,bootstrap,live):
    extra=read(root,"report.json")
    boot=read(bootstrap,"report.json")
    study=Path(extra["study"])
    main,fit,_,dirs,_=resolve(study)
    if (sha(bootstrap/"report.json")!=read(bootstrap,"completed.json")["report.json"]
            or sha(root/"report.json")!=read(root,"completed.json")["report.json"]
            or boot["digest"]!=sha(root/"report.json") or extra["study_sha"]!=sha(study/"report.json")
            or boot["archive"]!=sha(bootstrap/"paired.npz")
            or sha(Path(__file__).with_name("axis_residual.py"))!=extra["source"]):
        raise ValueError("Changed reports")
    with np.load(bootstrap/"paired.npz",allow_pickle=False) as z:
        if boot["comparisons"]!=summarize(z["ap"]):
            raise ValueError("Different bootstrap summaries")
    fixed,_=checked_cache(AUDIT,"baseline")
    with np.load(AUDIT/"baseline.npz",allow_pickle=False) as z:
        base=dict(z)
    static=np.isin(base["rows"][:,5],(*TAIL,4))
    count=0
    signed={"train":[],"val":[]}
    for s in range(3):
        name=f"diagnostic-{s}.npz"
        if main["archives"][name]!=sha(study/name):
            raise ValueError("Different directional targets")
        for split,source in (("train",fit/f"oof-{s}.npz"),("val",study/name)):
            r=dataset(dirs[s],split)["rows"]
            with np.load(source,allow_pickle=False) as z:
                target=dict(ix=z["ix"],truth=z["truth"])
                b=r[target["ix"]]
                size=np.tile(b[:,8:10].astype(float)-b[:,6:8].astype(float),(1,2)).clip(min=1.)
                err=(target["truth"]-b[:,6:10].astype(float)-z["single"][target["ix"]].clip(-.15,.15)*size)
                signed[split].append((err[b[:,5]==2,1::2]*[-1.,1.]).ravel())
        lock=static|(r[:,10]==5)
        for folder,report,arms in ((study,main,ALL),(root,extra,ARMS)):
            for arm in arms:
                name=f"{arm}-{s}.npz"
                if sha(folder/name)!=report["archives"][name]:
                    raise ValueError("Changed output "+name)
                with np.load(folder/name,allow_pickle=False) as z:
                    data=dict(z)
                pred=data["rows"]
                if (not np.array_equal(pred[lock],base["rows"][lock]) or
                    not np.array_equal(pred[:,4:],base["rows"][:,4:]) or
                    any(not np.array_equal(data[k],base[k]) for k in ("offsets","gt"))):
                    raise ValueError("Candidate order, protection or rank changed")
                raw=measure(**data)
                verify_locked(r,raw,fixed,data["tp"],base["tp"])
                if scores(pred,data["tp"],raw,fixed)!=report["scores"][arm][str(s)]:
                    raise ValueError("AP mismatch")
                if arm=="single":
                    single=pred
                stats={str(k):v for k,v in direction(r,target,single,pred).items()}
                if stats!=report["diagnostics"][arm][str(s)]["sides"]:
                    raise ValueError("Wrong side metrics")
                count+=1
    verify_live(live,study,root)
    print("verified",count,"paired outputs,",int(static.sum()),"six-class locks per output,",len(LIVE)*3,"GPU replays")
    for label,values in signed.items():
        a=np.concatenate(values)
        print(label,"fracture TB signed residual px before overlap rule",float(a.mean()),
              "outward fraction among errors >=1px",float((a>=1).sum()/(abs(a)>=1).sum()))
    for kind,d in (("main",main),("supplement",extra)):
        for k in d["scores"]:
            v=d["diagnostics"][k]
            q=np.array([[x["balanced"] for x in t["sides"]["2"]] for t in v.values()])
            print(kind,k,"fracture direction balanced percent",np.round(100*q.mean(0),5),"mean",round(q.mean()*100,5))
    for k,v in boot["comparisons"].items():
        print(k,"stable mAP pp",np.round(v["map50_95"]["percentiles_pp"],6),"positive",v["map50_95"]["positive"])


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--residual",type=Path,required=True)
    p.add_argument("--bootstrap",type=Path,required=True)
    p.add_argument("--live",type=Path,nargs=3,required=True)
    a=p.parse_args()
    if len(set(a.live))!=3:
        p.error("Supply three distinct GPU replay directories")
    try:
        audit(a.residual,a.bootstrap,a.live)
    except (OSError,ValueError,RuntimeError,TypeError,KeyError,IndexError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
