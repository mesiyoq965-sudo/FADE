"""Verify paired outputs, direction errors, protected classes, GPU replay and patient statistics."""
import argparse
from pathlib import Path

import numpy as np

from .transport_bootstrap import summarize
from .transport_train import verify
from .transport_model import ARMS,BASE
from .transport_live import DEFAULT
from .transport_eval import review,directories
from .task_eval import Matcher
from .axis_train import direction
from .compare import read
from .edge_report import checked_cache
from .module_report import sha
from .phase_eval import verify_locked
from .tail_audit import measure
from .task_features import TAIL,AUDIT
from .task_study import dataset,scores

LIVE=tuple(DEFAULT)


def verify_live(roots,study):
    seen=set()
    for path in roots:
        run=read(path,"run.json")
        args=run["args"]
        s=args["seed"]
        done=read(path,"completed.json")
        if (s in seen or Path(args["study"]).resolve()!=study.resolve()
                or not set(LIVE)<=set(done)
                or run["code"]["transport_live.py"]!=sha(Path(__file__).with_name("transport_live.py"))):
            raise ValueError("Incomplete or different live replay")
        seen.add(s)
        for k in LIVE:
            base,arm=study,k
            if not done[k]["identical"] or read(path,k+".json")["cache_sha256"]!=sha(path/(k+".npz")):
                raise ValueError("Changed GPU archive")
            with np.load(path/(k+".npz"),allow_pickle=False) as x,np.load(base/f"{arm}-{s}.npz",allow_pickle=False) as y:
                if any(not np.array_equal(x[n],y[n]) for n in ("rows","tp","offsets","gt")):
                    raise ValueError("Stale GPU result")
    if seen!={0,1,2}:
        raise ValueError("Expected seeds 0, 1 and 2")


def audit(root,bootstrap,live):
    report=read(root,"report.json")
    boot=read(bootstrap,"report.json")
    fit=Path(report["fit"])
    m=verify(fit)
    dirs,_,_,roots=directories(m)
    if (sha(bootstrap/"report.json")!=read(bootstrap,"completed.json")["report.json"]
            or sha(root/"report.json")!=read(root,"completed.json")["report.json"]
            or sha(root/"table.md")!=read(root,"completed.json")["table.md"]
            or boot["digest"]!=sha(root/"report.json") or report["fit_sha"]!=sha(fit/"completed.json")
            or boot["archive"]!=sha(bootstrap/"paired.npz")
            or boot["code"]!=sha(Path(__file__).with_name("transport_bootstrap.py"))
            or sha(Path(__file__).with_name("transport_eval.py"))!=report["source"]):
        raise ValueError("Changed reports")
    with np.load(bootstrap/"paired.npz",allow_pickle=False) as z:
        if boot["comparisons"]!=summarize(z["ap"]) or len(z["ap"])!=boot["args"]["repeats"]:
            raise ValueError("Different bootstrap summaries")
    fixed,_=checked_cache(AUDIT,"baseline")
    with np.load(AUDIT/"baseline.npz",allow_pickle=False) as z:
        base=dict(z)
    static=np.isin(base["rows"][:,5],(*TAIL,4))
    count=0
    for s in range(3):
        if sha(roots[s]/"val.npz")!=report["val_sha"][str(s)]:
            raise ValueError("Validation probes changed")
        name=f"diagnostic-{s}.npz"
        if report["archives"][name]!=sha(root/name):
            raise ValueError("Different directional targets")
        val=dataset(dirs[s],"val")
        r=val["rows"]
        matcher=Matcher(val)
        with np.load(root/name,allow_pickle=False) as z:
            target=dict(ix=z["ix"],truth=z["truth"])
        lock=static|(r[:,10]==5)
        for arm in ARMS:
            name=f"{arm}-{s}.npz"
            if sha(root/name)!=report["archives"][name]:
                raise ValueError("Changed output "+name)
            with np.load(root/name,allow_pickle=False) as z:
                data=dict(z)
            pred=data["rows"]
            if (not np.array_equal(pred[lock],base["rows"][lock]) or
                not np.array_equal(pred[:,4:],base["rows"][:,4:]) or
                any(not np.array_equal(data[k],base[k]) for k in ("offsets","gt"))):
                raise ValueError("Candidate order, protection or rank changed")
            if not np.array_equal(matcher.match(pred),data["tp"]):
                raise ValueError("Stored IoU decisions disagree with boxes")
            raw=measure(**data)
            verify_locked(r,raw,fixed,data["tp"],base["tp"])
            if scores(pred,data["tp"],raw,fixed)!=report["scores"][arm][str(s)]:
                raise ValueError("AP mismatch")
            if arm=="single":
                single=pred
            if arm=="prior":
                prior=pred
            diag=report["diagnostics"][arm][str(s)]
            for key,ref in ([("sides",single)] if arm in BASE else [("sides",single),("increment",prior)]):
                stats={str(k):v for k,v in direction(r,target,ref,pred).items()}
                if stats!=diag[key]:
                    raise ValueError("Wrong side metrics")
            count+=1
    verify_live(live,root)
    rerun=dict(scores=report["scores"])
    review(rerun)
    if any(report[k]!=v for k,v in rerun.items()):
        raise ValueError("Different paired results")
    print("verified",count,"paired outputs,",int(static.sum()),"six-class locks per output,",len(LIVE)*3,"GPU replays")
    print("phase_pass",report["phase_pass"])
    for k in ARMS:
        v=report["diagnostics"][k]
        key="sides" if k in BASE else "increment"
        q=np.array([[x["balanced"] for x in t[key]["2"]] for t in v.values()])
        print(k,key,"fracture balanced percent",np.round(100*q.mean(0),5),"mean",round(q.mean()*100,5))
    for k,v in boot["comparisons"].items():
        print(k,"stable mAP pp",np.round(v["map50_95"]["percentiles_pp"],6),"positive",v["map50_95"]["positive"])


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--bootstrap",type=Path,required=True)
    p.add_argument("--live",type=Path,nargs=3,required=True)
    a=p.parse_args()
    if len(set(a.live))!=3:
        p.error("Supply three distinct GPU replay directories")
    try:
        audit(a.study,a.bootstrap,a.live)
    except (OSError,ValueError,RuntimeError,TypeError,KeyError,IndexError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
