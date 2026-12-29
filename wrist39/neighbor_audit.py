"""Recheck factorial interventions, raw TP flags, the training-only screen and three slim replays."""
from pathlib import Path
import argparse
import json

import numpy as np

from .compare import read
from .edge_report import checked_cache
from .module_report import sha
from .neighbor_bootstrap import summarize
from .neighbor_factors import summary
from .neighbor_live import verify_output
from .phase_eval import verify_locked
from .task_features import AUDIT,TAIL
from .task_eval import Matcher
from .task_study import scores,dataset
from .transport_eval import directories
from .transport_model import known_shift
from .transport_screen import judge
from .transport_train import verify


def checked(root):
    done=read(root,"completed.json")
    if "report.json" not in done or any(sha(root/k)!=v for k,v in done.items()):
        raise ValueError("Missing or stale report artifacts")
    return read(root,"report.json")


def audit(a):
    factors=checked(a.factors)
    study=Path(factors["args"]["study"])
    main=checked(study)
    fit=Path(main["fit"])
    meta=verify(fit)
    dirs,_,_,roots=directories(meta)
    boot=checked(a.bootstrap)
    screen=checked(a.screen)
    if (factors["code"]!=sha(Path(__file__).with_name("neighbor_factors.py"))
            or boot["code"]!=sha(Path(__file__).with_name("neighbor_bootstrap.py"))
            or boot["digest"]!=sha(a.factors/"report.json") or factors["study"]!=sha(study/"report.json")
            or boot["archive"]!=sha(a.bootstrap/"paired.npz")
            or main["fit_sha"]!=sha(fit/"completed.json") or main["fit_sha"]!=screen["fit_digest"]
            or screen["split"]!="train_oof" or len(screen["scores"])!=3
            or any(sha(Path(__file__).with_name(k))!=v for k,v in screen["code"].items())):
        raise ValueError("Factor, screen or bootstrap inputs changed")
    with np.load(a.bootstrap/"paired.npz",allow_pickle=False) as z:
        if len(z["ap"])!=boot["args"]["repeats"] or summarize(z["ap"])!=boot["comparisons"]:
            raise ValueError("Incorrect patient quantiles")
    tests=judge([{k:{int(i):p for i,p in v.items()} for k,v in s.items()} for s in screen["scores"]])
    if tests!=screen["tests"] or all(v["passed"] for v in tests.values())!=screen["eligible"]:
        raise ValueError("Training eligibility changed")
    seen=set()
    for root in a.live:
        done=read(root,"completed.json")
        s=done["seed"]
        if (s in seen or done["source"]!=sha(Path(__file__).with_name("neighbor_live.py"))
                or done["study_sha"]!=sha(study/"report.json") or not done["identical"]
                or done["digest"]!=sha(root/"weighted.npz") or read(root,"run.json")["args"]["seed"]!=s):
            raise ValueError("Stale or duplicate slim run")
        verify_output(root,study,s)
        seen.add(s)
    if seen!={0,1,2}:
        raise ValueError("Missing slim run")
    fixed,_=checked_cache(AUDIT,"baseline")
    with np.load(AUDIT/"baseline.npz",allow_pickle=False) as z:
        original=dict(z)
    tables={}
    for s in range(3):
        tr=dataset(dirs[s],"train")["rows"]
        if sha(roots[s]/"train.npz")!=meta["train"][str(s)]:
            raise ValueError("Training archive changed")
        with np.load(roots[s]/"train.npz",allow_pickle=False) as z,np.load(fit/f"oof-{s}.npz",allow_pickle=False) as out:
            if known_shift(z["vectors"],tr,out)!=read(fit,f"model-{s}.json")["probe"]:
                raise ValueError("Known-motion test mismatch")
        data=dataset(dirs[s],"val")
        r=data["rows"]
        matcher=Matcher(data)
        lock=np.isin(r[:,5],(*TAIL,4))|(r[:,10]==5)
        for arm in factors["scores"]:
            name=f"{arm}-{s}.npz"
            if sha(a.factors/name)!=factors["archives"][name]:
                raise ValueError("Changed predictions")
            with np.load(a.factors/name,allow_pickle=False) as z:
                v=dict(z)
            p=v["rows"]
            if (not np.array_equal(p[:,4:],r[:,4:6]) or not np.array_equal(p[lock],r[lock,:6])
                    or any(not np.array_equal(v[t],original[t]) for t in ("offsets","gt"))):
                raise ValueError("Changed protection, P5 or ranking")
            raw,h=matcher.score(p)
            if not np.array_equal(h,v["tp"]):
                raise ValueError("Changed threshold hits")
            verify_locked(r,raw,fixed,h,original["tp"])
            t=scores(p,h,raw,fixed)
            if t!=factors["scores"][arm][str(s)]:
                raise ValueError("Recomputed AP differs")
            if arm in ("weighted","uniform") and t!=main["scores"][arm][str(s)]:
                raise ValueError("Reference endpoints changed")
            tables.setdefault(arm,{})[s]=t
    if (len(tables)!=11 or any(len(t)!=3 for t in tables.values())
            or json.loads(json.dumps(summary(tables),allow_nan=False))!=factors["summary"]):
        raise ValueError("Factor table mismatch")
    print("verified",len(tables)*3,"factor outputs, 3 slim replays, 3 known-motion checks,",
          len(screen["scores"])*len(screen["scores"][0]),"train-only outputs (eligibility arithmetic)")
    print("confidence screen eligible",screen["eligible"])
    for key,v in boot["comparisons"].items():
        print(key,*[np.round(v[k]["percentiles_pp"],6) for k in ("map50_95","fracture")])


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ("factors","bootstrap","screen"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--live",nargs=3,type=Path,required=True)
    a=p.parse_args()
    if len(set(a.live))!=3:
        p.error("Expected three different live runs")
    try:
        audit(a)
    except (ValueError,KeyError,IndexError,TypeError,OSError,RuntimeError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
