"""Recheck numeric probes, frozen gate updates, held-out folds and attribution files."""
import argparse
from pathlib import Path

import numpy as np

from .compare import read
from .data import read_manifest
from .inner_attribution import checked,review,table,locate
from .inner_live import verify
from .inner_model import ARMS
from .inner_pairs import judge,HEADS
from .inner_precision import heldout,stats
from .inner_study import source
from .inner_interval import ARMS as PRECISION_ARMS,check_draws,prepare,evaluate
from .inner_influence import summary
from .module_report import sha
from .run import key_hash
from .task_features import partitions


def audit(attribution,precision,folds):
    attr=checked(attribution)
    index=Path(attr["study"])
    d=checked(index)
    pr=checked(precision)
    cross=checked(folds)
    if (d["source"]!=source("inner_study.py") or attr["study_sha"]!=sha(index/"report.json")
            or attr["source"]!=source("inner_attribution.py") or pr["source"]!=source("inner_precision.py")
            or cross["code"]!=source("inner_pairs.py") or cross["fit_sha"]!=d["fit_sha"]
            or sha(Path(cross["args"]["carrier"])/"completed.json")!=cross["carrier_sha"]):
        raise ValueError("Source, training features or patient study changed")
    paths=locate([Path(k) for k in attr["precise"].values()],d)
    _,keys,_=partitions(read_manifest()["train"])
    ids=heldout(keys)
    if key_hash([keys[i] for i in ids])!=pr["order"] or pr["patients"]!=len({keys[i].split("_")[0] for i in ids}):
        raise ValueError("Different numerical holdout")
    for s in range(3):
        k=str(s)
        path=Path(d["runs"][k]["trained"])
        meta=verify(path)
        t=read(path,"telemetry.json")
        if (meta["seed"]!=s or pr["seeds"][k]["fit"]!=sha(path/"completed.json")
                or t["parameters"]!=3072 or t["updates"]!={arm:512 for arm in ARMS}
                or attr["precise_sha"][k]!=sha(paths[s]/"completed.json")):
            raise ValueError("Mismatched seed, training updates or checkpoint")
        with np.load(precision/f"probe-{s}.npz",allow_pickle=False) as z:
            if not np.array_equal(z["images"],ids) or stats(z["matrix"])!=pr["seeds"][k]["stats"]:
                raise ValueError("Precision diagnostics differ")
        with np.load(folds/f"changes-{s}.npz",allow_pickle=False) as z:
            if (set(z["fold"])!={0,1,2,3} or len(read(folds,f"models-{s}.json"))!=32
                    or any(not np.isfinite(z[name]).all() or np.abs(z[name]).max()>.02 for name in HEADS)):
                raise ValueError("Invalid out-of-fold changes")
    raw=[{k:dict(ap={int(j):v for j,v in t["ap"].items()},axis={int(j):v for j,v in t["axis"].items()})
          for k,t in row.items()} for row in cross["scores"]]
    if judge(raw)!=(cross["tests"],cross["mae"],cross["eligible"]):
        raise ValueError("Cross-channel decision changed")
    for report,expected in ((d,48),(attr,129)):
        entries=report["archives"]
        if len(entries)!=expected or any(sha(Path(e["path"]))!=e["digest"] for e in entries.values()):
            raise ValueError("Prediction archive changed")
    recalc=dict(scores=attr["scores"])
    review(recalc)
    if (attr["precision_pass"]!=recalc["precision_pass"] or attr["comparisons"]!=recalc["comparisons"]
            or table(recalc)!=(attribution/"table.md").read_text(encoding="utf8")):
        raise ValueError("Recalculated comparisons differ")
    print("verified 21 trained gates, 3 numeric probes,",len(raw)*10,"training-fold conditions, 48 + 129 archives")
    print("cross_channel_pass",cross["eligible"],"phase_pass",d["phase_pass"],"precision_pass",attr["precision_pass"])


def paired(a):
    primary=checked(a.main)
    secondary=checked(a.interval)
    loo=checked(a.influence)
    digest=sha(a.attribution/"report.json")
    if (secondary["digest"]!=digest or loo["digest"]!=digest or loo["code"]!=source("inner_influence.py")
            or loo["base"]!=source("inner_interval.py") or loo["arms"]!=list(PRECISION_ARMS)
            or secondary["code"]!=loo["base"] or secondary["archive"]!=sha(a.interval/"paired.npz")
            or secondary["arms"]!=loo["arms"] or primary["patients"]!=loo["patients"]):
        raise ValueError("Different study, arms or draw order")
    n,cache,val=prepare(a.attribution)
    with np.load(a.influence/"loo.npz",allow_pickle=False) as z:
        ap=z["ap"]
        if (n!=len(ap) or not np.array_equal(val,z["identity"]) or summary(cache,val,ap)!=loo["comparisons"]):
            raise ValueError("Omission summaries changed")
        for i in (0,n//2,n-1):
            w=np.ones(n,int)
            w[i]=0
            if not np.array_equal(evaluate(cache,w),ap[i]):
                raise ValueError("Omitted patient differs")
    with np.load(a.interval/"paired.npz",allow_pickle=False) as z:
        now=z["ap"]
    check_draws(now,a.main,argparse.Namespace(study=a.attribution,**{
        k:secondary["args"][k] for k in ("seed","repeats")}))
    with np.load(a.main/"paired.npz",allow_pickle=False) as z:
        previous=z["ap"]
    print("verified",n,"omissions, three omissions replayed and four common arms identical for every draw")
    for k in ("fp32_full_joint","fp32_full_separate","fp32_full_self"):
        for baseline in ("single","contrast","weighted"):
            diff=now[:,PRECISION_ARMS.index(k)]-previous[:,primary["arms"].index(baseline)]
            values=100.*diff.mean(1)
            ci=np.quantile(np.column_stack((values.sum(1)/8,values[:,0])),[.025,.975],axis=0).T
            print(k,"minus",baseline,"stable mAP and fracture intervals pp",ci.round(7).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ("attribution","precision","folds"):
        p.add_argument("--"+name,required=True,type=Path)
    optional=("main","interval","influence")
    for name in optional:
        p.add_argument("--"+name,type=Path)
    a=p.parse_args()
    if sum(getattr(a,k) is not None for k in optional) not in (0,3):
        p.error("Supply --main, --interval and --influence together")
    try:
        audit(a.attribution,a.precision,a.folds)
        if a.main:
            paired(a)
    except (ValueError,KeyError,IndexError,TypeError,OSError,RuntimeError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
