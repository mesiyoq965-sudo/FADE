"""Nested diagnostics for training duration, shared capacity and calibration-origin mismatch."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .data import ROOT,read_manifest
from .edge_report import ORDERS
from .inner_study import changes
from .module_report import compare,sha
from .patch_curves import ARMS,POLICIES,EPOCHS,SPLITS,choose,roles
from .patch_train import source,code
from .patch_eval import offsets
from .phase_model import refine
from .phase_eval import verify_locked
from .run import record,positive
from .task_eval import Matcher,pairs
from .task_features import TAIL,partitions
from .task_fit import scale
from .task_study import scores

ORIGINS=("voted","weighted")
GROUPS={"joint":("separate","self"),"compact":("compact_sep","compact_self")}


def checked(root):
    records=read(root,"completed.json")
    if "report.json" not in records or any(sha(root/n)!=v for n,v in records.items()):
        raise ValueError("Stale or incomplete curves")
    return read(root,"report.json")


def curve_summary(root,report):
    series={k:[] for k in SPLITS}
    picked=[]
    counters=[]
    for f in range(4):
        t=report["folds"][str(f)]
        with np.load(root/f"curves-{f}.npz",allow_pickle=False) as z:
            sel=choose(z["select"][:,:,:,0])
            if sel!=t["selection"]:
                raise ValueError("Inner stopping rule changed")
            picked.append(sel["epoch"])
            counters.append(sel["above_one_se"])
            for k in series:
                if (z[k].mean(0).tolist()!=t["means"][k] or len(z[k])!=t["patients"][k]
                        or not np.isfinite(z[k]).all()):
                    raise ValueError("Unverifiable curve")
                series[k].append(z[k])
    result={}
    for i,name in enumerate(ARMS):
        stats={}
        for k,groups in series.items():
            v=np.concatenate(groups)[:,:,i]
            means=v.mean(0)
            paired=v[:,1:,0]-v[:,:1,0]
            diff=paired.mean(0)
            split_change=np.array([(t[:,-1,i,0]-t[:,2,i,0]).mean() for t in groups])
            stats[k]=dict(n=len(v),loss=means[:,0].tolist(),mae=means[:,1].tolist(),
                   iou=means[:,2].tolist(),pixels=means[:,3].tolist(),loss_delta=diff.tolist(),
                   fold_8_minus_2=split_change.tolist(),loss8_minus_2=float(means[-1,0]-means[2,0]),
                   mae8_minus_2=float(means[-1,1]-means[2,1]),iou8_minus_2=float(means[-1,2]-means[2,2]))
            if k=="outer":
                stats[k]["paired_se"]=(paired.std(0,ddof=1)/np.sqrt(len(v))).tolist()
                chosen=np.concatenate([part[:,report["folds"][str(j)]["selection"]["index"][i],i,0]
                                       for j,part in enumerate(groups)])
                stats[k]["selected_delta"]=float((chosen-v[:,0,0]).mean())
        result[name]=dict(curves=stats,selected=np.array(picked)[:,i].tolist(),
            above_one_se=int(np.array(counters)[:,i].sum()),
            fit_lower_outer_higher_8v2=sum(x<0<y for x,y in zip(stats["fit"]["fold_8_minus_2"],
                stats["outer"]["fold_8_minus_2"],strict=True)))
    return result


def patient_impact(pred,base,r,patients):
    out={}
    for k in (2,7):
        delta=pred.astype(np.int8)-base.astype(np.int8)
        take=r[:,5]==k
        plus=np.unique(patients[take&(delta>0).any(1)])
        minus=np.unique(patients[take&(delta<0).any(1)])
        out[k]=dict(any_gain=len(plus),any_loss=len(minus),both=len(np.intersect1d(plus,minus)),
                    affected=len(np.union1d(plus,minus)))
    return out


def evaluate(a):
    deadline=time.monotonic()+a.minutes*60
    src=checked(a.fit)
    cache=Path(src["args"]["cache"])
    if (src["code"]!=code() or src["script"]!=sha(Path(__file__).with_name("patch_curves.py"))
            or src["cache"]!=sha(cache/"completed.json") or src["arms"]!=list(ARMS)
            or src["epochs"]!=list(EPOCHS) or src["policies"]!=list(POLICIES)):
        raise ValueError("Changed training or source")
    s=src["seed"]
    root=ROOT/"outputs/wrist39"/f"curve-study-s{s}-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    result=dict(seed=s,fit=a.fit,fit_sha=sha(a.fit/"completed.json"),source=sha(Path(__file__)),
                learning=curve_summary(a.fit,src),results={},archives={})
    data,target,folds,_,anchor,coord=source(cache,s)
    r,o=data["rows"],data["offsets"]
    _,keys,_=partitions(read_manifest()["train"])
    _,person=np.unique([k.split("_")[0] for k in keys],return_inverse=True)
    patient=np.repeat(person,np.diff(o))
    for f in range(4):
        groups=roles(folds,f)
        parts=[np.unique(patient[groups==k]) for k in range(3)]
        if any(len(np.intersect1d(parts[i],parts[j])) for i in range(3) for j in range(i)):
            raise ValueError("Overlapping patient roles")
    with np.load(a.fit/"oof.npz",allow_pickle=False) as z:
        if not np.array_equal(z["folds"],folds):
            raise ValueError("Patient folds changed")
        delta=z["delta"]
    if delta.shape!=(len(POLICIES),len(ARMS),len(r),4) or not np.isfinite(delta).all():
        raise ValueError("Bad out-of-fold proposals")
    lock=np.isin(r[:,5],(*TAIL,4))|(r[:,10]==5)
    matcher=Matcher(data)
    fixed,tp0=matcher.score(r[:,:6].copy())
    ij=pairs(r,o)
    size=scale(r[:,6:10].astype(float))
    fit=Path(read(cache,"inputs.json")["fit"])
    with np.load(fit/f"oof-{s}.npz",allow_pickle=False) as z:
        coord["voted"]=.5*z["weighted"]
    for origin in ORIGINS:
        out=result["results"][origin]={}
        base,_=refine(r,o,dict(single=coord[origin]),"single",{2:0.,7:0.},ij)
        baseline=matcher.match(base)
        if origin=="voted" and not np.array_equal(base,anchor):
            raise ValueError("Unexpected uncalibrated origin")
        raw,_=matcher.score(base)
        verify_locked(r,raw,fixed,baseline,tp0)
        out["zero"]=dict(scores=scores(base,baseline,raw,fixed))
        for i,p in enumerate(POLICIES):
            archive={}
            for j,k in enumerate(ARMS):
                if time.monotonic()>deadline or (root/"STOP").exists():
                    raise RuntimeError("Interrupted at trial boundary")
                step=coord[origin]+delta[i,j]/size
                pred,trace=refine(r,o,dict(single=step),"single",{2:0.,7:0.},ij)
                if not np.array_equal(pred[lock],r[lock,:6]) or not np.array_equal(pred[:,4:],r[:,4:6]):
                    raise ValueError("Changed P5 or protected detection")
                raw,hits=matcher.score(pred)
                verify_locked(r,raw,fixed,hits,tp0)
                out[p+"_"+k]=dict(scores=scores(pred,hits,raw,fixed),trace=trace,
                    patients=patient_impact(hits,baseline,r,patient),changes=changes(r,base,pred,hits,baseline),
                    diagnostics=offsets(r,target,base,pred))
                archive[k]=np.packbits(hits,axis=0)
            name=f"{origin}-{p}.npz"
            np.savez_compressed(root/name,**archive,baseline=np.packbits(baseline,axis=0),length=len(r))
            result["archives"][name]=sha(root/name)
            print(origin,p,"mAP",out[p+"_joint"]["scores"]["original"]["map50_95"],flush=True)
    record(root/"report.json",result)
    record(root/"completed.json",dict(result["archives"],**{"report.json":sha(root/"report.json")}))
    print("complete",s,flush=True)


def review(group):
    pairs0=[(name,"zero") for name in group if name!="zero"]
    for p in POLICIES:
        pairs0.extend((p+"_"+k,p+"_"+z) for k,controls in GROUPS.items() for z in controls)
        pairs0.extend([(p+"_joint",p+"_compact"),(p+"_joint",p+"_boost")])
    pairs0.extend((a+"_"+k,"two_"+k) for k in ARMS for a in ("eight","selected"))
    comps={x+"_minus_"+y:{o:compare({s:v[o] for s,v in group[x].items()},
                {s:v[o] for s,v in group[y].items()}) for o in ORDERS} for x,y in pairs0}
    passes={}
    for k,controls in GROUPS.items():
        name="selected_"+k
        refs=["zero",*["selected_"+z for z in controls]]
        passes[k]=all(comps[name+"_minus_"+ref][o][key]["wins"]==3 for ref in refs
                         for o in ORDERS for key in ("map50_95","fracture"))
    return dict(comparisons=comps,eligible=passes)


def table(d):
    lines=["# Patient-disjoint training diagnostics","",
        "All data below belong to the calibration training pool. No validation or test images.",
        "Loss differences in millionths against the corresponding zero gate. Means across seeds.","",
        "|Model|Fit 2|Fit 8|Inner 2|Inner 8|Outer 2|Outer 8|Outer selected|Selected 8/12|>1 SE /12|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ARMS:
        a=[d["learning"][s][k] for s in d["learning"]]
        v=[np.mean([t["curves"][p]["loss_delta"][q] for t in a])*1.e6 for p in SPLITS for q in (1,3)]
        v.append(np.mean([t["curves"]["outer"]["selected_delta"] for t in a])*1.e6)
        lines.append("|"+"|".join([k,*[f"{x:+.3f}" for x in v],str(sum(t["selected"].count(8) for t in a)),
                                   str(sum(t["above_one_se"] for t in a))])+"|")
    for origin in ORIGINS:
        lines+=["","## "+origin,"","Original AP in percent. Changes in pp against the matching zero gate.",
                "","|Policy|mAP|Fracture|Text|mAP diff|SD|Wins|Fracture diff|SD|Wins|",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name,v in d["scores"][origin].items():
            row=[name,*[f"{100*np.mean([z['original'][k] for z in v.values()]):.6f}" for k in ("map50_95","fracture","text")]]
            if name=="zero":
                row+=["-"]*6
            else:
                q=d["checks"][origin]["comparisons"][name+"_minus_zero"]["original"]
                for key in ("map50_95","fracture"):
                    row.extend([f"{q[key]['mean_pp']:+.6f}",f"{q[key]['sd_pp']:.6f}",str(q[key]["wins"])])
            lines.append("|"+"|".join(row)+"|")
    return "\n".join(lines)+"\n"


def combine(a):
    d=dict(source=sha(Path(__file__)),runs={},hashes={},learning={},scores={k:{} for k in ORIGINS})
    for root in a.studies:
        t=checked(root)
        s=t["seed"]
        if (s in d["runs"] or t["source"]!=d["source"]
                or t["fit_sha"]!=sha(Path(t["fit"])/"completed.json")):
            raise ValueError("Unpaired nested study")
        d["runs"][s]=root
        d["hashes"][s]=sha(root/"report.json")
        d["learning"][s]=t["learning"]
        for k in ORIGINS:
            for name,v in t["results"][k].items():
                d["scores"][k].setdefault(name,{})[s]=v["scores"]
    if set(d["runs"])!={0,1,2}:
        raise ValueError("Expected three geometry seeds")
    d["checks"]={k:review(v) for k,v in d["scores"].items()}
    root=ROOT/"outputs/wrist39"/f"curve-report-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    record(root/"report.json",d)
    (root/"table.md").write_text(table(d),encoding="utf8")
    record(root/"completed.json",{k:sha(root/k) for k in ("report.json","table.md")})
    print("weighted eligibility",d["checks"]["weighted"]["eligible"],flush=True)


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
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            evaluate(a) if a.fit else combine(a)
    except (OSError,TypeError,RuntimeError,ValueError,KeyError,IndexError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
