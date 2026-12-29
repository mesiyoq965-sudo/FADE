"""Recompute the link factorial and matched old/new/off comparisons."""
import argparse
import itertools
import math
import statistics
import time
from pathlib import Path

import torch

from .compare import read, metrics
from .data import NAMES,ROOT
from .localize import make_model,read_local
from .module_report import check_val, compare, sha
from .run import record, seed_all
from .signal_study import ARMS, coefficients, load_signal, make_signal
from .stability import breakdown

ORIGINAL=("full","independent","geometry","context")
OFF={"fft":"no_fft","haar":"no_haar","g2f":"context","f2c":"geometry"}


def indexed(root,prefix="signal-"):
    done=read(root,"completed.json")
    meta=read(root,"run.json")["args"]
    if (not meta["arms"] or not meta["seeds"] or not done["runs"]
            or read(root,"index.json")!=done or len(done["runs"])!=len(set(done["runs"]))
            or len(done["runs"])!=len(meta["arms"])*len(meta["seeds"])):
        raise ValueError("Incomplete, duplicated or stale queue")
    pairs=set(itertools.product(meta["arms"],meta["seeds"]))
    dirs=[]
    for name in done["runs"]:
        if Path(name).name!=name or not name.startswith(prefix):
            raise ValueError("Invalid training directory")
        f=root.parent/name
        a=read(f,"run.json")["args"]
        pair=a["mode"],a["seed"]
        if pair not in pairs:
            raise ValueError("Unexpected study arm or seed")
        pairs.remove(pair)
        dirs.append(f)
    if pairs:
        raise ValueError("Missing study arm")
    return dirs


def verify_checkpoint(folder,arm,seed,info):
    seed_all(seed)
    tail=[i for i,n in NAMES.items() if n in info["tail"]]
    factory=make_model if arm in ORIGINAL else make_signal
    init,source=factory(tail,arm)
    net=(read_local if arm in ORIGINAL else load_signal)(folder/"last.pt")
    if (net.model[-1].nl!=3 or source["weights_sha256"]!=info["weights_sha256"]
            or sum(p.numel() for p in net.parameters() if p.requires_grad)!=info["trainable"]):
        raise ValueError("Invalid head or trainable parameters")
    for old,m in zip(init.model[-1].adapters,net.model[-1].adapters):
        if ((old.use_geo,old.use_context)!=(m.use_geo,m.use_context)
                or getattr(m.freq,"arm",None)!=getattr(old.freq,"arm",None)):
            raise ValueError("Control flag changed")
    if arm in ARMS:
        eff=read(folder,"effective.json")
        if eff!=dict(arm=arm,seed=seed,coefficients=[coefficients(m) for m in net.model[-1].adapters]):
            raise ValueError("Wrong effective coefficients")
    initial=init.state_dict()
    changed=[]
    for key,tensor in net.state_dict().items():
        if not torch.isfinite(tensor).all():
            raise ValueError("Non-finite weights")
        if not torch.equal(tensor,initial[key]):
            if ".adapters." not in key:
                raise ValueError("Frozen parameter or buffer changed")
            changed.append(key)
    for i,m in enumerate(net.model[-1].adapters):
        parts=["geo.","ctx.","project.","fuse.","pyramid.","freq.mix"]
        if arm!="no_fft":
            parts+=["freq.qkv.","freq.out.","freq.bands."]
        if arm!="no_haar":
            parts.append("freq.wave.gate.")
        for part in parts:
            if not any(f".adapters.{i}.{part}" in k for k in changed):
                raise ValueError(f"Missing update in {folder.name}: {part}")
        for on,coef in zip((m.use_geo,m.use_context),m.link_logits.detach()):
            if on!=(coef.item()!=0):
                raise ValueError("Unexpected learned coefficient")
    return changed


def effects(raw):
    seeds=set(raw.get("full",{}))
    if (not set(ORIGINAL).issubset(raw) or len(seeds)<3
            or any(set(group)!=seeds for group in raw.values())):
        raise ValueError("Need matching full, single-link and independent seed groups")
    out={}
    for name,first,second in (("geometry_alone","geometry","independent"),
                              ("context_alone","context","independent"),
                              ("geometry_given_context","full","context"),
                              ("context_given_geometry","full","geometry"),
                              ("both","full","independent")):
        out[name]=compare(raw[first],raw[second])
    # I = D-B-C+A, evaluated per seed before summarizing.
    def sum_scores(u,v):
        return {s:{k:raw[u][s][k]+raw[v][s][k] for k in raw[u][s]} for s in seeds}
    out["interaction"]=compare(sum_scores("full","independent"),sum_scores("geometry","context"))
    trials={}
    for arm,disabled in OFF.items():
        if arm not in raw:
            continue
        if disabled not in raw:
            raise ValueError("Missing disabled control")
        old=compare(raw["full"],raw[disabled])
        delta=compare(raw[arm],raw["full"])
        new=compare(raw[arm],raw[disabled])
        trials[arm]=dict(control=disabled,old_minus_off=old,new_minus_old=delta,new_minus_off=new,
                         positive_all=all(x["map50_95"]["wins"]==len(seeds) for x in (delta,new)))
    return out,trials


def verify_gradients(trace,arm):
    steps=[1,trace["updates"]//2+1,trace["updates"]]
    if [row["step"] for row in trace["gradients"]]!=steps:
        raise ValueError("Missing gradient sample")
    checks=active=0
    for row in trace["gradients"]:
        if set(row["branches"])!={"3","4"} or not 0<row["norm"]<math.inf:
            raise ValueError("Invalid scale or gradient norm")
        for level in row["branches"].values():
            if set(level)!={"geo","freq","ctx","project","gamma","g_to_f","f_to_c"}:
                raise ValueError("Missing branch")
            for k,v in level.items():
                off=(k=="g_to_f" and arm in ("independent","context","no_fft")
                     or k=="f_to_c" and arm in ("independent","geometry"))
                if not 0<=v<math.inf or off and v:
                    raise ValueError("Invalid gradient on branch")
                if not off:
                    checks+=1
                    active+=int(v>0)
    return dict(enabled=checks,nonzero=active)


def summarize_probes(paths,weights):
    by_id={d["checkpoint"]:(arm,seed) for arm in ("full",*OFF)
           for seed,d in weights[arm].items()}
    wanted={"fft":("fft_dc_fraction","fft_to_haar"),"haar":("wave_ll_change","wave_to_input_cosine"),
            "g2f":("g_to_mix_effect",),"f2c":("f_to_c_effect",)}
    output={}
    keys=None
    for path in paths:
        data=read(path.parent,path.name)
        if keys is None:
            keys=data["keys"]
        if (data["keys"]!=keys or data["split"]!="train" or data["images"]!=32
                or data["device"]!="cpu"):
            raise ValueError("Inconsistent feature sample")
        for digest,row in data["runs"].items():
            if digest not in by_id:
                raise ValueError("Unexpected or duplicate probe")
            arm,seed=by_id.pop(digest)
            for target,fields in wanted.items():
                if arm not in (target,"full"):
                    continue
                for level in ("P3","P4"):
                    for key in fields:
                        series=row["raw"][level][key]
                        if (len(series)!=32 or not all(math.isfinite(x) for x in series)
                                or statistics.median(series)!=row["medians"][level][key]):
                            raise ValueError("Invalid raw feature probe")
                        entry=output.setdefault(key,{}).setdefault(level,{}).setdefault(arm,{})
                        entry[seed]=statistics.median(series)
    if by_id:
        raise ValueError("Missing feature probe")
    for field in output.values():
        for level in field.values():
            for key,series in level.items():
                level[key]=dict(by_seed=series,mean=statistics.mean(series.values()),
                                sd=statistics.stdev(series.values()))
    return dict(paths=paths,keys=keys,summary=output)


def report(baseline,old,groups,targets=(),probes=()):
    base=read(baseline,"run.json")
    fixed=read(baseline,"metrics.json")
    if base["args"]["weights"] is not None or fixed["model"]["source"]!="wrist":
        raise ValueError("Use the fixed wrist detector as reference")
    counts={k:v["count"] for k,v in fixed["metrics"]["per_class"].items()}
    metrics(fixed,counts)
    files,raw,anchored,traces={},{},{},{}
    shared=code=target_code=None
    fixed_dirs=[d for g in targets for d in indexed(g,"localize-")]
    for f in list(old)+[d for g in groups for d in indexed(g)]+fixed_dirs:
        meta=read(f,"run.json")
        check_val(meta,base)
        a=meta["args"]
        arm,seed=a["mode"],a["seed"]
        frozen=f in fixed_dirs
        records=anchored if frozen else raw
        label="fixed_"+arm if frozen else arm
        if (frozen!=(a.get("assignment")=="frozen") or frozen and arm not in ORIGINAL
                or arm not in (*ORIGINAL,*ARMS) or seed in records.setdefault(arm,{})
                or a.get("unguarded") or a.get("weights") is not None):
            raise ValueError("Unexpected or repeated training group")
        info=read(f,"transfer.json")
        trace=read(f,"diagnostics.json")
        done=read(f,"completed.json")
        if (a["batch"]!=4 or a["size"]!=1024 or a["fp32"] or a["device"]!="cuda"
                or info["images"]!=a["train_limit"] or info["guard"]!=.0009
                or info["weights_sha256"]!=fixed["model"]["weights_sha256"]
                or done!=dict(epochs=1,images=info["images"],updates=math.ceil(info["images"]/4))
                or trace["updates"]!=done["updates"] or any(v[2]!=0 for v in trace["guard_counts"])
                or len(trace["gradients"])!=3):
            raise ValueError("Incompatible or incomplete training")
        sig=({k:v for k,v in info.items() if k not in ("params","trainable")},
             [meta["code"][k] for k in ("model.py","blocks.py","balance.py","run.py")])
        if shared is None:
            shared=sig
        if shared!=sig:
            raise ValueError("Mismatched training images, weights or shared code")
        if arm in ARMS:
            here=(meta["code"]["signal_study.py"],meta["code"]["localize.py"])
            if code is None:
                code=here
            if here!=code:
                raise ValueError("Mixed candidate versions")
        if frozen:
            here=(meta["code"]["target_study.py"],meta["code"]["localize.py"])
            if target_code is None:
                target_code=here
            t=read(f,"targets.json")
            if (target_code!=here or t["steps"]!=done["updates"] or t["foreground"]<=0
                    or len(t["sha256"])!=64 or t!=traces.setdefault(seed,t)):
                raise ValueError("Fixed assignments differed between arms")
        row=read(f,"metrics.json")
        metrics(row,counts)
        changed=verify_checkpoint(f,arm,seed,info)
        records[arm][seed]=breakdown(row["metrics"],info["tail"])
        files.setdefault(label,{})[seed]=dict(folder=f.name,checkpoint=sha(f/"last.pt"),
              sampled=verify_gradients(trace,arm),guard=trace["guard_counts"],
              trainer=meta["code"]["localize.py"],trainable=info["trainable"],
              changed=changed,updates=done["updates"],gradients=trace["gradients"],
              coefficients=read(f,"effective.json")["coefficients"] if arm in ARMS else trace["links"])
    if groups and not set(ARMS).issubset(raw):
        raise ValueError("Need the six candidate and removal groups")
    factorial,trials=effects(raw)
    fixed_results={}
    if targets:
        if not {"full","geometry"}.issubset(anchored):
            raise ValueError("Compare both links and geometry alone under the frozen teacher")
        for arm,values in anchored.items():
            fixed_results["fixed_minus_dynamic_"+arm]=compare(values,raw[arm])
        fixed_results["fixed_context_given_geometry"]=compare(anchored["full"],anchored["geometry"])
        if set(anchored)==set(ORIGINAL):
            extra,_=effects(anchored)
            fixed_results.update({"fixed_"+k:v for k,v in extra.items()})
    feature_data=summarize_probes(probes,files) if probes else {}
    return dict(baseline=baseline.name,base_metrics=breakdown(fixed["metrics"],info["tail"]),
                fixed_raw=anchored,target_hashes=traces,assignment_effects=fixed_results,probes=feature_data,
                training=shared[0],weights=files,raw=raw,links=factorial,trials=trials)


def table(data):
    lines=["# Matched signal study","","Paired differences in percentage points, sample SD and positive count.",
           "","| Contrast | mAP50-95 | Fracture | Tail | Without text |","|---|---:|---:|---:|---:|"]
    def append(label,row):
        cells=[]
        for metric in ("map50_95","fracture","tail_macro","without_text"):
            t=row[metric]
            cells.append(f"{t['mean_pp']:+.5f} +/- {t['sd_pp']:.5f} ({t['wins']}/{len(t['by_seed_pp'])})")
        lines.append("| "+label+" | "+" | ".join(cells)+" |")
    for k,d in data["links"].items():
        append(k,d)
    for arm,v in data["trials"].items():
        for k in ("old_minus_off","new_minus_old","new_minus_off"):
            append(arm+" "+k,v[k])
    for name,row in data["assignment_effects"].items():
        append(name,row)
    if data["probes"]:
        lines+=["","Mean of per-seed medians across the same 32 training images.",
                "","| Feature | Level | Old | Replacement |","|---|---|---:|---:|"]
        for name,levels in data["probes"]["summary"].items():
            for level,models in levels.items():
                old=models["full"]["mean"]
                new=next(v["mean"] for k,v in models.items() if k!="full")
                lines.append(f"| {name} | {level} | {old:.7g} | {new:.7g} |")
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--old",type=Path,nargs="+",required=True)
    p.add_argument("--groups",type=Path,nargs="+",default=[])
    p.add_argument("--targets",type=Path,nargs="+",default=[])
    p.add_argument("--probes",type=Path,nargs="+",default=[])
    a=p.parse_args()
    torch.set_num_threads(3)
    try:
        data=report(a.baseline,a.old,a.groups,a.targets,a.probes)
        out=ROOT/"outputs/wrist39"/f"signal-report-{time.time_ns()}"
        out.mkdir()
        record(out/"report.json",data)
        (out/"table.md").write_text(table(data),encoding="utf8")
        print(out)
        print(table(data))
    except (TypeError,KeyError,RuntimeError,ValueError,OSError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
