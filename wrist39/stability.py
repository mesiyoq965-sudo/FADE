"""Audit paired seeds of the protected box-only experiment against a fixed baseline."""
import argparse
import hashlib
import math
import statistics
import time
from pathlib import Path

import torch

from .compare import metrics,read
from .data import NAMES
from .intervene import scores
from .localize import GUARD,make_model,read_local
from .run import record, seed_all


def breakdown(row,tail):
    """Sensitivity analysis only. The eight-class macro remains primary."""
    result=scores(row,tail)
    result["map50"]=row["map50"]
    for key,omit in (("without_text",{"text"}),("without_text_fracture",{"text","fracture"})):
        result[key]=statistics.mean(v["ap50_95"] for k,v in row["per_class"].items() if k not in omit)
    return result


def audit_model(folder,flags,info):
    seed_all(flags["seed"])
    tail = [i for i,name in NAMES.items() if name in info["tail"]]
    net,base_info = make_model(tail,flags["mode"])
    loaded = read_local(folder/"last.pt")
    if base_info["weights_sha256"]!=info["weights_sha256"] or loaded.model[-1].nl!=3:
        raise ValueError("Baseline weights or prediction levels changed")
    for block in loaded.model[-1].adapters:
        if (block.use_geo,block.use_context)!=(flags["mode"] in ("geometry","full"),
                                               flags["mode"] in ("context","full")):
            raise ValueError("Checkpoint connection flags do not match the run")
    original=net.state_dict()
    updates={}
    for name,value in loaded.state_dict().items():
        if not torch.isfinite(value).all():
            raise ValueError("Nonfinite parameter")
        if torch.equal(value,original[name]):
            continue
        if ".adapters." not in name:
            raise ValueError("Unexpected change in a frozen tensor: "+name)
        updates[name]=(value-original[name]).norm().item()
    if not updates:
        raise ValueError("No learned changes")
    for i in (0,1):
        for part in ("geo.","freq.","ctx.","project.","gamma_logit"):
            if not any(f".adapters.{i}.{part}" in k for k in updates):
                raise ValueError("Missing branch update: "+part)
    return updates


def training_hash(folder,meta):
    """Normalize only the known diagnostic fix for a disconnected link."""
    source=(folder/"source"/"localize.py").read_bytes()
    if hashlib.sha256(source).hexdigest()!=meta["code"]["localize.py"]:
        raise ValueError("Local adaptation source snapshot changed")
    text=source.decode("utf-8-sig").replace("\r\n","\n")
    old='        row["g_to_f"],row["f_to_c"]=block.link_logits.grad.detach().abs().tolist()'
    new='''        link_grad=block.link_logits.grad
        if link_grad is None:
            if block.use_geo or block.use_context:
                raise RuntimeError("Missing gradient on an enabled connection")
            row["g_to_f"],row["f_to_c"]=0.,0.
        else:
            row["g_to_f"],row["f_to_c"]=link_grad.detach().abs().tolist()'''
    return hashlib.sha256(text.replace(old,new,1).encode()).hexdigest()


def paired_stats(enabled,other):
    if set(enabled["raw"])!=set(other):
        raise ValueError("Incomplete paired scores")
    differences={}
    for k in enabled["summary"]:
        values=[100*(enabled["raw"][s]["scores"][k]-other[s]["scores"][k])
                for s in enabled["seeds"]]
        differences[k]=dict(by_seed_pp=dict(zip(enabled["seeds"],values)),
                            mean_pp=statistics.mean(values),sd_pp=statistics.stdev(values),
                            wins=sum(v>0 for v in values))
    return differences


def paired_delta(enabled,control):
    if (enabled["mode"]!="full" or control["mode"]!="independent"
            or enabled["seeds"]!=control["seeds"] or enabled["protocol"]!=control["protocol"]):
        raise ValueError("Need matched full and independent runs on identical seeds and data")
    return paired_stats(enabled,control["raw"])


def guard_ablation(result,folders):
    """Match on actual checkpoint bytes, regardless of directory order or eval seed."""
    by_hash={v["checkpoint_sha256"]:s for s,v in result["raw"].items()}
    if len(by_hash)!=len(result["raw"]) or len(folders)!=len(by_hash):
        raise ValueError("Expected one distinct checkpoint and guard control per training seed")
    matched={}
    for folder in folders:
        meta=read(folder,"run.json")
        row=read(folder,"metrics.json")
        seed=by_hash.get(row["sha256"])
        if seed is None or seed in matched or not meta["args"]["unguarded"] or not meta["args"]["weights"]:
            raise ValueError("Missing, duplicate or incompatible guard control")
        protocol=result["protocol"]
        if (meta["val_keys_sha256"]!=protocol["val"] or meta["manifest_sha256"]!=protocol["manifest"]
                or meta["metrics"]!=protocol["metrics"] or meta["torch"]!=protocol["torch"]
                or meta["numpy"]!=protocol["numpy"] or training_hash(folder,meta)!=protocol["training_hash"]
                or any(meta["code"][k]!=v for k,v in protocol["code"].items())
                or any(meta["args"][k]!=protocol["args"][k] for k in ("size","batch","device","fp32","val_limit"))):
            raise ValueError("Mismatched guard evaluation")
        metrics(row,protocol["counts"])
        matched[seed]=dict(folder=folder.name,checkpoint_sha256=row["sha256"],
                           scores=breakdown(row["metrics"],result["tail"]))
    return dict(raw=matched,guard_minus_unguarded=paired_stats(result,matched))


def audit(baseline,folders):
    base = read(baseline,"run.json")
    fixed = read(baseline,"metrics.json")
    if base["args"]["weights"] is not None or fixed["model"]["source"]!="wrist":
        raise ValueError("Expected the fixed detector")
    counts = {k:v["count"] for k,v in fixed["metrics"]["per_class"].items()}
    metrics(fixed,counts)
    shared = None
    runs = {}
    for folder in folders:
        meta = read(folder,"run.json")
        flags = meta["args"]
        seed = flags["seed"]
        info = read(folder,"transfer.json")
        done = read(folder,"completed.json")
        trace = read(folder,"diagnostics.json")
        row = read(folder,"metrics.json")
        keys = ("size","batch","device","fp32","val_limit")
        if (seed in runs or flags["weights"] is not None or flags["unguarded"] or info["guard"]!=GUARD
                or base["val_keys_sha256"]!=meta["val_keys_sha256"] or base["metrics"]!=meta["metrics"]
                or any(base["args"][k]!=flags[k] for k in keys)
                or base["torch"]!=meta["torch"] or base["numpy"]!=meta["numpy"]
                or base["code"]["data.py"]!=meta["code"]["data.py"]
                or base["manifest_sha256"]!=meta["manifest_sha256"]
                or fixed["model"]["weights_sha256"]!=info["weights_sha256"]):
            raise ValueError("Unmatched baseline, duplicated seed or unprotected run")
        if (info["images"]!=flags["train_limit"] or done["epochs"]!=1 or done["images"]!=info["images"]
                or done["updates"]!=math.ceil(info["images"]/flags["batch"])
                or done["updates"]!=trace["updates"] or any(g[2]!=0 for g in trace["guard_counts"])):
            raise ValueError("Incomplete or failed run")
        contract=dict(args={k:v for k,v in flags.items() if k not in ("mode","seed","seeds")},
                      training_hash=training_hash(folder,meta),
                      metrics=meta["metrics"],counts=counts,torch=meta["torch"],numpy=meta["numpy"],
                      code={k:meta["code"][k] for k in ("model.py","blocks.py","balance.py","run.py","data.py")},
                      transfer=info,manifest=meta["manifest_sha256"],val=meta["val_keys_sha256"])
        signature=(flags["mode"],contract)
        if shared is None:
            shared = signature
        if signature!=shared:
            raise ValueError("Unpaired training protocol")
        metrics(row,counts)
        updates = audit_model(folder,flags,info)
        probes = trace["gradients"]
        checked = {}
        for layer in ("3","4"):
            names = list(probes[0]["branches"][layer])
            checked[layer] = {k:sum(p["branches"][layer][k]>0 for p in probes) for k in names}
        runs[seed]=dict(folder=folder.name, updates=done["updates"],changed_tensors=updates,
                        checkpoint_sha256=hashlib.sha256((folder/"last.pt").read_bytes()).hexdigest(),
                        gradients_nonzero=checked, gradient_probes=len(probes),links=trace["links"],
                        guard_counts=trace["guard_counts"],source_sha256=meta["code"]["localize.py"],
                        scores=breakdown(row["metrics"],info["tail"]))
    if len(runs)<3:
        raise ValueError("At least three distinct seeds required")
    ref = breakdown(fixed["metrics"],info["tail"])
    summary = {}
    for key,value in ref.items():
        values=[row["scores"][key] for row in runs.values()]
        summary[key]=dict(baseline_pct=100*value,mean_pct=100*statistics.mean(values),
                          sd_pp=100*statistics.stdev(values),delta_pp=100*(statistics.mean(values)-value),
                          min_delta_pp=100*(min(values)-value),wins=sum(v>value for v in values))
    return dict(mode=shared[0],baseline=baseline.name,seeds=sorted(runs),tail=info["tail"],
                protocol=shared[1],raw=runs,summary=summary)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--baseline",required=True,type=Path)
    p.add_argument("--runs",required=True,type=Path,nargs="+")
    p.add_argument("--controls",type=Path,nargs="+",help="paired independent runs for a full group")
    p.add_argument("--without-guard",type=Path,nargs="+",help="same weights evaluated with --unguarded")
    a=p.parse_args()
    torch.set_num_threads(3)
    try:
        result=audit(a.baseline,a.runs)
        if a.controls:
            control=audit(a.baseline,a.controls)
            result["full_minus_independent"]=paired_delta(result,control)
            result["control"]=control
        if a.without_guard:
            result["guard_control"]=guard_ablation(result,a.without_guard)
        path=a.baseline.parent/f"stability-{time.time_ns()}.json"
        record(path,result)
        print(path)
        for k in ("map50_95","fracture","tail_macro"):
            print(k,result["summary"][k])
            if a.controls:
                print("paired (pp)",result["full_minus_independent"][k])
            if a.without_guard:
                print("guard (pp)",result["guard_control"]["guard_minus_unguarded"][k])
    except (KeyError,OSError,TypeError,RuntimeError,ValueError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
