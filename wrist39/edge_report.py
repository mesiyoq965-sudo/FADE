"""Audit matched retraining, original AP, stable tie ordering and protected outputs."""
import argparse
import hashlib
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from .compare import read
from .data import NAMES,ROOT
from .edge import MODES,make_edge,read_edge
from .module_report import check_val,compare,sha
from .output_edge import make_output,read_output
from .post_guard import cache,replay
from .run import record,seed_all
from .signal_report import indexed,verify_checkpoint,verify_gradients
from .tail_audit import measure

OLD=("geometry","full","independent")
ORDERS=("original","stable")


def summarize(pc,tail):
    if set(pc)!=set(NAMES.values()) or not all(0<=v<=1 for v in pc.values()):
        raise ValueError("Invalid AP")
    return dict(**pc,map50_95=statistics.mean(pc.values()),
                tail_macro=statistics.mean(pc[k] for k in tail),
                without_text=statistics.mean(v for k,v in pc.items() if k!="text"))


def checked_cache(root,name):
    saved=read(root,name+".json")
    path=root/(name+".npz")
    if saved.pop("cache_sha256")!=sha(path):
        raise ValueError("Rank cache changed")
    with np.load(path,allow_pickle=False) as raw:
        if (len(raw["offsets"])!=3987 or len(raw["gt"])==0 or set(raw.files)!={"gt","offsets","tp","rows"}
                or raw["tp"].dtype!=np.bool_ or not np.isin(raw["rows"][:,5],list(NAMES)).all()):
            raise ValueError("Invalid saved detections")
        if measure(**raw)!=saved:
            raise ValueError("Recomputed AP or prediction hashes differ")
        gt_hash=hashlib.sha256(raw["gt"].tobytes()).hexdigest()
    return saved,gt_hash


def check_edge(folder,arm,seed,info):
    seed_all(seed)
    tail=[k for k,v in NAMES.items() if v in info["tail"]]
    builder,restore=(make_output,read_output) if arm=="output" else (make_edge,read_edge)
    init,src=builder(tail,arm)
    net=restore(folder/"last.pt")
    if (src["weights_sha256"]!=info["weights_sha256"] or net.model[-1].nl!=3
            or sum(p.numel() for p in net.parameters() if p.requires_grad)!=info["trainable"]):
        raise ValueError("Detector or parameter count changed")
    original=init.state_dict()
    changed=[]
    for k,v in net.state_dict().items():
        if not torch.isfinite(v).all():
            raise ValueError("Nonfinite parameter")
        if not torch.equal(v,original[k]):
            if ".adapters." not in k:
                raise ValueError("Frozen parameter changed")
            changed.append(k)
    coeff=[]
    for i,m in enumerate(net.model[-1].adapters):
        if (not m.use_geo or not m.use_context or m.ctx.mode!=arm or not m.link_logits.detach().ne(0).all()
                or arm!="scalar" and m.ctx.delta.detach().std()==0):
            raise ValueError("Link not active")
        for part in ("geo.","freq.qkv.","freq.wave.","ctx.","project.","pyramid.","fuse."):
            if not any(f".adapters.{i}.{part}" in k for k in changed):
                raise ValueError("Missing branch update")
        coeff.append(m.ctx.coefficient(.5*m.link_logits[1].tanh()).detach().flatten().tolist())
    if read(folder,"coefficients.json")!={"strengths":coeff}:
        raise ValueError("Incorrect context coefficients")
    return changed


def contrasts(raw,checks):
    seeds=set(raw["geometry"])
    if (len(seeds)<3 or any(set(group)!=seeds for group in raw.values())
            or not set(OLD).issubset(raw) or len(raw)>3 and not set(MODES).issubset(raw)):
        raise ValueError("Use complete matched seed groups")
    pairs=[("geometry","independent"),("full","geometry")]
    if "partial" in raw:
        pairs+=[(x,"geometry") for x in MODES]
        pairs+=[("partial",x) for x in ("full","independent","channel","scalar")]
        if "output" in raw:
            pairs+=[("output",x) for x in ("geometry","full","independent","partial")]
    out={}
    for left,right in pairs:
        out[left+"_minus_"+right]={}
        for order in ORDERS:
            old={s:raw[right][s][order] for s in seeds}
            new={s:raw[left][s][order] for s in seeds}
            out[left+"_minus_"+right][order]=compare(new,old)
    accepted=False
    if "partial" in raw:
        d=out["partial_minus_geometry"]
        accepted=(all(d[k]["map50_95"]["wins"]==len(seeds) for k in ORDERS)
                  and all(not v["different_boxes"] and not v["different_matches"]
                          for arm in ("geometry","partial") for v in checks[arm].values()))
    return out,accepted


def report(audit,queues,baseline,extra=None):
    base=read(baseline,"run.json")
    ref=read(baseline,"metrics.json")
    done=read(audit,"completed.json")
    meta=read(audit,"run.json")
    check_val(meta,base)
    fixed,gt=checked_cache(audit,"baseline")
    if (done["baseline"]!=ref["model"]["weights_sha256"] or ref["model"]["source"]!="wrist"
            or any(abs(v-ref["metrics"]["per_class"][k]["ap50_95"])>1e-12
                   for k,v in fixed["original"].items())):
        raise ValueError("Fixed detector mismatch")
    old=[audit.parent/name for name in done["weights"]]
    if {Path(f).parent.name for f in meta["args"]["weights"]}!=set(done["weights"]):
        raise ValueError("Incomplete original re-evaluation")
    new=[f for root in queues for f in indexed(root,"edge-")]
    if extra is not None:
        if not queues:
            raise ValueError("Include original experiment queues for the additional trial")
        new.extend(indexed(extra,"output-"))
    raw,checks,after,protected={},{},{},{}
    original_cache=cache(audit,"baseline")
    shared=code=None
    for f in old+new:
        origin=f in old
        meta=read(f,"run.json")
        a=meta["args"]
        mode,s=a["mode"],a["seed"]
        check_val(meta,base)
        if (mode not in (OLD if origin else (*MODES,"output")) or a.get("assignment") or a.get("weights")
                or a["train_limit"]!=2048 or s in raw.setdefault(mode,{})):
            raise ValueError("Unexpected or duplicate training run")
        info=read(f,"transfer.json")
        trace=read(f,"diagnostics.json")
        if (read(f,"completed.json")!={"epochs":1,"updates":512,"images":2048}
                or info["images"]!=2048 or info["guard"]!=.0009 or trace["updates"]!=512
                or any(v[2] for v in trace["guard_counts"]) or info["weights_sha256"]!=done["baseline"]):
            raise ValueError("Incomplete training or protected box changed")
        signature=({k:v for k,v in info.items() if k not in ("params","trainable")},
                   [meta["code"][k] for k in ("model.py","blocks.py","balance.py","data.py","run.py")])
        if shared is None:
            shared=signature
        if shared!=signature:
            raise ValueError("Mismatched weights, sample order, code or protected classes")
        digest=sha(f/"last.pt")
        if origin:
            if digest!=done["weights"][f.name]:
                raise ValueError("Original checkpoint changed")
            row,target=checked_cache(audit,f.name)
            changed=verify_checkpoint(f,mode,s,info)
        else:
            here=[meta["code"][k] for k in ("edge.py","localize.py","tail_audit.py")]
            if code is None:
                code=here
            if code!=here:
                raise ValueError("Mixed versions")
            row,target=checked_cache(f,"ranks")
            changed=check_edge(f,mode,s,info)
        scores=read(f,"metrics.json")["metrics"]
        if (gt!=target or scores["images"]!=3986 or scores["classes"]!=8 or any(
                abs(v-scores["per_class"][k]["ap50_95"])>1e-12 for k,v in row["original"].items())):
            raise ValueError("Different labels or unexplained AP drift")
        tail=info["tail"]
        def diff(field):
            return [k for k in tail if row["details"][k][field]!=fixed["details"][k][field]]
        checks.setdefault(mode,{})[s]=dict(folder=f.name,weights=digest,trainable=info["trainable"],
                changed=changed,gradients=verify_gradients(trace,mode),reached_cap=row["reached_cap"],
                different_boxes=diff("boxes_sha256"),different_matches=diff("tp_sha256"),
                details=row["details"])
        raw[mode][s]={order:summarize(row[order],tail) for order in ORDERS}
        inputs=cache(audit,f.name) if origin else cache(f,"ranks")
        guarded,changed_images=replay(original_cache,inputs,[k for k,v in NAMES.items() if v in tail])
        if any(guarded["details"][k]!=fixed["details"][k]
               or guarded["stable"][k]!=fixed["stable"][k] for k in tail):
            raise ValueError("Output guard did not restore original tail detections")
        protected.setdefault(mode,{})[s]=dict(changed_images=changed_images,
                different_boxes=[],different_matches=[],result=guarded)
        after.setdefault(mode,{})[s]={order:summarize(guarded[order],tail) for order in ORDERS}
    comparisons,accepted=contrasts(raw,checks)
    final,passed=contrasts(after,protected)
    if accepted:
        delta=comparisons["partial_minus_geometry"]["stable"]
        accepted=all(min(delta[name]["by_seed_pp"].values())>=0 for name in tail)
    return dict(baseline=baseline.name,audit=audit.name,queues=queues,extra=extra,fixed=fixed,training=shared[0],
                protected=protected,guarded_raw=after,guarded_comparisons=final,guarded_accepted=passed,
                raw=raw,checks=checks,comparisons=comparisons,accepted=accepted)


def table(result):
    lines=["# Context connection study","","Paired differences in percentage points, sample SD and wins.",
           "","| Trial | Order | mAP50-95 | Fracture | Five rare classes | Excluding text |",
           "|---|---|---:|---:|---:|---:|"]
    for key,tag in (("comparisons","pre"),("guarded_comparisons","post")):
        for name,d in result[key].items():
            for method,scores in d.items():
                row=[name,tag+" "+method]
                for metric in ("map50_95","fracture","tail_macro","without_text"):
                    v=scores[metric]
                    row.append(f"{v['mean_pp']:+.5f} +/- {v['sd_pp']:.5f} ({v['wins']}/{len(v['by_seed_pp'])})")
                lines.append("| "+" | ".join(row)+" |")
    lines+=["","| Arm | Seeds | Seeds with changed tail boxes | Seeds with changed matches |",
            "|---|---:|---:|---:|"]
    for mode,group in result["checks"].items():
        b,t=[sum(bool(v[k]) for v in group.values()) for k in ("different_boxes","different_matches")]
        lines.append(f"| {mode} | {len(group)} | {b} | {t} |")
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--queues",type=Path,nargs="+",default=[])
    p.add_argument("--extra",type=Path)
    a=p.parse_args()
    torch.set_num_threads(3)
    try:
        data=report(a.audit,a.queues,a.baseline,a.extra)
        root=ROOT/"outputs/wrist39"/f"edge-report-{time.time_ns()}"
        root.mkdir()
        record(root/"report.json",data)
        (root/"table.md").write_text(table(data),encoding="utf8")
        print(root)
        print(table(data))
    except (ValueError,TypeError,KeyError,RuntimeError,OSError,IndexError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
