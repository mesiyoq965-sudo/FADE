"""Verify constant-strength intervention, held-out routing, predictions and matched AP."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .adaptive import FIXED,FIELDS,MODES,RHO,describe,make_adaptive,read_adaptive
from .centered import make_centered,read_centered
from .compare import read
from .data import NAMES,ROOT
from .edge_report import OLD,ORDERS,checked_cache,report as controls,summarize,table
from .module_report import check_val,compare,sha
from .post_guard import cache,replay
from .run import record,seed_all
from .signal_report import indexed,verify_gradients


def validate_policy(f,mode):
    saved=read(f,"policy.json")
    path=f/"policy.npz"
    if (saved["archive"]!=sha(path) or saved["rho"]!=RHO or saved["fields"]!=list(FIELDS)):
        raise ValueError("Changed removal trace or nominal strength")
    phase="calibration" if mode.endswith("frozen") else "train"
    with np.load(path,allow_pickle=False) as data:
        expected={l+"_"+p for l in ("P3","P4") for p in (phase,"val")}
        if set(data.files)!=expected or set(saved["summary"])!=expected:
            raise ValueError("Missing trace")
        for level,c in (("P3",64),("P4",128)):
            for split,n in ((phase,2048),("val",3986)):
                key=level+"_"+split
                a=data[key]
                if a.shape!=(n,c,5) or describe(a)!=saved["summary"][key]:
                    raise ValueError("Invalid trace shape or edited summary")
                if mode in FIXED and not np.all(a[:,:,0]==FIXED[mode]):
                    raise ValueError("Fixed removal changed")
                if split=="val":
                    if mode=="learned" and not np.all(a[:,:,0]==a[0,0,0]):
                        raise ValueError("Layer-only control adapted to an image")
                    if mode in ("adaptive","centered") and saved["summary"][key]["within_channel_image_sd"]<=0:
                        raise ValueError("No input-dependent variation measured")
                    if mode.endswith("frozen"):
                        mean=data[level+"_calibration"][:,:,0].mean(0,dtype=np.float64).astype(np.float32)
                        if not np.all(a[:,:,0]==mean) or mean.tolist()!=saved["params"][level]:
                            raise ValueError("Mismatched calibration means")
    return saved


def verify_training(f,mode,seed,expected,policy):
    trace=read(f,"diagnostics.json")
    info=read(f,"transfer.json")
    if (read(f,"completed.json")!=dict(epochs=1,updates=512,images=2048) or trace["updates"]!=512
            or any(v[2]!=0 for v in trace["guard_counts"]) or policy["checkpoint"]!=sha(f/"last.pt")
            or {k:v for k,v in info.items() if k not in ("params","trainable")}!=expected):
        raise ValueError("Incomplete or inconsistent training")
    seed_all(seed)
    ids=[i for i,v in NAMES.items() if v in expected["tail"]]
    builder,restore=(make_centered,read_centered) if mode=="centered" else (make_adaptive,read_adaptive)
    base,src=builder(ids,mode)
    net=restore(f/"last.pt")
    if (src["weights_sha256"]!=info["weights_sha256"] or net.model[-1].nl!=3
            or sum(v.numel() for v in net.parameters() if v.requires_grad)!=info["trainable"]):
        raise ValueError("Inconsistent head, source or trainable count")
    ref=base.state_dict()
    changed=[]
    for name,t in net.state_dict().items():
        if not torch.isfinite(t).all():
            raise ValueError("Invalid checkpoint tensor")
        if not torch.equal(t,ref[name]):
            if ".adapters." not in name:
                raise ValueError("Frozen weights or buffers changed")
            changed.append(name)
    for i,m in enumerate(net.model[-1].adapters):
        if mode=="centered" and (m.ctx.seen.item()!=512 or not policy["fixed_validation_history"]):
            raise ValueError("Wrong history length or validation updates")
        params=dict(bias=float(m.link_logits[1].detach().tanh()),
                    weights=m.ctx.routing.detach().tolist() if mode in ("adaptive","centered") else [])
        if (m.ctx.mode!=mode or not m.use_context or not m.use_geo or m.link_logits[0].item()==0
                or (params["bias"]==0)!=(mode in FIXED) or params!=policy["params"][i]
                or any(v==0 for v in params["weights"])):
            raise ValueError("Missing or altered routing parameters")
        for part in ("geo.","freq.qkv.","freq.wave.","ctx.split.","project.","pyramid.","fuse."):
            if not any(f".adapters.{i}.{part}" in k for k in changed):
                raise ValueError("No branch update")
    # The old geometry mask checks the same case: only link 1 has a trainable scalar.
    sampled=verify_gradients(trace,"geometry" if mode in FIXED else "full")
    return dict(changed=changed,gradients=sampled,trainable=info["trainable"])


def compare_all(raw):
    expected={*OLD,*MODES,"frozen"}
    if "centered" in raw:
        expected.update(("centered","centered_frozen"))
    if set(raw)!=expected or any(set(rows)!={0,1,2} for rows in raw.values()):
        raise ValueError("Need three matched seeds per policy, including frozen")
    pairs=[(k,"geometry") for k in ("full",*MODES,"frozen")]
    pairs+=[("adaptive",k) for k in ("full","independent","half","learned","none","all","frozen")]
    pairs+=[("learned","half")]
    if "centered" in raw:
        pairs+=[("centered",k) for k in ("geometry","full","adaptive","half","learned","centered_frozen")]
        pairs+=[("centered_frozen","geometry")]
    return {a+"_minus_"+b:{order:compare({s:v[order] for s,v in raw[a].items()},
                                         {s:v[order] for s,v in raw[b].items()}) for order in ORDERS}
            for a,b in pairs}


def pass_both(results,name):
    return all(results[name][order]["map50_95"]["wins"]==3 for order in ORDERS)


def direction_change(dynamic,frozen):
    """Isolate the angle due to per-image conditioning with the same weights."""
    if (dynamic.shape!=frozen.shape or dynamic.ndim!=3 or dynamic.shape[-1]!=5
            or not np.array_equal(dynamic[:,:,2:4],frozen[:,:,2:4])):
        raise ValueError("Input signal or active mask changed in a matched intervention")
    active=dynamic[:,:,2]==1
    if not active.any():
        raise ValueError("No valid direction")
    shared=dynamic[:,:,3][active].astype(np.float64)
    errors=[]
    angles=[]
    for policy in (dynamic,frozen):
        removed=policy[:,:,0][active].astype(np.float64)
        phi=np.arctan2((1-removed)*np.sqrt(shared),np.sqrt(1-shared))
        errors.append(float(np.max(np.abs(np.sin(phi)**2-policy[:,:,4][active]))))
        angles.append(phi)
    if not np.isfinite(errors).all() or max(errors)>2e-5:
        raise ValueError("The measured common energy contradicts the angular model")
    diff=np.abs(angles[0]-angles[1])
    # Analytic chord length with fixed relative norm, not a downstream box metric.
    chord=2*RHO*np.sin(.5*diff)
    return dict(active=int(active.sum()),max_energy_error=max(errors),
                mean_angle_deg=float(np.degrees(diff).mean()),
                p95_angle_deg=float(np.percentile(np.degrees(diff),95)),
                mean_chord=float(chord.mean()),p95_chord=float(np.percentile(chord,95)))


def check_live(folder,ref,gt,weights,saved,locked):
    meta=read(folder,"run.json")
    check_val(meta,ref)
    run=read(folder,"metrics.json")
    predicted,target=checked_cache(folder,"ranks")
    if (meta["args"].get("lock_scores",False)!=locked or target!=gt or run["sha256"]!=weights
            or predicted!=saved["result"] or run["fallback"]!=[v["ordinal"] for v in saved["changed_images"]]):
        raise ValueError("Live GPU result differs from replay")
    return dict(folder=folder.name,seed=0,agrees=True,fallback=run["fallback"])


def score_lock(result,audit,locations,original,ids):
    """Separate sensitivity check: only use adaptations preserving all NMS ranks."""
    base=result["fixed"]
    tail=result["training"]["tail"]
    locked={}
    rows={}
    for mode,seeds in result["checks"].items():
        locked[mode]={}
        rows[mode]={}
        for seed,check in seeds.items():
            trial=cache(audit,check["folder"]) if mode in OLD else cache(locations[mode,seed],"ranks")
            output,edits=replay(original,trial,ids,lock_scores=True)
            if (any(output["details"][k]!=base["details"][k] or
                    any(output[order][k]!=base[order][k] for order in ORDERS) for k in tail)
                    or any(output["details"][k]["boxes"]!=base["details"][k]["boxes"]
                           for k in NAMES.values())):
                raise ValueError("Confidence lock did not preserve ranks or tail AP")
            locked[mode][seed]=dict(changed_images=edits,result=output)
            rows[mode][seed]={order:summarize(output[order],tail) for order in ORDERS}
    return dict(locked=locked,locked_raw=rows,locked_comparisons=compare_all(rows))


def report(audit,baseline,queues,frozen,live=None,centered=None,centered_frozen=None,locked_live=None):
    # Rebuild the old controls from weights, exact cached detections and their TP arrays.
    result=controls(audit,[],baseline)
    ref=read(baseline,"run.json")
    oldmeta=read(audit.parent/result["checks"]["geometry"][0]["folder"],"run.json")
    expected=result["training"]
    tail=expected["tail"]
    ids=[i for i,k in NAMES.items() if k in tail]
    original=cache(audit,"baseline")
    _,gt=checked_cache(audit,"baseline")
    code=None
    evidence={}
    if (centered is None)!=(centered_frozen is None):
        raise ValueError("Supply both exploratory queues or neither")
    rows=[d for root in queues for d in indexed(root,"adaptive-")]
    rows+=indexed(frozen,"frozen-")
    if centered is not None:
        rows+=indexed(centered,"centered-")+indexed(centered_frozen,"frozen-")
    sources={}
    matched={}
    locations={}
    for f in rows:
        meta=read(f,"run.json")
        check_val(meta,ref)
        args=meta["args"]
        mode,seed=args["mode"],args["seed"]
        static=mode.endswith("frozen")
        if (mode not in (*MODES,"frozen","centered","centered_frozen") or seed not in (0,1,2)
                or static!=f.name.startswith("frozen-") or seed in evidence.setdefault(mode,{})):
            raise ValueError("Wrong or duplicate arm/seed")
        common=("model.py","data.py","blocks.py","balance.py","run.py")
        if any(meta["code"][k]!=oldmeta["code"][k] for k in common):
            raise ValueError("Frozen network or data implementation changed")
        hashes=[meta["code"][k] for k in ("adaptive.py","localize.py","edge.py","tail_audit.py")]
        if code is None:
            code=hashes
        if hashes!=code:
            raise ValueError("Inconsistent policy implementation")
        for name in (["centered.py"] if mode.startswith("centered") else [])+(["freeze_policy.py"] if static else []):
            if sources.setdefault(name,meta["code"][name])!=meta["code"][name]:
                raise ValueError("Mixed intervention or centered policy versions")
        policy=validate_policy(f,mode)
        locations[mode,seed]=f
        if static:
            trained="adaptive" if mode=="frozen" else "centered"
            source=result["checks"][trained][seed]
            if (policy["source"]!=source["folder"] or policy["checkpoint"]!=source["weights"]
                    or policy["train_keys"]!=expected["train_keys_sha256"]
                    or read(f,"completed.json")!=dict(images=3986,calibration=2048)):
                raise ValueError("Different checkpoint or calibration images")
            with np.load(locations[trained,seed]/"policy.npz",allow_pickle=False) as dyn, \
                    np.load(f/"policy.npz",allow_pickle=False) as fixed:
                matched.setdefault(trained,{})[seed]={level:direction_change(
                    dyn[level+"_val"],fixed[level+"_val"]) for level in ("P3","P4")}
            train={}
        else:
            if args["train_limit"]!=2048:
                raise ValueError("Different training budget")
            train=verify_training(f,mode,seed,expected,policy)
        out,target=checked_cache(f,"ranks")
        stored=read(f,"metrics.json")["metrics"]
        if (target!=gt or stored["images"]!=3986 or stored["classes"]!=8
                or any(abs(stored["per_class"][k]["ap50_95"]-v)>1e-12 for k,v in out["original"].items())):
            raise ValueError("Stored AP or labels changed")
        guarded,edits=replay(original,cache(f,"ranks"),ids)
        if any(guarded["details"][k]!=result["fixed"]["details"][k]
               or guarded["stable"][k]!=result["fixed"]["stable"][k] for k in tail):
            raise ValueError("Final protected outputs or AP differ")
        evidence[mode][seed]=policy
        result["checks"].setdefault(mode,{})[seed]=dict(folder=f.name,weights=policy["checkpoint"],**train,
            different_boxes=[k for k in tail if out["details"][k]["boxes_sha256"]!=result["fixed"]["details"][k]["boxes_sha256"]],
            different_matches=[k for k in tail if out["details"][k]["tp_sha256"]!=result["fixed"]["details"][k]["tp_sha256"]])
        result["protected"].setdefault(mode,{})[seed]=dict(changed_images=edits,result=guarded)
        for key,view in (("raw",out),("guarded_raw",guarded)):
            result[key].setdefault(mode,{})[seed]={k:summarize(view[k],tail) for k in ORDERS}
    pre=compare_all(result["raw"])
    post=compare_all(result["guarded_raw"])
    result.pop("extra",None)
    result.update(queues=queues,frozen_queue=frozen,policy=evidence,comparisons=pre,guarded_comparisons=post,
                  intervention=matched,
                  accepted=pass_both(pre,"adaptive_minus_geometry"),
                  guarded_accepted=pass_both(post,"adaptive_minus_geometry"),
                  input_conditioned_gain=all(pass_both(post,"adaptive_minus_"+k)
                                             for k in ("half","learned","frozen")))
    if centered is not None:
        result.update(centered_queue=centered,centered_frozen_queue=centered_frozen,
            exploratory_accepted=pass_both(post,"centered_minus_geometry"),
            exploratory_input_gain=all(pass_both(post,"centered_minus_"+k)
                                       for k in ("half","learned","centered_frozen")))
    result.update(score_lock(result,audit,locations,original,ids))
    for key,folder,view in (("live",live,"protected"),("locked_live",locked_live,"locked")):
        if folder is not None:
            result[key]=check_live(folder,ref,gt,evidence["adaptive"][0]["checkpoint"],
                                   result[view]["adaptive"][0],view=="locked")
    return result


def render(result):
    lines=[table(result).replace("Context connection study","Fixed-strength context study"),
           "Pre and post refer to final output protection. The last drift table counts pre-protection differences.",
           "All post-protection tail detections, matching arrays and stable AP match the frozen detector.",
           "","Validation signal statistics. Means across seeds of per-channel measurements.",
           "","| Policy | Level | Mean removal | Within-channel SD over images | Shared before | Shared after | Max norm error |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for mode in (*MODES,"frozen","centered","centered_frozen"):
        if mode not in result["policy"]:
            continue
        for level in ("P3","P4"):
            rows=[d["summary"][level+"_val"] for d in result["policy"][mode].values()]
            keys=("lambda_mean","within_channel_image_sd","shared_before","shared_after")
            metrics=[f"{np.mean([r[k] for r in rows]):.6f}" for k in keys]
            lines.append("| "+" | ".join([mode,level,*metrics,f"{max(r['max_error'] for r in rows):.3g}"])+" |")
    lines+=["","Same weights, image-conditioned vs training-set channel means. "
            "Chord is the predicted norm of their difference divided by the context norm.",
            "","| Policy | Seed | Level | Mean angle (deg) | P95 angle (deg) | Mean chord | P95 chord | Max energy error |",
            "|---|---:|---|---:|---:|---:|---:|---:|"]
    for mode,seeds in result["intervention"].items():
        for seed,levels in seeds.items():
            for level,stats in levels.items():
                fields=("mean_angle_deg","p95_angle_deg","mean_chord","p95_chord","max_energy_error")
                lines.append("| "+" | ".join([mode,str(seed),level,*[f"{stats[k]:.6g}" for k in fields]])+" |")
    lines+=["","## Post-protection changes relative to the first connection alone",
            "","Stable order, in percentage points. Five protected classes contribute zero.",
            "","| Trial | Seed | Fallback images | mAP (%) | mAP delta | Fracture | Periosteal reaction | Text |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode,seeds in result["guarded_raw"].items():
        for seed in range(3):
            values=seeds[seed]["stable"]
            ref=result["guarded_raw"]["geometry"][seed]["stable"]
            count=len(result["protected"][mode][seed]["changed_images"])
            metrics=("map50_95","fracture","periosteal_reaction","text")
            delta=[100*(values[k]-ref[k]) for k in metrics]
            if abs(8*delta[0]-sum(delta[1:]))>1e-10:
                raise ValueError("Class deltas fail to explain mAP")
            row=[mode,str(seed),str(count),f"{100*values['map50_95']:.5f}",*[f"{v:+.5f}" for v in delta]]
            lines.append("| "+" | ".join(row)+" |")
    lines+=["","## Additional sensitivity check with every class and confidence locked",
            "","Separate from the main experiment. Tail AP equals the original detector in both orders.",
            "Fallback counts are for each trial arm. Differences are paired against geometry.",
            "","| Trial | Fallback images per seed | Original mAP delta (pp) | Stable mAP delta (pp) | Stable fracture delta (pp) |",
            "|---|---|---:|---:|---:|"]
    for mode,seeds in result["locked"].items():
        counts=", ".join(str(len(seeds[s]["changed_images"])) for s in range(3))
        row=[mode,counts]
        if mode in ("geometry","independent"):
            row.extend(["-"]*3)
        else:
            diff=result["locked_comparisons"][mode+"_minus_geometry"]
            for order,metric in (("original","map50_95"),("stable","map50_95"),("stable","fracture")):
                x=diff[order][metric]
                row.append(f"{x['mean_pp']:+.5f} +/- {x['sd_pp']:.5f} ({x['wins']}/3)")
        lines.append("| "+" | ".join(row)+" |")
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--queues",type=Path,nargs="+",required=True)
    p.add_argument("--frozen",type=Path,required=True)
    p.add_argument("--live",type=Path)
    p.add_argument("--locked-live",type=Path)
    p.add_argument("--centered",type=Path)
    p.add_argument("--centered-frozen",type=Path)
    a=p.parse_args()
    try:
        torch.set_num_threads(3)
        data=report(a.audit,a.baseline,a.queues,a.frozen,a.live,a.centered,a.centered_frozen,a.locked_live)
        output=ROOT/"outputs/wrist39"/f"adaptive-report-{time.time_ns()}"
        output.mkdir()
        record(output/"report.json",data)
        (output/"table.md").write_text(render(data),encoding="utf8")
        print(output)
        print(render(data))
    except (OSError,ValueError,KeyError,TypeError,IndexError,RuntimeError) as e:
        p.error(str(e))


if __name__=="__main__":
    main()
