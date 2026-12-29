"""Replay out-of-fold predictions and decompose interactions with the existing calibrator."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .compare import read
from .data import ROOT
from .localize import read_local
from .model import _load
from .module_report import sha
from .patch_curve_eval import checked,curve_summary,review,ORIGINS
from .patch_curves import ARMS,POLICIES,EPOCHS,infer
from .patch_features import selection
from .patch_train import source,BS,code
from .phase_eval import verify_locked
from .phase_model import refine
from .run import positive,record
from .task_eval import Matcher,pairs
from .task_features import reference,TAIL
from .task_fit import scale,iou
from .task_study import scores


def decomposition(e,c,d,q):
    if (e.ndim!=2 or not e.size or any(x.shape!=e.shape or
            not np.isfinite(x).all() for x in (e,c,d,q))):
        raise ValueError("Expected aligned, nonempty, finite matrices")
    e,c,d,q=[x.astype(float) for x in (e,c,d,q)]
    alone=e**2-(e-d)**2
    after=(e-c)**2-(e-c-q)**2
    overlap=-2*c*d
    remainder=2*(e-c)*(q-d)-q*q+d*d
    if not np.allclose(after-alone,overlap+remainder,atol=1.e-12,rtol=1.e-9):
        raise ValueError("Squared-error decomposition failed")
    denom=np.linalg.norm(c)*np.linalg.norm(d)
    return dict(n=len(e),alone=float(alone.mean()),after=float(after.mean()),
        overlap=float(overlap.mean()),remainder=float(remainder.mean()),
        cosine=float(np.sum(c*d)/denom) if denom else None,
        same=int((c*d>0).sum()),opposite=int((c*d<0).sum()),
        prior_mae=float(abs(c).mean()),new_mae=float(abs(d).mean()),
        gain_to_harm=int(((alone>0)&(after<0)).sum()),harm_to_gain=int(((alone<0)&(after>0)).sum()))


def diagnose(r,target,base,changed):
    out={}
    for k in (2,7):
        take=r[target["ix"],5]==k
        ix=target["ix"][take]
        gt=target["truth"][take].astype(float)
        length=scale(r[ix,6:10].astype(float))
        v,w,u,t=[z[ix,:4].astype(float) for z in (*base,*changed)]
        e,c,d,q=(gt-v)/length,(w-v)/length,(u-v)/length,(t-w)/length
        row=out[k]={}
        for name,axis in (("all",slice(None)),("lr",slice(0,None,2)),("tb",slice(1,None,2))):
            row[name]=decomposition(*(a[:,axis] for a in (e,c,d,q)))
        dv=iou(u,gt)-iou(v,gt)
        dw=iou(t,gt)-iou(w,gt)
        row["iou"]=dict(alone=float(dv.mean()),after=float(dw.mean()),
                        gain_to_harm=int(((dv>0)&(dw<0)).sum()),harm_to_gain=int(((dv<0)&(dw>0)).sum()))
    return out


def flips(r,bases,changed):
    x,y=[a.astype(np.int8)-b.astype(np.int8) for a,b in zip(changed,bases,strict=True)]
    out={}
    for k in (2,7):
        v,w=x[r[:,5]==k],y[r[:,5]==k]
        out[k]=dict(voted=int((v!=0).sum()),weighted=int((w!=0).sum()),
                    same=int((v*w>0).sum()),opposite=int((v*w<0).sum()),
                    voted_net=v.sum(0).tolist(),weighted_net=w.sum(0).tolist())
    return out


def graph(root,d):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    font=Path("C:/Windows/Fonts/msyh.ttc")
    from matplotlib.font_manager import FontProperties
    prop=FontProperties(fname=font) if font.exists() else None
    def label(c,e):
        return c if prop else e
    fig=Figure(figsize=(11,4.4),dpi=150,layout="constrained")
    FigureCanvasAgg(fig)
    left,right=fig.subplots(1,2)
    colors=("#175e85","#c77221","#26826e")
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.axhline(0,color="#555555",lw=.7)
    for j,(p,name) in enumerate(zip(("fit","select","outer"),("拟合","内层选轮","外层评价"),strict=True)):
        y=np.asarray([[0.,*v["joint"]["curves"][p]["loss_delta"]] for v in d["learning"].values()])*1.e6
        left.plot(EPOCHS,y.mean(0),color=colors[j],marker=("o","s","^")[j],
                  ls=("-","--",":")[j],label=label(name,p),lw=2)
    left.set_xticks(EPOCHS)
    left.set_xlabel(label("训练轮次","Epoch"),fontproperties=prop)
    left.set_title(label("联合门相对零门的患者平均损失变化（百万分之一）","Joint gate loss difference x 1e6"),fontproperties=prop)
    left.legend(prop=prop,frameon=False)
    x=np.arange(3)
    for i,k in enumerate(ORIGINS):
        t=d["scores"][k]
        v=[100*(t["eight_boost"][s]["original"]["fracture"]-t["zero"][s]["original"]["fracture"])
           for s in ("0","1","2")]
        rect=right.bar(x+(i-.5)*.38,v,.36,color=colors[i],label=label(("仅邻框投票","投票加旧校准器")[i],k))
        right.bar_label(rect,fmt="%+.3f",padding=3,fontsize=9)
    right.set_xticks(x,["Seed 0","Seed 1","Seed 2"])
    right.set_title(label("放大版联合门第 8 轮的骨折 AP 变化（百分点）","Boost at epoch 8, fracture AP change (pp)"),fontproperties=prop)
    right.margins(y=.28)
    right.legend(prop=prop,frameon=False,loc="lower center",ncol=2)
    fig.suptitle(label("训练患者四折筛查  |  左图为未放大版本，右图为同一增量作用于两种原点",
        "Training pool only  |  Direct gate loss and amplified gate AP"),fontproperties=prop,fontsize=14)
    fig.savefig(root/"learning.png")


@torch.inference_mode()
def audit(a):
    root=ROOT/"outputs/wrist39"/f"curve-audit-{time.time_ns()}"
    root.mkdir()
    print("Output",root,flush=True)
    deadline=time.monotonic()+a.minutes*60
    def stop():
        if time.monotonic()>=deadline or (root/"STOP").exists():
            raise RuntimeError("Stopped before next replay")
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    d=checked(a.report)
    if (d["source"]!=sha(Path(__file__).with_name("patch_curve_eval.py")) or
            set(d["runs"])!={"0","1","2"}):
        raise ValueError("Stale combined report")
    out=dict(report=a.report,digest=sha(a.report/"completed.json"),audit=sha(Path(__file__)),
             probes=0,verified=0,seeds={})
    for key,path in d["runs"].items():
        stop()
        s=int(key)
        path=Path(path)
        src=checked(path)
        fit=Path(src["fit"])
        meta=checked(fit)
        cache=Path(meta["args"]["cache"])
        if (src["seed"]!=s or meta["seed"]!=s or src["source"]!=d["source"] or
                d["hashes"][key]!=sha(path/"report.json") or src["fit_sha"]!=sha(fit/"completed.json")
                or meta["code"]!=code() or meta["cache"]!=sha(cache/"completed.json")
                or meta["script"]!=sha(Path(__file__).with_name("patch_curves.py"))
                or curve_summary(fit,meta)!=d["learning"][key]):
            raise ValueError("Inconsistent nested run")
        data,target,folds,_,_,coord=source(cache,s)
        r,o=data["rows"],data["offsets"]
        size=scale(r[:,6:10].astype(float))
        with np.load(fit/"oof.npz",allow_pickle=False) as z:
            delta=z["delta"]
            if not np.array_equal(z["folds"],folds):
                raise ValueError("Patient assignment mismatch")
        old=Path(read(cache,"inputs.json")["fit"])
        with np.load(old/f"oof-{s}.npz",allow_pickle=False) as z:
            coord["voted"]=.5*z["weighted"]
        head=read_local(reference(s)[0]).eval().requires_grad_(False).to("cuda").model[-1]
        for f in range(4):
            state=_load(fit/f"gates-{f}.pt")
            epochs=meta["folds"][str(f)]["selection"]["epoch"]
            for j in (0,1):
                ids=selection(r,j)
                loc=np.flatnonzero(folds[ids]==f)
                arr=np.load(cache/f"p{j+3}.npy",mmap_mode="r",allow_pickle=False)
                for pick in (loc[:BS],loc[(len(loc)-1)//BS*BS:]):
                    keep=ids[pick]
                    test=infer(head,j,arr,pick,scale(r[keep,6:10]),state[j],epochs,"cuda",stop)
                    if not np.array_equal(test,delta[:,:,keep]):
                        raise ValueError("Restored gate is different")
                    out["probes"]+=1
        matcher=Matcher(data)
        fixed,tp0=matcher.score(r[:,:6].copy())
        lock=np.isin(r[:,5],(*TAIL,4))|(r[:,10]==5)
        ij=pairs(r,o)
        def score(origin,k,shift):
            stop()
            pred,_=refine(r,o,dict(single=shift),"single",{2:0.,7:0.},ij)
            raw,hits=matcher.score(pred)
            verify_locked(r,raw,fixed,hits,tp0)
            if not np.array_equal(pred[lock],r[lock,:6]) or not np.array_equal(pred[:,4:],r[:,4:6]):
                raise ValueError("Protected boxes or ranking changed")
            calc=scores(pred,hits,raw,fixed)
            if calc!=d["scores"][origin][k][key] or calc!=src["results"][origin][k]["scores"]:
                raise ValueError("Recomputed AP mismatch")
            out["verified"]+=1
            return pred,hits
        base,hits0=zip(*(score(k,"zero",coord[k]) for k in ORIGINS))
        result=out["seeds"][key]={}
        for i,policy in enumerate(POLICIES):
            packed=[]
            for j,k in enumerate(ORIGINS):
                with np.load(path/f"{k}-{policy}.npz",allow_pickle=False) as z:
                    if int(z["length"])!=len(r) or not np.array_equal(np.packbits(hits0[j],axis=0),z["baseline"]):
                        raise ValueError("Baseline bits differ")
                    packed.append({name:z[name] for name in ARMS})
            for j,name in enumerate(ARMS):
                label=policy+"_"+name
                pred,hits=zip(*(score(k,label,coord[k]+delta[i,j]/size) for k in ORIGINS))
                if any(not np.array_equal(t[name],np.packbits(h,axis=0))
                       for t,h in zip(packed,hits,strict=True)):
                    raise ValueError("Hit bits differ")
                result[label]=dict(geometry=diagnose(r,target,base,pred),flips=flips(r,hits0,hits))
            print("replayed",s,policy,"outputs",out["verified"],flush=True)
    for k in ORIGINS:
        if json.loads(json.dumps(review(d["scores"][k])))!=d["checks"][k]:
            raise ValueError("Screening result mismatch")
    graph(root,d)
    record(root/"report.json",out)
    record(root/"completed.json",{k:sha(root/k) for k in ("report.json","learning.png")})
    print("verified",out["verified"],"CUDA batches",out["probes"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--minutes",type=positive,default=10)
    a=p.parse_args()
    if not torch.cuda.is_available() or a.minutes>60 or not a.report.is_dir():
        p.error("Expected CUDA, report directory and <=60 minutes")
    try:
        with threadpool_limits(limits=2):
            audit(a)
    except (RuntimeError,OSError,TypeError,ValueError,KeyError,IndexError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
