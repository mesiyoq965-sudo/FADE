"""Measure inference-only edge removals on one fixed full checkpoint (no retraining)."""
import hashlib
from pathlib import Path

from .blocks import WristBlock
from .data import evaluate
from .model import read_checkpoint
from .run import check, new_run, parser, record, setup


def contrasts(scores):
    a,b,c,d = (scores[k] for k in ("independent","geometry","context","full"))
    return dict(geometry_alone=b-a, context_alone=c-a, geometry_given_context=d-c,
                context_given_geometry=d-b, both=d-a, interaction=d-b-c+a)


def scores(metrics, tail):
    pc = metrics["per_class"]
    result = {k:v["ap50_95"] for k,v in pc.items()}
    result["map50_95"] = metrics["map50_95"]
    if tail and all(k in pc for k in tail):
        result["tail_macro"] = sum(pc[k]["ap50_95"] for k in tail)/len(tail)
    return result


def effects(results, tail=()):
    values = {k:scores(v,tail) for k,v in results.items()}
    return {metric:contrasts({k:v[metric]*100 for k,v in values.items()}) for metric in values["full"]}


def main():
    p = parser(__doc__)
    p.add_argument("--weights", type=Path, required=True)
    a = check(p,p.parse_args())
    try:
        _, val, device, amp = setup(a)
        net, arch = read_checkpoint(a.weights)
        if arch["mode"] != "full":
            raise ValueError("Intervene on a full model")
        net.to(device).eval()
        folder = new_run("intervene",a,val)
        results = {}
        for mode in ("independent","geometry","context","full"):
            for m in net.modules():
                if isinstance(m,WristBlock):
                    m.use_geo = mode in ("geometry","full")
                    m.use_context = mode in ("context","full")
            results[mode] = evaluate(net,val,folder,device,amp)
            record(folder/(mode+".json"), results[mode])
            print(mode,results[mode]["map50_95"],results[mode]["fracture_ap"],flush=True)
        record(folder/"effects.json",dict(weights_sha256=hashlib.sha256(a.weights.read_bytes()).hexdigest(),
                                          effects_pp=effects(results), method="fixed weights"))
    except (ValueError,OSError,RuntimeError,FloatingPointError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
