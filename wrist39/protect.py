"""Exploratory two-detector inference for classes with fewer than 100 training patients."""
import hashlib
from pathlib import Path

import torch
from torch import nn

from .compare import read
from .data import NAMES, evaluate
from .intervene import scores
from .model import build, read_checkpoint, transfer
from .run import check, new_run, parser, record, setup


class ProtectedDetector(nn.Module):
    """Route entire class predictions, retaining boxes from the corresponding detector."""
    def __init__(self, original, tuned, patients):
        super().__init__()
        if len(patients)!=len(NAMES) or not all(type(n) is int and n>=0 for n in patients):
            raise ValueError("Expected one count of distinct training patients per class")
        if original.names!=NAMES or tuned.names!=NAMES:
            raise ValueError("The two detectors must use the same eight classes")
        self.original, self.tuned = original,tuned
        self.names = NAMES.copy()
        self.register_buffer("protected",torch.tensor([n<100 for n in patients])[None,:,None])

    def forward(self,x):
        if self.training:
            raise RuntimeError("Use the protected detector in eval mode")
        old = self.original(x)[0]
        new = self.tuned(x)[0]
        return (self.combine(old,new),)

    def combine(self,old,new):
        if old.ndim!=3 or old.shape!=new.shape or old.size(1)!=4+len(NAMES):
            raise ValueError("Incompatible decoded detections")
        keep = torch.cat((old[:,:4],old[:,4:]*self.protected),dim=1)
        change = torch.cat((new[:,:4],new[:,4:]*(~self.protected)),dim=1)
        return torch.cat((keep,change),dim=2)


class SharedDetector(ProtectedDetector):
    """Evaluate the baseline trunk once. Reuse its features for both post-P3 paths."""
    def __init__(self, original, tuned, patients):
        super().__init__(original,tuned,patients)
        if len(original.model)!=23 or len(tuned.model)!=23:
            raise ValueError("Expected the local 23-layer detector")
        self.tuned = nn.ModuleList(list(tuned.model)[15:])

    @staticmethod
    def apply_path(layers,x,features):
        for layer in layers:
            if layer.i != len(features):
                raise ValueError("Unexpected feature index")
            source = layer.f
            if isinstance(source,int):
                inputs = x if source==-1 else features[source]
            else:
                inputs = [x if j==-1 else features[j] for j in source]
            x = layer(inputs)
            features.append(x if layer.i in (4,6,9,12,15,18,21) else None)
        return x

    def forward(self,x):
        if self.training:
            raise RuntimeError("Use the shared detector in eval mode")
        features = []
        layers = list(self.original.model)
        stem = self.apply_path(layers[:15],x,features)
        old = self.apply_path(layers[15:],stem,features.copy())[0]
        new = self.apply_path(self.tuned,stem,features.copy())[0]
        return (self.combine(old,new),)


def build_protected(run,shared=False):
    info = read(run,"transfer.json")
    meta = read(run,"run.json")
    done = read(run,"completed.json")
    if (info["images"]!=14403 or info["source"]!="wrist" or not meta["args"]["rapid"]
            or done["epochs"]!=1 or info["census"]["classes"]!=list(NAMES.values())):
        raise ValueError("Supply a completed one-pass training folder")
    baseline = build("plain")
    report = transfer(baseline,"wrist")
    if report["weights_sha256"]!=info["weights_sha256"]:
        raise ValueError("Baseline weights changed")
    net,arch = read_checkpoint(run/"best.pt")
    if arch["mode"]!=info["architecture"]["mode"]:
        raise ValueError("Architecture mismatch")
    patients = info["census"]["patients_per_class"]
    cls = SharedDetector if shared else ProtectedDetector
    return cls(baseline,net,patients).eval()


def main():
    p = parser(__doc__)
    p.add_argument("--run", type=Path,required=True)
    p.add_argument("--shared",action="store_true",help="share baseline layers 0-14 before both heads")
    a = check(p,p.parse_args())
    try:
        _,val,device,amp=setup(a)
        model=build_protected(a.run,a.shared)
        folder=new_run("shared" if a.shared else "protected",a,val)
        info = read(a.run,"transfer.json")
        result=evaluate(model.to(device),val,folder,device,amp)
        out=dict(method="shared trunk" if a.shared else "two-model exploratory routing before shared NMS",threshold=100,
                 protected=[NAMES[i] for i,k in enumerate(model.protected.flatten().tolist()) if k],
                 weights_sha256=hashlib.sha256((a.run/"best.pt").read_bytes()).hexdigest(),
                 baseline_sha256=info["weights_sha256"],parameters=sum(p.numel() for p in model.parameters()),
                 metrics=result,scores=scores(result,info["census"]["tail"]))
        record(folder/"metrics.json",out)
        print(out["protected"],out["scores"])
    except (KeyError,ValueError,TypeError,OSError,RuntimeError,FloatingPointError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
