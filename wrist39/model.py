"""Build a local YOLOv8n. Keep all parent C2f state names intact."""
import hashlib
import pickle
from copy import deepcopy
from pathlib import Path

import torch
import yaml
from torch import nn
from ultralytics.nn import tasks
from ultralytics.nn.modules import block, head, conv
from ultralytics.utils import DEFAULT_CFG

from .data import NAMES, ROOT

BASELINE = ROOT / "outputs/model_results1/YOLOv8n_Baseline_1024_Aligned/weights/best.pt"
COCO = ROOT / "yolov8n.pt"
MODES = ("plain", "independent", "geometry", "context", "full")


class EnhancedC2f(block.C2f):
    def __init__(self, original, enhancement):
        nn.Module.__init__(self)
        self.c, self.cv1, self.cv2, self.m = original.c, original.cv1, original.cv2, original.m
        self.enhancement = enhancement
        self.i, self.f, self.type = original.i, original.f, "EnhancedC2f"
        self.np = sum(p.numel() for p in self.parameters())

    def forward(self, x):
        return self.enhancement(super().forward(x))

    def forward_split(self, x):
        return self.enhancement(super().forward_split(x))


def build(mode="full", layers=(15, 18), gamma=.06, center_residual=False, links="legacy"):
    if (mode not in MODES or links not in ("legacy","bounded") or not isinstance(layers, (list, tuple)) or
            tuple(layers) not in ((15,), (18,), (15, 18)) or
            not all(type(i) is int for i in layers) or type(center_residual) is not bool
            or not isinstance(gamma,(int,float)) or not 0 < gamma < .5):
        raise ValueError("Invalid variant or layer selection")
    cfg = yaml.safe_load((Path(tasks.__file__).resolve().parents[1] / "cfg/models/v8/yolov8.yaml").read_text(encoding="utf8"))
    cfg.update(nc=len(NAMES), scale="n")
    net = tasks.DetectionModel(cfg, verbose=False)
    if mode != "plain":
        from .blocks import WristBlock
        for i in layers:
            c2f = net.model[i]
            if type(c2f) is not block.C2f:
                raise ValueError(f"Expected plain C2f at {i}")
            net.model[i] = EnhancedC2f(c2f, WristBlock(c2f.cv2.conv.out_channels, mode, gamma, center_residual, links))
    net.args = deepcopy(DEFAULT_CFG)
    net.args.box, net.args.cls, net.args.dfl = 7.5, .5, 1.5
    net.names = NAMES.copy()
    net.nc = len(NAMES)
    return net


def _load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, IndexError, KeyError, RuntimeError, TypeError) as exc:
        raise ValueError(f"Invalid or unsupported checkpoint: {path}") from exc


def transfer(net, source):
    if source not in ("coco", "wrist"):
        raise ValueError("Use coco or wrist initialization")
    path = COCO if source == "coco" else BASELINE
    allowed = [tasks.DetectionModel, nn.Sequential, nn.Conv2d, nn.BatchNorm2d, nn.SiLU,
               nn.ModuleList, nn.MaxPool2d, nn.Upsample, conv.Conv, conv.Concat,
               block.Bottleneck, block.C2f, block.SPPF, head.Detect, block.DFL, head.DFL, (block.DFL, "ultralytics.nn.modules.head.DFL")]
    with torch.serialization.safe_globals(allowed):
        ckpt = _load(path)
    if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model"), tasks.DetectionModel):
        raise ValueError(f"Expected a local detection model in {path}")
    loaded = ckpt["model"].float()
    if loaded.model[-1].nc != (80 if source == "coco" else len(NAMES)):
        raise ValueError("Unexpected checkpoint class count")
    state = loaded.state_dict()
    target = net.state_dict()
    keep = tasks.intersect_dicts(state, target)
    missing = sorted(k for k in target if k not in keep and ".enhancement." not in k)
    if missing and (source == "wrist" or any(not k.startswith("model.22.cv3.") for k in missing)):
        raise ValueError(f"Unexpected missing keys: {missing[:4]}")
    net.load_state_dict(keep, strict=False)
    counts = {}
    for i in (15, 18):
        keys = [k for k in target if k.startswith(f"model.{i}.") and ".enhancement." not in k]
        if not keys or any(not torch.equal(target[k], state[k]) for k in keys):
            raise ValueError(f"Incomplete C2f transfer at {i}")
        counts[str(i)] = len(keys)
    return dict(source=source, loaded=len(keep), c2f=counts, skipped=missing,
                weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read_checkpoint(path):
    ckpt = _load(Path(path))
    if not isinstance(ckpt, dict) or ckpt.get("format") != "wrist39-v1":
        raise ValueError("Expected a wrist39-v1 checkpoint")
    arch = ckpt.get("architecture")
    state = ckpt.get("state")
    required = {"mode","layers","gamma"}
    if (not isinstance(arch, dict) or not required <= set(arch) <= required | {"center_residual","links"}
            or not isinstance(state, dict) or not all(isinstance(k, str) and torch.is_tensor(v)
                                                      for k,v in state.items())):
        raise ValueError("Invalid wrist39 architecture or tensor state")
    net = build(**arch)
    net.load_state_dict(state, strict=True)
    return net, arch
