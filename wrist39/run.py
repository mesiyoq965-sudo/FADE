"""Shared argument checks and machine-readable, non-overwriting experiment records."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import ROOT, WristData, loader, read_manifest


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parser(description):
    p = argparse.ArgumentParser(description=description, allow_abbrev=False)
    p.add_argument("--size", type=positive, default=1024)
    p.add_argument("--batch", type=positive, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--val-limit", type=positive, help="fixed validation subset for debugging")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p


def check(p, a):
    if not 128 <= a.size <= 2048 or a.size % 32:
        p.error("--size must be a multiple of 32 in [128, 2048]")
    if not 0 <= a.workers <= 16 or not 0 <= a.seed < 2**32:
        p.error("workers must be in [0,16] and seed in [0,2^32)")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable, use --device cpu")
    return a


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def setup(a):
    seed_all(a.seed)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    manifest = read_manifest()
    ds = WristData("val", manifest, a.size, a.batch, a.val_limit or 0)
    batches = loader(ds, a.batch, a.workers)
    return manifest, batches, torch.device(a.device), a.device == "cuda" and not a.fp32


def record(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False), encoding="utf8")
    os.replace(tmp, path)


def key_hash(keys):
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()


def new_run(name, a, batches):
    folder = ROOT / "outputs/wrist39" / (name + "-" + str(time.time_ns()))
    folder.mkdir(parents=True)
    print("Output", folder, flush=True)
    files = sorted(Path(__file__).parent.glob("*.py"))
    snapshot = folder / "source"
    snapshot.mkdir()
    for path in files:
        (snapshot / path.name).write_bytes(path.read_bytes())
    manifest = ROOT / "data1/dataset_split_patientwise_70_20_10.csv"
    record(folder / "run.json", dict(args=vars(a), argv=sys.argv, torch=torch.__version__,
        numpy=np.__version__, python=sys.version, opencv=cv2.__version__,
        version="wrist39-v1", image_count=len(batches.dataset),
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        val_keys_sha256=key_hash(batches.dataset.keys),
        code={p.name: hashlib.sha256((snapshot / p.name).read_bytes()).hexdigest() for p in files},
        metrics=dict(split="val", square=True, tta=False, iou=.7, conf=.001, max_det=100)))
    return folder
