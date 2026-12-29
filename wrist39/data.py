"""Patient-wise manifest and read-only YOLO input. Ignore stale caches."""
import csv
import math
import random
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import DEFAULT_CFG
from ultralytics.models.yolo.detect.val import DetectionValidator

ROOT = Path(__file__).resolve().parents[1]
NAMES = dict(enumerate(("bone_anomaly", "bone_lesion", "fracture", "metal",
                       "periosteal_reaction", "pronator_sign", "soft_tissue", "text")))


def read_manifest(root=ROOT):
    splits = {s: {} for s in ("train", "val", "test")}
    patients, stems = {}, set()
    table = root / "data1/dataset_split_patientwise_70_20_10.csv"
    with table.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if not {"filestem", "patient_id", "split", "fracture_visible"} <= set(rows.fieldnames or ()):
            raise ValueError("Missing columns in patient manifest")
        for r in rows:
            split, pid, key = r["split"], r["patient_id"], r["filestem"]
            if split not in splits or not key or not pid or not pid.isdecimal() or not key.split("_")[0].isdecimal():
                raise ValueError("Invalid split, filename or patient ID")
            if int(key.split("_")[0]) != int(pid) or Path(key).name != key or key in stems:
                raise ValueError(f"Duplicate or inconsistent image key: {key}")
            if patients.setdefault(int(pid), split) != split:
                raise ValueError("Patient overlap across splits")
            stems.add(key)
            flag = r["fracture_visible"]
            if flag not in ("", "0", "0.0", "1", "1.0"):
                raise ValueError(f"Invalid fracture_visible for {key}")
            splits[split][key] = flag in ("1", "1.0")
    if not all(splits.values()):
        raise ValueError("Empty split in manifest")
    return splits


def read_boxes(path, fracture):
    boxes = []
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            c, x, y, w, h = map(float, line.split())
            if not (c in NAMES and 0 < w <= 1 and 0 < h <= 1 and
                    w/2-1e-5 <= x <= 1-w/2+1e-5 and h/2-1e-5 <= y <= 1-h/2+1e-5):
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"Invalid YOLO box {path}:{i}") from exc
        boxes.append((c, x, y, w, h))
    if len(set(boxes)) != len(boxes):
        raise ValueError(f"Duplicate label in {path}")
    if any(b[0] == 2 for b in boxes) != fracture:
        raise ValueError(f"Fracture ID mismatch in {path}. Expected remapped 8-class data.")
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 5)


class WristData(YOLODataset):
    def __init__(self, split, manifest, size, batch, limit=0, augment=False, root=ROOT):
        self.folder = root / "data" / split
        self.expected = manifest[split]
        self.keys = sorted(self.expected)
        if limit:
            if not 0 < limit <= len(self.keys):
                raise ValueError(f"Invalid {split} subset size {limit}")
            # Fixed nested subsets for all model seeds and all variants.
            random.Random(390).shuffle(self.keys)
            self.keys = self.keys[:limit]
        hyp = deepcopy(DEFAULT_CFG)
        hyp.mosaic, hyp.mixup, hyp.copy_paste = 1., .15, 0.
        hyp.hsv_h, hyp.hsv_s, hyp.hsv_v = 0., 0., .4
        hyp.degrees, hyp.translate, hyp.scale = 0., .1, .5
        hyp.fliplr, hyp.flipud = .5, 0.
        self.hyp = hyp
        super().__init__(img_path=str(self.folder / "images"), imgsz=size, batch_size=batch,
                         augment=augment, hyp=hyp, cache=False, rect=False,
                         data={"nc": len(NAMES), "names": NAMES})

    def get_img_files(self, img_path):
        found = {f.stem for f in Path(img_path).glob("*.png")}
        labels = {f.stem for f in (self.folder / "labels").glob("*.txt")}
        if found != self.expected.keys() or labels != found:
            raise ValueError(f"Image/label/manifest mismatch for {self.folder}")
        return [str(Path(img_path) / (k + ".png")) for k in self.keys]

    def get_labels(self):
        result = []
        for key, filename in zip(self.keys, self.im_files):
            b = read_boxes(self.folder / "labels" / (key + ".txt"), self.expected[key])
            result.append(dict(im_file=filename, cls=b[:, :1], bboxes=b[:, 1:], segments=[],
                               keypoints=None, normalized=True, bbox_format="xywh"))
        return result

    def load_image(self, i, rect_mode=True):
        im = cv2.imread(self.im_files[i], cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError(f"Unreadable PNG: {self.im_files[i]}")
        h, w = im.shape[:2]
        r = self.imgsz / max(h, w)
        if r != 1:
            size = tuple(min(self.imgsz, math.ceil(t*r)) for t in (w, h))
            im = cv2.resize(im, size, interpolation=cv2.INTER_LINEAR)
        if self.augment:
            self.buffer.append(i)
            self.buffer = self.buffer[-self.max_buffer_length:]
        return im, (h, w), im.shape[:2]


def loader(ds, batch, workers, train=False, seed=0):
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=train, num_workers=workers,
        collate_fn=ds.collate_fn, generator=torch.Generator().manual_seed(seed),
        pin_memory=torch.cuda.is_available())


@torch.inference_mode()
def evaluate(model, batches, folder, device, amp):
    model.eval()
    v = DetectionValidator(save_dir=folder, args=dict(plots=False, conf=.001, iou=.7,
                            max_det=100, imgsz=batches.dataset.imgsz, half=False))
    v.training, v.device, v.data = False, device, {}
    v.init_metrics(model)
    for i, batch in enumerate(batches):
        batch = v.preprocess(batch)
        with torch.autocast(device.type, enabled=amp):
            decoded = model(batch["img"])[0].float()
        if not torch.isfinite(decoded).all():
            raise FloatingPointError("Non-finite validation output")
        v.update_metrics(v.postprocess(decoded), batch)
        if (i+1) % 100 == 0:
            print(f"validation {v.seen}/{len(batches.dataset)}", flush=True)
    # The bundled 8.3 evaluator calls the old NumPy name at its AP integration step.
    legacy = not hasattr(np, "trapz")
    if legacy:
        np.trapz = np.trapezoid
    try:
        v.get_stats()
    finally:
        if legacy:
            del np.trapz
    box = v.metrics.box
    present = np.flatnonzero(v.nt_per_class)
    if not len(present):
        raise ValueError("Evaluation subset contains no targets")
    aps = {int(k): row for k, row in zip(box.ap_class_index, box.all_ap)}
    per_class = {}
    for k in present:
        ap = aps.get(int(k), np.zeros(10))
        per_class[NAMES[k]] = dict(count=int(v.nt_per_class[k]), ap50=float(ap[0]),
                                    ap50_95=float(ap.mean()))
    return dict(images=v.seen, classes=len(present), per_class=per_class,
                map50=float(box.map50), map50_95=float(box.map),
                fracture_ap=per_class.get("fracture", {}).get("ap50_95"))
