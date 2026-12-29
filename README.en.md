[简体中文](README.md)  ·  **English** · [Bilingual case study (PDF)](docs/Case-Study.pdf)

# FADE · Fracture localization in pediatric wrist radiographs

**Zheyu Liu** · Computer vision research · Python / PyTorch / YOLOv8n

[Two-page report in Chinese](docs/FADE.pdf) · [Inference code](wrist39/neighbor_live.py) · [19-way comparison](evidence/transport-study.md) · [Setup in Chinese](docs/RUN.md) · [Offline bundle](https://github.com/mesiyoq965-sudo/FADE/releases/tag/v1.0.0)

Several predictions can point to the same fracture. The highest-scoring box may locate the object well while missing one of its edges. If nearby predictions agree closely on the left edge, how much weight should they have in deciding where that edge goes?

I kept neighboring predictions from a single YOLOv8n forward pass and estimated a separate correction for each edge. **On 3,986 validation images, fracture AP50–95 rose from 56.03% for the fixed baseline to 56.45% on average across three runs of the full pipeline.** Adding weighted voting to the existing calibration accounted for about 0.051 percentage points. The patient-level bootstrap interval for that smaller difference includes zero.

![Fracture AP50–95 for four calibration methods. Dots represent individual seeds and vertical bars represent means.](docs/comparison.svg)

## Why estimate each edge separately?

Two boxes can agree on the left edge and disagree sharply on the right. A single weight for the entire box gives both edges the same influence. FADE finds nearby predictions on the same feature map, then weights the left, top, right and bottom estimates individually.

| Step | Implementation | Rationale |
|---|---|---|
| Retain all three scales | A 1024 × 1024 input produces 21,504 positions across P3, P4 and P5. Only P3 and P4 receive localization updates. | Keep the coarse scale available and track changes in infrequent classes. [Fine-tuning](wrist39/LOCALIZE.md) · [Box audit](wrist39/EDGE.md) |
| Select neighbors | Search a 5 × 5 window excluding the center. Require intersection over union (IoU) ≥ 0.5 and a score ≥ 0.001 for the target class. Rank by score times IoU and keep up to eight neighbors. | Reduce interference from other objects while reusing the same forward pass. [Selection code](wrist39/transport_features.py) |
| Estimate displacement | Combine class score, IoU and the spread of each edge’s predicted distance distribution from the DFL head. Clip individual and aggregate offsets, then add half the resulting correction to the previous estimate. | A neighbor with a diffuse prediction has less influence on that particular edge. [Voting code](wrist39/neighbor_live.py) |
| Preserve other outputs | Run non-maximum suppression once. Only fracture and text boxes on P3 and P4 can move during calibration. Keep class scores, candidate order, P5 and the other six classes unchanged. | Separate localization effects from reranking. The implementation checks protected predictions for exact equality. [Output checks](wrist39/phase_model.py) |

## Data and experimental design

I grouped the [GRAZPEDWRI-DX radiographs](https://www.nature.com/articles/s41597-022-01328-z) by patient before splitting the dataset. All images of a given patient stay in one partition. [Split counts](evidence/split.json)

| Partition | Patients | Images | Purpose |
|---|---:|---:|---|
| Training | 4,263 | 14,403 | Detector fine-tuning and calibration |
| Validation | 1,218 | 3,986 | Method comparison, per-class evaluation and paired resampling |
| Test | 610 | 1,938 | Held out during method selection |
| **Total** | **6,091** | **20,327** | |

**Both training protocols use the same fixed baseline.** The single-model experiment fine-tuned on the entire training set for one epoch. The two-stage pipeline used 2,048 training images per seed for geometry fine-tuning, then fitted calibration parameters on 7,209 images from 2,671 other training patients. The two stages used disjoint patient groups. [Protocol](wrist39/CARRIER.md) · [Calibration details](wrist39/AXIS.md)

### Validation results

AP50–95 is the mean of average precision values across IoU thresholds from 0.50 to 0.95. Fracture AP isolates the target class, while eight-class mAP tracks the broader effect. The table uses the original prediction ordering. Except for the fixed baseline, values are means across seeds 0, 1 and 2, with sample standard deviations in percentage points.

| Method | Eight-class mAP50–95 | Fracture AP50–95 |
|---|---:|---:|
| Fixed YOLOv8n baseline | 40.15683% | 56.02528% |
| Single-model localization fine-tuning | 40.20051% ± 0.01068 | 56.28589% ± 0.03528 |
| Two-stage · prior calibration (`prior`) | 40.23727% ± 0.00828 | 56.39762% ± 0.03279 |
| Two-stage · uniform votes (`uniform`) | 40.24850% ± 0.00982 | 56.42706% ± 0.04783 |
| **Two-stage · weighted votes (`weighted`)** | **40.25474% ± 0.00720** | **56.44827% ± 0.02994** |
| Two-stage · joint phase interaction (`joint`) | 40.24554% ± 0.01344 | 56.39930% ± 0.06810 |

[Per-seed scores](evidence/scores.csv) · [All 19 variants](evidence/transport-study.md) · [Ablation protocol](wrist39/TRANSPORT.md)

### What explains the difference?

- **Full pipeline versus fixed baseline.** Fracture AP increased by 0.423 percentage points and eight-class mAP by 0.098 points. These differences include geometry fine-tuning, calibration and weighted voting together.
- **Weighted voting versus prior calibration.** Holding the preceding stages fixed, the incremental change in fracture AP was about +0.051 points. In a separate analysis with stable ordering, I drew 2,000 paired bootstrap samples from 1,218 validation patients. The 95% percentile interval for the mean difference across seeds was [−0.015, +0.119] points. This leaves the size and direction of the effect on new patients uncertain. [Bootstrap summary](evidence/intervals.json)
- **Testing a more complex alternative.** Joint phase interaction trailed weighted voting on both metrics in all three seeds. A later four-fold screen of cross-position phase features used training patients only and met none of the eight selection criteria. The inference entry point still uses `weighted`. [Four-fold screen](evidence/lag-report.md) · [Criteria](evidence/screen.json) · [Implementation](wrist39/patch_lag.py)

## Reproduce the checks

### 1. Recalculate the table

Run the following commands from the repository root with Python 3.11. They use only the standard library and require no GPU, network access, weights or patient images.

```sh
python verify.py
python verify.py --json
python -B -m unittest test_verify
```

The [verification script](verify.py) checks 118 records covering 19 variants × 3 seeds × 2 orderings, three single-model runs and one fixed baseline. It rejects duplicate, missing or invalid scores and verifies the eight-class mean before reporting results. Computing AP from individual detections or repeating the patient-level bootstrap requires the original annotations and predictions.

### 2. Test the model implementation

Use a separate Python environment. The default suite runs 187 tests with temporary networks and synthetic inputs, covering weight transfer, gradients, protected candidates and invalid inputs.

```sh
python -m pip install -r requirements.txt
python -B -X utf8 check_models.py
```

### 3. Run inference with seed 0

Extract [FADE-offline.zip](downloads/FADE-offline.zip) and enter its `FADE` directory with the dependencies above installed. The archive supplies the detector state dictionary and two sets of calibration coefficients in `weights/`. A source checkout keeps those files inside the archive.

```sh
python -B -X utf8 infer.py
python -B -X utf8 infer.py --help
```

The default synthetic input exercises the inference path and reports the tensor shape. Pass a preprocessed 1024 × 1024 grayscale or RGB 8-bit PNG via `--image` to get pixel coordinates, labels and scores. In the original GPU environment, a replay across 3,986 validation images reproduced all 51,563 archived candidate rows exactly. [Replay record and parameter checksums](evidence/replay.json)

## Scope and project history

I used the validation set repeatedly during development. These numbers do not establish independent test performance or clinical utility. The public repository excludes patient images, annotations, file manifests and per-image predictions. The [run guide](docs/RUN.md) documents the data layout and initialization requirements for retraining. The detector uses [Ultralytics](https://github.com/ultralytics/ultralytics).

FADE began as a series of feature-enhancement experiments under the name FADE XRay. After revision 39, I separated the implementation into the `wrist39` package. The [research notes](wrist39/README.md) trace the work from [signal ablations](wrist39/SIGNALS.md) through localization, calibration and cross-position phase experiments. Timestamped paths refer to the original environment. The conclusions exclude the final resampling run because its output was incomplete.
