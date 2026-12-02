# UrbanVision: urban object detection benchmark

**Accuracy, efficiency and failure analysis for detecting vehicles, pedestrians and cyclists in street scenes.**

> How reliably can modern object-detection architectures find vehicles, pedestrians and cyclists in urban driving
> scenes, and what trade-offs appear between accuracy, latency and cost?

Sixteen measured training runs on one validation set (TensorFlow Object Detection API on SageMaker, plus Ultralytics
YOLO26), a deployed endpoint, and a systematic look at why cyclists are detected so poorly. The project started from a
student starter and is documented as such: see [NOTICE.md](NOTICE.md).

## Key findings

All numbers are from the owner's runs and use a validation set of 258 images. Runs are single unless noted
([details and caveats](reports/MODEL_BENCHMARK.md)).

| Model | mAP@[.50:.95] | Cyclist AP | Median latency | Setup |
|---|---:|---:|---:|---|
| EfficientDet D1 | 0.0711 | 0.0000 | 28.7 ms | TF, 640 px, 2,000 steps |
| SSD MobileNet V2 FPNLite | 0.0792 | 0.0000 | 15.8 ms | TF, 640 px, 2,000 steps |
| Faster R-CNN ResNet50 | 0.1061 | 0.0267 | 35.9 ms | TF, 640 px, 2,000 steps |
| YOLO26-small | 0.1804 | 0.0378 | 9.6 ms | PyTorch, 640 px, 10 epochs |
| YOLO26-medium | 0.2664 | 0.1359 | 31.4 ms | PyTorch, **1280 px, 80 epochs** |

- **This is not a ranking of architectures.** Framework, resolution, schedule and augmentation differ, no run was
  repeated, and latency is measured differently for TF and YOLO. The YOLO-medium gain mixes three changes.
- **Cyclists are the weak point for every model.** They are 0.59% of training objects (214 of 36,136), and the 42
  validation cyclists come from only 4 driving segments.
- **Repeating cyclist images helped one detector and not the other.** For Faster R-CNN it raised the share of cyclist
  images from 9.7% to 35.0% and training-frame hits at score 0.6 from 17 to 72 of 214, left unseen hits at 1 of 42,
  and lowered cyclist AP from 0.0267 to 0.0069 (memorisation). For YOLO26-small the same repetition raised cyclist AP
  from about 0.034 to 0.087, well beyond the seed-to-seed spread of 0.011.
- **What moved YOLO26-small most** ([controlled runs](reports/MODEL_BENCHMARK.md)): resolution for overall mAP (0.18 to
  0.235 at 1280 px), longer training and cyclist repetition for cyclist AP (about 0.085 each). Each is one run.
- **Combining the helpful settings did not add up, and at 1280 px the seed dominates.** At 640 px, 80 epochs plus
  cyclist repetition gave cyclist AP 0.074, below either alone. At 1280 px the full combination gave 0.069 with one
  seed and 0.124 with another; the medium model at 640 px gave 0.083. Seed noise there is about five times larger
  than at 640 px.
- **Fixing a configuration defect was needed before cyclists could be learned at all.** The starter set
  `num_classes: 3` while labels use ids 1, 2 and 4, which turns cyclist targets into all zeros
  ([findings](docs/STARTER_CODE_FINDINGS.md)).
- **Deployed model:** Faster R-CNN on an `ml.g4dn.xlarge` endpoint drew 800 vehicle and 821 pedestrian boxes at
  score 0.6 on 100 test frames and **no cyclist**, then was deleted and the deletion verified.

## Architecture

```mermaid
flowchart LR
  D[Waymo-derived TFRecords] --> A[Dataset analysis]
  D --> T[TF Object Detection API<br/>custom TF 2.13 image, SageMaker]
  D --> Y[Ultralytics YOLO26<br/>SageMaker PyTorch]
  T --> R[results.json per run<br/>COCO AP, per-class AP, latency]
  Y --> R
  R --> B[urbanvision benchmark / verify]
  R --> F[urbanvision failure-analysis]
  T --> E[SageMaker endpoint] --> V[Detection video] --> C[urbanvision cleanup]
  Y --> M[Local demo app/]
```

| Stage | Code |
|---|---|
| Data: TFRecord reading, statistics, YOLO conversion | `src/urban_detection/tfrecord.py`, `dataset.py`, `yolo.py` |
| Training | `1_model_training/` (TF), `3_extensions/yolo/source_dir/train.py` (YOLO) |
| Evaluation: COCO AP per class and checkpoint | `1_model_training/source_dir/eval_with_per_class.py`, `yolo.evaluate` |
| Benchmark and verification | `src/urban_detection/benchmark.py`, `configs/benchmark_reference.json` |
| Failure analysis | `src/urban_detection/failure_analysis.py`, `scripts/diagnose_class.py` |
| Inference and video | `src/urban_detection/inference.py`, `2_run_inference/`, `app/` |
| AWS helpers and cleanup | `src/urban_detection/aws.py`, `cleanup.py` |
| Experiment records and plans | `src/urban_detection/experiment_record.py`, `configs/experiments/` |

## Models

| Family | Models | Pretrained on |
|---|---|---|
| TF Object Detection API | EfficientDet D1, SSD MobileNet V2 FPNLite, Faster R-CNN ResNet50 V1 (all 640x640) | COCO 2017 (TF2 Model Zoo) |
| Ultralytics | YOLO26-small, YOLO26-medium | COCO (Ultralytics) |

## Dataset

Street images and boxes (vehicle, pedestrian, cyclist) from the
[Waymo Open Dataset](https://waymo.com/open/), as TFRecords prepared for the Udacity starter: 1,679 training and 258
validation images, 640x640. The data is **not** in this repository. Use is limited to non-commercial purposes under
the [Waymo agreement](https://waymo.com/open/terms/); the required attribution and what it means for this repository
are in [NOTICE.md](NOTICE.md). Some street frames appear in notebook outputs and figures, which is an open question
for the owner described there.

## Failure analysis

[reports/CYCLIST_FAILURE_ANALYSIS.md](reports/CYCLIST_FAILURE_ANALYSIS.md) separates what the data show from what they
suggest. In short: cyclists are rare and few distinct scenes; for the selected model about 70% of unseen cyclists have
no overlapping prediction at all, and where a box overlaps another class scores higher; score thresholds do not fix
Faster R-CNN; repeating the same images does not transfer for Faster R-CNN but does help YOLO. Small size is
plausible but cyclist-specific box sizes need the TFRecords and are pending. All planned single-factor experiments and combinations have been run ([`configs/experiments/`](configs/experiments/)). Threshold calibration on YOLO26-medium shows the
limit is the model, not the threshold: at 0.10 it finds the same 10 of 42 cyclists as at 0.25, with 12 more false boxes.

## Reproducibility

```bash
pip install -e ".[dev]"
urbanvision verify              # quoted numbers against the result files
urbanvision benchmark           # table, JSON and CSV from the result files
urbanvision failure-analysis    # cyclist analysis JSON
urbanvision experiments         # planned and completed experiments, with costs
```

What is recorded per run, what is not (seeds, commit) and what you cannot reproduce without AWS is in
[reports/EXPERIMENT_REPRODUCIBILITY.md](reports/EXPERIMENT_REPRODUCIBILITY.md). Re-running the tables costs nothing;
retraining costs about 0.21 to 2.94 USD per run.

## Local inference

No weights are committed to this repository. The trained YOLO26-medium weights (1280 px, the best run) are published
separately for research use only, under the Waymo agreement, with its notice and a copy of the agreement:
[paragonadey/urbanvision-yolo26m-waymo on Hugging Face](https://huggingface.co/paragonadey/urbanvision-yolo26m-waymo).
A hosted copy of the demo runs on free CPU (it sleeps when idle and takes several seconds per image): [UrbanVision demo on Hugging Face Spaces](https://huggingface.co/spaces/paragonadey/urbanvision-demo). To run it yourself, download `yolo_last.pt` into `models/`, or use your own weights from a finished run:

```bash
pip install -e ".[demo]"
python app/app.py --models-dir models/
```

The page lets you upload an image, pick a model and threshold, and see boxes, classes, scores and timing.

![The demo on a street photo: 9 vehicles, 15 pedestrians and 1 cyclist found at score 0.25](reports/figures/demo_screenshot.jpg)

*The demo with the published `yolo_last` weights on a street photo that is not Waymo data (supplied by the repository
owner). Score 0.25; the boxes are real model output. It labels one rider as a cyclist; several other riders in the scene get no cyclist
label, which is the weakness described in the cyclist analysis.* Without
weights it says so and does nothing else. It was verified by hand with YOLO26-medium weights on one frame and by
automated tests with a stub; the TensorFlow loader is written but not run. See [app/README.md](app/README.md).

## AWS deployment (optional)

Training and deployment use SageMaker Python SDK v3 with explicit `CONFIRM_LAUNCH` and `CONFIRM_DEPLOY` flags, a
runtime limit, and a verified cleanup. `urbanvision cleanup` lists, and with `--yes` deletes, only endpoints, configs
and models whose names start with `tf2-object-detection`. Costs, quotas, versions and troubleshooting:
[docs/AWS_WORKFLOW.md](docs/AWS_WORKFLOW.md). Per-run cost estimates: [reports/AWS_COST_REPORT.md](reports/AWS_COST_REPORT.md).

## Testing

```bash
python -m pytest        # no AWS credentials, GPU, dataset or weights needed
ruff check .
```

CI (`.github/workflows/ci.yml`) runs both on Python 3.10 and 3.12, and builds the demo interface. A test that
validates the configs against the real TensorFlow schema skips unless `TF_MODELS_DIR` points to a
`tensorflow/models` checkout.

## Repository layout

| Path | Contents |
|---|---|
| `portfolio/` | explained notebooks with saved outputs: start here to read the story |
| `1_model_training/`, `2_run_inference/`, `3_extensions/yolo/` | the notebooks that ran on AWS, with the code they use |
| `src/urban_detection/` | tested Python package; command `urbanvision` |
| `app/` | local demo |
| `configs/` | benchmark reference values, planned experiments |
| `experiments/`, `3_extensions/yolo/results/` | per-run configs, job records, measured results |
| `reports/` | benchmark, cyclist analysis, reproducibility, cost, figures |
| `evidence/` | screenshots of the real runs |
| `outputs/` | deployment records and summaries (videos are not committed) |
| `docs/` | AWS workflow, starter-code findings, [modernization audit](docs/MODERNIZATION_AUDIT.md) |
| `tests/`, `scripts/` | tests; report, backup and diagnosis scripts |

The package is named `urban_detection` and the repository keeps its original name; renaming either would touch every
notebook for no behavioural gain ([audit](docs/MODERNIZATION_AUDIT.md)).

## Limitations

- Single runs. Seed noise is measured only for YOLO26-small at 640 px (3 seeds); TensorFlow seeds are not fixed.
  Settings differ between model families.
- One validation set (258 images, 13 segments), also used to compare checkpoints; no separate test set.
- Cyclist evidence is 42 boxes in 4 segments. Cyclist box sizes, precision and calibration are not analysed.
- The video shows vehicles and pedestrians; no cyclist is detected in the 100 test frames by the deployed model. A
  supplementary clip on labelled dataset frames shows cyclists found in 1 of 42 unseen cases (YOLO: 6 of 42).
- Not safe or suitable for any driving use; the licence forbids it.

## Future work

The single factors and the combinations are measured. At 1280 px the seed moved cyclist AP from 0.069 to 0.124, so
the next step is not another setting but more evidence: several seeds per configuration, and more distinct cyclist
scenes, for which [a plan](docs/CUSTOM_CYCLIST_DATASET_PLAN.md) exists but no experiment yet.

## Licence and attribution

MIT ([LICENSE](LICENSE), Copyright 2022 Udacity for the starter code), `visualization_utils.py` from the TensorFlow
Authors (Apache 2.0), Ultralytics (AGPL-3.0, not redistributed), all subject to the Waymo non-commercial terms.
Full list and the required Waymo attribution: [NOTICE.md](NOTICE.md).

This project was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement
for Non-Commercial Use, available at waymo.com/open/terms, and your access and use of such work are governed by the
terms and conditions therein.
