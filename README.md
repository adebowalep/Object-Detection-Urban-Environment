# Object Detection in an Urban Environment

Detecting **vehicles, pedestrians and cyclists** in street scenes derived from the
[Waymo Open Dataset](https://waymo.com/open/), using transfer learning with the TensorFlow 2 Object
Detection API on AWS SageMaker (Python SDK v3).

> **Outcome:** three detectors were trained on SageMaker and compared. **Faster R-CNN ResNet50** performed
> best (mAP 0.1061) and was deployed, run on a 100-frame street video and removed. It detects vehicles and
> pedestrians in that video; no cyclist is boxed there. On labelled dataset frames it finds cyclists in only
> **1 of 42** unseen cases: the main open limitation.

> **Extension:** a YOLO26-medium benchmark at 1280 px reached **mAP 0.2664** on the same validation images
> ([details](portfolio/07_yolo_benchmark.ipynb)). It was not deployed and is not the course selection.

**Read the project:** the notebooks in [`portfolio/`](portfolio/) explain each stage.

## What it does

```mermaid
flowchart LR
  A[Waymo TFRecords<br/>public S3] --> B[Dataset analysis]
  A --> C[3 SageMaker training jobs<br/>custom TF 2.13 image in ECR]
  C --> D[COCO mAP, per-class AP,<br/>loss curves, latency]
  D --> E[Rule-based model selection]
  E --> F[SageMaker endpoint] --> G[Detection video] --> H[Delete endpoint]
```

| Model | Role |
|---|---|
| EfficientDet D1 640x640 | baseline (starter) |
| SSD MobileNet V2 FPNLite 640x640 | light single-stage detector |
| Faster R-CNN ResNet50 V1 640x640 | two-stage detector |

## Results

<!-- results:start -->
| Metric | EfficientDet D1 640x640 (baseline) | Faster R-CNN ResNet50 V1 640x640 | SSD MobileNet V2 FPNLite 640x640 |
|---|---|---|---|
| Training steps | 2000 | 2000 | 2000 |
| Training loss (final, total) | 0.2795 | 0.8119 | 0.5675 |
| Validation loss (final, total) | 0.3206 | 0.9992 | 0.9650 |
| mAP@[.50:.95] | 0.0711 | 0.1061 | 0.0792 |
| AP@.50 | 0.1647 | 0.2182 | 0.1640 |
| AP@.75 | 0.0544 | 0.0913 | 0.0694 |
| mAP small | 0.0300 | 0.0473 | 0.0305 |
| mAP medium | 0.2402 | 0.3893 | 0.2754 |
| mAP large | 0.5713 | 0.8172 | 0.6697 |
| AR@100 | 0.1054 | 0.1570 | 0.1116 |
| Vehicle AP | 0.1608 | 0.2125 | 0.1869 |
| Pedestrian AP | 0.0526 | 0.0792 | 0.0506 |
| Cyclist AP | 0.0000 | 0.0267 | 0.0000 |
| Latency p50 (ms, g5.xlarge) | 28.7 | 35.9 | 15.8 |
| SavedModel size (MB) | 51.0 | 118.5 | 16.5 |
| Billable job time (min) | 54.3 | 22.8 | 17.5 |
| Estimated job cost (USD) | 1.27 | 0.53 | 0.41 |

**Definitions.** COCO detection metrics on the validation set. mAP@[.50:.95] averages AP over
IoU thresholds 0.50 to 0.95 and over classes; AP@.50 and AP@.75 use one threshold. Small / medium /
large are COCO area ranges (under 32², 32² to 96², over 96² pixels). Total loss includes
regularization and is **not comparable across architectures**. Latency is a batch-1 forward pass on
the training instance. "unavailable" means the job did not report the value.
<!-- results:end -->

![EfficientDet D1 training curves](reports/figures/efficientdet_d1_training_curves.png)

![SSD MobileNet V2 training curves](reports/figures/ssd_mobilenet_v2_fpnlite_training_curves.png)

## Deployment

| Measure | Value |
|---|---|
| Endpoint | ml.g4dn.xlarge, InService after 5.0 minutes, deleted and verified afterwards |
| Request latency (median) | 436 ms round trip from the notebook |
| Boxes drawn at score 0.6 across 100 frames | 800 vehicle, 821 pedestrian, 0 cyclist |
| Second deployment, labelled cyclist clip | 1 of 42 validation and 16 of 214 training cyclist boxes found |
| Estimated training and endpoint cost | $6.11 (six recorded jobs, two deployments; excludes notebook hours, storage and one repeated YOLO job) |

## YOLO extension

| Metric | Faster R-CNN (selected) | YOLO26-small, 640 px | YOLO26-medium, 1280 px |
|---|---|---|---|
| mAP (IoU 0.50 to 0.95) | 0.1061 | 0.1804 | **0.2664** |
| Vehicle / pedestrian / cyclist AP | 0.213 / 0.079 / 0.027 | 0.326 / 0.177 / 0.038 | **0.416 / 0.248 / 0.136** |
| Median latency (ml.g5.xlarge) | 35.9 ms | **9.6 ms** | 31.4 ms |
| Training time (billable) | 22.8 min | 8.9 min | 125.4 min |

On labelled cyclist frames at a score above 0.6, YOLO26-medium finds 6 of 42 unseen cyclist boxes (Faster R-CNN: 1)
and 146 of 214 training ones (16): better, but still poor on unseen data.

Last checkpoint, same COCO scoring (checked against a TensorFlow model). The larger run changes resolution,
duration and model size together, so it is not a like-for-like architecture comparison.

## Engineering work on top of the starter

- **Found that cyclists could not be learned.** The label map uses ids 1, 2, 4 while the starter set
  `num_classes: 3`; the API one-hot encodes id 4 to all zeros. Fixed, with a pre-flight check.
- **Fitted the learning-rate schedule** to the run length (the starter stays in warmup for 2,000 steps).
- **Validation curves and per-class AP**: every checkpoint is evaluated, without altering COCO scoring.
- **Fixed the training image** for Python 3.8, with a build-time import check so a broken image cannot reach a
  billed job.
- **Removed a 300-second idle wait** between checkpoint evaluations in each training job.
- **Diagnosed the zero cyclist AP** from the model's raw scores: the class is barely learned, even on training
  images ([details](portfolio/02_efficientdet_d1_baseline.ipynb)).
- **Tested a fix for cyclists** by oversampling. It made unseen-cyclist AP worse (0.0267 to 0.0069), a sign of
  memorisation ([details](portfolio/06_cyclists.ipynb)).
- **Cost guards**: explicit confirmation before billed actions and a runtime limit.
- **Tests** for configs, data parsing, the training script, video output and report generation.

Details: [docs/REPOSITORY_AUDIT.md](docs/REPOSITORY_AUDIT.md).

## Layout

| Path | Contents |
|---|---|
| `portfolio/` | **start here**: explained notebooks with saved outputs |
| `1_model_training/` | dataset notebook, one training notebook per model, Docker image, training scripts |
| `2_run_inference/` | deployment and video notebooks |
| `experiments/<model>/` | `pipeline.config`, metadata, and (after a run) job record and results |
| `3_extensions/yolo/` | YOLO benchmark, two completed runs (Ultralytics is AGPL-3.0) |
| `src/urban_detection/` | shared, tested Python code |
| `scripts/` | reports, rubric audit, backup, redaction, upload bundle |
| `reports/` | experiment summary, comparison, selection, cost, figures |
| `outputs/` | detection video and deployment records |
| `evidence/` | [indexed screenshots](evidence/README.md) of the real runs |
| `tests/` | local tests (no AWS needed) |
| `docs/` | audit, runbook, setup, deployment notes |

## Run it

Follow [docs/RUNBOOK.md](docs/RUNBOOK.md), collecting the items in
[docs/EVIDENCE_CHECKLIST.md](docs/EVIDENCE_CHECKLIST.md) as you go. Local tests:

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

## Limitations

One short training run per model on a small subset, no hyperparameter search and no fixed seed.
Nothing here shows suitability for safety-critical autonomous driving.

## Credits and licence

Starter code: [Udacity](https://github.com/udacity/cd2688-object-detection-in-urban-environment-project)
(MIT, see `LICENSE`); `visualization_utils.py` from the TensorFlow Authors (Apache 2.0). Images and any
video derived from them come from the Waymo Open Dataset and are subject to
[its terms](https://waymo.com/open/terms/) (non-commercial use).
