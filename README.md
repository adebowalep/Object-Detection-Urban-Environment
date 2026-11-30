# Object Detection in an Urban Environment

Detecting **vehicles, pedestrians and cyclists** in street scenes derived from the
[Waymo Open Dataset](https://waymo.com/open/), using transfer learning with the TensorFlow 2 Object
Detection API on AWS SageMaker (Python SDK v3).

> **Project status:** dataset analysis and the EfficientDet D1 baseline are done (mAP 0.0711 after
> 2,000 steps; cyclist AP 0.0000). The other two models and the deployment have **not been run yet**.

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
Pending: this section is generated from measured results by `python scripts/make_report.py`.
<!-- results:end -->

## Engineering work on top of the starter

- **Found that cyclists could not be learned.** The label map uses ids 1, 2, 4 while the starter set
  `num_classes: 3`; the API one-hot encodes id 4 to all zeros. Fixed, with a pre-flight check.
- **Fitted the learning-rate schedule** to the run length (the starter stays in warmup for 2,000 steps).
- **Validation curves and per-class AP**: every checkpoint is evaluated, without altering COCO scoring.
- **Cost guards**: explicit confirmation before billed actions, runtime limit, verified cleanup.
- **Tests** for configs, data parsing, the training script, video output and report generation.

Details: [docs/REPOSITORY_AUDIT.md](docs/REPOSITORY_AUDIT.md).

## Layout

| Path | Contents |
|---|---|
| `1_model_training/` | dataset notebook, one training notebook per model, Docker image, training scripts |
| `2_run_inference/` | deployment and video notebook |
| `experiments/<model>/` | `pipeline.config`, metadata, and (after a run) job record and results |
| `src/urban_detection/` | shared, tested Python code |
| `scripts/` | reports, rubric audit, backup, redaction, upload bundle |
| `reports/` | experiment summary, comparison, selection, cost, figures |
| `outputs/` | detection video and deployment records |
| `evidence/` | console screenshots |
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
