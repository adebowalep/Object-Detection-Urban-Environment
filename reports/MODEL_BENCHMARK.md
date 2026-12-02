# Model benchmark

Sixteen measured runs on one validation set: three TensorFlow Object Detection API models, a follow-up that
oversampled cyclists, two Ultralytics YOLO26 headline runs, seven single-factor YOLO experiments (including the medium model at 640 px) and three combinations. The table is generated from the result files by
`urbanvision benchmark`; `urbanvision verify` checks quoted numbers against them.

> **This is not a controlled comparison.** The runs differ in framework, input size, schedule and augmentation,
> and the headline runs were not repeated. A gap between two columns can come from the architecture, from those
> settings, or from noise. Noise was measured only for YOLO26-small at 640 px (three seeds, see the second table). The list under the table says exactly what differs.

## Results

<!-- benchmark:start -->
| | EfficientDet D1 640x640 (baseline) | Faster R-CNN ResNet50 V1 640x640 | Faster R-CNN ResNet50 + cyclist oversampling | SSD MobileNet V2 FPNLite 640x640 | YOLO26-small, matched | YOLO26-medium 1280, best effort |
|---|---|---|---|---|---|---|
| Framework | tensorflow-od-api | tensorflow-od-api | tensorflow-od-api | tensorflow-od-api | ultralytics | ultralytics |
| Architecture | ssd / ssd_efficientnet-b1_bifpn_keras | faster_rcnn / faster_rcnn_resnet50_keras | faster_rcnn / faster_rcnn_resnet50_keras | ssd / ssd_mobilenet_v2_fpn_keras | yolo26s | yolo26m |
| Input (px) | 640 | 640 | 640 | 640 | 640 | 1280 |
| Schedule | 2000 steps | 2000 steps | 2000 steps | 2000 steps | 10 epochs | 80 epochs |
| Batch | 8 | 8 | 8 | 8 | 8 | 8 |
| Seed | not fixed | not fixed | not fixed | not fixed | 0 | 0 |
| Instance | ml.g5.xlarge | ml.g5.xlarge | ml.g5.xlarge | ml.g5.xlarge | ml.g5.xlarge | ml.g5.xlarge |
| **mAP@[.50:.95]** | 0.0711 | 0.1061 | 0.0981 | 0.0792 | 0.1804 | 0.2664 |
| **AP@.50** | 0.1647 | 0.2182 | 0.2057 | 0.1640 | 0.3280 | 0.4706 |
| **AP@.75** | 0.0544 | 0.0913 | 0.0802 | 0.0694 | 0.1674 | 0.2618 |
| **mAP small** | 0.0300 | 0.0473 | 0.0462 | 0.0305 | 0.1202 | 0.2211 |
| **mAP medium** | 0.2402 | 0.3893 | 0.3578 | 0.2754 | 0.5170 | 0.4978 |
| **mAP large** | 0.5713 | 0.8172 | 0.8259 | 0.6697 | 0.8916 | 0.8231 |
| **Vehicle AP** | 0.1608 | 0.2125 | 0.2103 | 0.1869 | 0.3264 | 0.4158 |
| **Pedestrian AP** | 0.0526 | 0.0792 | 0.0771 | 0.0506 | 0.1771 | 0.2477 |
| **Cyclist AP** | 0.0000 | 0.0267 | 0.0069 | 0.0000 | 0.0378 | 0.1359 |
| **Latency p50 (ms)** | 28.7 | 35.9 | 35.7 | 15.8 | 9.6 | 31.4 |
| **Model size (MB)** | 51.0 | 118.5 | 118.5 | 16.5 | 20.3 | 44.2 |
| **Billable time (min)** | 54.3 | 22.8 | 22.7 | 17.5 | 8.9 | 125.4 |
| **Est. cost (USD)** | 1.27 | 0.53 | 0.53 | 0.41 | 0.21 | 2.94 |

**What is not held equal across these runs:**

- framework differs: tensorflow-od-api, ultralytics
- input size (px) differs: 1280, 640
- training schedule differs: 10 epochs, 2000 steps, 80 epochs
- latency scope differs: forward pass and post-processing, predict call including pre- and post-processing
- random seed is not fixed for the TensorFlow runs; no run was repeated, so run-to-run variance is unknown

### Single-factor YOLO experiments

| Run (change from the control) | mAP | vs control | Cyclist AP | vs control | mAP small | Billable min | Est. USD |
|---|---|---|---|---|---|---|---|
| YOLO26-small, matched (control, seed 0) | 0.1804 |  | 0.0378 |  | 0.1202 | 8.9 | 0.21 |
| seed 1 (seed only) | 0.1762 | -0.0042 | 0.0267 | -0.0111 | 0.1263 | 8.9 | 0.21 |
| seed 2 (seed only) | 0.1820 | +0.0016 | 0.0369 | -0.0009 | 0.1252 | 9.1 | 0.21 |
| YOLO26-small, 640 px, 80 epochs: epochs 80 | 0.2060 | +0.0256 | 0.0842 | +0.0464 | 0.1522 | 34.2 | 0.80 |
| YOLO26-small, 1280 px: imgsz 1280 | 0.2349 | +0.0545 | 0.0618 | +0.0240 | 0.1822 | 14.1 | 0.33 |
| YOLO26-small, 960 px: imgsz 960 | 0.2158 | +0.0354 | 0.0572 | +0.0194 | 0.1633 | 10.6 | 0.25 |
| YOLO26-medium, 640 px, 10 epochs: model yolo26m.pt | 0.2127 | +0.0323 | 0.0827 | +0.0449 | 0.1564 | 10.0 | 0.24 |
| YOLO26-small, cyclist images repeated: oversample_extra 4, oversample_class 4 | 0.1992 | +0.0188 | 0.0869 | +0.0491 | 0.1477 | 10.1 | 0.24 |

Seed-to-seed spread at 640 px, 10 epochs (3 runs): mAP 0.1762 to 0.1820 (range 0.0058), cyclist AP 0.0267 to 0.0378 (range 0.0111).

### Combinations on YOLO26-small

| Run (change from the control) | mAP | vs control | Cyclist AP | vs control | mAP small | Billable min | Est. USD |
|---|---|---|---|---|---|---|---|
| YOLO26-small, matched (control, seed 0) | 0.1804 |  | 0.0378 |  | 0.1202 | 8.9 | 0.21 |
| YOLO26-small, 640 px, 80 epochs (single factor) | 0.2060 | +0.0256 | 0.0842 | +0.0464 | 0.1522 | 34.2 | 0.80 |
| YOLO26-small, cyclist images repeated (single factor) | 0.1992 | +0.0188 | 0.0869 | +0.0491 | 0.1477 | 10.1 | 0.24 |
| YOLO26-small, 1280 px (single factor) | 0.2349 | +0.0545 | 0.0618 | +0.0240 | 0.1822 | 14.1 | 0.33 |
| YOLO26-small, 80 epochs + cyclist images repeated: epochs 80, oversample_extra 4, oversample_class 4 | 0.1979 | +0.0175 | 0.0741 | +0.0363 | 0.1428 | 44.8 | 1.05 |
| YOLO26-small, 1280 px + 80 epochs + cyclist images repeated: epochs 80, imgsz 1280, oversample_extra 4, oversample_class 4 | 0.2299 | +0.0494 | 0.0691 | +0.0312 | 0.1793 | 100.7 | 2.36 |
| YOLO26-small, 1280 px + 80 epochs + repeated cyclists, seed 1: epochs 80, imgsz 1280, seed 1, oversample_extra 4, oversample_class 4 | 0.2478 | +0.0674 | 0.1236 | +0.0858 | 0.1975 | 99.2 | 2.33 |

Sources: `experiments/efficientdet_d1/results.json`, `experiments/faster_rcnn_resnet50/results.json`, `experiments/faster_rcnn_resnet50_cyclist/results.json`, `experiments/ssd_mobilenet_v2_fpnlite/results.json`, `3_extensions/yolo/results/matched/results.json`, `3_extensions/yolo/results/balanced/results.json`, `3_extensions/yolo/results/combo640/results.json`, `3_extensions/yolo/results/epochs80/results.json`, `3_extensions/yolo/results/medium640/results.json`, `3_extensions/yolo/results/seed1/results.json`, `3_extensions/yolo/results/seed2/results.json`, `3_extensions/yolo/results/res960/results.json`, `3_extensions/yolo/results/best/results.json`, `3_extensions/yolo/results/combo1280/results.json`, `3_extensions/yolo/results/combo1280s1/results.json`, `3_extensions/yolo/results/res1280/results.json`.
<!-- benchmark:end -->

`reports/benchmark.json` and `reports/benchmark.csv` hold the same values with more columns (AR@100, AP@.75).

## How the numbers were produced

| Item | Detail |
|---|---|
| Data | 1,679 training and 258 validation images, 640x640, from the Waymo Open Dataset (see [NOTICE.md](../NOTICE.md)). Training and validation are different TFRecord files (84 and 13), each file one driving segment. |
| Classes | vehicle (id 1), pedestrian (2), cyclist (4). Id 3 is unused; `num_classes` is 4 in every TensorFlow config. |
| Metric | COCO bounding-box AP with pycocotools. mAP is averaged over IoU 0.50 to 0.95 and over the three classes. AP50 and AP75 use one threshold. Small, medium and large are COCO area ranges (under 32 squared, 32 to 96 squared, above 96 squared pixels). |
| Same scorer | The TensorFlow jobs score with the Object Detection API; the YOLO runs with `urban_detection.yolo.evaluate` (pycocotools directly). `scripts/check_coco_eval.py` scored the Faster R-CNN model with the YOLO code and reproduced the job's mAP 0.1061 with a difference of 0.0000. |
| TensorFlow checkpoints | every checkpoint is scored (`job_output/eval_ckpt-N.json`); the headline is the final one. |
| YOLO checkpoints | the headline is the **last** epoch. Ultralytics' "best" checkpoint was chosen on these same validation images, so its 0.2788 (YOLO26-medium) is optimistic and reported only beside the headline. |
| Hardware | training and latency on one NVIDIA A10G (`ml.g5.xlarge`) |
| Seeds | TensorFlow runs: not fixed, not repeated. YOLO runs: seed 0, plus seeds 1 and 2 for the 640 px control only. |
| Cost | estimated from billable seconds at approximate on-demand rates (`reports/AWS_COST_REPORT.md`), not read from AWS. |

### Latency

Median of 50 images at batch 1 on the training instance. **The TensorFlow figure is the forward pass plus
post-processing; the YOLO figure is a full predict call including image preprocessing and post-processing.** They
are not the same quantity. The round trip to the deployed Faster R-CNN endpoint, including JSON encoding of the
image, was a median 436 ms (`outputs/detection_summary.json`).

### Model selection

For the TensorFlow models a rule was fixed before training: highest mAP wins; models within 0.01 mAP are tied and the
fastest wins. Faster R-CNN ResNet50 (mAP 0.1061, margin over the next 0.0269) was selected, deployed and then
removed (`reports/MODEL_SELECTION.md`). The YOLO runs were added afterwards as an extension and take no part in that
selection.

## Reading the results

What the table supports:

- Every run is weak on cyclists: the best cyclist AP is 0.136 and the TensorFlow models are at or below 0.027.
  See [CYCLIST_FAILURE_ANALYSIS.md](CYCLIST_FAILURE_ANALYSIS.md).
- Among the three TensorFlow runs, which share framework, input size and step count, Faster R-CNN has the highest mAP
  (0.1061 against 0.0792 and 0.0711) and the largest model; SSD MobileNet is the fastest and smallest. Their
  difference is one run each.
- YOLO26-small at 640 px with a similar step budget scores higher than the three TensorFlow runs (0.1804), which is
  informative about this data and training recipe. It is not a ranking of architectures: augmentation, optimiser and
  schedule details differ too.
- The best YOLO run changed model size, resolution and epochs together. Single-factor runs on YOLO26-small, each
  against the 640 px, 10-epoch control, split that gain (second table, `configs/experiments/`):
  - **Noise:** across three seeds mAP varies by 0.006 and cyclist AP by 0.011.
  - **Resolution** raises mAP most (+0.035 at 960 px, +0.055 at 1280 px) and small-object mAP, and cyclist AP by
    about 0.02.
  - **A longer schedule** (80 epochs at 640 px) raises mAP by 0.026 and cyclist AP by 0.046.
  - **Repeating the cyclist training images four times** raises cyclist AP by 0.049 and mAP by 0.019; that run also
    takes about 39% more optimiser steps.
  - **The two cyclist gains do not add up.** A longer schedule and repeated cyclist images together (`yolo_combo640`)
    give mAP 0.1979 and cyclist AP 0.0741, no better than either alone (0.0842 and 0.0869; the gap is about the
    size of the seed range, 0.011). Once the model trains for 80 epochs, repeating the cyclist images adds nothing
    measurable. One run.
  - **At 1280 px the seed matters more than the combination.** Resolution, 80 epochs and repeated cyclists together
    (`yolo_combo1280`, seed 0) give mAP 0.2299 and cyclist AP 0.0691; the same settings with seed 1
    (`yolo_combo1280s1`) give 0.2478 and 0.1236. The seed alone moved cyclist AP by 0.055, five times the 640 px
    spread, so no 1280 px cyclist comparison is settled. mAP stays near resolution alone (0.2349). Each run took
    1.7 h (about 2.35 USD).
  - **Model size** (`yolo_medium640`, YOLO26-medium at 640 px, 10 epochs) gives mAP 0.2127 (+0.032) and cyclist AP
    0.0827 (+0.045) at 10.6 ms, as much as 80 epochs or repeated cyclists on the small model. One seed.
  - None of the 640 px settings reaches the best run (mAP 0.2664, cyclist AP 0.1359); the large model with
    resolution and schedule together does. Each variant is one or two runs.

What it does not support: a statement that one architecture is better in general, any statement about performance
outside this validation set, or anything about safety.

## Limitations

- One validation set of 258 images from 13 driving segments, also used to compare checkpoints. There is no
  separate test set. The cyclist class has 42 labelled boxes in 4 segments.
- Run-to-run variance is known only for YOLO26-small at 640 px (3 seeds); the effects of the single-factor runs are
  each one run, compared with that spread. Total training loss is not comparable between architectures and is not tabulated here.
- YOLO latency and TensorFlow latency are measured differently (above).
- Costs are estimates from billable time. Notebook hours, storage and one repeated YOLO job are not included.
- The dataset licence allows non-commercial use only.

## Reproduce

```bash
pip install -e ".[dev]"
urbanvision verify            # quoted numbers against the result files
urbanvision benchmark         # rewrites reports/benchmark.* and the table above
pytest                        # includes a check that the committed files are current
```

Retraining is described in [../docs/AWS_WORKFLOW.md](../docs/AWS_WORKFLOW.md). It costs money and is **not** needed
to reproduce any table here.
