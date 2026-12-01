# Model comparison

<!-- generated:start -->
Generated 2026-12-01T02:44:49+00:00 from `experiments/*/results.json`.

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

![comparison](figures/model_comparison.png)
<!-- generated:end -->

## YOLO extension

| Metric | Faster R-CNN ResNet50 | YOLO26-small, matched | YOLO26-medium 1280, best effort |
|---|---|---|---|
| mAP (IoU 0.50 to 0.95) | 0.1061 | 0.1804 | **0.2664** |
| AP50 / AP75 | 0.2182 / 0.0913 | 0.3280 / 0.1674 | **0.4706 / 0.2618** |
| Small objects | 0.0473 | 0.1202 | **0.2211** |
| Medium / large objects | 0.3893 / 0.8172 | **0.5170 / 0.8916** | 0.4978 / 0.8231 |
| Vehicle / pedestrian AP | 0.2125 / 0.0792 | 0.3264 / 0.1771 | **0.4158 / 0.2477** |
| Cyclist AP | 0.0267 | 0.0378 | **0.1359** |
| Median latency on ml.g5.xlarge | 35.9 ms | **9.6 ms** | 31.4 ms |
| Billable time / estimated cost | 22.8 min / $0.53 | 8.9 min / $0.21 | 125.4 min / $2.94 |

- **Matched run.** With similar input size, batch and step count, YOLO26-small scores well above Faster R-CNN.
  Augmentations, schedule details and framework still differ, so the gap is not due to architecture alone.
- **Best-effort run.** A larger model, 1280 px input and 80 epochs raise mAP further, mostly through small
  objects, pedestrians and cyclists. Medium and large objects score lower than in the matched run. Several
  settings changed together, so the effect of each one is not known.
- **Overfitting signs.** After about epoch 45 the training losses keep falling while the validation losses are
  roughly flat, so longer training alone is unlikely to help much.
- **Checkpoint choice.** The headline is the last checkpoint. The checkpoint Ultralytics picked on the
  validation images scores 0.2788, which is optimistic.
- **Cyclists are still weak** (AP 0.1359 on only 42 validation boxes).
- **Same scoring.** `scripts/check_coco_eval.py` scored the Faster R-CNN model with the YOLO evaluation code and
  reproduced its training-job mAP (0.1061, difference 0.0000).
- **Latency** is measured differently: the YOLO timing includes pre- and post-processing in a predict call.
- **Limits.** One run each, one validation set of 258 images from few driving segments. YOLO was not deployed to
  an endpoint, and Faster R-CNN remains the model selected by the rule fixed beforehand.
