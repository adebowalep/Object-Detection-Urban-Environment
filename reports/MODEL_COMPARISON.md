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
