# Model comparison

<!-- generated:start -->
Generated 2026-11-30T23:35:35+00:00 from `experiments/*/results.json`.

| Metric | EfficientDet D1 640x640 (baseline) | Faster R-CNN ResNet50 V1 640x640 | SSD MobileNet V2 FPNLite 640x640 |
|---|---|---|---|
| Training steps | 2000 | not run | not run |
| Training loss (final, total) | 0.2795 | not run | not run |
| Validation loss (final, total) | 0.3206 | not run | not run |
| mAP@[.50:.95] | 0.0711 | not run | not run |
| AP@.50 | 0.1647 | not run | not run |
| AP@.75 | 0.0544 | not run | not run |
| mAP small | 0.0300 | not run | not run |
| mAP medium | 0.2402 | not run | not run |
| mAP large | 0.5713 | not run | not run |
| AR@100 | 0.1054 | not run | not run |
| Vehicle AP | 0.1608 | not run | not run |
| Pedestrian AP | 0.0526 | not run | not run |
| Cyclist AP | 0.0000 | not run | not run |
| Latency p50 (ms, g5.xlarge) | 28.7 | not run | not run |
| SavedModel size (MB) | 51.0 | not run | not run |
| Billable job time (min) | 54.3 | not run | not run |
| Estimated job cost (USD) | 1.27 | not run | not run |

**Definitions.** COCO detection metrics on the validation set. mAP@[.50:.95] averages AP over
IoU thresholds 0.50 to 0.95 and over classes; AP@.50 and AP@.75 use one threshold. Small / medium /
large are COCO area ranges (under 32², 32² to 96², over 96² pixels). Total loss includes
regularization and is **not comparable across architectures**. Latency is a batch-1 forward pass on
the training instance. "unavailable" means the job did not report the value.

![comparison](figures/model_comparison.png)
<!-- generated:end -->
