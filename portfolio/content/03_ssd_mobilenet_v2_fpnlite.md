<!-- source: 1_model_training/1b_train_ssd_mobilenet_v2.ipynb -->
# Urban object detection 3: SSD MobileNet V2 FPNLite

A light single-stage detector. The question: how much accuracy is traded for a smaller, cheaper model
that suits on-vehicle inference better?

## Environment

Training runs on Amazon SageMaker through the Python SDK **v3**, in a custom TensorFlow Object Detection
API image. The notebook instance only orchestrates, so it does not need a GPU.

<!-- cell: 7cca4420 quiet -->

<!-- cell: 0016437f -->

<!-- cell: d0b20072 -->

## Experiment settings

All three models share the same data, class map, batch size, step count and optimiser schedule, so that the
architecture is the main thing that differs. The configuration is validated before anything is billed.

<!-- cell: 327ee8f7 -->

<!-- cell: 209c4298 quiet -->

<!-- cell: 1b6c887a quiet -->

<!-- cell: 3ca5ffd7 quiet -->

## Training image

The image is built once and reused. Its base image runs Python 3.8, so the Dockerfile removes one newer type
hint from the TensorFlow model library and checks at build time that the training code imports.

<!-- cell: 8e9ed16d quiet -->

<!-- cell: 771d92ed quiet -->

<!-- cell: 823cabbe quiet -->

## Pretrained weights and a free pre-flight check

Transfer learning starts from a COCO checkpoint in the TensorFlow model zoo. Before launching, the model is
built and run once on the notebook instance, which catches configuration errors at no training cost.

<!-- cell: 27b284fb -->

<!-- cell: e01b9249 -->

## Training

Billed actions need explicit confirmation, and the job has a hard time limit. The job trains, evaluates each
saved checkpoint with COCO metrics (adding per-class AP without changing the scoring), exports the model and
measures inference latency.

<!-- cell: 380875bd quiet -->

<!-- cell: 0f0c92e6 quiet -->

## Measured results

<!-- cell: b76351ab -->

<!-- cell: f5db2f28 -->

## Analysis

| Step | mAP (IoU 0.50 to 0.95) |
|---|---|
| 0 (before training) | 0.0000 |
| 500 | 0.0013 |
| 1,000 | 0.0092 |
| 1,500 | 0.0452 |
| 2,000 | 0.0792 |

| Final metric | SSD MobileNet V2 | EfficientDet D1 baseline |
|---|---|---|
| mAP / AP50 / AP75 | 0.0792 / 0.1640 / 0.0694 | 0.0711 / 0.1647 / 0.0544 |
| Small / medium / large objects | 0.0305 / 0.2754 / 0.6697 | 0.0300 / 0.2402 / 0.5713 |
| Vehicle / pedestrian / cyclist AP | 0.1869 / 0.0506 / 0.0000 | 0.1608 / 0.0526 / 0.0000 |
| Training / validation total loss | 0.5675 / 0.9650 | 0.2795 / 0.3206 |
| Median latency on ml.g5.xlarge | 15.8 ms | 28.7 ms |
| Saved model size | 16.5 MB | 51.0 MB |
| Billable time / estimated cost | 17.5 min / about $0.41 | 54.3 min / about $1.27 |

- **Cheaper and faster, with slightly higher mAP.** The mAP lead is 0.008, from one run of each model, so it
  may be within run-to-run noise. The latency, size and cost differences are much larger.
- **Where the gain comes from.** AP50 is about equal while AP75 and large-object AP are higher, so the
  boxes it finds, especially large vehicles, are placed more precisely. Pedestrian AP is slightly lower.
- **A late learner.** mAP is close to zero for the first 1,000 steps and rises mostly in the last 1,000. It
  had not levelled off when training stopped, so a longer run is worth testing.
- **Loss behaves differently from the baseline.** Validation loss stays high for the first 1,000 steps, falls
  late and ends well above training loss. Batch normalisation statistics that update slowly (decay 0.997) are
  a possible explanation, but this has not been tested. Total loss is not comparable between architectures.
- **Cyclists remain undetected.** AP is 0.0000, as for the baseline.

## Proof of execution

![Completed SageMaker training job](../evidence/screenshots/E05_ssd_completed.png)

![TensorBoard: both models](../evidence/screenshots/E07_comparison_effdet_ssd_map_loss.jpg)
