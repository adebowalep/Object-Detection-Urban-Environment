<!-- source: 1_model_training/1c_train_faster_rcnn_resnet50.ipynb -->
# Urban object detection 4: Faster R-CNN ResNet50 and model comparison

A two-stage detector: it proposes regions, then classifies and refines them. The question: does the
second stage help with this dataset's small and crowded objects, and what does it cost in speed?

## Environment

Training runs on Amazon SageMaker through the Python SDK **v3**, in a custom TensorFlow Object Detection
API image. The notebook instance only orchestrates, so it does not need a GPU.

<!-- cell: c0ca36d7 quiet -->

<!-- cell: ee56bf5c -->

<!-- cell: a41930e0 -->

## Experiment settings

All three models share the same data, class map, batch size, step count and optimiser schedule, so that the
architecture is the main thing that differs. The configuration is validated before anything is billed.

<!-- cell: b5f09bc7 -->

<!-- cell: 31afbb52 quiet -->

<!-- cell: fa26073c quiet -->

<!-- cell: 6ae49af3 quiet -->

## Training image

The image is built once and reused. Its base image runs Python 3.8, so the Dockerfile removes one newer type
hint from the TensorFlow model library and checks at build time that the training code imports.

<!-- cell: cb64c9ae quiet -->

<!-- cell: c34ca45e quiet -->

<!-- cell: 18816fa3 quiet -->

## Pretrained weights and a free pre-flight check

Transfer learning starts from a COCO checkpoint in the TensorFlow model zoo. Before launching, the model is
built and run once on the notebook instance, which catches configuration errors at no training cost.

<!-- cell: 5309b2a4 -->

<!-- cell: 538be82b -->

## Training

Billed actions need explicit confirmation, and the job has a hard time limit. The job trains, evaluates each
saved checkpoint with COCO metrics (adding per-class AP without changing the scoring), exports the model and
measures inference latency.

<!-- cell: 6bfa8863 quiet -->

<!-- cell: dce2c7cb quiet -->

## Measured results

<!-- cell: bd758588 -->

<!-- cell: 3715c4ed -->

## Analysis

| Step | mAP (IoU 0.50 to 0.95) |
|---|---|
| 0 (before training) | 0.0000 |
| 500 | 0.0832 |
| 1,000 | 0.0910 |
| 1,500 | 0.1024 |
| 2,000 | 0.1061 |

- **Fast start, steady gains.** After 500 steps it already scores above the final result of both single-stage
  models, and mAP is still rising slowly when training stops.
- **First model to score on cyclists.** Cyclist AP is 0.0267 (AP50 0.0564). That is low, and with only 42
  validation cyclists it is also a noisy estimate, so it does not show reliable cyclist detection.
- **Losses.** Validation total loss falls to 0.9992, against 0.8119 for the final training reading. Single
  training readings jump from batch to batch, and total loss is not comparable between architectures.
- **The price is size and speed.** It is the largest model and has the highest latency of the three.

## How well are cyclists detected?

[`scripts/diagnose_class.py`](../scripts/diagnose_class.py) compares the exported model's raw scores with every
cyclist ground-truth box. [Full output](../reports/cyclist_diagnosis_faster_rcnn.json).

| Cyclist boxes | Train | Validation |
|---|---|---|
| Total | 214 | 42 |
| With an overlapping predicted box (IoU at least 0.5) | 112 (52%) | 12 (29%) |
| Median best cyclist score | 0.047 | 0.054 |
| Highest best cyclist score | 0.854 | 0.629 |
| Scoring at least 0.3 | 31 | 1 |
| Scoring at least 0.6 | 17 | 1 |

- **Learned in part, generalises poorly.** Unlike the baseline, this model gives some cyclists confident scores,
  but mostly on images it trained on.
- **Many cyclists are never proposed.** Most validation cyclists have no overlapping box.
- Overlap counts are not comparable with the baseline's, which has far more candidate boxes per image than the
  300 proposals here.

## Comparing the three models

The selection rule was fixed before training: the highest validation mAP wins, and if models are within 0.01
of each other, the one with the lowest latency wins.

<!-- cell: cc8b3808 quiet from=1_model_training/1_train_model.ipynb -->

| Metric | EfficientDet D1 | SSD MobileNet V2 | Faster R-CNN ResNet50 |
|---|---|---|---|
| mAP (IoU 0.50 to 0.95) | 0.0711 | 0.0792 | **0.1061** |
| AP50 / AP75 | 0.1647 / 0.0544 | 0.1640 / 0.0694 | **0.2182 / 0.0913** |
| Small objects | 0.0300 | 0.0305 | **0.0473** |
| Medium / large objects | 0.2402 / 0.5713 | 0.2754 / 0.6697 | **0.3893 / 0.8172** |
| Vehicle AP | 0.1608 | 0.1869 | **0.2125** |
| Pedestrian AP | 0.0526 | 0.0506 | **0.0792** |
| Cyclist AP | 0.0000 | 0.0000 | **0.0267** |
| Median latency on ml.g5.xlarge | 28.7 ms | **15.8 ms** | 35.9 ms |
| Saved model size | 51.0 MB | **16.5 MB** | 118.5 MB |
| Billable time / estimated cost | 54.3 min / $1.27 | **17.5 min / $0.41** | 22.8 min / $0.53 |

**Selected model: Faster R-CNN ResNet50.** Its mAP is 0.027 above the next best, well outside the 0.01 tie
margin, so latency does not decide. It leads on every accuracy measure in the table. SSD MobileNet V2 remains
the better choice where speed and model size matter more than accuracy.

These are single short runs without a fixed seed on a small validation set, and none of these scores shows
suitability for safety-critical driving.

## Proof of execution

![All three training jobs completed](../evidence/screenshots/E05_all_three_completed.png)

![Validation mAP for all three models](../evidence/screenshots/E07_all_three_models_map.jpg)

![Training and validation loss for all three models](../evidence/screenshots/E07_all_three_models_loss.jpg)
