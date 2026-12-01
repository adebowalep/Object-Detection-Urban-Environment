<!-- source: 1_model_training/1_train_model.ipynb -->
# Urban object detection 2: EfficientDet D1 baseline

A single-stage detector with an EfficientNet-B1 backbone and a BiFPN neck, which combines features at
several scales. It is the reference point that the other two architectures are compared against.

## Environment

Training runs on Amazon SageMaker through the Python SDK **v3**, in a custom TensorFlow Object Detection
API image. The notebook instance only orchestrates, so it does not need a GPU.

<!-- cell: 48265efe quiet -->

<!-- cell: 52fd9a79 -->

<!-- cell: b4d05a83 -->

## Experiment settings

All three models share the same data, class map, batch size, step count and optimiser schedule, so that the
architecture is the main thing that differs. The configuration is validated before anything is billed.

<!-- cell: 9cd04241 -->

<!-- cell: fecab47c quiet -->

<!-- cell: 33199b52 quiet -->

<!-- cell: 30bd5635 quiet -->

## Training image

The image is built once and reused. Its base image runs Python 3.8, so the Dockerfile removes one newer type
hint from the TensorFlow model library and checks at build time that the training code imports.

<!-- cell: 54fedf66 quiet -->

<!-- cell: 4d3bf6c6 quiet -->

<!-- cell: e0bfe57c quiet -->

## Pretrained weights and a free pre-flight check

Transfer learning starts from a COCO checkpoint in the TensorFlow model zoo. Before launching, the model is
built and run once on the notebook instance, which catches configuration errors at no training cost.

<!-- cell: f8e2bd47 -->

<!-- cell: 4ab75399 -->

## Training

Billed actions need explicit confirmation, and the job has a hard time limit. The job trains, evaluates each
saved checkpoint with COCO metrics (adding per-class AP without changing the scoring), exports the model and
measures inference latency.

<!-- cell: a58e2681 quiet -->

<!-- cell: 67240193 quiet -->

## Measured results

<!-- cell: 82939135 -->

<!-- cell: ff3af085 -->

## Analysis

| Step | mAP (IoU 0.50 to 0.95) |
|---|---|
| 0 (before training) | 0.0003 |
| 500 | 0.0363 |
| 1,000 | 0.0663 |
| 1,500 | 0.0705 |
| 2,000 | 0.0711 |

| Final metric | Value |
|---|---|
| mAP / AP50 / AP75 | 0.0711 / 0.1647 / 0.0544 |
| Small / medium / large objects | 0.0300 / 0.2402 / 0.5713 |
| Vehicle / pedestrian / cyclist AP | 0.1608 / 0.0526 / 0.0000 |
| Training / validation total loss | 0.2795 / 0.3206 |
| Median latency on ml.g5.xlarge | 28.7 ms |
| Billable time / estimated cost | 54.3 min / about $1.27 |

- **Learning mostly happens early.** mAP gains 0.066 in the first 1,000 steps and under 0.005 in the next
  1,000, while the learning rate decays towards zero.
- **Losses stay close.** Validation loss falls from 1.27 and ends about 0.04 above training loss, which shows
  no strong sign of overfitting within 2,000 steps.
- **Object size dominates.** Large objects score far higher than small ones, and most boxes are small.
- **Cyclists were not detected in evaluation.** Cyclist AP is 0.0000 at all five evaluated checkpoints
  (investigated below).
- **Scope.** This is one short run with no fixed seed on a small validation set. These scores do not show
  that the model is suitable for safety-critical driving.

## Why is cyclist AP zero?

[`scripts/diagnose_class.py`](../scripts/diagnose_class.py) compares the exported model's raw scores, before
non-maximum suppression, with every cyclist ground-truth box. For each box it takes the highest score among
predicted boxes that overlap it (IoU of at least 0.5).
[Full output](../reports/cyclist_diagnosis.json).

| | Train | Validation |
|---|---|---|
| Cyclist boxes | 214 | 42 |
| With any overlapping predicted box | 117 (55%) | 15 (36%) |
| Median best cyclist score | 0.023 | 0.028 |
| Highest best cyclist score | 0.094 | 0.050 |
| Boxes scoring at least 0.3 | 0 | 0 |
| Covered boxes where another class scores higher | 117 of 117 | 15 of 15 |

- **The class was barely learned, even on training images.** Scores stay far below any usable threshold. The
  classifier starts at about 0.01 by design, and cyclists ended only slightly above that. This is
  underfitting of the class rather than a failure to generalise.
- **Localisation is also weak.** Many cyclist boxes have no predicted box overlapping them at all.
- **Likely cause, still to be tested.** Cyclists are 0.6% of training boxes and training was short. Low scores
  would also leave cyclists outside the 100 detections kept per image.
- **Next experiment.** Show the model cyclist images more often, using training data only, and compare per-class
  AP with this run.

## Proof of execution

![Completed SageMaker training job](../evidence/screenshots/E05_effdet_completed.png)

![TensorBoard: mAP and loss](../evidence/screenshots/E07_effdet_tensorboard_map_loss.jpg)
