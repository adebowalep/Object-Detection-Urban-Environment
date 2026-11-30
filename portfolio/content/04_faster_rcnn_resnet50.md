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

Read the table and curves above together: overall COCO mAP, AP for each class, AP by object size,
the gap between training and validation loss, latency and training cost.

## Comparing the three models

The selection rule was fixed before training: the highest validation mAP wins, and if models are within 0.01
of each other, the one with the lowest latency wins.

<!-- cell: cc8b3808 quiet from=1_model_training/1_train_model.ipynb -->

The full table, which marks any model that has not been run, is in
[`reports/MODEL_COMPARISON.md`](../reports/MODEL_COMPARISON.md).

![Model comparison](../reports/figures/model_comparison.png)
