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

Read the table and curves above together: overall COCO mAP, AP for each class, AP by object size,
the gap between training and validation loss, latency and training cost.
