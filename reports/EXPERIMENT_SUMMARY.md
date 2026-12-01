# Experiment summary

<!-- generated:start -->
## Configurations

| Setting | EfficientDet D1 640x640 (baseline) | Faster R-CNN ResNet50 V1 640x640 | SSD MobileNet V2 FPNLite 640x640 |
|---|---|---|---|
| meta_architecture | ssd | faster_rcnn | ssd |
| feature_extractor | ssd_efficientnet-b1_bifpn_keras | faster_rcnn_resnet50_keras | ssd_mobilenet_v2_fpn_keras |
| num_classes | 4 | 4 | 4 |
| batch_size | 8 | 8 | 8 |
| num_steps | 2000 | 2000 | 2000 |
| optimizer | momentum_optimizer | momentum_optimizer | momentum_optimizer |
| lr_schedule | cosine_decay_learning_rate | cosine_decay_learning_rate | cosine_decay_learning_rate |
| learning_rate_base | 0.01 | 0.01 | 0.01 |
| warmup_steps | 200 | 200 | 200 |
| augmentations | random_horizontal_flip, random_scale_crop_and_pad_to_square | random_horizontal_flip | random_horizontal_flip, random_crop_image |
| pretrained checkpoint | [download](http://download.tensorflow.org/models/object_detection/tf2/20200711/efficientdet_d1_coco17_tpu-32.tar.gz) | [download](http://download.tensorflow.org/models/object_detection/tf2/20200711/faster_rcnn_resnet50_v1_640x640_coco17_tpu-8.tar.gz) | [download](http://download.tensorflow.org/models/object_detection/tf2/20200711/ssd_mobilenet_v2_fpnlite_640x640_coco17_tpu-8.tar.gz) |

## Training jobs

| Experiment | Job name | Status | Start | End | Billable s | Model artifact |
|---|---|---|---|---|---|---|
| EfficientDet D1 640x640 (baseline) | tf2-od-effdet-d1-2026-11-30-22-14-36-273 | Completed | 2026-11-30 22:15:47.151000+00:00 | 2026-11-30 23:10:04.929000+00:00 | 3257 | `s3://sagemaker-us-east-1-<ACCOUNT_ID>/tf2-od-effdet-d1/tf2-od-effdet-d1-2026-11-30-22-14-36-273/output/model.tar.gz` |
| Faster R-CNN ResNet50 V1 640x640 | tf2-od-frcnn-r50-2026-12-01-01-17-01-391 | Completed | 2026-12-01 01:21:48.934000+00:00 | 2026-12-01 01:44:33.605000+00:00 | 1365 | `s3://sagemaker-us-east-1-<ACCOUNT_ID>/tf2-od-frcnn-r50/tf2-od-frcnn-r50-2026-12-01-01-17-01-391/output/model.tar.gz` |
| SSD MobileNet V2 FPNLite 640x640 | tf2-od-ssd-mnv2-2026-12-01-00-23-02-082 | Completed | 2026-12-01 00:24:12.561000+00:00 | 2026-12-01 00:41:40.607000+00:00 | 1048 | `s3://sagemaker-us-east-1-<ACCOUNT_ID>/tf2-od-ssd-mnv2/tf2-od-ssd-mnv2-2026-12-01-00-23-02-082/output/model.tar.gz` |
<!-- generated:end -->
