# Evidence

Screenshots of the real runs, numbered E00 to E13 in the order they were taken. Account details were cropped or
blacked out by the owner before publication; this was not independently verified.
Street images come from the Waymo Open Dataset and remain subject to its terms.

## Cost and setup

| File | What it shows |
|---|---|
| [E00_budget_before_resources.png](screenshots/E00_budget_before_resources.png) | Cloud-lab budget before any resource was created |
| [E00_budget_after_two_jobs_display.png](screenshots/E00_budget_after_two_jobs_display.png) | Budget panel after two jobs; it still showed $25.00, so it lags behind usage |
| [E01_dataset_overview.png](screenshots/E01_dataset_overview.png) | Class counts, box sizes, objects per image and brightness for both splits |
| [E01_dataset_examples.webp](screenshots/E01_dataset_examples.webp) | Example street scenes with ground-truth boxes |
| [E02_quota_g5_notebook_and_training.png](screenshots/E02_quota_g5_notebook_and_training.png) | ml.g5.xlarge notebook and training quotas |
| [E02_quota_g4dn_endpoint.png](screenshots/E02_quota_g4dn_endpoint.png) | ml.g4dn.xlarge endpoint quota |
| [E02_quota_m5_notebook.png](screenshots/E02_quota_m5_notebook.png) | ml.m5.xlarge notebook quota (the instance used) |
| [E03_ecr_images_current.png](screenshots/E03_ecr_images_current.png) | Training images in ECR; the newer tag is the one used for training |
| [E03_ecr_repository_images.png](screenshots/E03_ecr_repository_images.png) | Earlier first image, which failed the config check on Python 3.8 (superseded) |

## Training jobs

| File | What it shows |
|---|---|
| [E04_effdet_inprogress.png](screenshots/E04_effdet_inprogress.png) | EfficientDet D1 job in progress |
| [E04_ssd_inprogress.png](screenshots/E04_ssd_inprogress.png) | SSD MobileNet V2 job in progress |
| [E04_frcnn_inprogress.png](screenshots/E04_frcnn_inprogress.png) | Faster R-CNN job in progress, with the two completed jobs |
| [E05_both_jobs_completed.png](screenshots/E05_both_jobs_completed.png) | Both jobs completed (older jobs in the list are not part of this project) |
| [E05_effdet_completed.png](screenshots/E05_effdet_completed.png) | EfficientDet D1: completed, 3257 billable seconds |
| [E05_ssd_completed.png](screenshots/E05_ssd_completed.png) | SSD: completed, 1048 billable seconds |
| [E05_frcnn_completed.png](screenshots/E05_frcnn_completed.png) | Faster R-CNN: completed, 1365 billable seconds |
| [E05_all_three_completed.png](screenshots/E05_all_three_completed.png) | All three project jobs completed |

## Metrics

| File | What it shows |
|---|---|
| [E06_effdet_training_log_1.png](screenshots/E06_effdet_training_log_1.png) | EfficientDet D1 training loss log, part 1 |
| [E06_effdet_training_log_2.png](screenshots/E06_effdet_training_log_2.png) | EfficientDet D1 training loss log, part 2 |
| [E06_effdet_training_log_3.png](screenshots/E06_effdet_training_log_3.png) | EfficientDet D1 training loss log, part 3 |
| [E06_effdet_training_log_4.png](screenshots/E06_effdet_training_log_4.png) | EfficientDet D1 training loss log, part 4 |
| [E06_effdet_training_log_5.png](screenshots/E06_effdet_training_log_5.png) | EfficientDet D1 training loss log, part 5 |
| [E06_effdet_training_log_6.png](screenshots/E06_effdet_training_log_6.png) | EfficientDet D1 training loss log, part 6 |
| [E06_effdet_training_log_7.png](screenshots/E06_effdet_training_log_7.png) | EfficientDet D1 training loss log, part 7 |
| [E06_effdet_eval_steps_0_to_1000.png](screenshots/E06_effdet_eval_steps_0_to_1000.png) | EfficientDet D1 evaluation lines, steps 0 to 1,000 |
| [E06_effdet_eval_steps_0_to_1500.png](screenshots/E06_effdet_eval_steps_0_to_1500.png) | EfficientDet D1 evaluation lines, steps 0 to 1,500 |
| [E06_effdet_eval_all_checkpoints.png](screenshots/E06_effdet_eval_all_checkpoints.png) | EfficientDet D1 evaluation lines, all five checkpoints |
| [E06_ssd_final_metrics.jpg](screenshots/E06_ssd_final_metrics.jpg) | SSD final COCO and per-class metrics from CloudWatch |
| [E06_ssd_results_table.png](screenshots/E06_ssd_results_table.png) | SSD results table collected in the notebook |
| [E06_frcnn_training_log_steps_100_to_900.png](screenshots/E06_frcnn_training_log_steps_100_to_900.png) | Faster R-CNN training loss and step time, steps 100 to 900 |
| [E06_frcnn_final_metrics.png](screenshots/E06_frcnn_final_metrics.png) | Faster R-CNN final COCO and per-class metrics from CloudWatch |
| [E06_frcnn_results_table.png](screenshots/E06_frcnn_results_table.png) | Faster R-CNN results table collected in the notebook |

## TensorBoard

| File | What it shows |
|---|---|
| [E07_effdet_tensorboard_map_loss.jpg](screenshots/E07_effdet_tensorboard_map_loss.jpg) | EfficientDet D1 mAP and loss, no smoothing |
| [E07_comparison_effdet_ssd_map_loss.jpg](screenshots/E07_comparison_effdet_ssd_map_loss.jpg) | EfficientDet D1 and SSD on the same axes, no smoothing |
| [E07_all_three_models_map.jpg](screenshots/E07_all_three_models_map.jpg) | Validation mAP, AP50 and AP75 for all three models, no smoothing |
| [E07_all_three_models_loss.jpg](screenshots/E07_all_three_models_loss.jpg) | Training and validation total loss for all three models, no smoothing |
| [E08_effdet_tensorboard_images_side_by_side.jpg](screenshots/E08_effdet_tensorboard_images_side_by_side.jpg) | EfficientDet D1 predictions beside ground truth |
| [E08_effdet_tensorboard_image_detail.jpg](screenshots/E08_effdet_tensorboard_image_detail.jpg) | EfficientDet D1 predictions, enlarged |
| [E08_ssd_and_effdet_tensorboard_images.jpg](screenshots/E08_ssd_and_effdet_tensorboard_images.jpg) | Predictions beside ground truth for both models (different frames) |
| [E08_all_three_models_images.jpg](screenshots/E08_all_three_models_images.jpg) | Predictions beside ground truth for all three models (different frames) |

## YOLO extension

| File | What it shows |
|---|---|
| [E04_yolo_matched_inprogress.png](screenshots/E04_yolo_matched_inprogress.png) | YOLO26-small (matched) job in progress |
| [E07_yolo_matched_tensorboard_metrics.jpg](screenshots/E07_yolo_matched_tensorboard_metrics.jpg) | Ultralytics validation precision, recall and mAP per epoch, no smoothing |
| [E07_yolo_matched_tensorboard_loss.jpg](screenshots/E07_yolo_matched_tensorboard_loss.jpg) | Training and validation losses per epoch, no smoothing |

| [E04_yolo_best_inprogress.png](screenshots/E04_yolo_best_inprogress.png) | YOLO26-medium 1280 job in progress |
| [E05_yolo_jobs_completed.png](screenshots/E05_yolo_jobs_completed.png) | YOLO jobs completed (the second small job was an accidental repeat; older jobs are not part of this project) |
| [E06_yolo_best_progress_epoch_10.png](screenshots/E06_yolo_best_progress_epoch_10.png) | Per-epoch scores read from CloudWatch at epoch 10 |
| [E07_yolo_both_runs_metrics.jpg](screenshots/E07_yolo_both_runs_metrics.jpg) | Precision, recall and mAP of both runs, no smoothing |
| [E07_yolo_both_runs_loss.jpg](screenshots/E07_yolo_both_runs_loss.jpg) | Training and validation losses of both runs, no smoothing |
| [E08_yolo_best_validation_predictions.jpg](screenshots/E08_yolo_best_validation_predictions.jpg) | YOLO26-medium predictions on validation images (validation-picked checkpoint) |

## Deployment and cleanup

| File | What it shows |
|---|---|
| [E09_notebook_endpoint_inservice.png](screenshots/E09_notebook_endpoint_inservice.png) | Notebook output: endpoint InService after 5.0 minutes |
| [E10_detection_summary.png](screenshots/E10_detection_summary.png) | Detection counts by threshold; no cyclist boxes |
| [E11_frame_063_vehicles_pedestrians.png](screenshots/E11_frame_063_vehicles_pedestrians.png) | Video frame with vehicle and pedestrian detections |
| [E11_frame_000_person_with_bicycle.png](screenshots/E11_frame_000_person_with_bicycle.png) | Person with a bicycle, detected as a pedestrian |
| [E11_cyclist_validation_frame.png](screenshots/E11_cyclist_validation_frame.png) | Cyclist found in a validation frame (second deployment) |
| [E11_cyclist_training_frame.png](screenshots/E11_cyclist_training_frame.png) | Cyclist found in a training frame (second deployment) |
| [E13_notebook_cleanup_verified.png](screenshots/E13_notebook_cleanup_verified.png) | Endpoint, configuration and model deleted and verified |
| [E13_console_no_endpoints.png](screenshots/E13_console_no_endpoints.png) | Console: no endpoints left |

## Still to capture

- E12 (endpoint log) is optional and was not captured.
- Final cleanup and cost: E14 and E15.
