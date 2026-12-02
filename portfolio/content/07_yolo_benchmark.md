<!-- source: 3_extensions/yolo/1_yolo_benchmark.ipynb -->
# Urban object detection 7: YOLO benchmark

An extension to the TensorFlow comparison: how far does a current single-stage detector get on the same data? Two
runs on Amazon SageMaker, both scored with COCO metrics on the same validation images. Ultralytics YOLO is
released under **AGPL-3.0**.

| Run | Model | Input | Epochs | Purpose |
|---|---|---|---|---|
| Matched | YOLO26-small | 640 px | 10 | closer comparison with the TensorFlow models |
| Best effort | YOLO26-medium | 1280 px | 80 | highest accuracy |

## Training the best-effort run

<!-- cell: yolo-settings -->

<!-- cell: yolo-staging quiet -->

<!-- cell: yolo-launch quiet -->

Progress recorded from CloudWatch (Ultralytics' own scorer):

<!-- cell: 83b547c3-3e54-4667-967d-b0bcc709ed16 -->

## Results

<!-- cell: yolo-collect -->

<!-- cell: yolo-compare -->

<!-- cell: yolo-curves -->

## Analysis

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

## Inference videos

The best-effort model (last checkpoint) was run on the notebook's CPU. This is **not a deployment**.

<!-- cell: yv-test-summary from=3_extensions/yolo/2_yolo_video.ipynb -->

| Boxes counted on the 100 test frames | Faster R-CNN, score above 0.6 | YOLO26-medium, above 0.6 | YOLO26-medium, above 0.25 (drawn) |
|---|---|---|---|
| Vehicle | 800 | 1,608 | 2,248 |
| Pedestrian | 821 | 1,317 | 2,235 |
| Cyclist | 0 | 7 | 50 |

The test frames are unlabelled, so these counts are **not accuracy**, and the two models' scores are not on the
same scale. The cyclist boxes seen when checking the video are mostly small, distant figures that could not be
confirmed as cyclists; some may be false detections.

### Labelled cyclist frames

<!-- cell: yv-cyc-summary from=3_extensions/yolo/2_yolo_video.ipynb -->

| Labelled cyclist boxes found, score above 0.6 | Faster R-CNN | YOLO26-medium |
|---|---|---|
| Validation, not trained on (42 boxes) | 1 | **6** |
| Training, seen by the model (214 boxes) | 16 | **146** |

At the drawing threshold of 0.25 YOLO finds 10 of 42 validation and 173 of 214 training boxes, with no cyclist
detection that misses a label on validation frames and 24 on training frames. The large gap between training and
validation shows the model still **generalises poorly to unseen cyclists**.

### Side-by-side frames

Images: Waymo Open Dataset. The cyclist frames shown were chosen because YOLO found the cyclist.

<!-- cell: yv-compare from=3_extensions/yolo/2_yolo_video.ipynb -->

## Proof of execution

![YOLO jobs completed](../evidence/screenshots/E05_yolo_jobs_completed.png)

![Validation metrics of both runs](../evidence/screenshots/E07_yolo_both_runs_metrics.jpg)

![Training and validation losses of both runs](../evidence/screenshots/E07_yolo_both_runs_loss.jpg)
