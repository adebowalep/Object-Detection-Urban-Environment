<!-- source: 1_model_training/1d_train_faster_rcnn_cyclist.ipynb -->
# Urban object detection 6: the cyclist problem

Cyclists are the rarest class and the hardest one here. This notebook covers two follow-ups: an attempt to
improve them by oversampling, and a clip showing what the deployed model does on frames that contain them.

## Experiment: repeat the cyclist images

Only the training data changes. Each training image with a cyclist is added four more times.

<!-- cell: cyc-create -->

<!-- cell: cyc-data -->

## Results

<!-- cell: cyc-collect -->

<!-- cell: cyc-compare -->

| | Selected Faster R-CNN | With cyclist oversampling |
|---|---|---|
| mAP (IoU 0.50 to 0.95) | **0.1061** | 0.0981 |
| Vehicle / pedestrian AP | 0.2125 / 0.0792 | 0.2103 / 0.0771 |
| Cyclist AP | **0.0267** | 0.0069 |
| Train cyclist boxes scoring at least 0.6 (of 214) | 17 | **72** |
| Validation cyclist boxes scoring at least 0.6 (of 42) | 1 | 1 |

**The change did not help.** Four extra copies of each cyclist image raised their share of the training images
from 9.7% to 35.0%. The model became far more confident on the cyclists it trained on, but no better on unseen
ones, and cyclist AP fell. This points to memorising repeated images: copies add no new riders, viewpoints or
scenes.

- This is one run of each, with only 42 validation cyclist boxes, so the size of the AP drop is uncertain.
- The new model's mAP is within 0.01 of the selected model and its latency 0.2 ms lower, so the tie rule applied
  to all four runs would pick it. The rule was fixed for the three architectures, this was a follow-up, and it
  detects cyclists worse, so the selection was not changed.
- Next steps (not run): collect more distinct cyclist scenes, or combine milder sampling with stronger
  augmentation.

Raw-score checks: [selected model](../reports/cyclist_diagnosis_faster_rcnn.json),
[oversampled model](../reports/cyclist_diagnosis_oversampled.json).

## Cyclist clip from the deployed model

The 100-frame test video shows no cyclist box, and no one clearly riding a bicycle was seen in it. The selected
model was therefore deployed a second time and run on dataset frames that have a labelled cyclist. **All
validation frames are shown. Training frames are shown only when the cyclist was found**, and every frame is
labelled with its split. It illustrates behaviour and does not measure accuracy.

<!-- cell: clip-data from=2_run_inference/2b_cyclist_clip.ipynb -->

<!-- cell: clip-deploy from=2_run_inference/2b_cyclist_clip.ipynb -->

<!-- cell: clip-run from=2_run_inference/2b_cyclist_clip.ipynb -->

<!-- cell: clip-summary from=2_run_inference/2b_cyclist_clip.ipynb -->

<!-- cell: clip-video from=2_run_inference/2b_cyclist_clip.ipynb -->

| Split | Labelled cyclist boxes | Found at score above 0.6 | Cyclist detections matching no label |
|---|---|---|---|
| Validation (not trained on) | 42 | **1** | 0 |
| Training (seen by the model) | 214 | 16 | 0 |

The clip holds 58 frames: 42 validation and 16 training. Finding 1 of 42 unseen cyclists means the model is
**not reliable on cyclists**.

### Examples

<!-- cell: clip-examples from=2_run_inference/2b_cyclist_clip.ipynb -->

## Cleanup

<!-- cell: clip-delete from=2_run_inference/2b_cyclist_clip.ipynb -->

The [deployment record](../outputs/cyclist_deployment_record.json) confirms that no endpoint, endpoint
configuration or model remained.
