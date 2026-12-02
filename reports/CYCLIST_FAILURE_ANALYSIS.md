# Why are cyclists detected so poorly?

Every number below comes from a saved artifact and can be regenerated with `urbanvision failure-analysis`
(output: [`cyclist_analysis.json`](cyclist_analysis.json)) and `python scripts/plot_cyclist_analysis.py`. Causes are
**hypotheses until a controlled experiment supports them**; the last sections separate what the data show from what
they only suggest.

![Class balance, cyclist AP per checkpoint, seen versus unseen cyclists](figures/cyclist_analysis.png)

## Research questions

1. How rare are cyclists in the data, and is the rarity enough to explain the result?
2. Are cyclists small, compared with the other classes?
3. Where does detection break: no box at all, wrong class, or low score?
4. Does a score threshold fix it?
5. Do improvements on training images carry over to unseen images?
6. How much evidence is there at all?

## Measured results

### A. Class distribution (`reports/dataset_stats.json`)

| | Train (1,679 images, 84 TFRecord files) | Validation (258 images, 13 files) |
|---|---|---|
| Vehicle objects | 27,907 (77.2%) | 5,963 (73.4%) |
| Pedestrian objects | 8,015 (22.2%) | 2,114 (26.0%) |
| Cyclist objects | **214 (0.59%)** | **42 (0.52%)** |
| Vehicle-to-cyclist ratio | 130 : 1 | 142 : 1 |
| Images containing a cyclist | 163 of 1,679 (9.7%) | 42 of 258 (16.3%) |
| Cyclists per image that has one | 1.31 | 1.00 |

All 42 validation cyclists are in 42 different images but in only **4 driving segments** (20, 11, 9 and 2 boxes).
The 163 training images with cyclists come from 22 segments. Frames of one segment are neighbours in time, so the
sample of distinct situations is close to 4, not 42.

### B. Object size

Dataset-wide (COCO area buckets at 640x640): **76% of training boxes and 82% of validation boxes are smaller than
32 px** (27,485 of 36,136 and 6,682 of 8,119). Cyclist-specific sizes **cannot be computed from the files in this
repository** because the TFRecords are not stored here. The code is ready and tested on synthetic boxes:
`urbanvision box-sizes --data <folder with val/*.tfrecord>`. Result: pending.

Indirect evidence only: every model scores far lower on small objects than on large ones (Faster R-CNN mAP small
0.047, large 0.817), and the run that raised the input to 1280 px raised small-object mAP (0.120 to 0.221) and cyclist
AP (0.038 to 0.136) at the same time as it changed model size and training length.

### C. Where detection breaks (`reports/cyclist_diagnosis_*.json`)

Raw per-class scores of the exported models compared with the labelled cyclist boxes (42 validation, 214 training):

| Model | Split | Boxes with any predicted box at IoU 0.5 or more | Best cyclist score at least 0.05 / 0.3 / 0.6 | Boxes where another class scored higher |
|---|---|---|---|---|
| EfficientDet D1 | validation | 15 of 42 | 0 / 0 / 0 | 15 of 15 |
| EfficientDet D1 | train | 117 of 214 | 25 / 0 / 0 | 117 of 117 |
| Faster R-CNN | validation | 12 of 42 | 7 / 1 / 1 | 12 of 12 |
| Faster R-CNN | train | 112 of 214 | 54 / 31 / 17 | 84 of 112 |

Two readings follow, both limited to what these counts measure. First, for the selected model about 70% of unseen
cyclists (30 of 42) have **no predicted box that overlaps them at all**, so the failure starts before
classification. Second, wherever a box does overlap, a different class (a pedestrian or a vehicle) scored higher than
cyclist in every validation case. The scores are raw, before non-maximum suppression, so "at least 0.6" is an upper
bound on recall at that threshold.

### D. Score thresholds

- Faster R-CNN draws **0 cyclists on the 100 unlabelled test frames at every threshold from 0.3 to 0.6**
  (`outputs/detection_summary.json`). On validation cyclists its best raw score has a median of 0.054.
- YOLO26-medium (1280 px) draws 50, 15 and 7 cyclist boxes at 0.25, 0.4 and 0.6 on the same frames. Those frames have
  **no labels**, so how many are right is unknown. The model's own cyclist-clip check on labelled frames finds 10 of
  42 validation cyclists at 0.25 (6 at 0.6), and on cyclist-labelled frames it draws no unmatched cyclist box in
  validation and 24 in training.
- Precision and false-positive rate need per-image predictions on every labelled frame, which the clip does not give.
  That analysis is now done for YOLO26-medium (section I). Scores from different architectures are not calibrated
  alike, so they must not be compared threshold against threshold.

### E. Seen versus unseen cyclists

| Faster R-CNN | Cyclists with a score of 0.6 or more, unseen (validation) | Same, training frames |
|---|---|---|
| Baseline | 1 of 42 (95% interval 0.4% to 12.3%) | 17 of 214 (8%) |
| Cyclists oversampled (share of images with a cyclist 9.7% to 35.0%) | 1 of 42 | **72 of 214 (34%)** |

For Faster R-CNN, oversampling made the model far better on the cyclist images it trained on and no better on the
unseen ones. Validation cyclist AP went from 0.0267 to 0.0069, which points to memorisation of those 163 images
rather than learning the class. (YOLO26-small responded differently to the same idea: see H.) A gap between seen and
unseen frames also exists without oversampling. YOLO26-medium finds 146 of 214 training boxes at 0.6 against 6 of
42 unseen (95% interval for unseen 6.7% to 27.8%; intervals assume independent samples, which four segments do not
give, so true uncertainty is wider).

### F. Per-segment concentration (YOLO26-medium, score 0.25)

| Validation segment | Labelled cyclists | Found |
|---|---|---|
| A | 20 | 1 |
| B | 11 | 4 |
| C | 9 | 5 |
| D | 2 | 0 |

Nearly half of the validation cyclists (20 of 42) are in one segment where the model finds 1 of 20. Any headline figure on this set is
dominated by a few scenes.

### G. Training duration

Faster R-CNN cyclist AP at the five evaluated checkpoints: 0, 0.0104, 0.0079, 0.0212, 0.0267, still rising at the
last. For YOLO26-small, an 80-epoch run at 640 px reached cyclist AP 0.0842 against 0.027 to 0.038 for 10 epochs (see H). EfficientDet D1 and SSD MobileNet stay at 0 throughout although their overall mAP rises (EfficientDet only slightly at the end). Runs lasted 2,000
steps (TensorFlow) or 10 epochs; the 80-epoch YOLO run had flat validation losses after about epoch 45. So "undertrained"
is supported for the short YOLO26-small runs and plausible for the TensorFlow runs. The long medium run's flat
validation loss does not rule out further cyclist gains from longer training. Checkpoint steps were not recorded, so the
curve is by checkpoint index.

### H. Controlled YOLO26-small experiments (new, 2026-12-02)

Each run changes one setting from the 640 px, 10-epoch control (`configs/experiments/`, table in
[MODEL_BENCHMARK.md](MODEL_BENCHMARK.md)). Seed noise comes from three runs of the control.

| Change | mAP | Cyclist AP | mAP small |
|---|---:|---:|---:|
| Control, three seeds | 0.1762 to 0.1820 | 0.0267 to 0.0378 | 0.1202 to 0.1263 |
| Input 960 px | 0.2158 | 0.0572 | 0.1633 |
| Input 1280 px | 0.2349 | 0.0618 | 0.1822 |
| 80 epochs | 0.2060 | 0.0842 | 0.1522 |
| Cyclist images repeated 4 extra times | 0.1992 | 0.0869 | 0.1477 |
| 80 epochs and cyclist images repeated (combination) | 0.1979 | 0.0741 | 0.1428 |
| YOLO26-medium, 640 px, 10 epochs | 0.2127 | 0.0827 | 0.1564 |
| 1280 px + 80 epochs + repeated cyclists, seed 0 | 0.2299 | 0.0691 | 0.1793 |
| same, seed 1 | 0.2478 | 0.1236 | 0.1975 |

- Resolution acts mainly on overall and small-object mAP; its effect on cyclist AP (+0.02) is about twice the seed range.
- A longer schedule and repeating cyclist images each add about +0.05 cyclist AP, several times the seed range.
- Repeating cyclist images used about 39% more optimiser steps than the control, so step count is a second changed
  factor; the 80-epoch run (8 times the steps) reached the same cyclist AP, so extra steps alone are unlikely to
  explain it, but this was not isolated.
- Every variant is one run. Cyclist AP rests on 42 boxes in 4 segments, so these effects are suggestive, not settled.
- **The two gains do not add up.** The combination of 80 epochs and repeated cyclist images (cyclist AP 0.0741) is not
  better than either alone (0.0842, 0.0869); the gap is about the seed range (0.011), so the plain reading is that
  once training is long, repeating the same 163 cyclist images adds nothing. One run.
- At 1280 px the same combination gave cyclist AP 0.0691 (seed 0) and 0.1236 (seed 1): seed noise at that size is
  about 0.055, five times the 640 px spread, so these two runs cannot rank the settings. The medium model at 640 px
  reached 0.0827, about the gain of each single factor on the small model.
- None reaches YOLO26-medium at 1280 px for 80 epochs (cyclist AP 0.1359); the large model with resolution and
  schedule together is the only configuration so far above 0.13 without a seed-dependent result.

### I. Per-class thresholds (YOLO26-medium, 1280 px, all 258 validation images)

Greedy matching at IoU 0.5 per class and image, from `scripts/export_predictions.py` and `urbanvision calibrate`
([`threshold_calibration.json`](threshold_calibration.json)). Score thresholds of 0.10, 0.25, 0.40 and 0.60:

| Cyclist, score at least | Found of 42 | False boxes | Precision | Recall | F1 | False boxes per image |
|---|---:|---:|---:|---:|---:|---:|
| 0.10 | 10 | 18 | 0.36 | 0.24 | 0.29 | 0.070 |
| 0.25 | 10 | 6 | 0.63 | 0.24 | **0.34** | 0.023 |
| 0.40 | 7 | 4 | 0.64 | 0.17 | 0.26 | 0.016 |
| 0.60 | 6 | 1 | 0.86 | 0.14 | 0.24 | 0.004 |

- **Recall is capped by the model.** Going from 0.25 to 0.10 finds no extra cyclist and adds 12 false boxes. The 32
  missed cyclists have no matching box with a score even of 0.10, so no threshold recovers them.
- Best F1 per class: vehicle 0.711 at 0.35, pedestrian 0.575 at 0.20, cyclist 0.345 at 0.25. A single global
  threshold of 0.25 costs little for vehicles and pedestrians (F1 0.708 and 0.572) and nothing for cyclists.
- Leave-one-segment-out chose the same threshold for every held-out segment (vehicle: 0.30 once, otherwise 0.35), so
  the choice is stable but, for cyclists, only 4 segments carry evidence.
- Limits: one model; the cyclist precision rests on 16 predicted boxes; the same validation set was used to
  compare models, so these figures are descriptive, not an untouched test.

## Hypotheses against the evidence

| Hypothesis | Verdict | Basis |
|---|---|---|
| Class imbalance | **Contributes** | 130:1 ratio. Repeating cyclist images did not help unseen cyclists for Faster R-CNN (E) but raised YOLO26-small's cyclist AP from about 0.034 to 0.087 (H). The effect depends on the detector. |
| Small objects, low resolution | **Supported for overall and small-object mAP; weaker for cyclists** | 76-82% of all boxes are small. Resolution alone raised small-object mAP from about 0.124 to 0.182 and cyclist AP by about 0.02 (H). Cyclist box sizes pending. |
| Few distinct training scenes | **Plausible** | 163 images from 22 segments; memorisation under oversampling for Faster R-CNN (E); not seen for YOLO (H). Untested directly. |
| Visual similarity with pedestrians | **Consistent with the data** | Another class outscored cyclist in every validation case where a box overlapped (C). Not tested directly. |
| Short training | **Supported for YOLO26-small** | 80 epochs raised cyclist AP by about 0.05 (H); rising at the final TF checkpoint (G). |
| Model capacity | **Contributes** | The medium model at 640 px, 10 epochs reaches cyclist AP 0.083 (+0.045 over the small control, one seed), about the gain of each other single factor; the best medium run (0.136) combines size, resolution and schedule. |
| Confidence threshold | **Not the cause** | Faster R-CNN raw scores are low (C, D). For YOLO26-medium, 0.10 finds the same 10 of 42 as 0.25 (I). |
| Occlusion, annotation quality | **Not analysed** | No attributes or manual audit available. |
| Domain shift between train and validation | **Cannot be separated** | Confounded with the segment effect (F). |

## Limitations

- 42 validation cyclists in 4 segments. Seed noise is known only for YOLO26-small at 640 px (3 seeds, cyclist AP range
  0.011); for the TensorFlow runs it is unknown, and the difference between 0.0267 and 0.0069 cyclist AP may be partly
  noise.
- The saved diagnoses cover Faster R-CNN, EfficientDet and the oversampled Faster R-CNN; SSD and YOLO have no raw-score
  diagnosis, only the clip counts.
- Analyses that need the TFRecords or model weights were not repeated. The section H experiments are new training runs.

## Not completed, and why

| Analysis | Needs |
|---|---|
| Per-class box size and aspect ratio | TFRecords (code ready, tested on synthetic boxes) |
| Failure-example gallery with false positives and misses | Dataset frames; existing images in `reports/figures/detection_cyclist_*.png` are not extended, to avoid publishing more of the dataset (see [NOTICE.md](../NOTICE.md)) |
| Precision and false positives vs threshold for the TF models and YOLO26-small | Per-image predictions from those weights (done for YOLO26-medium, I) |
| Occlusion, annotation audit | Attributes or manual labelling |
| Variance across seeds for the TensorFlow models | New training runs and a seed hook (YOLO seeds: done, H) |

## Next experiments

Done (see H, I): seed repeats, resolution, schedule, cyclist repetition on YOLO26-small, threshold calibration. Next, in priority order:

1. Combine the effective factors on YOLO26-small. Done at 640 px (80 epochs plus cyclist repetition: they did not add
   up, H). Next: the same at 1280 px, then a repeat with a second seed.
2. YOLO26-medium at 640 px, 10 epochs: isolates model size.
3. Threshold calibration is done for YOLO26-medium (I): it shows the limit is recall, so more or different training
   data matters more than thresholds.
4. An independent cyclist test set from more scenes ([plan](../docs/CUSTOM_CYCLIST_DATASET_PLAN.md)): the 42-box,
   4-segment validation set limits every conclusion above.

Cloud runs need the owner's approval first.
