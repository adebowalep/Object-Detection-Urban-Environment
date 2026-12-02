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
- Precision and false-positive rate over a whole labelled test set cannot be computed from these files, because the
  clip contains only frames that have a cyclist. **This analysis is not possible without per-image predictions on a
  labelled set.** Scores from different architectures are not calibrated alike, so they must not be compared
  threshold against threshold.

### E. Seen versus unseen cyclists

| Faster R-CNN | Cyclists with a score of 0.6 or more, unseen (validation) | Same, training frames |
|---|---|---|
| Baseline | 1 of 42 (95% interval 0.4% to 12.3%) | 17 of 214 (8%) |
| Cyclists oversampled (share of images with a cyclist 9.7% to 35.0%) | 1 of 42 | **72 of 214 (34%)** |

Oversampling made the model far better on the cyclist images it trained on and no better on the unseen ones.
Validation cyclist AP went from 0.0267 to 0.0069. The model memorised those 163 images rather than learning the
class. YOLO26-medium shows the same pattern at a smaller scale: 146 of 214 training boxes found at 0.6 against 6 of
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
last. EfficientDet D1 and SSD MobileNet stay at 0 throughout although their overall mAP rises (EfficientDet only slightly at the end). Runs lasted 2,000
steps (TensorFlow) or 10 epochs; the 80-epoch YOLO run had flat validation losses after about epoch 45. So "undertrained"
is plausible for the TensorFlow runs and unsupported for the long YOLO run. Checkpoint steps were not recorded, so the
curve is by checkpoint index.

## Hypotheses against the evidence

| Hypothesis | Verdict | Basis |
|---|---|---|
| Class imbalance | **Contributes; not sufficient** | 130:1 ratio. Fixing only the share of cyclist images did not help unseen cyclists (E). |
| Small objects, low resolution | **Plausible, not established** | 76-82% of all boxes are small; the larger-input run improved most (B), but it changed three things. Cyclist box sizes pending. |
| Few distinct training scenes | **Plausible** | 163 images from 22 segments; memorisation under oversampling (E). |
| Visual similarity with pedestrians | **Consistent with the data** | Another class outscored cyclist in every validation case where a box overlapped (C). Not tested directly. |
| Short training | **Partly** | Rising cyclist AP at the final TF checkpoint (G); not for the long YOLO run. |
| Model capacity | **Unknown** | YOLO26-s 0.038 versus -m 0.136 differs in resolution and schedule too. |
| Confidence threshold | **Not the cause** for Faster R-CNN | Raw scores are low; lowering the threshold finds little (C, D). Open for YOLO. |
| Occlusion, annotation quality | **Not analysed** | No attributes or manual audit available. |
| Domain shift between train and validation | **Cannot be separated** | Confounded with the segment effect (F). |

## Limitations

- 42 validation cyclists in 4 segments. One run per model, no repeated seeds, so run-to-run noise is unknown. The
  difference between 0.0267 and 0.0069 cyclist AP may be partly noise.
- The saved diagnoses cover Faster R-CNN, EfficientDet and the oversampled Faster R-CNN; SSD and YOLO have no raw-score
  diagnosis, only the clip counts.
- Analyses that need the TFRecords, model weights or a GPU were not repeated in this work. Nothing was retrained.

## Not completed, and why

| Analysis | Needs |
|---|---|
| Per-class box size and aspect ratio | TFRecords (code ready, tested on synthetic boxes) |
| Failure-example gallery with false positives and misses | Dataset frames; existing images in `reports/figures/detection_cyclist_*.png` are not extended, to avoid publishing more of the dataset (see [NOTICE.md](../NOTICE.md)) |
| Precision and false positives vs threshold; calibration | Per-image predictions on labelled frames, from the weights |
| Occlusion, annotation audit | Attributes or manual labelling |
| Variance across seeds | New training runs (planned, not launched) |

## Recommended experiments

In priority order, each changing one factor and recorded in [`configs/experiments/`](../configs/experiments/)
(`urbanvision experiments --details`). None has been run; all cloud runs need the owner's approval.

1. Seed repeats of the small YOLO run (about 0.42 USD): sets how large a difference must be.
2. Resolution ablation at 960 and 1280 px (about 1.30 USD): tests the small-object hypothesis alone.
3. Schedule ablation, 10 versus 80 epochs (about 1.40 USD).
4. Class-balanced sampling on YOLO (about 0.30 USD): checks whether the memorisation seen with Faster R-CNN is the
   method or the detector.
5. Per-class threshold calibration on CPU (no cloud cost), after the weights and the cyclist box sizes are in hand.

Larger gains would more likely come from more distinct cyclist scenes than from re-weighting the same 163 images, but
that is a hypothesis; this repository has no experiment on it.
