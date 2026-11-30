<!-- source: 1_model_training/0_explore_dataset.ipynb -->
# Urban object detection 1: what is in the data?

**Goal:** detect vehicles, pedestrians and cyclists in street scenes derived from the
[Waymo Open Dataset](https://waymo.com/open/).

Before spending money on GPU training, this notebook answers four questions that decide how the models
should be configured and how their scores should be read:

1. Which class ids actually appear in the records?
2. How balanced are the classes?
3. How large are the objects?
4. How do the training and validation splits differ?

## Setup

<!-- cell: install-deps quiet -->

<!-- cell: 81b4d484 -->

## Loading the records

The training and validation TFRecords come from a public S3 bucket. The records are parsed directly, so the
analysis needs no TensorFlow installation on the notebook instance.

<!-- cell: c2bebf56 -->

## Class ids, class balance and object sizes

The label map uses ids **1, 2 and 4**: there is no class 3. A detector configured for three classes would
silently never learn cyclists, because id 4 falls outside the one-hot vector. All model configurations here
use `num_classes: 4`, and the cell below fails if an unexpected id appears.

<!-- cell: 04827196 -->

<!-- cell: 15db967f -->

## Hard scenes

Frames are picked by simple measurable criteria (darkest, most crowded, most cyclists, most pedestrians).
They show the extremes, not typical frames. The images themselves are not published here, because they come
from the Waymo Open Dataset; the cell below reproduces them when run.

<!-- cell: 23664a91 quiet -->

## Findings

| Measure | Train | Validation |
|---|---|---|
| Images | 1,679 | 258 |
| Vehicle boxes | 27,907 (77.2%) | 5,963 (73.4%) |
| Pedestrian boxes | 8,015 (22.2%) | 2,114 (26.0%) |
| Cyclist boxes | 214 (0.6%) | 42 (0.5%) |
| Images with a cyclist | 163 (9.7%) | 42 (16.3%) |
| Small boxes (under 32 px) | 76.1% | 82.3% |
| Medium boxes (32 to 96 px) | 19.4% | 14.4% |
| Large boxes (96 px or more) | 4.6% | 3.3% |
| Objects per image: mean / median / max | 21.5 / 17 / 76 | 31.5 / 30 / 76 |
| Dark images (mean grey under 60) | 163 (9.7%) | 20 (7.8%) |

**What this means for modelling**

- **Severe class imbalance.** There are about 130 vehicle boxes for each cyclist box. With only 42
  validation cyclists, cyclist AP is also a noisy estimate, so per-class AP is reported next to mAP.
- **Mostly small objects.** Small, distant objects are likely to limit the overall score.
- **Difficult conditions.** Night scenes, overcast or wet streets and heavily overlapping crowds are present.
  Several examples are near-identical neighbouring frames, so variety is lower than the image count suggests.
- **A harder validation split.** It is more crowded, with more small objects, so a gap between training and
  validation loss need not come from overfitting alone.
