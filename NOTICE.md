# Notice and attribution

## Origin

This project began as a student project built on the Udacity starter repository
[cd2688-object-detection-in-urban-environment-project](https://github.com/udacity/cd2688-object-detection-in-urban-environment-project)
(MIT licence, Copyright (c) 2022 Udacity; the licence text is in [LICENSE](LICENSE) and must stay with any copy of
that code). The Git history keeps the untouched starter as its first commit, so every later change can be diffed
against it.

| Part | Source |
|---|---|
| Starter notebooks, Dockerfile, `pipeline.config` for EfficientDet D1, the 100 test frames' layout | Udacity starter (MIT). The notebooks and configs have since been changed; [docs/STARTER_CODE_FINDINGS.md](docs/STARTER_CODE_FINDINGS.md) lists the defects found and what was changed. |
| `2_run_inference/visualization_utils.py` | TensorFlow Authors, Apache License 2.0, as shipped in the starter |
| Training and evaluation code from the TensorFlow Object Detection API (cloned into the training image, not stored here) | TensorFlow Authors, Apache License 2.0 |
| COCO-pretrained TF2 Model Zoo checkpoints (EfficientDet D1, SSD MobileNet V2 FPNLite, Faster R-CNN ResNet50) | TensorFlow Model Garden, downloaded at training time, Apache License 2.0 |
| Ultralytics YOLO26 library and `yolo26*.pt` starting weights | Ultralytics, **AGPL-3.0** (an enterprise licence also exists). Used for training in `3_extensions/yolo/`; neither the library nor its weights are redistributed here. Anyone who distributes or serves weights fine-tuned from them takes on the AGPL terms. |
| `src/urban_detection/`, `scripts/`, `tests/`, `app/`, `configs/`, `experiments/`, `reports/`, the YOLO extension code, the cyclist analysis | Original work by the repository owner, added after the starter |

The original work is distributed under the repository's MIT [LICENSE](LICENSE), **subject to the Waymo terms below**,
which apply to the project as a whole because everything here was made using that dataset.

## Waymo Open Dataset

The images, labels, trained models and results come from the
[Waymo Open Dataset](https://waymo.com/open/), through the TFRecords prepared for the Udacity project. Use is governed
by the [Waymo Dataset License Agreement for Non-Commercial Use](https://waymo.com/open/terms/) (the March 2025 version
was read on 2026-12-02). In short, as the repository owner understands it; read the agreement itself:

- Non-commercial purposes only (research, teaching, scientific publication, personal experimentation).
- Anything made using the dataset, including software and models, must carry this attribution:

  > This project was made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License
  > Agreement for Non-Commercial Use, available at waymo.com/open/terms, and your access and use of such work are
  > governed by the terms and conditions therein.

  ```bibtex
  @misc{waymo_open_dataset,
    title = {Waymo Open Dataset: An autonomous driving dataset},
    website = {\url{https://www.waymo.com/open}},
    year = {2019-2025}
  }
  ```
- Only small extracts of data may be published, for illustration in research publications.
- Trained model weights may be published only with a prominent notice that they are released under the Waymo
  agreement, that further use is subject to its non-commercial terms, a copy of the agreement, and the attribution
  above. **No weights are committed to this repository.** The YOLO26-medium weights of the best run were published on
  2026-12-03 at https://huggingface.co/paragonadey/urbanvision-yolo26m-waymo with that notice, the attribution and a copy of
  the agreement, under the clause on distributing trained models; they also carry the Ultralytics AGPL-3.0 terms. A demo Space that loads them is at https://huggingface.co/spaces/paragonadey/urbanvision-demo (its source files are public there).
- Models and weights must not be used in operating a vehicle, in production systems or for primarily commercial
  purposes. Nothing here is suitable for that, and the results are far below what such use would need.

### Open question for the owner

The repository shows street frames from the dataset (notebook outputs, `reports/figures/`, `evidence/`,
`portfolio/`). Whether that amount is a "small extract for illustration" under the agreement is a judgement this
repository does not settle. They were published at the owner's decision on 2026-12-01. The modernization added no
new dataset imagery. If in doubt, remove them: the numbers and charts stand without them.

## Other

- Everything measured here comes from the owner's runs; see [reports/EXPERIMENT_REPRODUCIBILITY.md](reports/EXPERIMENT_REPRODUCIBILITY.md).
- No credentials are stored. Account identifiers in result files are replaced by `<ACCOUNT_ID>`.
