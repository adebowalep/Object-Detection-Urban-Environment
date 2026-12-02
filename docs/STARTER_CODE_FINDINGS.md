# Findings in the starter code (30 November 2026)

**Source check.** The supplied ZIP (`cd2688-object-detection-in-urban-environment-project-main.zip`) is
file-for-file identical to the official repository at commit `dc944ed` (3 November 2026). No upstream
fixes were missing. The first Git commit here is that untouched starter, so `git diff <first commit>`
shows every change. The original ZIP was not modified.

## Files

| File | Purpose | Starter status | Changes made | Remaining risk |
|---|---|---|---|---|
| `1_model_training/1_train_model.ipynb` | train baseline, write-up | SDK v3 workflow complete; write-up empty; contains the author's old outputs | outputs cleared; pre-flight, config check, cost confirmation, 3 h limit, result collection, comparison, write-up structure | not executed |
| `1b_…`, `1c_…ipynb` | the two other models | did not exist | added | not executed |
| `0_explore_dataset.ipynb` | dataset analysis | did not exist | added | not executed on the real data |
| `docker/Dockerfile` | TF 2.13 GPU + Object Detection API | working according to the starter's saved outputs | none | most Python dependencies unpinned |
| `docker/build_and_push.sh` | build and push to ECR | working | none | rebuilds without cache each time it runs (notebooks now reuse the image) |
| `source_dir/run_training.sh` | train, evaluate, export | working with defects | see findings | tested only with a fake `python` |
| `source_dir/pipeline.config` | EfficientDet D1 config | defects | now equals the baseline experiment config | validated against the proto schema, not trained |
| `2_run_inference/2_deploy_model.ipynb` | deploy, infer, video, delete | complete except `model_artifact` | see findings | not executed |
| `2_run_inference/visualization_utils.py` | drawing | working | none | |
| `data/test_video/` | 100 frames, 640x640 RGB | complete | none (excluded from Git; copy from the starter) | whether cyclists appear clearly is unverified |

## Findings

| # | Finding | How it was established | Action |
|---|---|---|---|
| 1 | `num_classes: 3` but label ids are 1, 2, **4**. `inputs.py` subtracts 1 and calls `one_hot(depth=num_classes)`, so cyclists become all-zero targets and cannot be learned. This would fail the cyclist requirement. | public `label_map.pbtxt` and TensorFlow source | `num_classes: 4` (id 3 unused) |
| 2 | Warmup of 2,500 steps and cosine length 300,000 with a 2,000-step run: training never leaves warmup. | config and notebook | schedule fitted to 2,000 steps for all models |
| 3 | SageMaker SDK v3 defaults to a 1-hour maximum training runtime. | SDK source (`defaults.py`) | 3-hour `StoppingCondition` |
| 4 | `[ ${SM_NUM_GPUS} > 0 ]` is a shell redirect, not a comparison; no `set -e`, so failures did not stop the script. | script | fixed |
| 5 | Serving container TF 2.8 for a model exported with TF 2.13, although the comment says they match. The starter's outputs show 2.8 reached InService for EfficientDet. | notebook | default 2.13; `'2.8'` documented as fallback |
| 6 | Deployment notebook holds an S3 path from another AWS account; both notebooks ship with that account's outputs. | notebooks | path emptied, outputs cleared |
| 7 | Only the final checkpoint is evaluated: one validation point, no per-class AP. Enabling `include_metrics_per_category` needs a non-standard pycocotools and raises otherwise. | source | evaluate every checkpoint; read-only wrapper for per-class AP |
| 8 | `tensorflow/models` is cloned at whatever HEAD is current. | notebook | commit recorded in `experiments/tf_models_commit.txt` |
| 9 | Cleanup cell fails if deployment stopped half way. | notebook | deletes by name and verifies |

## Deviation from the starter

The starter configuration sets `num_classes: 3`. That is the cause of finding 1, so 4 is used.
