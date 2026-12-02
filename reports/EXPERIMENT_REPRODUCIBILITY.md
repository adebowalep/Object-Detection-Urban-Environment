# Experiment reproducibility

What is recorded for each run, what is not, and what you can and cannot reproduce without spending money.

## Status of each result

| Result | Status | Evidence |
|---|---|---|
| mAP, per-class AP, latency, size, time of the six runs | **Historical measurement** from the owner's AWS runs, 2026-12-01 | `experiments/*/results.json`, `3_extensions/yolo/results/*/results.json`, job records, CloudWatch and TensorBoard screenshots in `evidence/` |
| The same tables and reports | **Regenerated** from those files by code in this repository | `urbanvision benchmark`, `urbanvision verify`, tests |
| Cyclist analysis numbers | **Recomputed** from saved diagnoses and clip summaries | `urbanvision failure-analysis` |
| Quoted headline values of 2026-12-02 | **Checked**, all five match | `configs/benchmark_reference.json`, `urbanvision verify` |
| Any training, evaluation on GPU, deployment or cleanup against AWS | **Not run** in the modernization | n/a |
| Planned experiments | **Pending**, none launched | `configs/experiments/*.yaml` |

Nothing in the modernization was retrained, and no figure was changed.

## What is recorded per run

| Item | TensorFlow runs | YOLO runs |
|---|---|---|
| Configuration | `experiments/<run>/pipeline.config`, copy of the one the job used in `job_output/` | `output/args.yaml`, hyperparameters in `job.json` |
| Training job | `job.json` (name, instance, times, billable seconds, image, hyperparameters, model location) | same |
| Installed packages | `job_output/pip_freeze.txt` | `output/pip_freeze.txt` |
| Software source | TF Object Detection API commit in `experiments/tf_models_commit.txt`; Dockerfile in `1_model_training/docker/` | pinned `ultralytics-opencv-headless==8.4.224` in `3_extensions/yolo/source_dir/requirements.txt` |
| Data split | file counts and per-class totals in `reports/dataset_stats.json`; training and validation are different TFRecord files | same data converted by `urban_detection.yolo` |
| Metrics | `eval_ckpt-N.json` per checkpoint, `eval_final.json` | `eval_final.json`, `eval_best_checkpoint.json`, `results.csv` |
| Hardware | `latency.json` (GPU name), instance type in `job.json` | same |
| Random seed | **not fixed**; the API exposes no single training seed | `seed: 0` |
| Git commit of the code | **not recorded** at the time | **not recorded** at the time |

The last row is a gap. New experiments should write a record with
`urban_detection.experiment_record.new_record`, which stores the commit (and whether the tree was dirty), Python and
package versions, seed, dataset description, hardware and, once known, metrics and artifacts.

## What you can reproduce for free

```bash
git clone https://github.com/adebowalep/Object-Detection-Urban-Environment
cd Object-Detection-Urban-Environment
pip install -e ".[dev]"
urbanvision verify              # 5 runs checked, 0 mismatches
urbanvision benchmark           # rewrites reports/benchmark.json, benchmark.csv and the table in MODEL_BENCHMARK.md
urbanvision failure-analysis    # rewrites reports/cyclist_analysis.json
python scripts/plot_cyclist_analysis.py
python -m pytest                # no AWS, GPU or dataset needed
```

## What needs resources you may not have

| To do | Needs | Cost |
|---|---|---|
| Retrain any run | an AWS account with SageMaker quotas, the Docker image in ECR, the public TFRecords; follow [docs/AWS_WORKFLOW.md](../docs/AWS_WORKFLOW.md) | 0.21 to 2.94 USD per run (estimates) |
| Re-score a model | its weights (not in the repository) and the TFRecords | free on a CPU |
| Per-class box sizes | the TFRecords | free |
| Run the demo | weights from a finished run | free |
| TensorFlow config schema check | a `tensorflow/models` checkout and `protoc`; set `TF_MODELS_DIR` | free (skipped otherwise) |

## Variance and fairness

Single runs, no repeated seeds: the spread between runs is unknown, so small gaps (for example 0.0792 versus 0.0711
mAP) should not be read as ordering. Settings that differ between columns of the benchmark are listed in
[MODEL_BENCHMARK.md](MODEL_BENCHMARK.md). The first planned experiment (`configs/experiments/01_seed_variance.yaml`,
about 0.42 USD) measures the spread for YOLO; there is no equivalent for the TensorFlow runs because they have no
seed hook yet.

## Artifacts

Model archives (`model.tar.gz`) were written to the owner's S3 bucket and copied to a git-ignored `backups/` folder.
They are not committed, because of size and because publishing weights trained on the Waymo dataset carries
obligations ([NOTICE.md](../NOTICE.md)). Result files that mention S3 paths use `<ACCOUNT_ID>` in place of the
account number, so those paths are not usable by anyone else.
