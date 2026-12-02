# AWS workflow (optional)

Everything that needs AWS is optional. The benchmark, analysis, tests and demo run from the files in this
repository. Use this workflow only to **retrain, redeploy or run a new experiment**, and only after you have
decided to spend the money. Every billed notebook cell is behind an explicit confirmation flag.

## What costs money

| Resource | Rate (us-east-1, approximate on-demand) | In this project |
|---|---|---|
| Training, `ml.g5.xlarge` | 1.41 USD/h | 8.9 to 125 billable minutes per run, 0.21 to 2.94 USD (estimates, see `reports/AWS_COST_REPORT.md`) |
| Endpoint, `ml.g4dn.xlarge` | 0.74 USD/h | billed from creation to deletion; used for about an hour per deployment |
| Notebook instance, `ml.m5.xlarge` | 0.23 USD/h | billed while switched on, including while a training job runs elsewhere |
| ECR image and S3 artifacts | storage only | small, but not zero; delete when no longer needed |

The notebook never needs a GPU: training and inference run on their own instances.
Prices change; check the AWS pricing page. The figures in `reports/AWS_COST_REPORT.md` are estimates from
billable time, not charges read from AWS.

Cost-efficient habits: run `urbanvision benchmark`, `verify` and `failure-analysis` locally (free); score saved
checkpoints on a CPU; launch one training job at a time; stop the notebook instance when idle.

## Set-up

- Region with the quotas below (the runs here used `us-east-1`).
- Service Quotas, each at least 1: `ml.g5.xlarge for training job usage`, `ml.g4dn.xlarge for endpoint usage`, and the
  notebook instance type.
- Notebook instance: Amazon Linux 2, JupyterLab, 20 GB volume, an IAM role with SageMaker, S3 and ECR access. Do not
  put personal information in resource names or tags, and never save access keys in a notebook or a screenshot.
- Clone this repository in the instance. The 100 unlabelled test frames used for the demonstration video come from
  the [starter repository](https://github.com/udacity/cd2688-object-detection-in-urban-environment-project) and
  are not committed here: copy its `data/test_video` into `data/test_video`.
- The kernel is `conda_python3`. Each notebook installs what it needs in its first cell; restart the kernel after it.

## Versions

| Component | Version |
|---|---|
| Notebook kernel | Python 3.10+ |
| SageMaker SDK | `>=3,<4` (3.28.0 for the recorded runs; each notebook prints the exact version) |
| TensorFlow training image | `tensorflow/tensorflow:2.13.0-gpu`, built from `1_model_training/docker/Dockerfile` and pushed to ECR |
| TF Object Detection API | commit recorded in `experiments/tf_models_commit.txt` |
| TensorFlow serving image | SageMaker TensorFlow inference 2.13 |
| YOLO training image | SageMaker PyTorch 2.8.0 GPU, Python 3.12; Ultralytics pinned in `3_extensions/yolo/source_dir/requirements.txt` |
| Installed packages of each job | `experiments/<run>/job_output/pip_freeze.txt` and `3_extensions/yolo/results/<run>/output/pip_freeze.txt` |
| Random seeds | TensorFlow runs: not fixed. YOLO runs: `seed 0`. |

## Order of work

1. `1_model_training/0_explore_dataset.ipynb`: reads the public TFRecords, writes `reports/dataset_stats.json`. Free.
2. `1_model_training/1_train_model.ipynb`, `1b_`, `1c_`, `1d_`: build and push the image once (10 to 20 minutes), check the
   config, then launch with `CONFIRM_LAUNCH = True`. One job at a time. Look at the first job's per-class AP before
   starting the next: a class at exactly 0 means investigate first.
3. Collect results (the notebooks do this), then `python scripts/backup.py --models` and download the archive. Model
   artifacts live in S3 and in `backups/` (git-ignored); they are never committed.
4. `urbanvision benchmark` and `python scripts/make_report.py` regenerate the tables and reports from the result files.
5. `2_run_inference/2_deploy_model.ipynb`: deploy the selected model, run the frames, write the video, delete the
   endpoint. Needs `CONFIRM_DEPLOY = True`, refuses to create a second endpoint, and verifies deletion.
6. `3_extensions/yolo/`: the YOLO benchmark notebook (`CONFIRM_LAUNCH`, preset `matched` or `best`) and the inference
   video notebook, which runs on a CPU.

## Deployment notes

- Resources: a `Model`, an `EndpointConfig` and an `Endpoint` with the same generated name
  (`tf2-object-detection-<timestamp>`), one `ml.g4dn.xlarge`.
- Request: `{"instances": [<640x640x3 RGB uint8 as nested lists>]}`. Response: `predictions[0]` with `detection_boxes`
  (normalised ymin, xmin, ymax, xmax), `detection_classes`, `detection_scores`.
- Classes: 1 vehicle, 2 pedestrian, 4 cyclist. Id 3 is unused and filtered out.
- The serving container is TensorFlow 2.13 to match training. The starter used 2.8; set `SERVING_TF_VERSION = '2.8'` if
  the model fails to load.
- If a class never appears in the video, read `outputs/detection_summary.json` (boxes at 0.3 to 0.6). A lower
  threshold may be used if it is stated. If the class does not appear at any useful threshold, the honest fixes are
  more training or a different model, never drawing boxes by hand. This is exactly what happened with cyclists: see
  `reports/CYCLIST_FAILURE_ANALYSIS.md`.

## Cleanup

Delete in this order, and check that nothing is left:

```bash
urbanvision cleanup                 # lists endpoints, configs and models named tf2-object-detection-*; deletes nothing
urbanvision cleanup --yes           # deletes exactly those and verifies
```

`cleanup` matches names that **start with** the prefix (`--prefix` can be repeated) and refuses an empty prefix, so it
cannot reach unrelated resources. Then: delete the ECR repository `tf2-object-detection` when the images are no
longer needed, stop and delete the notebook instance, and delete S3 model artifacts after you have backed them up.
Check Cost Explorer (it can lag by a day) for the real figure.

## If something goes wrong

| Symptom | Action |
|---|---|
| Browser session timed out during training | the job keeps running; rerun the set-up cells and the collect cell |
| Job `Failed` | read the failure reason and the CloudWatch log before relaunching |
| Out of memory (most likely Faster R-CNN) | set `batch_size: 4` in that config and record the difference |
| `ResourceLimitExceeded` | the quota is 0; request an increase of the exact quota named above |
| Docker build fails in the TensorFlow models step | check out the commit in `experiments/tf_models_commit.txt` inside `docker/models` and rebuild |
| `eval_final.json is missing` | evaluation failed; search the log for `WARNING` and the traceback |
| Endpoint fails or the model does not load | read the log, delete the endpoint, try `SERVING_TF_VERSION = '2.8'` |
