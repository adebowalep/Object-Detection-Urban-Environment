# Runbook for the Udacity workspace

Evidence ids (E00…) refer to [EVIDENCE_CHECKLIST.md](EVIDENCE_CHECKLIST.md).

## 0. On your computer

```bash
python3 scripts/bundle_for_workspace.py
```

This writes `dist/project_code.zip` (from files tracked by Git).

## 1. Create the notebook instance

See [ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md). Take **E00** and **E02**. When it is InService open
JupyterLab, upload `project_code.zip` into the top folder (`SageMaker/`), then in a terminal:

```bash
cd ~/SageMaker
unzip project_code.zip
cp -r cd2688-object-detection-in-urban-environment-project/data/test_video Object-Detection-Urban-Environment/data/
```

## 2. Notebooks, in order

In every notebook: kernel `conda_python3`, run the install cell, **restart the kernel**, then run cells
one by one.

| Step | Notebook | You must | Billed beyond the notebook |
|---|---|---|---|
| a | `0_explore_dataset` | write the findings cell; **E01** | no |
| b | `1_train_model` up to the config check | builds and pushes the image (10-20 min); **E03** | no (ECR storage only) |
| c | `1_train_model` launch cell | set `CONFIRM_LAUNCH = True`; **E04** | training job |
| d | `1_train_model` collect cells | **E05-E08**; save | no |
| e | `1b_…` then `1c_…` | same, one job at a time; check the remaining budget between jobs | training job each |
| f | `1_train_model` comparison cell | selects the model | no |
| g | write-up | see step 3 | no |

Look at the first job's results before starting the next one: if per-class AP shows `cyclist` as
unavailable or exactly 0, stop and investigate.

## 3. Write-up

Create a backup and download it:

```bash
cd ~/SageMaker/Object-Detection-Urban-Environment && python scripts/backup.py --models
```

Download the `backups/project_*.zip` file (and the model archives). Replace every _To be written_ marker
in `1_train_model.ipynb` using the measured numbers. You can unzip the backup over your local copy to
work from the result files.

## 4. Deploy

Run `2_run_inference/2_deploy_model.ipynb` in one sitting. Set `CONFIRM_DEPLOY = True`. **E09-E12**.
Download `outputs/` and watch the video **before** the cleanup cells, then run them. **E13**.

## 5. Close down

1. `python scripts/make_report.py` and `python scripts/check_submission.py`
2. `python scripts/backup.py --models`, download everything, open the zip to confirm it is complete.
3. ECR: delete the `tf2-object-detection` repository once the project is accepted (**E14**).
4. **Stop**, then delete, the notebook instance. **E14**
5. Cost Explorer (it can lag by a day) and the remaining Udacity budget: **E15**. Enter the real figure
   in `reports/AWS_COST_REPORT.md`.
6. Keep the S3 model artifacts until the submission passes; delete them afterwards.

## If something goes wrong

| Symptom | Action |
|---|---|
| Session timed out during training | the job keeps running; later rerun setup cells and the collect cell |
| Job `Failed` | read the failure reason and CloudWatch log **before** relaunching |
| Out of memory (most likely Faster R-CNN) | set `batch_size: 4` in that config, note the difference in the write-up |
| `ResourceLimitExceeded` | quota is 0; request an increase of the exact quota named above |
| Docker build fails in the TensorFlow models step | in `docker/models` run `git fetch --depth 1 origin 8f3b2e48fff92a7fa8d504908b51a6eb51e868a0 && git checkout FETCH_HEAD`, rebuild (this commit was used to check the configs, not to test a build) |
| `eval_final.json is missing` | evaluation failed; search the log for `WARNING` and the traceback |
| Endpoint fails or model will not load | read the log; delete the endpoint; try `SERVING_TF_VERSION = '2.8'` |
