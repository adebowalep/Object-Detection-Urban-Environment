# Evidence checklist

Save screenshots in `evidence/screenshots/` as `E05_effdet_completed.png` and so on (use the model name
for per-model items). **Capture each one at the stated moment: several cannot be recreated after cleanup.**

Before publishing: crop or blur the **account id and user name** (top right of the console), role ARNs
and bucket names. Never capture access keys or session tokens.

| Done | Id | When | What to capture | Portfolio value |
|---|---|---|---|---|
| [x] | E00 | before creating anything | remaining Udacity budget | cost discipline |
| [x] | E01 | after dataset notebook | class counts, overview and example figures (also saved to `reports/figures/`) | data understanding |
| [x] | E02 | before training | the three service quotas | rubric support |
| [x] | E03 | after image push | ECR repository and image tag | MLOps |
| [x] | E04 | during **each** job | training job InProgress | execution proof |
| [x] | E05 | after **each** job | job page: Completed, billable time, S3 artifact | reproducibility |
| [x] | E06 | after **each** job | CloudWatch: final `Eval metrics at step` and `PER_CLASS_METRICS` | measured mAP |
| [x] | E07 | after **each** job | TensorBoard loss and mAP curves | rubric: loss discussion |
| [x] | E08 | after **each** job | TensorBoard Images tab | qualitative results |
| [x] notebook output | E09 | endpoint ready | endpoint InService, instance type | **deployment proof** |
| [x] | E10 | after inference | saved deployment notebook with outputs | **rubric** |
| [x] cyclist from the supplementary clip | E11 | after video | one frame each with vehicle, pedestrian, cyclist; keep `output.avi` | **rubric and showcase** |
| [ ] | E12 | optional | endpoint CloudWatch log | operations |
| [x] | E13 | right after cleanup | empty Endpoints, Endpoint configurations, Models | cost discipline |
| [ ] | E14 | end | notebook Stopped/deleted, ECR removed | cost discipline |
| [ ] | E15 | a day later | Cost Explorer or remaining budget | cost report |

## Files to download before the lab closes

- all notebooks **saved with outputs**
- `experiments/` (job records, results), `reports/`, `outputs/` (video), `logs/`
- the three `model.tar.gz` archives

`python scripts/backup.py --models` gathers all of these.

## For the public portfolio (after submitting)

1. Copy the project and run `python scripts/sanitize_notebooks.py` in the copy; then search it for any
   remaining identifiers.
2. Put a short clip or GIF of your own output video at the top of the README.
3. Street images (E01 examples, E08, E11, example figures and notebook outputs) are included. They remain
   subject to the Waymo Open Dataset terms; keep the credit in the README.
4. Check the Udacity honor code and the Waymo Open Dataset terms before publishing publicly.
