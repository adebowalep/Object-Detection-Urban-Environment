# Environment setup

Follow the classroom **Setup Instructions**. Notes specific to this project:

## Budget ($25, no extra credit)

Estimates at approximate us-east-1 rates; training durations are guesses until measured.

| Item | Rate/h | With `ml.g5.xlarge` notebook | With `ml.m5.xlarge` notebook |
|---|---|---|---|
| Notebook, about 6 h switched on | $1.41 / $0.23 | $8.45 | $1.38 |
| 3 training jobs, 0.5-1.2 h each on g5 | $1.41 | $2.10 - $5.10 | $2.10 - $5.10 |
| Endpoint, about 1 h on g4dn | $0.74 | $0.74 | $0.74 |
| **Total** | | **about $11 - $14** | **about $4 - $7** |

The notebook never needs a GPU: training and inference run on separate instances, and the Docker build
and config check run on CPU. The classroom specifies `ml.g5.xlarge`; `ml.m5.xlarge` is a cheaper
choice if your lab allows it (not tested in the Udacity lab). Either way **stop the notebook whenever
you are not using it**, including while a training job runs (the job continues without it).

## Quotas (Service Quotas > Amazon SageMaker), each at least 1

- the notebook type you pick, `... for notebook instance usage`
- `ml.g5.xlarge for training job usage`
- `ml.g4dn.xlarge for endpoint usage`

## Notebook instance

- Region `us-east-1`; platform Amazon Linux 2 / JupyterLab; volume size 20 GB (Additional configuration).
- IAM role as in the classroom (SageMaker, S3, ECR policies).
- Git repository: the Udacity starter URL (it provides the 100 test frames).
- Do not put personal information in resource names or tags.
- Never save or screenshot the access keys on the Cloud Resources tab. The notebooks use the instance role.

## Versions

| Component | Version |
|---|---|
| Kernel | `conda_python3` (Python 3.10+) |
| SageMaker SDK | `>=3,<4` (starter run used 3.28.0); exact version printed in each notebook |
| Training image | `tensorflow/tensorflow:2.13.0-gpu` |
| Object Detection API | HEAD at clone time, recorded in `experiments/tf_models_commit.txt` (configs here were checked against `8f3b2e48`) |
| Serving image | SageMaker TensorFlow inference 2.13 |
| Training packages | `pip_freeze.txt` in each `experiments/<model>/job_output/` |
| Seeds | not fixed (the API exposes no single training seed) |
