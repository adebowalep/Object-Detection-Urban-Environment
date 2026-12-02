"""Thin boto3 helpers used by the notebooks. Everything here is read-only
except download_job_outputs, which only writes local files."""
import shutil
import tarfile
import tempfile
from pathlib import Path

from . import ROOT
from .inference import split_s3_uri
from .results import now, write_json

ALLOWED_REGIONS = ('us-east-1', 'us-east-2', 'us-west-1', 'us-west-2')
QUOTAS = (
    'ml.g5.xlarge for training job usage',
    'ml.g4dn.xlarge for endpoint usage',
)


def _client(name):
    import boto3
    return boto3.client(name)


def preflight():
    """Print region, quotas and anything that is currently costing money."""
    import boto3
    region = boto3.session.Session().region_name
    print(f'Region: {region}')
    if region not in ALLOWED_REGIONS:
        raise RuntimeError(f'{region} is not available in the Udacity Cloud Lab')
    try:
        found = {}
        for page in _client('service-quotas').get_paginator('list_service_quotas').paginate(ServiceCode='sagemaker'):
            for quota in page['Quotas']:
                if quota['QuotaName'] in QUOTAS:
                    found[quota['QuotaName']] = quota['Value']
        for name in QUOTAS:
            print(f'Quota "{name}": {found.get(name, "not listed - check the console")}')
    except Exception as error:  # the Cloud Lab may not allow this API
        print(f'Cannot read Service Quotas ({type(error).__name__}). Check these in the console: {", ".join(QUOTAS)}')
    list_running()
    print('Check your remaining budget on the Udacity Cloud Resources tab before launching anything.')


def list_running() -> dict:
    """Billable SageMaker resources that exist right now."""
    sm = _client('sagemaker')
    calls = {
        'training jobs in progress': lambda: [
            j['TrainingJobName'] for j in sm.list_training_jobs(StatusEquals='InProgress')['TrainingJobSummaries']],
        'endpoints': lambda: [e['EndpointName'] for e in sm.list_endpoints()['Endpoints']],
        'notebook instances in service': lambda: [
            n['NotebookInstanceName'] for n in sm.list_notebook_instances(StatusEquals='InService')['NotebookInstances']],
        'endpoint configs': lambda: [c['EndpointConfigName'] for c in sm.list_endpoint_configs()['EndpointConfigs']],
        'models': lambda: [m['ModelName'] for m in sm.list_models()['Models']],
    }
    state = {}
    for label, call in calls.items():
        try:
            state[label] = call()
        except Exception as error:
            state[label] = f'unknown ({type(error).__name__})'
        print(f'{label}: {state[label] or "none"}')
    return state


def latest_job_name(base_name: str) -> str:
    jobs = _client('sagemaker').list_training_jobs(
        NameContains=base_name, SortBy='CreationTime', SortOrder='Descending')['TrainingJobSummaries']
    if not jobs:
        raise RuntimeError(f'No training job named {base_name}* found')
    return jobs[0]['TrainingJobName']


def describe_job(job_name: str) -> dict:
    d = _client('sagemaker').describe_training_job(TrainingJobName=job_name)
    return {
        'job_name': job_name,
        'status': d['TrainingJobStatus'],
        'failure_reason': d.get('FailureReason'),
        'created': d.get('CreationTime'),
        'training_start': d.get('TrainingStartTime'),
        'training_end': d.get('TrainingEndTime'),
        'billable_seconds': d.get('BillableTimeInSeconds'),
        'training_seconds': d.get('TrainingTimeInSeconds'),
        'instance_type': d['ResourceConfig'].get('InstanceType'),
        'training_image': d['AlgorithmSpecification'].get('TrainingImage'),
        'hyperparameters': d.get('HyperParameters'),
        'model_artifact': d.get('ModelArtifacts', {}).get('S3ModelArtifacts'),
        'output_path': d['OutputDataConfig']['S3OutputPath'],
        'tensorboard_path': d.get('TensorBoardOutputConfig', {}).get('S3OutputPath'),
        'recorded': now(),
    }


def _download_prefix(bucket, prefix, destination: Path, must_contain: str):
    s3, count = _client('s3'), 0
    for page in s3.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get('Contents', []):
            if must_contain not in item['Key']:
                continue
            target = destination / item['Key'][len(prefix):].lstrip('/')
            target.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, item['Key'], str(target))
            count += 1
    return count


def download_job_outputs(job_name: str, experiment: str) -> Path:
    """Save job.json, the evaluation files and the TensorBoard logs of a finished job."""
    job = describe_job(job_name)
    folder = ROOT / 'experiments' / experiment
    output_dir, log_dir = folder / 'job_output', ROOT / 'logs' / experiment
    # Remove anything from an earlier job so that results are never mixed.
    for stale in (output_dir, log_dir):
        shutil.rmtree(stale, ignore_errors=True)
    (folder / 'results.json').unlink(missing_ok=True)
    write_json(folder / 'job.json', job)
    if job['status'] != 'Completed':
        raise RuntimeError(f"{job_name} is {job['status']}: {job['failure_reason']}")

    bucket, key = split_s3_uri(job['output_path'].rstrip('/') + f'/{job_name}/output/output.tar.gz')
    output_dir.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / 'output.tar.gz'
        _client('s3').download_file(bucket, key, str(archive))
        with tarfile.open(archive) as tar:
            for member in tar.getmembers():
                name = Path(member.name).name
                if member.isfile() and name.endswith(('.json', '.config', '.txt')):
                    (output_dir / name).write_bytes(tar.extractfile(member).read())

    bucket, prefix = split_s3_uri(job['tensorboard_path'].rstrip('/') + '/')
    count = _download_prefix(bucket, f'{prefix}{job_name}/', log_dir, 'tfevents')
    if count == 0:  # layout differs between SDK versions
        for page in _client('s3').get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=prefix):
            for item in page.get('Contents', []):
                if job_name in item['Key'] and 'tfevents' in item['Key']:
                    subdir = 'eval' if '/eval' in item['Key'] else 'train'
                    target = log_dir / subdir / Path(item['Key']).name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    _client('s3').download_file(bucket, item['Key'], str(target))
                    count += 1
    print(f'Downloaded {count} TensorBoard event files to {log_dir}')
    return log_dir
