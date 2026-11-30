"""download_job_outputs with a fake S3, checking that old results are never reused."""
import io
import tarfile

from urban_detection import aws


class FakeS3:
    def download_file(self, bucket, key, target):
        with tarfile.open(target, 'w:gz') if key.endswith('output.tar.gz') else open(target, 'wb') as f:
            if key.endswith('output.tar.gz'):
                info = tarfile.TarInfo('latency.json')
                info.size = 2
                f.addfile(info, io.BytesIO(b'{}'))

    def get_paginator(self, _):
        keys = ['logs/job-2/tensorboard-output/eval/events.tfevents.1']

        class Pages:
            def paginate(self, Bucket, Prefix):
                return [{'Contents': [{'Key': k} for k in keys if k.startswith(Prefix)]}]
        return Pages()


def test_stale_outputs_are_removed(tmp_path, monkeypatch):
    folder = tmp_path / 'experiments/x'
    for old in (folder / 'results.json', folder / 'job_output/eval_final.json', tmp_path / 'logs/x/old.tfevents'):
        old.parent.mkdir(parents=True, exist_ok=True)
        old.write_text('old')
    job = {'job_name': 'job-2', 'status': 'Completed', 'output_path': 's3://b/out', 'tensorboard_path': 's3://b/logs/'}
    monkeypatch.setattr(aws, 'ROOT', tmp_path)
    monkeypatch.setattr(aws, 'describe_job', lambda name: job)
    monkeypatch.setattr(aws, '_client', lambda name: FakeS3())
    logs = aws.download_job_outputs('job-2', 'x')
    assert sorted(p.name for p in (folder / 'job_output').iterdir()) == ['latency.json']
    assert not (folder / 'results.json').exists()
    assert [p.name for p in logs.rglob('*') if p.is_file()] == ['events.tfevents.1']
