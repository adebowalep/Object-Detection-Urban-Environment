#!/usr/bin/env python3
"""Zip the project (notebooks, results, figures, videos) and, with --models, download
each model.tar.gz first. Run on the notebook instance, then download the zip."""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from urban_detection.inference import split_s3_uri
from urban_detection.results import load_experiments, now

SKIP = {'.git', 'models', 'build', 'checkpoint', 'tfrecords', 'test_video', 'dist', 'backups',
        '.ipynb_checkpoints', '__pycache__', '.pytest_cache'}


def main():
    backups = ROOT / 'backups'
    backups.mkdir(exist_ok=True)
    if '--models' in sys.argv:
        import boto3
        for e in load_experiments():
            if e['job'] and e['job'].get('model_artifact'):
                bucket, key = split_s3_uri(e['job']['model_artifact'])
                target = backups / f"{e['name']}_model.tar.gz"
                boto3.client('s3').download_file(bucket, key, str(target))
                print('Downloaded', target)
    archive = backups / f"project_{now()[:19].replace(':', '')}.zip"
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in ROOT.rglob('*'):
            if path.is_file() and not SKIP & set(path.relative_to(ROOT).parts):
                z.write(path, Path(ROOT.name) / path.relative_to(ROOT))
    print(f'Wrote {archive} ({archive.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
