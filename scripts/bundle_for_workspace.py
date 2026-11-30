#!/usr/bin/env python3
"""Create dist/project_code.zip, the small upload for the SageMaker notebook instance.
Contains the files Git tracks (so no test frames, checkpoints or secrets)."""
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
files = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT, check=True, capture_output=True,
                       text=True).stdout.split('\0')
(ROOT / 'dist').mkdir(exist_ok=True)
archive = ROOT / 'dist' / 'project_code.zip'
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for name in filter(None, files):
        if (ROOT / name).is_file():
            z.write(ROOT / name, f'Object-Detection-Urban-Environment/{name}')
print(f'Wrote {archive} ({archive.stat().st_size / 1e6:.1f} MB)')
