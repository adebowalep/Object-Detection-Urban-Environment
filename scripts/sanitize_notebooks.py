#!/usr/bin/env python3
"""Redact AWS account ids and credentials before publishing the portfolio.

Edits files in place. Run it only on the copy you publish, after you have
submitted to Udacity. It cannot redact screenshots: crop or blur those by hand.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = [
    (re.compile(r'(?<![\d.])\d{12}(?=\.dkr\.ecr|:role|:training-job|:endpoint|:model)'), '<ACCOUNT_ID>'),
    (re.compile(r'(?<=sagemaker-us-(?:east|west)-\d-)\d{12}'), '<ACCOUNT_ID>'),
    (re.compile(r'(arn:aws:[a-z0-9-]*:[a-z0-9-]*:)\d{12}'), r'\1<ACCOUNT_ID>'),
    (re.compile(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b'), '<ACCESS_KEY>'),
    (re.compile(r'voclabs/user\d+=[^\s"\\]+'), 'voclabs/<USER>'),
]


def sanitize(text: str) -> str:
    for pattern, replacement in RULES:
        text = pattern.sub(replacement, text)
    return text


def main():
    check_only = '--check' in sys.argv
    changed = []
    for pattern in ('**/*.ipynb', 'experiments/**/*.json', 'outputs/*.json', 'reports/**/*.md', '*.md'):
        for path in ROOT.glob(pattern):
            if set(path.relative_to(ROOT).parts) & {'build', 'models', '.ipynb_checkpoints'}:
                continue
            text = path.read_text()
            clean = sanitize(text)
            if clean != text:
                changed.append(str(path.relative_to(ROOT)))
                if not check_only:
                    path.write_text(clean)
    print(('Would redact' if check_only else 'Redacted') + f' {len(changed)} files:', *changed, sep='\n  ')


if __name__ == '__main__':
    main()
