"""Documentation matches the files it describes: links resolve and README numbers equal the artifacts."""
import json
import re

import pytest

from conftest import ROOT
from urban_detection import benchmark

DOCS = [ROOT / 'README.md', ROOT / 'NOTICE.md', ROOT / 'app' / 'README.md',
        *sorted((ROOT / 'reports').glob('*.md')), *sorted((ROOT / 'docs').glob('*.md')), ROOT / 'evidence' / 'README.md',
        ROOT / 'portfolio' / 'README.md']
LINK = re.compile(r'\]\((?!https?://|#|mailto:)([^)\s]+)\)')


@pytest.mark.parametrize('path', DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_resolve(path):
    broken = []
    for target in LINK.findall(path.read_text()):
        if not (path.parent / target.split('#')[0]).exists():
            broken.append(target)
    assert not broken, broken


def test_readme_headline_table_matches_the_result_files():
    readme = (ROOT / 'README.md').read_text()
    reference = json.loads(benchmark.REFERENCE.read_text())
    runs = {run.key: run for run in benchmark.load_runs()}
    for key, expected in reference['runs'].items():
        run = runs[key]
        for metric, digits in (('mAP', 4), ('AP_cyclist', 4), ('latency_ms', 1)):
            assert f'{run.metrics[metric]:.{digits}f}' in readme, (key, metric)
        assert f'{expected["mAP"]:.4f}' in readme


def test_required_waymo_attribution_is_in_the_readme_and_notice():
    sentence = 'provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use'
    for name in ('README.md', 'NOTICE.md'):
        text = ' '.join((ROOT / name).read_text().replace('>', ' ').split())
        assert sentence in text, name


def test_original_licence_is_kept():
    text = (ROOT / 'LICENSE').read_text()
    assert 'Copyright (c) 2022 Udacity' in text and 'MIT License' in text
