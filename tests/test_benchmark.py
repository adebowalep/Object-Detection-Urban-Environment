import json

import pytest

from conftest import ROOT
from urban_detection import benchmark


@pytest.fixture(scope='module')
def runs():
    return benchmark.load_runs()


def test_every_measured_run_is_loaded(runs):
    keys = {run.key for run in runs}
    assert {'efficientdet_d1', 'ssd_mobilenet_v2_fpnlite', 'faster_rcnn_resnet50', 'faster_rcnn_resnet50_cyclist',
            'yolo_matched', 'yolo_best'} <= keys


def test_quoted_numbers_match_the_artifacts(runs):
    reference = json.loads(benchmark.REFERENCE.read_text())
    assert benchmark.verify_reference(runs, reference) == []


def test_verify_reports_a_wrong_number_instead_of_correcting_it(runs):
    reference = {'digits': {'mAP': 4}, 'runs': {'faster_rcnn_resnet50': {'mAP': 0.2}, 'missing_run': {'mAP': 0.1}}}
    problems = benchmark.verify_reference(runs, reference)
    assert len(problems) == 2
    assert 'mAP quoted 0.2' in problems[0] and 'no results file' in problems[1]


def test_follow_up_runs_are_flagged(runs):
    flagged = {run.key for run in runs if run.follow_up}
    variants = {run.key for run in runs if run.variant_of}
    assert flagged == {'faster_rcnn_resnet50_cyclist'} | variants and len(variants) == 10


def test_input_size_is_read_from_the_config(runs):
    sizes = {run.key: run.input_px for run in runs}
    assert sizes['ssd_mobilenet_v2_fpnlite'] == 640 and sizes['yolo_best'] == 1280


def test_differences_name_the_confounders(runs):
    text = ' '.join(benchmark.differences(runs))
    assert 'framework differs' in text and 'input size' in text and 'seed is not fixed' in text


def test_table_json_and_csv_round_trip(runs, tmp_path):
    table = benchmark.markdown_table(runs)
    assert table.count('\n') > 15 and 'Cyclist AP' in table
    benchmark.write_json(runs, tmp_path / 'b.json')
    benchmark.write_csv(runs, tmp_path / 'b.csv')
    data = json.loads((tmp_path / 'b.json').read_text())
    assert len(data['runs']) == len(runs) and data['differences']
    assert (tmp_path / 'b.csv').read_text().splitlines()[0].startswith('key,title')


def test_committed_benchmark_files_are_current(runs):
    """reports/benchmark.json is generated; if this fails, run `urbanvision benchmark`."""
    committed = json.loads((ROOT / 'reports' / 'benchmark.json').read_text())
    assert committed['runs'] == json.loads(json.dumps(benchmark.to_records(runs)))


def test_benchmark_report_block_is_current(runs):
    text = (ROOT / 'reports' / 'MODEL_BENCHMARK.md').read_text()
    block = text.split('<!-- benchmark:start -->\n')[1].split('\n<!-- benchmark:end -->')[0]
    assert block == benchmark.report_block(runs)


def test_write_report_keeps_the_text_around_the_block(runs, tmp_path):
    path = tmp_path / 'r.md'
    path.write_text('# T\n\nintro\n\n<!-- benchmark:start -->\nold\n<!-- benchmark:end -->\n\noutro\n')
    benchmark.write_report(runs, path)
    text = path.read_text()
    assert 'intro' in text and 'outro' in text and 'old' not in text and 'mAP@[.50:.95]' in text


def test_yolo_experiments_are_variants_of_the_matched_run(runs):
    by_key = {run.key: run for run in runs}
    assert by_key['yolo_matched'].variant_of is None and by_key['yolo_best'].variant_of is None
    changes = {key: run.changes for key, run in by_key.items() if run.variant_of}
    assert changes['yolo_seed1'] == {'seed': 1} and changes['yolo_seed2'] == {'seed': 2}
    assert changes['yolo_res960'] == {'imgsz': 960} and changes['yolo_res1280'] == {'imgsz': 1280}
    assert changes['yolo_epochs80'] == {'epochs': 80}
    assert changes['yolo_balanced'] == {'oversample_extra': 4, 'oversample_class': 4}


def test_every_experiment_changes_exactly_the_planned_factor(runs):
    """A variant that changed something else would not be a single-factor experiment."""
    for run in runs:
        if run.variant_of and not benchmark.is_combination(run):
            assert len(benchmark.factors(run.changes)) == 1, (run.key, run.changes)


def test_combinations_change_the_planned_factors_and_are_reported_apart(runs):
    by_key = {run.key: run for run in runs}
    assert benchmark.factors(by_key['yolo_combo640'].changes) == {'epochs', 'oversample'}
    assert not benchmark.is_combination(by_key['yolo_balanced'])
    combos = benchmark.combination_table(runs)
    assert 'epochs 80' in combos and '(single factor)' in combos
    assert by_key['yolo_combo640'].title not in benchmark.experiment_table(runs)


def test_headline_table_excludes_the_variants_and_the_experiment_table_has_the_control(runs):
    block = benchmark.report_block(runs)
    head, experiments = block.split('### Single-factor YOLO experiments')
    assert 'seed 1' not in head and 'YOLO26-small, matched' in head
    assert 'control, seed 0' in experiments and 'Seed-to-seed spread' in experiments


def test_seed_spread_is_computed_from_the_results(runs):
    table = benchmark.experiment_table(runs)
    seeds = [r.metrics['mAP'] for r in runs if r.key in ('yolo_matched', 'yolo_seed1', 'yolo_seed2')]
    assert f'range {max(seeds) - min(seeds):.4f}' in table


def test_results_files_contain_no_account_number():
    import re
    for path in (ROOT / '3_extensions' / 'yolo' / 'results').rglob('*.json'):
        assert not re.search(r'(?<![0-9])[0-9]{12}(?![0-9])', path.read_text()), path


def test_run_order_does_not_depend_on_the_filesystem(runs, tmp_path, monkeypatch):
    """CI failed once because the order of directory listing differs between macOS and Linux."""
    import random
    import shutil
    base = ROOT / '3_extensions' / 'yolo' / 'results'
    names = [p.name for p in base.iterdir() if (p / 'results.json').exists()]
    random.Random(1).shuffle(names)          # create the folders in a scrambled order
    for name in names:
        (tmp_path / name).mkdir()
        shutil.copy(base / name / 'results.json', tmp_path / name / 'results.json')
    monkeypatch.setattr(benchmark, '_relative', str)  # tmp_path is outside the repository
    ours = [r.key for r in benchmark._yolo_runs(tmp_path)]
    assert ours == [r.key for r in benchmark._yolo_runs(base)]
    assert ours[0] == 'yolo_matched' and ours == sorted(ours, key=ours.index)
