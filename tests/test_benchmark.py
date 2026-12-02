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
    assert flagged == {'faster_rcnn_resnet50_cyclist'}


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
