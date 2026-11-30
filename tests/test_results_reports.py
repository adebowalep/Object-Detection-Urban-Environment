"""Table, selection and report logic, using synthetic numbers in a temporary folder."""
import json
import shutil

import pytest

from conftest import ROOT
from sanitize_notebooks import sanitize
from urban_detection import report, results as res


def fake_results(mAP, latency):
    return {'final_eval': {'summary': {'Precision/mAP': mAP}, 'per_class': {'vehicle': {'AP': mAP}}},
            'latency': {'latency_ms_p50': latency}, 'config': {'num_steps': 2000},
            'scalars': {'train': {'Loss/total_loss': [[100, 2.0], [2000, 1.0]]}, 'eval': {}},
            'job': {'billable_seconds': 3600, 'instance_type': 'ml.g5.xlarge',
                    'model_artifact': 's3://b/j/output/model.tar.gz'}}


def test_missing_metrics_are_not_invented():
    r = res.row(fake_results(0.2, 30.0))
    assert r['mAP'] == 0.2 and r['val_loss'] is None and r['AP_cyclist'] is None
    assert r['train_loss'] == 1.0 and r['est_cost_usd'] == pytest.approx(1.408)
    assert res.row(None) == {}


def test_selection_rule():
    rows = {'a': {'mAP': .30, 'latency_ms': 90}, 'b': {'mAP': .295, 'latency_ms': 20}, 'c': {'mAP': .1, 'latency_ms': 5}}
    assert res.select_best(rows)[0] == 'b'
    rows['b']['mAP'] = .25
    assert res.select_best(rows)[0] == 'a'
    rows['b']['mAP'] = None
    with pytest.raises(ValueError):
        res.select_best(rows)


def test_reports(tmp_path, monkeypatch):
    shutil.copytree(ROOT / 'experiments', tmp_path / 'experiments',
                    ignore=shutil.ignore_patterns('results.json', 'job.json', 'job_output', 'selected_model.json'))
    (tmp_path / 'README.md').write_text('# t\n\n<!-- results:start -->\npending\n<!-- results:end -->\nkeep me\n')
    for module, name, value in [(report, 'ROOT', tmp_path), (report, 'REPORTS', tmp_path / 'reports'),
                                (report, 'OUTPUTS', tmp_path / 'outputs')]:
        monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(report, 'load_experiments', lambda: res.load_experiments(tmp_path / 'experiments'))

    report.build_reports()
    assert not (tmp_path / 'reports/MODEL_COMPARISON.md').exists()  # nothing to compare yet

    for i, e in enumerate(res.load_experiments(tmp_path / 'experiments')):
        data = fake_results(0.1 + i / 10, 20.0)
        res.write_json(e['folder'] / 'results.json', data)
        res.write_json(e['folder'] / 'job.json', {**data['job'], 'job_name': 'j', 'status': 'Completed',
                       'training_start': 'x', 'training_end': 'y'})
    report.build_reports()
    assert json.loads((tmp_path / 'experiments/selected_model.json').read_text())['name'] == 'ssd_mobilenet_v2_fpnlite'
    readme = (tmp_path / 'README.md').read_text()
    assert 'mAP@[.50:.95]' in readme and 'pending' not in readme and 'keep me' in readme
    note = tmp_path / 'reports/MODEL_SELECTION.md'
    note.write_text(note.read_text() + '\nmy analysis\n')
    report.build_reports()
    assert 'my analysis' in note.read_text()


def test_sanitize():
    text = ('arn:aws:iam::123456789012:role/x 123456789012.dkr.ecr.us-east-1.amazonaws.com '
            's3://sagemaker-us-east-1-123456789012/a ASIAABCDEFGHIJKLMNOP')
    clean = sanitize(text)
    assert '123456789012' not in clean and 'ASIA' not in clean
