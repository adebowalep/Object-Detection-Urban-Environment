import json

import pytest

from urban_detection import experiment_record as er


def test_new_record_has_the_required_fields(tmp_path):
    record = er.new_record('demo', {'epochs': 1}, seed=3, dataset={'train': 'x'}, hardware={'gpu': 'none'})
    for key in ('experiment', 'git', 'software', 'config', 'seed', 'dataset', 'hardware', 'metrics', 'artifacts'):
        assert key in record
    assert record['software']['python'] and 'commit' in record['git']
    path = er.write_record(record, tmp_path / 'sub' / 'record.json')
    assert json.loads(path.read_text())['seed'] == 3


def test_unfixed_seed_is_stated_not_hidden():
    assert er.new_record('d', {}, None, {})['seed_note'] == 'not fixed'


def test_every_committed_plan_is_valid_and_pending():
    plans = er.load_plans()
    assert len(plans) >= 5
    for plan in plans:
        assert er.validate_plan(plan) == [], plan['name']
        assert plan['status'] == 'pending'  # nothing was run in this work
    assert [p['priority'] for p in plans] == sorted(p['priority'] for p in plans)


def test_validate_plan_rejects_multi_factor_changes_and_missing_approval():
    plan = dict.fromkeys(er.PLAN_FIELDS, 'x')
    plan.update(status='pending', change=['resolution', 'epochs'], how_to_run='just run it')
    problems = er.validate_plan(plan)
    assert any('one factor' in p for p in problems) and any('approval' in p for p in problems)


def test_validate_plan_reports_missing_fields():
    assert any('missing field: question' in p for p in er.validate_plan({'status': 'pending'}))


@pytest.mark.parametrize('status', ['draft', None])
def test_validate_plan_rejects_unknown_status(status):
    plan = dict.fromkeys(er.PLAN_FIELDS, 'x')
    plan['status'] = status
    assert any('status must be' in p for p in er.validate_plan(plan))
