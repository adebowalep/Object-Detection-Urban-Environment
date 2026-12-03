import json

import pytest

from urban_detection import cli


def test_every_command_has_help(capsys):
    for command in ('benchmark', 'verify', 'failure-analysis', 'box-sizes', 'experiments', 'cleanup'):
        with pytest.raises(SystemExit) as stop:
            cli.main([command, '--help'])
        assert stop.value.code == 0
    assert 'usage: urbanvision' in capsys.readouterr().out


def test_verify_passes_on_the_repository(capsys):
    assert cli.main(['verify']) == 0
    assert '0 mismatches' in capsys.readouterr().out


def test_verify_fails_on_a_wrong_reference(tmp_path, capsys):
    bad = tmp_path / 'ref.json'
    bad.write_text(json.dumps({'digits': {}, 'runs': {'faster_rcnn_resnet50': {'mAP': 0.9}}}))
    assert cli.main(['verify', '--reference', str(bad)]) == 1
    assert 'MISMATCH' in capsys.readouterr().out


def test_benchmark_writes_files(tmp_path, capsys):
    assert cli.main(['benchmark', '--output', str(tmp_path)]) == 0
    assert (tmp_path / 'benchmark.json').exists() and (tmp_path / 'benchmark.csv').exists()


def test_experiments_lists_without_running_anything(capsys):
    assert cli.main(['experiments']) == 0
    assert 'completed' in capsys.readouterr().out


def test_failure_analysis_command(tmp_path):
    assert cli.main(['failure-analysis', '--output', str(tmp_path / 'a.json')]) == 0
    assert 'class_balance' in json.loads((tmp_path / 'a.json').read_text())


def test_cleanup_is_dry_run_without_yes():
    args = cli.build_parser().parse_args(['cleanup'])
    assert args.yes is False
