import json
import os
import re
import shutil
import subprocess
import sys

import pytest

from conftest import ROOT
from urban_detection import CATEGORY_INDEX
from urban_detection.pipeline import parse, summarize, validate
from urban_detection.results import load_experiments

EXPERIMENTS = load_experiments()


def test_three_experiments_two_without_efficientnet():
    assert len(EXPERIMENTS) in (3, 4) and EXPERIMENTS[0]['baseline']  # 4th: cyclist oversampling
    compared = [e for e in EXPERIMENTS if not (e['folder'] / 'oversampling.json').exists()]
    extractors = [summarize((e['folder'] / 'pipeline.config').read_text())['feature_extractor'] for e in compared]
    assert len(compared) == 3 and sum('efficient' not in x for x in extractors) == 2


@pytest.mark.parametrize('exp', EXPERIMENTS, ids=lambda e: e['name'])
def test_config_is_consistent(exp):
    assert validate((exp['folder'] / 'pipeline.config').read_text(), 2000) == []
    assert exp['checkpoint_url'].endswith(exp['checkpoint_dir_in_archive'] + '.tar.gz')
    assert len(exp['job_base_name']) < 40


def test_comparison_settings_match():
    summaries = [summarize((e['folder'] / 'pipeline.config').read_text()) for e in EXPERIMENTS]
    for key in ('num_classes', 'batch_size', 'num_steps', 'learning_rate_base', 'warmup_steps',
                'metrics_set', 'train_input_path', 'eval_input_path'):
        assert len({s[key] for s in summaries}) == 1, key


def test_three_classes_would_drop_cyclists():
    text = (EXPERIMENTS[0]['folder'] / 'pipeline.config').read_text()
    broken = text.replace('num_classes: 4', 'num_classes: 3')
    assert any('silently ignored' in p for p in validate(broken, 2000))
    assert max(CATEGORY_INDEX) == 4


def test_parser_handles_lists_comments_and_bad_input():
    assert parse('a { b: [1, 2] # {\n c: "x#y" }') == {'a': [{'b': ['1', '2'], 'c': ['x#y']}]}
    with pytest.raises(ValueError):
        parse('a { b: 1')


def test_source_dir_config_is_the_baseline():
    assert (ROOT / '1_model_training/source_dir/pipeline.config').read_text() == \
        (ROOT / 'experiments/efficientdet_d1/pipeline.config').read_text()


@pytest.mark.skipif(not (os.environ.get('TF_MODELS_DIR') and shutil.which('protoc')),
                    reason='set TF_MODELS_DIR to a tensorflow/models checkout to validate against the real schema')
def test_configs_against_object_detection_protos(tmp_path):
    research = os.path.join(os.environ['TF_MODELS_DIR'], 'research')
    protos = [os.path.join('object_detection/protos', f) for f in
              os.listdir(os.path.join(research, 'object_detection/protos')) if f.endswith('.proto')]
    subprocess.run(['protoc', *protos, f'--python_out={tmp_path}'], cwd=research, check=True)
    code = ('import sys; sys.path.append(sys.argv[1])\n'
            'from google.protobuf import text_format\n'
            'from object_detection.protos import pipeline_pb2\n'
            'for p in sys.argv[2:]: text_format.Merge(open(p).read(), pipeline_pb2.TrainEvalPipelineConfig())\n')
    configs = [str(e['folder'] / 'pipeline.config') for e in EXPERIMENTS]
    subprocess.run([sys.executable, '-c', code, str(tmp_path), *configs], check=True)
