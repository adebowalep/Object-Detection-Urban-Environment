import os
import re
import stat
import subprocess
import sys
import types

import nbformat
import numpy as np
import pytest

from conftest import ROOT

NOTEBOOKS = sorted(p for p in ROOT.glob('[12]_*/*.ipynb'))
SOURCE = ROOT / '1_model_training/source_dir'


@pytest.mark.parametrize('path', NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_valid_python_and_sdk_v3(path):
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type != 'code' or cell.source.startswith('%%'):
            continue
        source = '\n'.join('pass' if line.lstrip().startswith(('%', '!')) else line
                           for line in cell.source.split('\n'))
        compile(source, path.name, 'exec')
        assert not re.search(r'sagemaker\.estimator|TensorFlowModel|\.deploy\(', cell.source)


def test_all_expected_notebooks_exist():
    assert len(NOTEBOOKS) == 7


def test_billed_actions_need_confirmation():
    for path in NOTEBOOKS:
        text = path.read_text()
        if 'model_trainer.train(' in text:
            assert 'CONFIRM_LAUNCH' in text
        if 'Endpoint.create(' in text:
            assert 'CONFIRM_DEPLOY' in text


def run_training(tmp_path, fail=''):
    """Run run_training.sh with a fake python to check its control flow."""
    fake = tmp_path / 'bin/python'
    fake.parent.mkdir(parents=True)
    fake.write_text(f'''#!{sys.executable}
import os, sys, pathlib
args = sys.argv[1:]
opt = dict(zip(args[1::1], args[2::1]))
script = args[0]
open(os.environ['LOG'], 'a').write(script + ' ' + opt.get('--checkpoint_dir', '') + '\\n')
if script == 'model_main_tf2.py':
    for i in (1, 2, 10):
        pathlib.Path(opt['--model_dir'], f'ckpt-{{i}}.index').write_text('x')
elif script == 'eval_with_per_class.py':
    if opt['--checkpoint_dir'].endswith(os.environ.get('FAIL') or 'never'): sys.exit(1)
    pathlib.Path(os.environ['PER_CLASS_OUT']).write_text(opt['--checkpoint_dir'])
elif script == 'exporter_main_v2.py':
    pathlib.Path(opt['--output_directory'], 'saved_model').mkdir(parents=True)
''')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    for folder in ('model', 'out', 'ckpt'):
        (tmp_path / folder).mkdir()
    (tmp_path / 'pipeline.config').write_text('x')
    env = {**os.environ, 'PATH': f"{fake.parent}:{os.environ['PATH']}", 'LOG': str(tmp_path / 'log'), 'FAIL': fail,
           'SM_HP_MODEL_DIR': str(tmp_path / 'ckpt'), 'SM_HP_PIPELINE_CONFIG_PATH': 'pipeline.config',
           'SM_HP_NUM_TRAIN_STEPS': '2000', 'SM_HP_SAMPLE_1_OF_N_EVAL_EXAMPLES': '1', 'SM_NUM_GPUS': '1',
           'SM_OUTPUT_DATA_DIR': str(tmp_path / 'out'), 'SM_MODEL_DIR': str(tmp_path / 'model')}
    subprocess.run(['bash', str(SOURCE / 'run_training.sh')], cwd=tmp_path, env=env, check=True)
    assert (tmp_path / 'model/1').is_dir()
    return tmp_path


def test_training_script_evaluates_in_order_and_exports(tmp_path):
    root = run_training(tmp_path)
    evals = [line.split('ckpt-')[-1] for line in (root / 'log').read_text().splitlines() if line.startswith('eval')]
    assert evals == ['1', '2', '10']
    assert (root / 'out/eval_final.json').read_text().endswith('ckpt-10')


def test_failed_final_evaluation_leaves_no_final_metrics(tmp_path):
    root = run_training(tmp_path, fail='ckpt-10')
    assert not (root / 'out/eval_final.json').exists()


def test_per_class_ap(tmp_path, monkeypatch):
    class Wrapper:
        def ComputeMetrics(self):
            return {'Precision/mAP': 0.5}, {}
    coco = types.SimpleNamespace(COCOEvalWrapper=Wrapper)
    metrics = types.ModuleType('object_detection.metrics')
    metrics.coco_tools = coco
    monkeypatch.setitem(sys.modules, 'object_detection', types.ModuleType('object_detection'))
    monkeypatch.setitem(sys.modules, 'object_detection.metrics', metrics)
    monkeypatch.syspath_prepend(str(SOURCE))
    monkeypatch.setenv('PER_CLASS_OUT', str(tmp_path / 'e.json'))
    sys.modules.pop('eval_with_per_class', None)
    import eval_with_per_class as wrapper

    precision = np.full((10, 101, 2, 4, 3), -1.0)
    precision[:, :, 0, 0, -1] = 0.2
    precision[0, :, 0, 0, -1] = 0.7
    evaluator = Wrapper()
    evaluator.eval = {'precision': precision}
    evaluator.params = types.SimpleNamespace(iouThrs=np.linspace(.5, .95, 10), catIds=[1, 4])
    evaluator.GetCategory = lambda i: {'name': {1: 'vehicle', 4: 'cyclist'}[i]}
    wrapper.compute_metrics_and_save(evaluator)
    import json
    saved = json.loads((tmp_path / 'e.json').read_text())
    assert saved['per_class']['vehicle']['AP'] == pytest.approx(0.25)
    assert saved['per_class']['vehicle']['AP50'] == pytest.approx(0.7)
    assert saved['per_class']['cyclist']['AP'] is None

    # model_main_tf2.py passes wait_interval=300; the wrapper removes only that wait.
    seen = wrapper.without_wait(lambda **kwargs: kwargs)(wait_interval=300, timeout=10)
    assert seen == {'wait_interval': 0, 'timeout': 10}


@pytest.mark.parametrize('path', NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_installs_what_the_lab_kernel_lacks(path):
    """The lab's conda_python3 kernel has no OpenCV, so each notebook installs its own."""
    code = [c.source for c in nbformat.read(path, as_version=4).cells if c.cell_type == 'code']
    installs = '\n'.join(line for source in code for line in source.split('\n') if line.startswith('%pip install'))
    assert 'matplotlib' in installs
    if path.name in ('0_explore_dataset.ipynb', '2_deploy_model.ipynb', '2b_cyclist_clip.ipynb'):
        assert 'opencv-python-headless' in installs


@pytest.mark.skipif(sys.version_info < (3, 12), reason='older Python rejects this by itself')
def test_fstrings_also_parse_on_the_lab_python():
    """The lab runs Python 3.10, which cannot reuse an f-string's own quote inside its braces."""
    import io
    import json
    import tokenize
    sources = [(str(p), p.read_text()) for folder in ('src', 'scripts') for p in (ROOT / folder).rglob('*.py')]
    for path in ROOT.rglob('*.ipynb'):
        for cell in json.loads(path.read_text())['cells']:
            if cell['cell_type'] == 'code':
                code = ''.join(cell['source'])
                sources.append((path.name, '\n'.join('pass' if line.lstrip().startswith(('%', '!')) else line
                                                     for line in code.split('\n'))))
    for name, code in sources:
        quotes = []
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            if token.type in (tokenize.FSTRING_START, tokenize.STRING):
                quote = token.string.lstrip('rRbBuUfF')[0]
                assert quote not in quotes, f'{name}: {token.line.strip()}'
            if token.type == tokenize.FSTRING_START:
                quotes.append(quote)
            elif token.type == tokenize.FSTRING_END:
                quotes.pop()
