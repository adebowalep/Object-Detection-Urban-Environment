import json
import sys

import nbformat

from conftest import ROOT

sys.path.insert(0, str(ROOT / 'scripts'))
import build_portfolio  # noqa: E402


def test_every_portfolio_notebook_is_built_and_valid():
    contents = sorted((ROOT / 'portfolio/content').glob('*.md'))
    assert len(contents) == 7
    for content in contents:
        nb = nbformat.read(ROOT / 'portfolio' / f'{content.stem}.ipynb', as_version=4)
        nbformat.validate(nb)
        text = ''.join(c.source for c in nb.cells if c.cell_type == 'markdown')
        assert 'EVIDENCE' not in text and '_To be written' not in text


def test_build_copies_outputs_redacts_and_keeps_them(tmp_path):
    def code(cell_id, outputs):
        return {'cell_type': 'code', 'id': cell_id, 'metadata': {}, 'execution_count': 1,
                'source': ['print(1)'], 'outputs': outputs}

    def stream(name, text):
        return {'output_type': 'stream', 'name': name, 'text': [text]}

    source = tmp_path / 'src.ipynb'
    cells = [code('shown', [stream('stdout', 'arn:aws:iam::123456789012:role/x'),
                            stream('stderr', 'warning')]),
             code('noisy', [stream('stdout', 'long log')])]
    source.write_text(json.dumps({'cells': cells, 'metadata': {}}))
    (tmp_path / 'portfolio').mkdir()
    content = tmp_path / 'page.md'
    content.write_text('<!-- source: src.ipynb -->\n# Title\n<!-- cell: shown -->\n<!-- cell: noisy quiet -->\n')

    built = json.loads(build_portfolio.build(content, tmp_path).read_text())['cells']
    shown, noisy = [c for c in built if c['cell_type'] == 'code']
    assert len(shown['outputs']) == 1 and '123456789012' not in json.dumps(shown)
    assert noisy['outputs'] == []

    # A source without outputs must not wipe the outputs already saved in the portfolio copy.
    for cell in cells:
        cell['outputs'] = []
    source.write_text(json.dumps({'cells': cells, 'metadata': {}}))
    rebuilt = json.loads(build_portfolio.build(content, tmp_path).read_text())['cells']
    assert [c for c in rebuilt if c['cell_type'] == 'code'][0]['outputs'] == shown['outputs']
