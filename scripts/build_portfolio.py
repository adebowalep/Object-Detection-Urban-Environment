#!/usr/bin/env python3
"""Build the portfolio notebooks: written explanations from portfolio/content/, code and saved
outputs copied from the working notebooks. Nothing is executed, so no training is repeated.

Run it again whenever the working notebooks have new outputs. A cell that has no output in the
source keeps the output already in the portfolio copy.
"""
import json
import re
from pathlib import Path

from sanitize_notebooks import sanitize

ROOT = Path(__file__).resolve().parents[1]
MARKER = re.compile(r'<!-- cell: (?P<id>[\w-]+)(?P<options>[^>]*?) -->')
SOURCE = re.compile(r'<!-- source: (?P<path>\S+) -->')
NOTE = ('> Reading copy with saved outputs. To run the code, use `{source}`, '
        'because paths are relative to that folder. Built on the Udacity starter (MIT licence).')


def clean_outputs(outputs):
    """Drop errors and warning streams, and redact account details."""
    kept = [o for o in outputs if o['output_type'] != 'error' and o.get('name') != 'stderr']
    return json.loads(sanitize(json.dumps(kept)))


def markdown_cell(index, text):
    return {'cell_type': 'markdown', 'id': f'md-{index}', 'metadata': {},
            'source': text.strip().splitlines(keepends=True)}


def build(content_file: Path, root: Path = ROOT) -> Path:
    text = content_file.read_text()
    source = SOURCE.search(text)['path']
    text = SOURCE.sub('', text, count=1)
    target = root / 'portfolio' / f'{content_file.stem}.ipynb'
    previous = {}
    if target.exists():
        previous = {c['id']: c for c in json.loads(target.read_text())['cells'] if c['cell_type'] == 'code'}

    notebooks, cells, position = {}, [], 0
    for match in [*MARKER.finditer(text), None]:
        chunk = text[position:match.start() if match else len(text)]
        if chunk.strip():
            cells.append(markdown_cell(len(cells), chunk))
            if len(cells) == 1:
                cells.append(markdown_cell(len(cells), NOTE.format(source=source)))
        if match is None:
            break
        position = match.end()
        options = match['options'].split()
        origin = next((o[5:] for o in options if o.startswith('from=')), source)
        if origin not in notebooks:
            notebooks[origin] = json.loads((root / origin).read_text())
        found = [c for c in notebooks[origin]['cells'] if c.get('id') == match['id']]
        if not found:
            raise KeyError(f"{content_file.name}: cell {match['id']} is not in {origin}")
        outputs, count = found[0].get('outputs', []), found[0].get('execution_count')
        if not outputs and match['id'] in previous:
            outputs, count = previous[match['id']]['outputs'], previous[match['id']]['execution_count']
        cells.append({'cell_type': 'code', 'id': match['id'], 'metadata': {},
                      'execution_count': count,
                      'source': sanitize(''.join(found[0]['source'])).splitlines(keepends=True),
                      'outputs': [] if 'quiet' in options else clean_outputs(outputs)})

    metadata = notebooks[source]['metadata'] if source in notebooks else {}
    target.write_text(json.dumps({'cells': cells, 'metadata': metadata, 'nbformat': 4,
                                  'nbformat_minor': 5}, indent=1, ensure_ascii=False) + '\n')
    return target


def main():
    for content_file in sorted((ROOT / 'portfolio/content').glob('*.md')):
        target = build(content_file)
        cells = [c for c in json.loads(target.read_text())['cells'] if c['cell_type'] == 'code']
        print(f"{target.relative_to(ROOT)}: {sum(bool(c['outputs']) for c in cells)} of "
              f'{len(cells)} code cells have saved output')


if __name__ == '__main__':
    main()
