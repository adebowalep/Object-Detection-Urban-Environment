"""Collect measured results and turn them into tables. Missing values stay missing."""
import json
from datetime import datetime, timezone

from . import EXPERIMENTS

# Approximate us-east-1 on-demand USD per hour. Check https://aws.amazon.com/sagemaker-ai/pricing/
PRICE_PER_HOUR = {
    'ml.g5.xlarge': 1.408,
    'ml.g4dn.xlarge': 0.736,
    'ml.m5.xlarge': 0.23,
}

SELECTION_TIE_MARGIN = 0.01  # absolute mAP

EVAL_KEYS = {
    'mAP': 'Precision/mAP',
    'AP50': 'Precision/mAP@.50IOU',
    'AP75': 'Precision/mAP@.75IOU',
    'mAP_small': 'Precision/mAP (small)',
    'mAP_medium': 'Precision/mAP (medium)',
    'mAP_large': 'Precision/mAP (large)',
    'AR@100': 'Recall/AR@100',
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + '\n')


def load_experiments(base=EXPERIMENTS) -> list:
    """All experiments, baseline first, each with its job.json and results.json if present."""
    experiments = []
    for meta_file in sorted(base.glob('*/experiment.json')):
        folder = meta_file.parent
        exp = read_json(meta_file)
        exp['folder'] = folder
        exp['job'] = read_json(folder / 'job.json')
        exp['results'] = read_json(folder / 'results.json')
        experiments.append(exp)
    return sorted(experiments, key=lambda e: (not e['baseline'], e['name']))


def last_value(series):
    return series[-1][1] if series else None


def row(results: dict) -> dict:
    """One comparison-table column from a results.json. Unavailable metrics are None."""
    if not results:
        return {}
    final = results.get('final_eval') or {}
    summary = final.get('summary', {})
    per_class = final.get('per_class', {})
    scalars = results.get('scalars', {})
    latency = results.get('latency') or {}
    values = {name: summary.get(key) for name, key in EVAL_KEYS.items()}
    for cls in ('vehicle', 'pedestrian', 'cyclist'):
        values[f'AP_{cls}'] = per_class.get(cls, {}).get('AP')
        values[f'AP50_{cls}'] = per_class.get(cls, {}).get('AP50')
    values['train_loss'] = last_value(scalars.get('train', {}).get('Loss/total_loss'))
    values['val_loss'] = last_value(scalars.get('eval', {}).get('Loss/total_loss'))
    values['latency_ms'] = latency.get('latency_ms_p50')
    values['model_mb'] = latency.get('saved_model_mb')
    job = results.get('job', {})
    values['train_steps'] = results.get('config', {}).get('num_steps')
    seconds = job.get('billable_seconds')
    values['job_minutes'] = seconds / 60 if seconds else None
    price = PRICE_PER_HOUR.get(job.get('instance_type'))
    values['est_cost_usd'] = seconds / 3600 * price if seconds and price else None
    return values


def select_best(rows: dict, margin: float = SELECTION_TIE_MARGIN):
    """Decision rule fixed before training.

    1. Highest COCO mAP@[.50:.95] wins.
    2. Models within `margin` of it count as tied; the tied model with the lowest
       measured latency wins.
    Returns (name, reason). Raises if any model has no mAP.
    """
    missing = [name for name, r in rows.items() if r.get('mAP') is None]
    if missing or not rows:
        raise ValueError(f'No measured mAP for: {missing or "any model"}')
    top = max(rows, key=lambda n: rows[n]['mAP'])
    tied = [n for n in rows if rows[top]['mAP'] - rows[n]['mAP'] <= margin]
    timed = [n for n in tied if rows[n].get('latency_ms') is not None]
    if len(tied) > 1 and len(timed) == len(tied):
        winner = min(tied, key=lambda n: rows[n]['latency_ms'])
        return winner, (f'mAP within {margin} of the best ({rows[top]["mAP"]:.4f}) for {tied}; '
                        f'{winner} has the lowest median latency')
    return top, f'highest mAP ({rows[top]["mAP"]:.4f})'


def fmt(value, digits=4):
    if value is None:
        return 'unavailable'
    return f'{value:.{digits}f}' if isinstance(value, float) else str(value)


TABLE_ROWS = [
    ('Training steps', 'train_steps', 0), ('Training loss (final, total)', 'train_loss', 4),
    ('Validation loss (final, total)', 'val_loss', 4), ('mAP@[.50:.95]', 'mAP', 4),
    ('AP@.50', 'AP50', 4), ('AP@.75', 'AP75', 4), ('mAP small', 'mAP_small', 4),
    ('mAP medium', 'mAP_medium', 4), ('mAP large', 'mAP_large', 4), ('AR@100', 'AR@100', 4),
    ('Vehicle AP', 'AP_vehicle', 4), ('Pedestrian AP', 'AP_pedestrian', 4),
    ('Cyclist AP', 'AP_cyclist', 4), ('Latency p50 (ms, g5.xlarge)', 'latency_ms', 1),
    ('SavedModel size (MB)', 'model_mb', 1), ('Billable job time (min)', 'job_minutes', 1),
    ('Estimated job cost (USD)', 'est_cost_usd', 2),
]


def markdown_table(experiments: list) -> str:
    rows = [row(e['results']) for e in experiments]
    lines = ['| Metric | ' + ' | '.join(e['title'] for e in experiments) + ' |',
             '|---|' + '---|' * len(experiments)]
    for label, key, digits in TABLE_ROWS:
        cells = []
        for r in rows:
            if not r:
                cells.append('not run')
                continue
            value = r.get(key)
            cells.append(fmt(value, digits) if value is not None else 'unavailable')
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)
