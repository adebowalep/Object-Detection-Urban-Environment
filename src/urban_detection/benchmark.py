"""One comparison table over every measured run, TensorFlow and YOLO, with what differs between them.

Nothing here measures anything. It reads the result files that the training jobs produced, puts them in one
schema, and states which settings differ so that no one reads the table as a controlled comparison.
"""
import csv
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import ROOT
from .pipeline import summarize
from .results import load_experiments, read_json, row

YOLO_RESULTS = ROOT / '3_extensions' / 'yolo' / 'results'
REFERENCE = ROOT / 'configs' / 'benchmark_reference.json'
CONTROL_RUN = 'yolo_matched'                       # the baseline of the single-factor YOLO experiments
YOLO_HEADLINE_RUNS = ('yolo_matched', 'yolo_best')  # the other YOLO runs are variants of CONTROL_RUN

# Reported in the order of the comparison tables.
METRIC_COLUMNS = ['mAP', 'AP50', 'AP75', 'mAP_small', 'mAP_medium', 'mAP_large', 'AR@100',
                  'AP_vehicle', 'AP_pedestrian', 'AP_cyclist', 'latency_ms', 'model_mb', 'job_minutes', 'est_cost_usd']


@dataclass
class Run:
    key: str
    title: str
    framework: str                 # 'tensorflow-od-api' or 'ultralytics'
    architecture: str
    input_px: int | None
    schedule: str                  # e.g. '2000 steps' or '80 epochs'
    batch: int | None
    seed: int | None               # None means not fixed or not recorded
    instance: str | None
    gpu: str | None
    follow_up: bool                # a later experiment on the same model, not a separate candidate
    latency_scope: str
    source: str                    # repository-relative path of the results file
    metrics: dict = field(default_factory=dict)
    variant_of: str | None = None  # a controlled experiment against this run (see configs/experiments/)
    changes: dict = field(default_factory=dict)   # settings that differ from that run
    hyperparameters: dict = field(default_factory=dict)


def _input_size(config_text: str) -> int | None:
    """Longest side the model is fed, from the pipeline.config image resizer."""
    for pattern in (r'max_dimension:\s*(\d+)', r'fixed_shape_resizer\s*\{\s*height:\s*(\d+)'):
        match = re.search(pattern, config_text)
        if match:
            return int(match.group(1))
    return None


def _relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def _tensorflow_runs(base: Path) -> list[Run]:
    runs = []
    for exp in load_experiments(base):
        if not exp['results']:
            continue
        config_text = (exp['folder'] / 'pipeline.config').read_text()
        settings = summarize(config_text)
        results = exp['results']
        job = results.get('job', {})
        latency = results.get('latency') or {}
        runs.append(Run(
            key=exp['name'], title=exp['title'], framework='tensorflow-od-api',
            architecture=f"{settings['meta_architecture']} / {settings['feature_extractor']}",
            input_px=_input_size(config_text), schedule=f"{settings['num_steps']} steps",
            batch=settings['batch_size'], seed=None, instance=job.get('instance_type'),
            gpu=(latency.get('gpus') or [None])[0], follow_up=(exp['folder'] / 'oversampling.json').exists(),
            latency_scope='forward pass and post-processing', source=_relative(exp['folder'] / 'results.json'),
            metrics=row(results)))
    return runs


def _yolo_runs(base: Path) -> list[Run]:
    runs = []
    def order(path):  # fixed order on every machine: input size, the control first, then by name
        return (read_json(path)['config'].get('imgsz') or 0, path.parent.name != 'matched', path.parent.name)

    for folder in sorted(base.glob('*/results.json'), key=order):
        results = read_json(folder)
        config, job = results['config'], results.get('job', {})
        latency = results.get('latency') or {}
        runs.append(Run(
            key=results['experiment'], title=results['title'], framework='ultralytics',
            architecture=config['model'].removesuffix('.pt'), input_px=config.get('imgsz'),
            schedule=f"{config['epochs']} epochs" if config.get('epochs') else 'matched to TF steps',
            batch=config.get('batch'), seed=config.get('seed'), instance=job.get('instance_type'),
            gpu=(latency.get('gpus') or [None])[0], follow_up=False,
            latency_scope='predict call including pre- and post-processing', source=_relative(folder),
            metrics=row(results), hyperparameters={k: v for k, v in config.items() if k != 'num_steps'}))
    base = next((run for run in runs if run.key == CONTROL_RUN), None)
    for run in runs:
        if base and run.key not in YOLO_HEADLINE_RUNS:
            run.variant_of = base.key
            run.changes = {k: v for k, v in run.hyperparameters.items() if base.hyperparameters.get(k) != v}
            run.follow_up = True
    return runs


def load_runs(tf_base: Path | None = None, yolo_base: Path = YOLO_RESULTS) -> list[Run]:
    from . import EXPERIMENTS
    return _tensorflow_runs(tf_base or EXPERIMENTS) + _yolo_runs(yolo_base)


def differences(runs: list[Run]) -> list[str]:
    """Plain statements of what is not held equal across the runs."""
    notes = []
    for label, values in (('framework', {r.framework for r in runs}),
                          ('input size (px)', {r.input_px for r in runs}),
                          ('training schedule', {r.schedule for r in runs}),
                          ('batch size', {r.batch for r in runs}),
                          ('latency scope', {r.latency_scope for r in runs})):
        if len(values) > 1:
            notes.append(f"{label} differs: {', '.join(sorted(map(str, values)))}")
    if any(r.seed is None for r in runs):
        notes.append('random seed is not fixed for the TensorFlow runs; no run was repeated, so run-to-run variance is unknown')
    return notes


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return 'n/a'
    return f'{value:.{digits}f}' if isinstance(value, float) else str(value)


def markdown_table(runs: list[Run]) -> str:
    setup = [('Framework', lambda r: r.framework), ('Architecture', lambda r: r.architecture),
             ('Input (px)', lambda r: fmt(r.input_px)), ('Schedule', lambda r: r.schedule),
             ('Batch', lambda r: fmt(r.batch)), ('Seed', lambda r: fmt(r.seed) if r.seed is not None else 'not fixed'),
             ('Instance', lambda r: fmt(r.instance))]
    metrics = [('mAP@[.50:.95]', 'mAP', 4), ('AP@.50', 'AP50', 4), ('AP@.75', 'AP75', 4), ('mAP small', 'mAP_small', 4),
               ('mAP medium', 'mAP_medium', 4), ('mAP large', 'mAP_large', 4), ('Vehicle AP', 'AP_vehicle', 4),
               ('Pedestrian AP', 'AP_pedestrian', 4), ('Cyclist AP', 'AP_cyclist', 4), ('Latency p50 (ms)', 'latency_ms', 1),
               ('Model size (MB)', 'model_mb', 1), ('Billable time (min)', 'job_minutes', 1), ('Est. cost (USD)', 'est_cost_usd', 2)]
    lines = ['| | ' + ' | '.join(r.title for r in runs) + ' |', '|---|' + '---|' * len(runs)]
    for label, get in setup:
        lines.append(f'| {label} | ' + ' | '.join(str(get(r)) for r in runs) + ' |')
    for label, key, digits in metrics:
        lines.append(f'| **{label}** | ' + ' | '.join(fmt(r.metrics.get(key), digits) for r in runs) + ' |')
    return '\n'.join(lines)


def to_records(runs: list[Run]) -> list[dict]:
    records = []
    for run in runs:
        record = asdict(run)
        metrics = record.pop('metrics')
        record.update({name: metrics.get(name) for name in METRIC_COLUMNS})
        records.append(record)
    return records


def write_json(runs: list[Run], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'runs': to_records(runs), 'differences': differences(runs)}
    path.write_text(json.dumps(payload, indent=2) + '\n')


def write_csv(runs: list[Run], path: Path) -> None:
    records = to_records(runs)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def verify_reference(runs: list[Run], reference: dict) -> list[str]:
    """Compare quoted numbers with the artifacts. Returns the discrepancies; empty means all match.

    `reference` maps run key -> {metric: value, 'digits': {metric: decimals}}. A quoted value matches when it equals
    the artifact rounded to the quoted number of decimals.
    """
    by_key = {run.key: run for run in runs}
    problems = []
    for key, expected in reference['runs'].items():
        run = by_key.get(key)
        if run is None:
            problems.append(f'{key}: no results file found')
            continue
        for metric, value in expected.items():
            digits = reference['digits'].get(metric, 4)
            actual = run.metrics.get(metric)
            if actual is None or round(actual, digits) != round(value, digits):
                problems.append(f'{key}: {metric} quoted {value}, artifact has {fmt(actual, digits + 2)}')
    return problems


def factors(changes: dict) -> set:
    """What was changed, counting the two cyclist-repetition settings as one factor."""
    return {'oversample' if key.startswith('oversample_') else key for key in changes}


def is_combination(run: Run) -> bool:
    return run.variant_of is not None and len(factors(run.changes)) > 1


def headline_runs(runs: list[Run]) -> list[Run]:
    return [run for run in runs if run.variant_of is None]


def experiment_table(runs: list[Run]) -> str:
    """The single-factor YOLO experiments next to their control, with the change from the control."""
    control = next((run for run in runs if run.key == CONTROL_RUN), None)
    variants = [run for run in runs if run.variant_of == CONTROL_RUN and not is_combination(run)]
    if control is None or not variants:
        return ''
    seeds = [control] + sorted((run for run in variants if set(run.changes) == {'seed'}), key=lambda run: run.seed)
    others = sorted((run for run in variants if set(run.changes) != {'seed'}),
                    key=lambda run: (sorted(run.changes), [str(v) for v in run.changes.values()]))

    def cells(run, label):
        m = run.metrics
        delta = lambda key: f"{m[key] - control.metrics[key]:+.4f}" if run is not control else ''  # noqa: E731
        return (f"| {label} | {fmt(m['mAP'])} | {delta('mAP')} | {fmt(m['AP_cyclist'])} | {delta('AP_cyclist')} | "
                f"{fmt(m['mAP_small'])} | {fmt(m['job_minutes'], 1)} | {fmt(m['est_cost_usd'], 2)} |")

    lines = ['| Run (change from the control) | mAP | vs control | Cyclist AP | vs control | mAP small | Billable min | Est. USD |',
             '|---|---|---|---|---|---|---|---|', cells(control, f'{control.title} (control, seed {control.seed})')]
    lines += [cells(run, f"seed {run.seed} (seed only)") for run in seeds[1:]]
    lines += [cells(run, f"{run.title}: {', '.join(f'{k} {v}' for k, v in run.changes.items())}") for run in others]
    spread = [r.metrics for r in seeds]
    if len(spread) > 1:
        low = lambda key: min(m[key] for m in spread)  # noqa: E731
        high = lambda key: max(m[key] for m in spread)  # noqa: E731
        lines += ['', f'Seed-to-seed spread at 640 px, 10 epochs ({len(spread)} runs): mAP {low("mAP"):.4f} to {high("mAP"):.4f} '
                      f'(range {high("mAP") - low("mAP"):.4f}), cyclist AP {low("AP_cyclist"):.4f} to {high("AP_cyclist"):.4f} '
                      f'(range {high("AP_cyclist") - low("AP_cyclist"):.4f}).']
    return '\n'.join(lines)


def combination_table(runs: list[Run]) -> str:
    """Runs that change several settings together, set against the control and the single factors they combine."""
    control = next((run for run in runs if run.key == CONTROL_RUN), None)
    combos = [run for run in runs if is_combination(run)]
    if control is None or not combos:
        return ''
    singles = {frozenset(factors(run.changes)): run for run in runs
               if run.variant_of == CONTROL_RUN and len(factors(run.changes)) == 1}

    def cells(run, label):
        m = run.metrics
        delta = lambda key: f"{m[key] - control.metrics[key]:+.4f}" if run is not control else ''  # noqa: E731
        return (f"| {label} | {fmt(m['mAP'])} | {delta('mAP')} | {fmt(m['AP_cyclist'])} | {delta('AP_cyclist')} | "
                f"{fmt(m['mAP_small'])} | {fmt(m['job_minutes'], 1)} | {fmt(m['est_cost_usd'], 2)} |")

    lines = ['| Run (change from the control) | mAP | vs control | Cyclist AP | vs control | mAP small | Billable min | Est. USD |',
             '|---|---|---|---|---|---|---|---|', cells(control, f'{control.title} (control, seed {control.seed})')]
    ordered = sorted(combos, key=lambda r: (r.input_px or 0, r.seed or 0, r.key))
    shown: dict[str, Run] = {}
    for run in ordered:  # each single factor once, however many combinations use it
        for f in sorted(factors(run.changes) - {'seed'}):
            part = singles.get(frozenset({f}))
            if part is not None:
                shown.setdefault(part.key, part)
    lines += [cells(part, f"{part.title} (single factor)") for part in shown.values()]
    for run in ordered:
        lines.append(cells(run, f"{run.title}: {', '.join(f'{k} {v}' for k, v in run.changes.items())}"))
    return '\n'.join(lines)


def report_block(runs: list[Run]) -> str:
    """The generated part of reports/MODEL_BENCHMARK.md."""
    main = headline_runs(runs)
    lines = [markdown_table(main), '', '**What is not held equal across these runs:**', '']
    lines += [f'- {note}' for note in differences(main)]
    table = experiment_table(runs)
    if table:
        lines += ['', '### Single-factor YOLO experiments', '', table]
    combos = combination_table(runs)
    if combos:
        lines += ['', '### Combinations on YOLO26-small', '', combos]
    lines += ['', 'Sources: ' + ', '.join(f'`{run.source}`' for run in runs) + '.']
    return '\n'.join(lines)


def write_report(runs: list[Run], path: Path) -> None:
    """Rewrite only the generated block of the Markdown report; the text around it is kept."""
    from .report import replace_block
    replace_block(path, 'benchmark', report_block(runs), 'Model benchmark')
