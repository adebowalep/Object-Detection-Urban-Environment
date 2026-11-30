"""Build experiments/<name>/results.json from the downloaded outputs of a training job."""
from pathlib import Path

from . import FIGURES, ROOT
from .aws import download_job_outputs
from .pipeline import summarize
from .results import now, read_json, write_json


def read_scalars(log_dir: Path) -> dict:
    """{'train': {tag: [[step, value]]}, 'eval': {...}} from TensorBoard event files."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from tensorboard.util import tensor_util

    scalars = {'train': {}, 'eval': {}}
    for event_file in sorted(log_dir.rglob('*tfevents*')):
        split = 'eval' if 'eval' in event_file.relative_to(log_dir).parts[:-1] else 'train'
        accumulator = EventAccumulator(str(event_file), size_guidance={'tensors': 0, 'scalars': 0})
        accumulator.Reload()
        tags = accumulator.Tags()
        for tag in tags.get('tensors', []):
            for event in accumulator.Tensors(tag):
                value = tensor_util.make_ndarray(event.tensor_proto)
                if value.shape == () and value.dtype.kind in 'fi':
                    scalars[split].setdefault(tag, {})[event.step] = float(value)
        for tag in tags.get('scalars', []):
            for event in accumulator.Scalars(tag):
                scalars[split].setdefault(tag, {})[event.step] = float(event.value)
    return {split: {tag: sorted(map(list, points.items())) for tag, points in data.items()}
            for split, data in scalars.items()}


def build_results(experiment: str, scalars: dict) -> dict:
    folder = ROOT / 'experiments' / experiment
    output = folder / 'job_output'
    final_eval = read_json(output / 'eval_final.json')
    if final_eval is None:
        raise RuntimeError(
            'eval_final.json is missing: the final evaluation failed. Read the CloudWatch log of the job.')
    config_file = output / 'pipeline.config'
    results = {
        'experiment': experiment,
        'collected': now(),
        'job': read_json(folder / 'job.json'),
        'config': summarize(config_file.read_text()),
        'metric_definition': 'COCO detection metrics; mAP is averaged over IoU 0.50:0.95',
        'final_eval': final_eval,
        'latency': read_json(output / 'latency.json'),
        'scalars': scalars,
    }
    write_json(folder / 'results.json', results)
    return results


def plot_curves(results: dict):
    import matplotlib.pyplot as plt
    scalars, name = results['scalars'], results['experiment']
    FIGURES.mkdir(parents=True, exist_ok=True)
    panels = [
        ('Total loss', [('train', 'Loss/total_loss'), ('eval', 'Loss/total_loss')]),
        ('Loss components', [(s, t) for s in ('train', 'eval') for t in sorted(scalars[s])
                             if t.startswith('Loss/') and t != 'Loss/total_loss' and 'regularization' not in t]),
        ('Validation mAP', [('eval', 'DetectionBoxes_Precision/mAP'),
                            ('eval', 'DetectionBoxes_Precision/mAP@.50IOU')]),
        ('Learning rate', [('train', 'learning_rate')]),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    for axis, (title, series) in zip(axes.flat, panels):
        for split, tag in series:
            points = scalars[split].get(tag)
            if points:
                steps, values = zip(*points)
                label = f"{split} {tag.split('/', 1)[-1]}"
                axis.plot(steps, values, label=label, marker='o' if split == 'eval' else None)
        axis.set_title(title)
        axis.set_xlabel('training step')
        axis.grid(alpha=0.3)
        if axis.lines:
            axis.legend(fontsize=7)
        else:
            axis.text(0.5, 0.5, 'not logged', ha='center', transform=axis.transAxes)
    figure.suptitle(f"{name} - job {results['job']['job_name']}")
    figure.tight_layout()
    path = FIGURES / f'{name}_training_curves.png'
    figure.savefig(path, dpi=130)
    return figure


def collect(experiment: str, job_name: str) -> dict:
    """Download, parse, save and plot everything for one finished training job."""
    log_dir = download_job_outputs(job_name, experiment)
    results = build_results(experiment, read_scalars(log_dir))
    plot_curves(results)
    return results
