"""Generate the reports from the files the experiments actually produced."""
from . import OUTPUTS, ROOT
from .pipeline import summarize
from .results import (PRICE_PER_HOUR, SELECTION_TIE_MARGIN, load_experiments, markdown_table, now,
                      read_json, row, select_best, write_json)

REPORTS = ROOT / 'reports'
DEFINITIONS = """**Definitions.** COCO detection metrics on the validation set. mAP@[.50:.95] averages AP over
IoU thresholds 0.50 to 0.95 and over classes; AP@.50 and AP@.75 use one threshold. Small / medium /
large are COCO area ranges (under 32², 32² to 96², over 96² pixels). Total loss includes
regularization and is **not comparable across architectures**. Latency is a batch-1 forward pass on
the training instance. "unavailable" means the job did not report the value."""


def replace_block(path, name: str, content: str, title: str):
    """Rewrite only the generated block of a Markdown file; keep hand-written text."""
    start, end = f'<!-- {name}:start -->', f'<!-- {name}:end -->'
    block = f'{start}\n{content}\n{end}'
    text = path.read_text() if path.exists() else f'# {title}\n\n{block}\n'
    if start in text and end in text:
        text = text[:text.index(start)] + block + text[text.index(end) + len(end):]
    else:
        text = text.rstrip() + '\n\n' + block + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def configuration_table(experiments) -> str:
    configs = [summarize((e['folder'] / 'pipeline.config').read_text()) for e in experiments]
    lines = ['| Setting | ' + ' | '.join(e['title'] for e in experiments) + ' |',
             '|---|' + '---|' * len(experiments)]
    for key in ('meta_architecture', 'feature_extractor', 'num_classes', 'batch_size', 'num_steps',
                'optimizer', 'lr_schedule', 'learning_rate_base', 'warmup_steps', 'augmentations'):
        cells = [', '.join(c[key]) if isinstance(c[key], list) else str(c[key]) for c in configs]
        lines.append(f'| {key} | ' + ' | '.join(cells) + ' |')
    lines.append('| pretrained checkpoint | ' + ' | '.join(f"[download]({e['checkpoint_url']})" for e in experiments) + ' |')
    return '\n'.join(lines)


def job_table(experiments) -> str:
    lines = ['| Experiment | Job name | Status | Start | End | Billable s | Model artifact |', '|---' * 7 + '|']
    for e in experiments:
        j = e['job']
        if j:
            lines.append(f"| {e['title']} | {j['job_name']} | {j['status']} | {j['training_start']} | "
                         f"{j['training_end']} | {j['billable_seconds']} | `{j['model_artifact']}` |")
        else:
            lines.append(f"| {e['title']} | not run | | | | | |")
    return '\n'.join(lines)


def plot_comparison(experiments):
    import matplotlib.pyplot as plt
    done = [e for e in experiments if e['results']]
    rows = [row(e['results']) for e in done]
    keys = ['mAP', 'AP50', 'AP_vehicle', 'AP_pedestrian', 'AP_cyclist']
    figure, (left, right) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={'width_ratios': [3, 2]})
    for i, (e, r) in enumerate(zip(done, rows)):
        positions = [k + i * 0.8 / len(done) for k in range(len(keys))]
        left.bar(positions, [r.get(k) or 0 for k in keys], width=0.8 / len(done), label=e['title'])
        if r.get('latency_ms') is not None and r.get('mAP') is not None:
            right.scatter(r['latency_ms'], r['mAP'])
            right.annotate(e['name'], (r['latency_ms'], r['mAP']), fontsize=8)
    left.set_xticks([k + 0.4 - 0.4 / len(done) for k in range(len(keys))], keys)
    left.set_title('Validation AP')
    left.legend(fontsize=8)
    right.set_xlabel('latency p50 (ms)')
    right.set_ylabel('mAP@[.50:.95]')
    right.set_title('Accuracy against latency')
    figure.tight_layout()
    (REPORTS / 'figures').mkdir(parents=True, exist_ok=True)
    figure.savefig(REPORTS / 'figures' / 'model_comparison.png', dpi=130)
    plt.close(figure)


def cost_report(experiments) -> str:
    lines = ['Rates are approximate us-east-1 on-demand prices; check the AWS pricing page. '
             'These are **estimates from billable time, not charges read from AWS**. Record the real '
             'figure from Cost Explorer or the Udacity budget below.', '',
             '| Item | Instance | Hours | Estimated USD |', '|---|---|---|---|']
    total = 0.0
    for e in experiments:
        j = e['job']
        if j and j.get('billable_seconds'):
            hours = j['billable_seconds'] / 3600
            price = PRICE_PER_HOUR.get(j['instance_type'])
            cost = hours * price if price else None
            total += cost or 0
            lines.append(f"| training {e['name']} (latest job only) | {j['instance_type']} | {hours:.2f} | "
                         f"{'unknown rate' if cost is None else f'{cost:.2f}'} |")
    for path in sorted((ROOT / '3_extensions/yolo/results').glob('*/job.json')):
        j = read_json(path)
        hours = j['billable_seconds'] / 3600
        cost = hours * PRICE_PER_HOUR[j['instance_type']]
        total += cost
        lines.append(f"| training yolo {path.parent.name} | {j['instance_type']} | {hours:.2f} | {cost:.2f} |")
    for file in ('deployment_record.json', 'cyclist_deployment_record.json'):
        record = read_json(OUTPUTS / file)
        if not (record and record.get('deleted')):
            continue
        from datetime import datetime
        hours = (datetime.fromisoformat(record['deleted']) - datetime.fromisoformat(record['created'])).total_seconds() / 3600
        # "created" is written once the endpoint is InService; add the creation time.
        hours += record.get('minutes_to_in_service', 0) / 60
        cost = hours * PRICE_PER_HOUR[record['instance_type']]
        total += cost
        lines.append(f"| endpoint {record['endpoint_name']} | {record['instance_type']} | {hours:.2f} | {cost:.2f} |")
    lines += [f'| **Total of the items above** | | | **{total:.2f}** |', '',
              'Not included: notebook instance hours, failed or repeated jobs, S3 and ECR storage.']
    return '\n'.join(lines)


def build_reports():
    every = load_experiments()
    # Follow-up runs on altered training data are reported separately and never compete for selection.
    experiments = [e for e in every if not (e['folder'] / 'oversampling.json').exists()]
    replace_block(REPORTS / 'EXPERIMENT_SUMMARY.md', 'generated',
                  f'## Configurations\n\n{configuration_table(experiments)}\n\n## Training jobs\n\n{job_table(experiments)}',
                  'Experiment summary')
    done = [e for e in experiments if e['results']]
    if not done:
        print('No results.json yet: only the configuration summary was written.')
        return
    table = markdown_table(experiments)
    replace_block(REPORTS / 'MODEL_COMPARISON.md', 'generated',
                  f'Generated {now()} from `experiments/*/results.json`.\n\n{table}\n\n{DEFINITIONS}\n\n'
                  '![comparison](figures/model_comparison.png)', 'Model comparison')
    plot_comparison(experiments)
    replace_block(REPORTS / 'AWS_COST_REPORT.md', 'generated', cost_report(every), 'AWS cost report')
    replace_block(ROOT / 'README.md', 'results', f'{table}\n\n{DEFINITIONS}', 'Results')
    rows = {e['name']: row(e['results']) for e in done}
    if len(done) < len(experiments):
        print(f'{len(done)}/{len(experiments)} experiments have results: no model is selected yet.')
        return
    name, reason = select_best(rows)
    chosen = next(e for e in done if e['name'] == name)
    artifact = chosen['results']['job']['model_artifact']
    write_json(ROOT / 'experiments' / 'selected_model.json',
               {'name': name, 'reason': reason, 'model_artifact': artifact, 'selected': now()})
    replace_block(REPORTS / 'MODEL_SELECTION.md', 'generated',
                  f'**Rule (fixed before training):** highest mAP@[.50:.95]; models within '
                  f'{SELECTION_TIE_MARGIN} of it count as tied and the lowest latency wins.\n\n'
                  f'**Selected: {chosen["title"]}** - {reason}.\n\nArtifact: `{artifact}`\n\n{table}',
                  'Model selection')
    print(f'Selected {name}: {reason}')
