"""Command line entry point: `urbanvision <command>`.

Commands that read files run anywhere. `cleanup` is the only command that can touch AWS, and it only lists
unless `--yes` is given.
"""
import argparse
import json
import sys
from pathlib import Path

from . import ROOT, benchmark, calibration, experiment_record, failure_analysis


def _benchmark(args) -> int:
    runs = benchmark.load_runs()
    if not runs:
        print('No results found.', file=sys.stderr)
        return 1
    out = Path(args.output)
    benchmark.write_json(runs, out / 'benchmark.json')
    benchmark.write_csv(runs, out / 'benchmark.csv')
    benchmark.write_report(runs, out / 'MODEL_BENCHMARK.md')
    print(benchmark.markdown_table(runs))
    print()
    for note in benchmark.differences(runs):
        print('-', note)
    print(f'\nWrote benchmark.json, benchmark.csv and the generated block of MODEL_BENCHMARK.md in {out}')
    return 0


def _verify(args) -> int:
    reference = json.loads(Path(args.reference).read_text())
    problems = benchmark.verify_reference(benchmark.load_runs(), reference)
    for problem in problems:
        print('MISMATCH', problem)
    print(f'{len(reference["runs"])} runs checked, {len(problems)} mismatches')
    return 1 if problems else 0


def _failure_analysis(args) -> int:
    path = failure_analysis.write(Path(args.output))
    print(f'Wrote {path}')
    return 0


def _box_sizes(args) -> int:
    boxes = failure_analysis.collect_boxes(Path(args.data))
    print(json.dumps(failure_analysis.box_sizes(boxes), indent=2))
    return 0


def _calibrate(args) -> int:
    data = json.loads(Path(args.predictions).read_text())
    report = {'model': data['model'], 'imgsz': data['imgsz'], **calibration.analyse(data['images'])}
    out = Path(args.output)
    out.write_text(json.dumps(report, indent=2) + '\n')
    for name, entry in report['classes'].items():
        best = entry['best_f1_on_all_data']
        loso = entry['leave_one_segment_out']
        def show(value):
            return 'n/a' if value is None else f'{value:.3f}'
        print(f"{name}: {entry['labelled_boxes']} boxes in {entry['segments_with_class']} segments; best F1 {show(best['f1'])} at "
              f"{best['threshold']:.2f} (recall {show(best['recall'])}, precision {show(best['precision'])}); "
              f"leave-one-segment-out F1 {show(loso['f1'])}")
    print(f'Wrote {out}')
    return 0


def _experiments(args) -> int:
    plans = experiment_record.load_plans()
    for plan in plans:
        problems = experiment_record.validate_plan(plan)
        flag = 'INVALID ' + '; '.join(problems) if problems else ''
        cost = f"${plan['cost_actual_usd']} actual (estimated {plan['cost_estimate_usd']:.2f})" if 'cost_actual_usd' in plan \
            else f"about ${plan['cost_estimate_usd']:.2f}"
        print(f"{plan['priority']}. {plan['name']} [{plan['status']}] {cost}  {flag}")
        if args.details:
            print(f"   question: {plan['question']}\n   change:   {plan['change']}\n   run:      {' '.join(plan['how_to_run'].split())}")
    return 1 if any(experiment_record.validate_plan(p) for p in plans) else 0


def _cleanup(args) -> int:
    from . import cleanup
    import boto3
    client = boto3.client('sagemaker')
    found = cleanup.plan(client, tuple(args.prefix))
    if found.empty():
        print('Nothing to delete under', ', '.join(args.prefix))
        return 0
    for action in cleanup.delete(client, found, confirm=args.yes):
        print(action)
    if args.yes:
        left = cleanup.verify(client, tuple(args.prefix))
        print('Still present:' if not left.empty() else 'Verified: nothing left.', *left.lines())
        return 0 if left.empty() else 1
    print('\nDry run. Add --yes to delete exactly the items above.')
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='urbanvision', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    p = commands.add_parser('benchmark', help='one table over all measured runs, plus JSON and CSV')
    p.add_argument('--output', default=str(ROOT / 'reports'))
    p.set_defaults(run=_benchmark)

    p = commands.add_parser('verify', help='check quoted numbers against the result files')
    p.add_argument('--reference', default=str(benchmark.REFERENCE))
    p.set_defaults(run=_verify)

    p = commands.add_parser('failure-analysis', help='write the cyclist analysis JSON from saved artifacts')
    p.add_argument('--output', default=str(ROOT / 'reports' / 'cyclist_analysis.json'))
    p.set_defaults(run=_failure_analysis)

    p = commands.add_parser('box-sizes', help='per-class box sizes from TFRecords (data not in the repository)')
    p.add_argument('--data', required=True, help='folder with *.tfrecord files, e.g. data/tfrecords/val')
    p.set_defaults(run=_box_sizes)

    p = commands.add_parser('calibrate', help='precision, recall and false alarms per score threshold, from exported predictions')
    p.add_argument('--predictions', required=True, help='JSON from scripts/export_predictions.py')
    p.add_argument('--output', default=str(ROOT / 'reports' / 'threshold_calibration.json'))
    p.set_defaults(run=_calibrate)

    p = commands.add_parser('experiments', help='list planned experiments (none are run by this command)')
    p.add_argument('--details', action='store_true')
    p.set_defaults(run=_experiments)

    p = commands.add_parser('cleanup', help='list, and with --yes delete, project SageMaker endpoints, configs and models')
    p.add_argument('--prefix', action='append', default=None, help='name prefix to match (default: tf2-object-detection)')
    p.add_argument('--yes', action='store_true', help='actually delete; without it this only lists')
    p.set_defaults(run=_cleanup)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == 'cleanup' and not args.prefix:
        from .cleanup import DEFAULT_PREFIXES
        args.prefix = list(DEFAULT_PREFIXES)
    return args.run(args)


if __name__ == '__main__':
    sys.exit(main())
