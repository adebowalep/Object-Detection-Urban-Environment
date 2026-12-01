#!/usr/bin/env python3
"""Audit the rubric against files that only a real run can produce."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from urban_detection import OUTPUTS, ROOT
from urban_detection.pipeline import validate
from urban_detection.report import replace_block
from urban_detection.results import load_experiments, now, read_json, row

NOTEBOOKS = {'efficientdet_d1': '1_train_model.ipynb',
             'ssd_mobilenet_v2_fpnlite': '1b_train_ssd_mobilenet_v2.ipynb',
             'faster_rcnn_resnet50': '1c_train_faster_rcnn_resnet50.ipynb'}


def executed(path: Path) -> bool:
    """True if every non-empty code cell has been run and none ended in an error."""
    cells = [c for c in json.loads(path.read_text())['cells'] if c['cell_type'] == 'code' and ''.join(c['source']).strip()]
    return bool(cells) and all(c['execution_count'] for c in cells) and not any(
        o['output_type'] == 'error' for c in cells for o in c['outputs'])


def main():
    experiments = load_experiments()
    others = [e for e in experiments if not e['baseline']]
    trained = [e for e in others if e['results'] and e['job'] and e['job']['status'] == 'Completed']
    writeup = (ROOT / '1_model_training' / '1_train_model.ipynb').read_text()
    summary = read_json(OUTPUTS / 'detection_summary.json') or {}
    seen = summary.get('frames_with_class_at_drawn_threshold', {})
    videos = read_json(OUTPUTS / 'video_check.json')
    deployment = read_json(OUTPUTS / 'deployment_record.json') or {}

    clip = read_json(OUTPUTS / 'cyclist_clip_summary.json') or {}

    checks = [
        ('A1 two non-EfficientNet models trained', len(trained) >= 2, 'experiments/*/job.json, results.json'),
        ('A2 pipeline.config for every model is consistent',
         all(not validate((e['folder'] / 'pipeline.config').read_text(), 2000) for e in experiments),
         'experiments/*/pipeline.config (static check)'),
        ('A2 every training notebook executed',
         all(executed(ROOT / '1_model_training' / n) for n in NOTEBOOKS.values()), '1_model_training/*.ipynb'),
        ('B mAP measured for all models',
         all(row(e['results']).get('mAP') is not None for e in experiments), 'reports/MODEL_COMPARISON.md'),
        ('B write-up completed (no "To be written" left)', 'To be written' not in writeup, '1_train_model.ipynb'),
        ('B model selected', (ROOT / 'experiments' / 'selected_model.json').exists(), 'reports/MODEL_SELECTION.md'),
        ('C deployment reached InService', deployment.get('status') == 'InService', 'outputs/deployment_record.json'),
        ('C deployment notebook executed', executed(ROOT / '2_run_inference' / '2_deploy_model.ipynb'), '2_deploy_model.ipynb'),
        ('C video generated and decodable', bool(videos) and (OUTPUTS / 'output.avi').exists(), 'outputs/output.avi'),
        *[(f'C {name} detections drawn', seen.get(name, {}).get('count', 0) > 0, 'outputs/detection_summary.json')
          for name in ('vehicle', 'pedestrian', 'cyclist')],
        ('C cyclist found in the supplementary clip',
         any(s.get('cyclist_boxes_found', 0) > 0 for s in clip.get('splits', {}).values())
         and (OUTPUTS / 'cyclist_clip.avi').exists(), 'outputs/cyclist_clip_summary.json'),
        ('Cleanup: endpoint deleted', bool(deployment.get('deleted')), 'outputs/deployment_record.json'),
    ]
    lines = [f'Automated audit, {now()}. A static check shows PASS without any cloud run; every other '
             'PASS needs files produced by execution. Watch the video and read the write-up yourself.', '',
             '| Check | Status | Evidence |', '|---|---|---|']
    lines += [f"| {name} | {'PASS' if ok else 'NOT TESTED / INCOMPLETE'} | {where} |" for name, ok, where in checks]
    replace_block(ROOT / 'RUBRIC_COMPLIANCE.md', 'audit', '\n'.join(lines), 'Rubric compliance')
    print('\n'.join(lines))
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == '__main__':
    sys.exit(main())
