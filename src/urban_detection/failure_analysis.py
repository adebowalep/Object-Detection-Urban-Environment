"""Why are cyclists detected so poorly? Analyses that run on the saved artifacts, without a GPU or AWS.

Every function here reads measured files or takes arrays. Nothing is estimated from outside the data. What
cannot be computed from the files in the repository is left as a function that needs the TFRecords
(`box_sizes`) and reported as pending, not guessed.
"""
import json
import math
from pathlib import Path

import numpy as np

from . import CATEGORY_INDEX, ROOT
from .results import read_json

CLASSES = [CATEGORY_INDEX[i]['name'] for i in sorted(CATEGORY_INDEX)]
COCO_SMALL, COCO_MEDIUM = 32 ** 2, 96 ** 2  # COCO area limits in square pixels


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion. With 42 boxes the interval is wide; that is the point."""
    if total <= 0:
        raise ValueError('total must be positive')
    if not 0 <= successes <= total:
        raise ValueError('successes must be between 0 and total')
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def class_balance(stats: dict) -> dict:
    """Objects, images and shares per class and split, from reports/dataset_stats.json."""
    report = {}
    for split, values in stats.items():
        objects = values['objects_per_class']
        total = sum(objects.values())
        report[split] = {
            'images': values['images'],
            'objects': dict(objects),
            'share_of_objects': {name: objects[name] / total for name in objects},
            'images_containing': dict(values['images_containing_class']),
            'share_of_images': {name: values['images_containing_class'][name] / values['images'] for name in objects},
            'objects_per_image_containing': {name: objects[name] / values['images_containing_class'][name] for name in objects},
            'vehicle_to_cyclist_ratio': objects['vehicle'] / objects['cyclist'],
        }
    return report


def checkpoint_curve(experiment_folder: Path) -> list[dict]:
    """Per-class AP at each evaluated checkpoint of one TensorFlow run (eval_ckpt-N.json).

    Checkpoints are identified by index. The files do not record the training step of each one, so no step is
    given; the last checkpoint is the final model.
    """
    points = []
    paths = (experiment_folder / 'job_output').glob('eval_ckpt-*.json')
    for path in sorted(paths, key=lambda p: int(p.stem.split('-')[1])):
        data = json.loads(path.read_text())
        points.append({'checkpoint': int(path.stem.split('-')[1]), 'mAP': data['summary']['Precision/mAP'],
                       **{name: data['per_class'][name]['AP'] for name in data['per_class']}})
    return points


def score_recall(diagnosis: dict, class_name: str = 'cyclist') -> dict:
    """Share of labelled boxes whose best overlapping prediction scored at least each threshold.

    Built from `scripts/diagnose_class.py` output. The scores are the model's raw per-class scores before
    non-maximum suppression, so this is an upper bound on recall at that threshold. It says nothing about
    false positives: that needs labels on frames the model also fires on.
    """
    report = {}
    for split, values in diagnosis.items():
        boxes = values['ground_truth_boxes']
        entry = {'images': values['images'], 'labelled_boxes': boxes,
                 'with_overlapping_prediction': values['with_an_overlapping_prediction'],
                 'another_class_scores_higher': values['another_class_scores_higher'],
                 'median_best_score': values.get(f'median_best_{class_name}_score')}
        for key, count in values.items():
            if key.startswith(f'{class_name}_score_at_least_'):
                threshold = key.rsplit('_', 1)[1]
                entry[f'recall_at_{threshold}'] = count / boxes
                entry[f'count_at_{threshold}'] = count
        report[split] = entry
    return report


def generalisation_gap(clip: dict) -> dict:
    """Cyclist boxes found at the clip's score threshold, unseen (validation) versus trained-on frames.

    Wilson intervals are included because the validation sample is 42 boxes.
    """
    report = {}
    for split, values in clip['splits'].items():
        found, total = values['cyclist_boxes_found'], values['labelled_cyclist_boxes']
        low, high = wilson_interval(found, total)
        report[split] = {'found': found, 'labelled': total, 'rate': found / total, 'ci95': [low, high],
                         'detections_not_matching_a_label': values['cyclist_detections_not_matching_a_label']}
        if 'cyclist_boxes_found_at_0.6' in values:
            at_06 = values['cyclist_boxes_found_at_0.6']
            report[split]['found_at_0.6'] = at_06
            report[split]['ci95_at_0.6'] = list(wilson_interval(at_06, total))
    return report


def segment_concentration(clip: dict) -> dict:
    """Labelled cyclist boxes and boxes found, per driving segment (TFRecord file) and split.

    Frames of one segment are neighbours in time and show the same scene, so they are not independent samples.
    The count of segments is the honest sample size for "how many different situations were tested".
    """
    report = {}
    for split in clip['splits']:
        segments = {}
        for frame in clip['frames']:
            if frame['split'] != split:
                continue
            entry = segments.setdefault(frame['frame'].split('#')[0], {'frames': 0, 'labelled': 0, 'found': 0})
            entry['frames'] += 1
            entry['labelled'] += frame['labelled']
            entry['found'] += frame['matched']
        report[split] = {'segments': len(segments),
                         'by_segment': sorted(segments.values(), key=lambda s: -s['labelled'])}
    return report


def test_frame_detections(summary: dict) -> dict:
    """Boxes drawn per class at each score threshold on the 100 unlabelled test frames."""
    return summary['boxes_by_threshold']


def box_sizes(boxes_by_class: dict, width: int = 640, height: int = 640) -> dict:
    """Pixel-size statistics per class from normalised [ymin, xmin, ymax, xmax] boxes.

    Pure function, tested with synthetic boxes. The repository does not contain the TFRecords, so the real run
    is pending: `urbanvision box-sizes --data <tfrecord folder>`.
    """
    report = {}
    for name, boxes in boxes_by_class.items():
        array = np.asarray(boxes, dtype=float).reshape(-1, 4)
        if not len(array):
            report[name] = {'count': 0}
            continue
        heights = (array[:, 2] - array[:, 0]) * height
        widths = (array[:, 3] - array[:, 1]) * width
        areas = heights * widths
        report[name] = {
            'count': int(len(array)),
            'median_height_px': float(np.median(heights)), 'median_width_px': float(np.median(widths)),
            'median_area_px2': float(np.median(areas)),
            'share_small': float(np.mean(areas < COCO_SMALL)),
            'share_medium': float(np.mean((areas >= COCO_SMALL) & (areas < COCO_MEDIUM))),
            'share_large': float(np.mean(areas >= COCO_MEDIUM)),
            'median_aspect_h_over_w': float(np.median(heights / np.maximum(widths, 1e-9))),
        }
    return report


def collect_boxes(record_folder: Path) -> dict:
    """Group the labelled boxes of a TFRecord folder by class name."""
    from .tfrecord import parse_example, read_records
    boxes = {name: [] for name in CLASSES}
    for path in sorted(Path(record_folder).glob('*.tfrecord')):
        for record in read_records(path):
            example = parse_example(record)
            labels = [int(x) for x in example.get('image/object/class/label', [])]
            coords = np.array([example[f'image/object/bbox/{k}'] for k in ('ymin', 'xmin', 'ymax', 'xmax')]).T
            for label, box in zip(labels, coords):
                boxes[CATEGORY_INDEX[label]['name']].append(box.tolist())
    return boxes


def assemble(root: Path = ROOT) -> dict:
    """Every analysis that the saved artifacts support, in one dictionary."""
    stats = read_json(root / 'reports' / 'dataset_stats.json')
    result = {'class_balance': class_balance(stats) if stats else None}
    result['ap_by_checkpoint'] = {
        output.parent.name: checkpoint_curve(output.parent)
        for output in sorted((root / 'experiments').glob('*/job_output'))}
    result['score_recall'] = {}
    for label, name in (('efficientdet_d1', 'cyclist_diagnosis'), ('faster_rcnn_resnet50', 'cyclist_diagnosis_faster_rcnn'),
                        ('faster_rcnn_resnet50_cyclist', 'cyclist_diagnosis_oversampled')):
        data = read_json(root / 'reports' / f'{name}.json')
        if data:
            result['score_recall'][label] = score_recall(data)
    result['clip'] = {}
    for label, name in (('faster_rcnn_resnet50', 'cyclist_clip_summary'), ('yolo_best', 'yolo_cyclist_clip_summary')):
        data = read_json(root / 'outputs' / f'{name}.json')
        if data:
            result['clip'][label] = generalisation_gap(data)
            result.setdefault('segments', {})[label] = segment_concentration(data)
    detection = read_json(root / 'outputs' / 'detection_summary.json')
    result['faster_rcnn_test_frame_boxes'] = test_frame_detections(detection) if detection else None
    yolo_detection = read_json(root / 'outputs' / 'yolo_detection_summary.json')
    result['yolo_best_test_frame_boxes'] = yolo_detection.get('boxes_by_threshold') if yolo_detection else None
    result['box_sizes'] = 'pending: needs the TFRecords (urbanvision box-sizes --data <folder>)'
    return result


def write(path: Path | None = None) -> Path:
    path = path or ROOT / 'reports' / 'cyclist_analysis.json'
    path.write_text(json.dumps(assemble(), indent=2) + '\n')
    return path

