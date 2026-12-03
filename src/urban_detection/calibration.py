"""Score thresholds: what a threshold costs in false alarms and gains in found objects.

Works on saved per-image predictions and ground truth (see scripts/export_predictions.py), so it needs no model, no
GPU and no AWS. Boxes are normalised [ymin, xmin, ymax, xmax]. A prediction is a true positive when it overlaps a
not yet matched box of the same class with IoU 0.5 or more, most confident first, as in `cyclist_clip.match`.

Scores come from one model and are not calibrated probabilities, and scores of different models must not be compared
threshold against threshold.
"""
import numpy as np

from . import CATEGORY_INDEX
from .cyclist_clip import iou

CLASS_IDS = sorted(CATEGORY_INDEX)
DEFAULT_THRESHOLDS = (0.1, 0.25, 0.4, 0.6)


def match_image(truth_boxes, truth_labels, pred_boxes, pred_labels, pred_scores, class_id: int, min_iou: float = 0.5):
    """Scores and true-positive flags of this image's predictions of one class, and its number of labelled boxes."""
    truth = [b for b, label in zip(truth_boxes, truth_labels) if label == class_id]
    order = sorted((i for i, label in enumerate(pred_labels) if label == class_id), key=lambda i: -pred_scores[i])
    free = list(range(len(truth)))
    scores, hits = [], []
    for i in order:
        best, which = max(((iou(pred_boxes[i], truth[j]), j) for j in free), default=(0.0, None))
        hit = which is not None and best >= min_iou
        if hit:
            free.remove(which)
        scores.append(float(pred_scores[i]))
        hits.append(bool(hit))
    return np.array(scores), np.array(hits, dtype=bool), len(truth)


def collect(images: list, class_id: int) -> dict:
    """Pool the matches of many images: all scores, hit flags, the labelled boxes, and the image count."""
    scores, hits, labelled = [], [], 0
    for image in images:
        s, h, n = match_image(image['truth_boxes'], image['truth_labels'], image['boxes'], image['labels'],
                              image['scores'], class_id)
        scores.append(s)
        hits.append(h)
        labelled += n
    return {'scores': np.concatenate(scores) if scores else np.array([]),
            'hits': np.concatenate(hits) if hits else np.array([], dtype=bool),
            'labelled': labelled, 'images': len(images)}


def at_threshold(pool: dict, threshold: float) -> dict:
    """Precision, recall, F1 and false alarms per image when only scores of `threshold` or more are kept."""
    keep = pool['scores'] >= threshold
    tp = int(pool['hits'][keep].sum())
    fp = int(keep.sum()) - tp
    fn = pool['labelled'] - tp
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / pool['labelled'] if pool['labelled'] else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {'threshold': threshold, 'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall, 'f1': f1,
            'false_alarms_per_image': fp / pool['images'] if pool['images'] else None}


def best_f1_threshold(pool: dict, grid=None) -> float:
    """Threshold with the highest F1 on this pool; ties go to the higher threshold."""
    grid = np.round(np.arange(0.05, 0.951, 0.05), 2) if grid is None else grid
    best, choice = -1.0, float(grid[-1])
    for t in grid:
        f1 = at_threshold(pool, float(t))['f1'] or 0.0
        if f1 >= best:
            best, choice = f1, float(t)
    return choice


def leave_one_segment_out(images: list, class_id: int, grid=None) -> dict:
    """Choose the best-F1 threshold on all other segments, then score the held-out one; pool the held-out results.

    This is the honest version of "tune the threshold": the segment being scored never took part in choosing it.
    Segments that hold no labelled box of the class are scored too, so their false alarms count.
    """
    segments = sorted({image['segment'] for image in images})
    pooled = {'tp': 0, 'fp': 0, 'fn': 0}
    chosen = {}
    for held in segments:
        rest = collect([i for i in images if i['segment'] != held], class_id)
        threshold = best_f1_threshold(rest, grid)
        chosen[held] = threshold
        result = at_threshold(collect([i for i in images if i['segment'] == held], class_id), threshold)
        for key in pooled:
            pooled[key] += result[key]
    tp, fp, fn = pooled['tp'], pooled['fp'], pooled['fn']
    return {'thresholds_by_held_out_segment': chosen, **pooled,
            'precision': tp / (tp + fp) if tp + fp else None, 'recall': tp / (tp + fn) if tp + fn else None,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def analyse(images: list, thresholds=DEFAULT_THRESHOLDS) -> dict:
    """The whole report for a list of images: per class, fixed thresholds, the best threshold and leave-one-segment-out."""
    report = {'images': len(images), 'segments': len({i['segment'] for i in images}), 'classes': {}}
    for class_id in CLASS_IDS:
        name = CATEGORY_INDEX[class_id]['name']
        pool = collect(images, class_id)
        best = best_f1_threshold(pool)
        report['classes'][name] = {
            'labelled_boxes': pool['labelled'],
            'images_with_class': sum(class_id in i['truth_labels'] for i in images),
            'segments_with_class': len({i['segment'] for i in images if class_id in i['truth_labels']}),
            'fixed_thresholds': [at_threshold(pool, t) for t in thresholds],
            'best_f1_on_all_data': at_threshold(pool, best),
            'leave_one_segment_out': leave_one_segment_out(images, class_id),
        }
    return report
