#!/usr/bin/env python3
"""Why does a class score zero AP? Compare the exported model's raw scores with that class's
ground-truth boxes. Needs TensorFlow; runs on a CPU, with no training job and no endpoint.

    python scripts/diagnose_class.py --model backups/efficientdet_d1_model.tar.gz
"""
import argparse
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from urban_detection import CATEGORY_INDEX
from urban_detection.tfrecord import parse_example, read_records

NUM_CLASSES = 4  # ids 1, 2 and 4 are used
THRESHOLDS = (0.05, 0.3, 0.6)


def iou(box, boxes):
    """IoU of one [ymin, xmin, ymax, xmax] box with many."""
    top_left = np.maximum(box[:2], boxes[:, :2])
    bottom_right = np.minimum(box[2:], boxes[:, 2:])
    overlap = np.prod(np.clip(bottom_right - top_left, 0, None), axis=1)
    areas = np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0, None), axis=1)
    return overlap / np.maximum(areas + np.prod(box[2:] - box[:2]) - overlap, 1e-9)


def score_column(scores, class_id: int):
    """Raw scores have one column per class, sometimes preceded by a background column."""
    offset = {NUM_CLASSES: -1, NUM_CLASSES + 1: 0}[scores.shape[1]]
    return scores[:, class_id + offset]


def inspect(truth_boxes, truth_labels, raw_boxes, raw_scores, class_id: int, min_iou=0.5):
    """For each ground-truth box of the class: the best raw score of every class among the
    predicted boxes that overlap it. None means no predicted box overlaps it."""
    rows = []
    for box, label in zip(truth_boxes, truth_labels):
        if label != class_id:
            continue
        near = iou(box, raw_boxes) >= min_iou
        rows.append({c['name']: float(score_column(raw_scores, i)[near].max()) if near.any() else None
                     for i, c in CATEGORY_INDEX.items()})
    return rows


def summarise(rows, class_id: int) -> dict:
    name = CATEGORY_INDEX[class_id]['name']
    scores = np.array([r[name] for r in rows if r[name] is not None])
    covered = [r for r in rows if r[name] is not None]
    return {
        'ground_truth_boxes': len(rows),
        'with_an_overlapping_prediction': len(covered),
        f'median_best_{name}_score': float(np.median(scores)) if scores.size else None,
        f'max_best_{name}_score': float(scores.max()) if scores.size else None,
        **{f'{name}_score_at_least_{t}': int((scores >= t).sum()) for t in THRESHOLDS},
        'another_class_scores_higher': sum(max(r, key=r.get) != name for r in covered),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='model.tar.gz or an extracted SavedModel folder')
    parser.add_argument('--data', default=str(ROOT / 'data/tfrecords'))
    parser.add_argument('--class_id', type=int, default=4, choices=sorted(CATEGORY_INDEX))
    parser.add_argument('--output', help='default: reports/<class>_diagnosis.json')
    args = parser.parse_args()

    import tensorflow as tf
    model = Path(args.model)
    if model.is_file():
        folder = Path(tempfile.mkdtemp())
        with tarfile.open(model) as tar:
            for member in tar.getmembers():
                if member.isfile() and '..' not in Path(member.name).parts:
                    tar.extract(member, folder)
        model = folder / '1'
    detect = tf.saved_model.load(str(model)).signatures['serving_default']

    report = {}
    for split in ('val', 'train'):
        files = sorted(Path(args.data, split).glob('*.tfrecord'))
        if not files:
            raise SystemExit(f'No records in {Path(args.data, split)}: run the dataset notebook first.')
        rows, images = [], 0
        for path in files:
            for record in read_records(path):
                example = parse_example(record)
                labels = [int(x) for x in example.get('image/object/class/label', [])]
                if args.class_id not in labels:
                    continue
                boxes = np.array([example[f'image/object/bbox/{k}']
                                  for k in ('ymin', 'xmin', 'ymax', 'xmax')]).T
                image = tf.io.decode_image(example['image/encoded'][0], channels=3, expand_animations=False)
                out = detect(input_tensor=image[None])
                rows += inspect(boxes, labels, out['raw_detection_boxes'][0].numpy(),
                                out['raw_detection_scores'][0].numpy(), args.class_id)
                images += 1
                if images % 20 == 0:
                    print(f'{split}: {images} images', flush=True)
        report[split] = {'images': images, **summarise(rows, args.class_id)}
    name = CATEGORY_INDEX[args.class_id]['name']
    target = Path(args.output) if args.output else ROOT / 'reports' / f'{name}_diagnosis.json'
    target.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print(f'Saved {target}')


if __name__ == '__main__':
    main()
