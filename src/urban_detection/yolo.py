"""YOLO extension: convert the TFRecords to YOLO labels and score predictions with COCO metrics."""
from pathlib import Path

import numpy as np

from . import CATEGORY_INDEX
from .tfrecord import parse_example, read_records

CLASS_IDS = sorted(CATEGORY_INDEX)          # dataset ids [1, 2, 4]
YOLO_INDEX = {c: i for i, c in enumerate(CLASS_IDS)}  # YOLO needs 0, 1, 2
SUMMARY_KEYS = [                            # order of pycocotools' COCOeval.stats; names as in the TF API
    'Precision/mAP', 'Precision/mAP@.50IOU', 'Precision/mAP@.75IOU', 'Precision/mAP (small)',
    'Precision/mAP (medium)', 'Precision/mAP (large)', 'Recall/AR@1', 'Recall/AR@10', 'Recall/AR@100',
    'Recall/AR@100 (small)', 'Recall/AR@100 (medium)', 'Recall/AR@100 (large)']


def image_suffix(data: bytes) -> str:
    if data.startswith(b'\xff\xd8'):
        return '.jpg'
    if data.startswith(b'\x89PNG'):
        return '.png'
    raise ValueError('Image is neither JPEG nor PNG')


def read_frame(record: bytes) -> dict:
    """Encoded image, size, normalized [ymin, xmin, ymax, xmax] boxes and class ids."""
    ex = parse_example(record)
    boxes = np.array([ex.get(f'image/object/bbox/{k}', []) for k in ('ymin', 'xmin', 'ymax', 'xmax')]).T
    boxes = np.clip(boxes.reshape(-1, 4), 0.0, 1.0)
    return {'image': ex['image/encoded'][0], 'width': ex['image/width'][0], 'height': ex['image/height'][0],
            'boxes': boxes, 'labels': [int(x) for x in ex.get('image/object/class/label', [])],
            'area': ex.get('image/object/area', []), 'is_crowd': ex.get('image/object/is_crowd', [])}


def label_lines(boxes, labels) -> list:
    """YOLO label rows: class cx cy w h, all normalized."""
    lines = []
    for (ymin, xmin, ymax, xmax), label in zip(boxes, labels):
        lines.append(f'{YOLO_INDEX[label]} {(xmin + xmax) / 2:.6f} {(ymin + ymax) / 2:.6f} '
                     f'{xmax - xmin:.6f} {ymax - ymin:.6f}')
    return lines


def convert_split(record_dir: Path, destination: Path, split: str) -> list:
    """Write images/<split> and labels/<split>. Returns one frame dict per image, in order."""
    images, labels = destination / 'images' / split, destination / 'labels' / split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    frames = []
    for path in sorted(Path(record_dir).glob('*.tfrecord')):
        for record in read_records(path):
            frame = read_frame(record)
            name = f'{split}_{len(frames):06d}'
            frame['path'] = images / (name + image_suffix(frame['image']))
            frame['path'].write_bytes(frame.pop('image'))
            (labels / f'{name}.txt').write_text('\n'.join(label_lines(frame['boxes'], frame['labels'])))
            frames.append(frame)
    if not frames:
        raise ValueError(f'No records in {record_dir}')
    return frames


def oversample(frames: list, class_id: int, extra_copies: int) -> dict:
    """Write `extra_copies` more copies of every frame that has the class, next to the originals.

    Same idea as the Faster R-CNN experiment (src/urban_detection/oversample.py): the class's images are repeated, no
    pixel or label is changed. Returns the images before and after and the class's share of images.
    """
    if extra_copies < 0:
        raise ValueError('extra_copies must be zero or more')
    selected = [f for f in frames if class_id in f['labels']]
    for frame in selected:
        image = Path(frame['path'])
        label = image.parents[2] / 'labels' / image.parent.name / (image.stem + '.txt')
        for copy in range(1, extra_copies + 1):
            (image.parent / f'{image.stem}_dup{copy}{image.suffix}').write_bytes(image.read_bytes())
            (label.parent / f'{image.stem}_dup{copy}.txt').write_text(label.read_text())
    total = len(frames) + len(selected) * extra_copies
    return {'original_images': len(frames), 'images_with_class': len(selected), 'extra_images': len(selected) * extra_copies,
            'share_before': len(selected) / len(frames), 'share_after': len(selected) * (1 + extra_copies) / total,
            'extra_copies': extra_copies, 'class_id': class_id}


def data_yaml(destination: Path) -> str:
    names = '\n'.join(f"  {YOLO_INDEX[c]}: {CATEGORY_INDEX[c]['name']}" for c in CLASS_IDS)
    return f'path: {destination}\ntrain: images/train\nval: images/val\nnames:\n{names}\n'


def coco_ground_truth(frames: list) -> dict:
    """Boxes in pixels. As in the TF evaluation, a recorded area or crowd flag wins when present."""
    images, annotations = [], []
    for image_id, frame in enumerate(frames, 1):
        width, height = frame['width'], frame['height']
        images.append({'id': image_id, 'width': width, 'height': height})
        for i, ((ymin, xmin, ymax, xmax), label) in enumerate(zip(frame['boxes'], frame['labels'])):
            w, h = float((xmax - xmin) * width), float((ymax - ymin) * height)
            area = frame['area'][i] if i < len(frame['area']) and frame['area'][i] > 0 else w * h
            annotations.append({
                'id': len(annotations) + 1, 'image_id': image_id, 'category_id': label,
                'bbox': [float(xmin * width), float(ymin * height), w, h], 'area': float(area),
                'iscrowd': int(frame['is_crowd'][i]) if i < len(frame['is_crowd']) else 0})
    categories = [{'id': c, 'name': CATEGORY_INDEX[c]['name']} for c in CLASS_IDS]
    return {'images': images, 'annotations': annotations, 'categories': categories}


def coco_detections(image_id: int, xyxy, scores, classes) -> list:
    """Predictions of one image (pixel xyxy, YOLO class indices) in COCO result format."""
    return [{'image_id': image_id, 'category_id': CLASS_IDS[int(c)], 'score': float(s),
             'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]}
            for (x1, y1, x2, y2), s, c in zip(xyxy, scores, classes)]


def _mean_valid(values):
    valid = values[values > -1]
    return float(valid.mean()) if valid.size else None


def evaluate(ground_truth: dict, detections: list) -> dict:
    """COCO bbox metrics in the same structure as the TF jobs' eval_final.json."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if not detections:
        raise ValueError('The model returned no detections at all')
    truth = COCO()
    truth.dataset = ground_truth
    truth.createIndex()
    evaluator = COCOeval(truth, truth.loadRes(detections), 'bbox')
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    precision = evaluator.eval['precision']  # [IoU, recall, category, area, max detections]
    thresholds = evaluator.params.iouThrs
    per_class = {}
    for k, category in enumerate(evaluator.params.catIds):
        per_class[CATEGORY_INDEX[category]['name']] = {
            'AP': _mean_valid(precision[:, :, k, 0, -1]),
            'AP50': _mean_valid(precision[int(np.argmin(np.abs(thresholds - 0.5))), :, k, 0, -1]),
            'AP75': _mean_valid(precision[int(np.argmin(np.abs(thresholds - 0.75))), :, k, 0, -1])}
    return {'summary': dict(zip(SUMMARY_KEYS, map(float, evaluator.stats))), 'per_class': per_class}
