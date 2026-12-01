"""A supplementary clip made from labelled dataset frames that contain a given class.

The 100 test frames hold no clear cyclist, so this clip shows the deployed model on
dataset frames that do. Every validation frame is shown, found or not. A training frame
is shown only if the model found the class in it, and the model saw it during training,
so the clip is an illustration and not a measure of accuracy.
"""
import numpy as np

from . import CATEGORY_INDEX
from .tfrecord import parse_example, read_records

BANNERS = {
    'val': 'VALIDATION frame (not trained on) - all frames with a labelled {name}',
    'train': 'TRAINING frame (seen in training) - selected: {name} found',
}


def labelled_frames(files, class_id: int):
    """Yield (name, encoded image, class boxes) for every record that has the class.

    Boxes are [ymin, xmin, ymax, xmax], normalised like the endpoint's boxes.
    """
    for path in sorted(files):
        for index, record in enumerate(read_records(path)):
            example = parse_example(record)
            labels = np.array(example.get('image/object/class/label', []), dtype=int)
            if class_id not in labels:
                continue
            boxes = np.array([example[f'image/object/bbox/{k}']
                              for k in ('ymin', 'xmin', 'ymax', 'xmax')], dtype=np.float32).T
            yield f'{path.name}#{index}', example['image/encoded'][0], boxes[labels == class_id]


def iou(box, other) -> float:
    height = max(0.0, min(box[2], other[2]) - max(box[0], other[0]))
    width = max(0.0, min(box[3], other[3]) - max(box[1], other[1]))
    overlap = height * width
    union = ((box[2] - box[0]) * (box[3] - box[1])
             + (other[2] - other[0]) * (other[3] - other[1]) - overlap)
    return float(overlap / union) if union > 0 else 0.0


def match(truth, boxes, classes, scores, class_id: int, threshold: float, min_iou: float = 0.5) -> dict:
    """Pair drawn detections of the class with its labelled boxes, most confident first.

    A detection is drawn when its score is above the threshold, as in the video.
    """
    drawn = sorted((i for i in range(len(scores)) if classes[i] == class_id and scores[i] > threshold),
                   key=lambda i: -scores[i])
    free = list(range(len(truth)))
    matched = 0
    for i in drawn:
        overlaps = [(iou(boxes[i], truth[j]), j) for j in free]
        best, j = max(overlaps, default=(0.0, None))
        if best >= min_iou:
            free.remove(j)
            matched += 1
    return {'labelled': len(truth), 'drawn': len(drawn), 'matched': matched,
            'unmatched': len(drawn) - matched}


def shown(split: str, result: dict) -> bool:
    """Validation frames are always shown; training frames only with a correct detection."""
    return split == 'val' or result['matched'] > 0


def summarise(results, class_id: int) -> dict:
    """Totals per split over every frame that was sent to the model, shown or not."""
    name = CATEGORY_INDEX[class_id]['name']
    report = {}
    for split in BANNERS:
        rows = [r for r in results if r['split'] == split]
        report[split] = {
            'frames_with_labelled_class': len(rows),
            'frames_shown': sum(shown(split, r) for r in rows),
            f'labelled_{name}_boxes': sum(r['labelled'] for r in rows),
            f'{name}_boxes_found': sum(r['matched'] for r in rows),
            f'{name}_detections_not_matching_a_label': sum(r['unmatched'] for r in rows),
        }
    return report


def add_banner(image: np.ndarray, split: str, class_id: int) -> np.ndarray:
    """Write the frame's origin across the top, so the clip cannot be mistaken for test footage."""
    import cv2
    text = BANNERS[split].format(name=CATEGORY_INDEX[class_id]['name'])
    image = np.ascontiguousarray(image.copy())
    width = image.shape[1]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = (width - 16) / cv2.getTextSize(text, font, 1.0, 1)[0][0]
    scale = min(scale, 0.8)
    height = int(40 * max(scale, 0.5))
    image[:height] = (0, 0, 0)
    cv2.putText(image, text, (8, int(height * 0.7)), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return image
