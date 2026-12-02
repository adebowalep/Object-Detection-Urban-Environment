"""Exploratory analysis of the TFRecord dataset."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import CATEGORY_INDEX
from .tfrecord import parse_example, read_records

COLORS = {1: (0, 80, 255), 2: (0, 220, 0), 4: (255, 160, 0)}
DARK_THRESHOLD = 60  # mean grey level 0-255; a rough proxy for night scenes


def download_split(bucket: str, prefix: str, destination: Path) -> list:
    import boto3
    s3 = boto3.client('s3')
    destination.mkdir(parents=True, exist_ok=True)
    files = []
    for page in s3.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=prefix + '/'):
        for item in page.get('Contents', []):
            target = destination / Path(item['Key']).name
            if not target.exists() or target.stat().st_size != item['Size']:
                s3.download_file(bucket, item['Key'], str(target))
            if target.suffix == '.tfrecord':
                files.append(target)
    return sorted(files)


def decode_frame(record: bytes):
    """Return (RGB image, boxes [ymin,xmin,ymax,xmax] normalized, class ids)."""
    import cv2
    ex = parse_example(record)
    image = cv2.imdecode(np.frombuffer(ex['image/encoded'][0], np.uint8), cv2.IMREAD_COLOR)
    boxes = np.array([ex.get(f'image/object/bbox/{k}', []) for k in ('ymin', 'xmin', 'ymax', 'xmax')]).T
    labels = [int(x) for x in ex.get('image/object/class/label', [])]
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), boxes.reshape(-1, 4), labels


def analyse_split(files: list) -> dict:
    classes, sizes, shapes = Counter(), {i: [] for i in CATEGORY_INDEX}, Counter()
    frames = []
    for path in files:
        for index, record in enumerate(read_records(path)):
            image, boxes, labels = decode_frame(record)
            height, width = image.shape[:2]
            shapes[f'{width}x{height}'] += 1
            classes.update(labels)
            for (ymin, xmin, ymax, xmax), label in zip(boxes, labels):
                area = max(ymax - ymin, 0) * height * max(xmax - xmin, 0) * width
                sizes.setdefault(label, []).append(float(np.sqrt(area)))
            frames.append({'file': str(path), 'index': index, 'brightness': float(image.mean()),
                           'objects': len(labels), 'labels': Counter(labels)})
    if not frames:
        raise ValueError('No records found')
    all_sizes = np.array([s for v in sizes.values() for s in v])
    objects = np.array([f['objects'] for f in frames])

    def name(i):
        return CATEGORY_INDEX.get(i, {'name': f'unknown id {i}'})['name']

    summary = {
        'files': len(files),
        'images': len(frames),
        'image_sizes': dict(shapes),
        'class_ids': sorted(classes),
        'objects_per_class': {name(i): n for i, n in sorted(classes.items())},
        'images_containing_class': {name(i): sum(1 for f in frames if f['labels'][i]) for i in sorted(classes)},
        'objects_per_image': {'mean': float(objects.mean()), 'median': float(np.median(objects)),
                              'max': int(objects.max())},
        'box_size_coco_buckets': {'small (<32px)': int((all_sizes < 32).sum()),
                                  'medium (32-96px)': int(((all_sizes >= 32) & (all_sizes < 96)).sum()),
                                  'large (>=96px)': int((all_sizes >= 96).sum())},
        'median_brightness': float(np.median([f['brightness'] for f in frames])),
        f'dark_images (mean grey < {DARK_THRESHOLD})': sum(f['brightness'] < DARK_THRESHOLD for f in frames),
    }
    return {'summary': summary, 'sizes': sizes, 'frames': frames}


def plot_overview(stats: dict, path: Path):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(len(stats), 4, figsize=(18, 4 * len(stats)), squeeze=False)
    for row, (split, s) in zip(axes, stats.items()):
        per_class = s['summary']['objects_per_class']
        row[0].bar(list(per_class), list(per_class.values()))
        row[0].set_yscale('log')
        row[0].set_title(f'{split}: objects per class (log scale)')
        for i, category in CATEGORY_INDEX.items():
            if s['sizes'].get(i):
                row[1].hist(s['sizes'][i], bins=np.logspace(0, 3, 40), histtype='step', label=category['name'])
        row[1].set_xscale('log')
        row[1].set_title(f'{split}: box size, sqrt(area) px')
        row[1].legend()
        row[2].hist([f['objects'] for f in s['frames']], bins=30)
        row[2].set_title(f'{split}: objects per image')
        row[3].hist([f['brightness'] for f in s['frames']], bins=30)
        row[3].set_title(f'{split}: mean brightness')
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.show()


def plot_examples(stats: dict, path: Path):
    import cv2
    import matplotlib.pyplot as plt
    frames = stats['frames']
    picks, used = [], set()
    for title, key in [('darkest', lambda f: -f['brightness']), ('most objects', lambda f: f['objects']),
                       ('most cyclists', lambda f: f['labels'][4]), ('most pedestrians', lambda f: f['labels'][2])]:
        ranked = sorted((f for f in frames if (f['file'], f['index']) not in used), key=key, reverse=True)
        for f in ranked[:2]:
            used.add((f['file'], f['index']))
            picks.append((title, f))
    figure, axes = plt.subplots(4, 2, figsize=(14, 28))
    for axis, (title, frame) in zip(axes.flat, picks):
        record = next(r for i, r in enumerate(read_records(frame['file'])) if i == frame['index'])
        image, boxes, labels = decode_frame(record)
        image = np.ascontiguousarray(image)
        h, w = image.shape[:2]
        for (ymin, xmin, ymax, xmax), label in zip(boxes, labels):
            cv2.rectangle(image, (int(xmin * w), int(ymin * h)), (int(xmax * w), int(ymax * h)),
                          COLORS.get(label, (255, 0, 0)), 2)
        axis.imshow(image)
        axis.set_title(f"{title}: {frame['objects']} objects (blue vehicle, green pedestrian, orange cyclist)", fontsize=9)
    for axis in axes.flat:
        axis.axis('off')
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.show()
