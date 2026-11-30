"""Handling of frames, endpoint responses and output video."""
import os
import re

import numpy as np

from . import CATEGORY_INDEX


def sort_frames(paths):
    """Sort frame_<n>.png numerically, which is chronological order."""
    def index(path):
        match = re.search(r'_(\d+)\.\w+$', os.path.basename(path))
        if not match:
            raise ValueError(f'Unexpected frame name: {path}')
        return int(match.group(1))
    return sorted(paths, key=index)


def split_s3_uri(uri: str):
    if not uri.startswith('s3://') or '/' not in uri[5:]:
        raise ValueError(f'Not an s3://bucket/key URI: {uri}')
    return tuple(uri[5:].split('/', 1))


def validate_artifact_uri(uri: str) -> str:
    if not uri:
        raise ValueError('model_artifact is empty. Use the S3 model artifact of your completed training job.')
    if not uri.startswith('s3://') or not uri.endswith('/output/model.tar.gz'):
        raise ValueError(f'model_artifact should look like s3://<bucket>/.../<job>/output/model.tar.gz, got: {uri}')
    return uri


def job_name_from_artifact(uri: str) -> str:
    return validate_artifact_uri(uri).split('/')[-3]


def parse_prediction(response: dict):
    """Return (boxes[N,4], classes[N], scores[N]) from a TensorFlow Serving response.

    Only the three classes of the dataset are kept (id 3 is unused).
    """
    detections = response['predictions'][0]
    boxes = np.asarray(detections['detection_boxes'], dtype=np.float32).reshape(-1, 4)
    classes = np.asarray(detections['detection_classes']).astype(int)
    scores = np.asarray(detections['detection_scores'], dtype=np.float32)
    if not len(boxes) == len(classes) == len(scores):
        raise ValueError('Boxes, classes and scores have different lengths')
    keep = np.isin(classes, list(CATEGORY_INDEX))
    return boxes[keep], classes[keep], scores[keep]


def count_detections(classes, scores, threshold: float) -> dict:
    return {c['name']: int(np.sum((classes == i) & (scores > threshold)))
            for i, c in CATEGORY_INDEX.items()}


def write_video(images, path: str, fourcc: str = 'MJPG', fps: int = 10) -> str:
    """Write RGB uint8 frames to a video file and fail loudly if OpenCV cannot."""
    import cv2
    if not images:
        raise ValueError('No frames to write')
    height, width = images[0].shape[:2]
    if any(image.shape[:2] != (height, width) for image in images):
        raise ValueError('All frames must have the same size')
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f'OpenCV cannot write {path} with codec {fourcc}')
    for image in images:
        writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    writer.release()
    return str(path)


def verify_video(path: str, expected_frames: int) -> dict:
    """Decode every frame of the video and check the count."""
    import cv2
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise RuntimeError(f'{path} is missing or empty')
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames, shape = 0, None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames, shape = frames + 1, frame.shape
    capture.release()
    if frames != expected_frames:
        raise RuntimeError(f'{path}: decoded {frames} frames, expected {expected_frames}')
    return {'path': os.path.basename(str(path)), 'frames': frames, 'fps': fps,
            'width': shape[1], 'height': shape[0], 'bytes': os.path.getsize(path),
            'duration_s': frames / fps if fps else None}
