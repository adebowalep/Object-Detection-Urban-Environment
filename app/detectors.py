"""Detectors for the local demo: load real weights, run them, draw the result.

Nothing here produces a prediction without a model file. If no weights are found `discover` returns an empty dict
and the app says so; it never substitutes made-up boxes.
"""
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLASS_NAMES = {1: 'vehicle', 2: 'pedestrian', 4: 'cyclist'}   # dataset ids, as in urban_detection.CATEGORY_INDEX
COLOURS = {'vehicle': (230, 80, 40), 'pedestrian': (40, 160, 230), 'cyclist': (60, 200, 90)}
DEFAULT_THRESHOLD = 0.25   # Ultralytics' default; the Faster R-CNN video used 0.6. Scores are not comparable across models.


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]   # x1, y1, x2, y2 in pixels
    label: str
    score: float


class YoloDetector:
    """Ultralytics YOLO weights trained by 3_extensions/yolo (class indices 0, 1, 2 = vehicle, pedestrian, cyclist).

    Needs `pip install ultralytics` (AGPL-3.0). Weights trained on the Waymo Open Dataset are for
    non-commercial use only; see NOTICE.md.
    """

    def __init__(self, path: Path, imgsz: int = 1280):
        from ultralytics import YOLO
        self.name = f'YOLO ({Path(path).stem}, {imgsz} px)'
        self.imgsz = imgsz
        self.model = YOLO(str(path))

    def predict(self, image: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> list[Detection]:
        result = self.model.predict(image[..., ::-1], imgsz=self.imgsz, conf=threshold, verbose=False)[0]  # Ultralytics wants BGR arrays
        names = self.model.names
        return [Detection(tuple(map(float, box)), str(names[int(c)]), float(s))
                for box, c, s in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy(), result.boxes.conf.cpu().numpy())]


class SavedModelDetector:
    """A TensorFlow Object Detection API SavedModel (the extracted `1/` folder of a model.tar.gz).

    Uses the same serving signature as scripts/diagnose_class.py. Needs TensorFlow. Written against that
    signature but not run in the environment where the demo was verified, which had no TensorFlow.
    """

    def __init__(self, path: Path):
        import tensorflow as tf
        self.name = f'TensorFlow SavedModel ({Path(path).parent.name})'
        self._tf = tf
        self.fn = tf.saved_model.load(str(path)).signatures['serving_default']

    def predict(self, image: np.ndarray, threshold: float = 0.6) -> list[Detection]:
        out = self.fn(input_tensor=self._tf.convert_to_tensor(image[None], dtype=self._tf.uint8))
        height, width = image.shape[:2]
        detections = []
        for box, cls, score in zip(out['detection_boxes'][0].numpy(), out['detection_classes'][0].numpy().astype(int),
                                   out['detection_scores'][0].numpy()):
            if score > threshold and cls in CLASS_NAMES:
                ymin, xmin, ymax, xmax = box
                detections.append(Detection((xmin * width, ymin * height, xmax * width, ymax * height), CLASS_NAMES[cls], float(score)))
        return detections


def discover(models_dir: Path) -> dict:
    """Detectors for the model files found in `models_dir`: *.pt (YOLO) and */saved_model.pb folders (TensorFlow)."""
    found = {}
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        return found
    for path in sorted(models_dir.glob('*.pt')):
        found[path.stem] = lambda path=path: YoloDetector(path)
    for pb in sorted(models_dir.glob('**/saved_model.pb')):
        found[pb.parent.parent.name + '/' + pb.parent.name] = lambda folder=pb.parent: SavedModelDetector(folder)
    return found


def draw(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Boxes and labels on a copy of the RGB image."""
    from PIL import Image, ImageDraw
    canvas = Image.fromarray(image.copy())
    pen = ImageDraw.Draw(canvas)
    for d in detections:
        colour = COLOURS.get(d.label, (255, 255, 0))
        x1, y1, x2, y2 = d.box
        pen.rectangle([x1, y1, x2, y2], outline=colour, width=2)
        text = f'{d.label} {d.score:.2f}'
        pen.rectangle([x1, max(0, y1 - 12), x1 + 7 * len(text), max(12, y1)], fill=colour)
        pen.text((x1 + 2, max(0, y1 - 12)), text, fill=(255, 255, 255))
    return np.asarray(canvas)


def run(detector, image: np.ndarray, threshold: float) -> dict:
    """Run one image through a detector. The time is wall clock for this call, on this machine."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected an RGB image')
    started = time.perf_counter()
    detections = detector.predict(image, threshold)
    seconds = time.perf_counter() - started
    counts = {name: sum(d.label == name for d in detections) for name in COLOURS}
    return {'annotated': draw(image, detections), 'detections': detections, 'counts': counts, 'seconds': seconds}
