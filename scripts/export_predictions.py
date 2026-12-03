#!/usr/bin/env python3
"""Save a YOLO model's predictions and the ground truth for every validation image, for threshold analysis.

Run where the TFRecords and the weights are (the notebook instance), on a CPU:

    python scripts/export_predictions.py --model backups/yolo26m_best_model.tar.gz --data data/tfrecords/val \
        --imgsz 1280 --output backups/predictions_yolo_best.json

The output holds boxes, classes and scores only, no images. It is derived from the Waymo Open Dataset labels, so keep
it out of Git (backups/ is ignored). Then, anywhere: `urbanvision calibrate --predictions <that file>`.
"""
import argparse
import json
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from urban_detection import yolo  # noqa: E402
from urban_detection.tfrecord import read_records  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True, help='model.tar.gz containing yolo_last.pt, or a .pt file')
    parser.add_argument('--data', required=True, help='folder of validation *.tfrecord files')
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    import cv2
    import numpy as np
    from ultralytics import YOLO

    model_path = Path(args.model)
    if model_path.suffix == '.gz':
        folder = Path(tempfile.mkdtemp())
        with tarfile.open(model_path) as tar:
            (folder / 'yolo_last.pt').write_bytes(tar.extractfile('yolo_last.pt').read())
        model_path = folder / 'yolo_last.pt'
    model = YOLO(str(model_path))

    images = []
    for path in sorted(Path(args.data).glob('*.tfrecord')):
        for index, record in enumerate(read_records(path)):
            frame = yolo.read_frame(record)
            picture = cv2.imdecode(np.frombuffer(frame['image'], np.uint8), cv2.IMREAD_COLOR)
            result = model.predict(source=picture, imgsz=args.imgsz, conf=0.001, max_det=100, verbose=False)[0].boxes
            boxes = np.asarray(result.xyxyn.cpu().numpy(), dtype=float).reshape(-1, 4)[:, [1, 0, 3, 2]]  # to ymin, xmin, ymax, xmax
            images.append({
                'id': f'{path.name}#{index}', 'segment': path.name,
                'truth_boxes': [list(map(float, b)) for b in frame['boxes']], 'truth_labels': frame['labels'],
                'boxes': [list(map(float, b)) for b in boxes],
                'labels': [yolo.CLASS_IDS[int(c)] for c in result.cls.cpu().numpy()],
                'scores': [float(s) for s in result.conf.cpu().numpy()]})
            if len(images) % 20 == 0:
                print(f'{len(images)} images', flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({'model': str(args.model), 'imgsz': args.imgsz, 'images': images}))
    print(f'Wrote {args.output}: {len(images)} images')


if __name__ == '__main__':
    main()
