"""SageMaker entry point: convert the data, train YOLO, score it with COCO metrics, time it."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from urban_detection import yolo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='yolo26s.pt')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    output = Path(os.environ['SM_OUTPUT_DATA_DIR'])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'pip_freeze.txt').write_text(
        subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)

    data = Path('/tmp/yolo_data')
    train = yolo.convert_split(Path(os.environ['SM_CHANNEL_TRAIN']), data, 'train')
    val = yolo.convert_split(Path(os.environ['SM_CHANNEL_VAL']), data, 'val')
    print(f'Converted {len(train)} training and {len(val)} validation images. '
          f'Records with area: {any(f["area"] for f in val)}, with crowd flags: {any(f["is_crowd"] for f in val)}')
    (data / 'data.yaml').write_text(yolo.data_yaml(data))

    from ultralytics import YOLO
    # Settings matched to the TF runs where possible: 640 px, batch 8, about 2,000 optimiser steps,
    # SGD with momentum 0.9 and a cosine schedule from 0.01. nbs=batch makes every batch one step.
    model = YOLO(args.model)
    model.train(data=str(data / 'data.yaml'), epochs=args.epochs, batch=args.batch, nbs=args.batch,
                imgsz=args.imgsz, optimizer='SGD', lr0=0.01, momentum=0.9, cos_lr=True, warmup_epochs=1,
                close_mosaic=3, patience=args.epochs, seed=args.seed, workers=4,
                project='/tmp/yolo_runs', name='run', exist_ok=True)
    run = Path(model.trainer.save_dir)
    for name in ('results.csv', 'args.yaml'):
        shutil.copy(run / name, output / name)

    # The last checkpoint, not "best": the validation set must not choose the model.
    weights = run / 'weights' / 'last.pt'
    model_dir = Path(os.environ['SM_MODEL_DIR'])
    shutil.copy(weights, model_dir / 'yolo_last.pt')
    final = YOLO(str(weights))

    def predict(path):
        # COCO evaluation settings: very low score threshold, at most 100 detections per image.
        return final.predict(source=str(path), imgsz=args.imgsz, conf=0.001, max_det=100, verbose=False)[0]

    detections = []
    for image_id, frame in enumerate(val, 1):
        boxes = predict(frame['path']).boxes
        detections += yolo.coco_detections(image_id, boxes.xyxy.cpu().numpy(),
                                           boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy())
    result = yolo.evaluate(yolo.coco_ground_truth(val), detections)
    print('PER_CLASS_METRICS ' + json.dumps(result))
    (output / 'eval_final.json').write_text(json.dumps(result, indent=2))

    import cv2
    import torch
    images = [cv2.imread(str(f['path'])) for f in val[:55]]
    times = []
    for i, image in enumerate(images):
        torch.cuda.synchronize()
        start = time.perf_counter()
        final.predict(source=image, imgsz=args.imgsz, conf=0.001, max_det=100, verbose=False)
        torch.cuda.synchronize()
        if i >= 5:  # warm-up
            times.append((time.perf_counter() - start) * 1000)
    latency = {'num_images': len(times), 'latency_ms_mean': float(np.mean(times)),
               'latency_ms_p50': float(np.percentile(times, 50)),
               'latency_ms_p95': float(np.percentile(times, 95)),
               'saved_model_mb': round(weights.stat().st_size / 1e6, 2),
               'gpus': [torch.cuda.get_device_name(0)],
               'note': 'Batch 1 predict call including pre- and post-processing, on the training instance.'}
    print('LATENCY ' + json.dumps(latency))
    (output / 'latency.json').write_text(json.dumps(latency, indent=2))


if __name__ == '__main__':
    main()
