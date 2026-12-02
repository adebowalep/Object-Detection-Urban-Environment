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

from urban_detection import yolo, yolo_tb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='yolo26s.pt')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--optimizer', default='SGD')
    parser.add_argument('--warmup_epochs', type=float, default=1)
    parser.add_argument('--close_mosaic', type=int, default=3)
    parser.add_argument('--match_steps', type=int, default=1,
                        help='1: every batch is one optimiser step, as in the TF runs. 0: Ultralytics default.')
    parser.add_argument('--oversample_extra', type=int, default=0,
                        help='extra copies of every training image that contains the oversampled class (0: none)')
    parser.add_argument('--oversample_class', type=int, default=4, help='dataset class id; 4 is cyclist')
    args = parser.parse_args()
    output = Path(os.environ['SM_OUTPUT_DATA_DIR'])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'pip_freeze.txt').write_text(
        subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)

    data = Path('/tmp/yolo_data')
    train = yolo.convert_split(Path(os.environ['SM_CHANNEL_TRAIN']), data, 'train')
    val = yolo.convert_split(Path(os.environ['SM_CHANNEL_VAL']), data, 'val')
    if args.oversample_extra:
        info = yolo.oversample(train, args.oversample_class, args.oversample_extra)
        (output / 'oversampling.json').write_text(json.dumps(info, indent=2))
        print('OVERSAMPLING ' + json.dumps(info))
    print(f'Converted {len(train)} training and {len(val)} validation images. '
          f'Records with area: {any(f["area"] for f in val)}, with crowd flags: {any(f["is_crowd"] for f in val)}')
    (data / 'data.yaml').write_text(yolo.data_yaml(data))

    from ultralytics import YOLO
    # The "matched" preset follows the TF runs (640 px, batch 8, about 2,000 SGD steps). The "best" preset
    # trains for accuracy instead. With optimizer=auto, Ultralytics chooses the learning rate and momentum.
    settings = dict(optimizer=args.optimizer)
    if args.optimizer != 'auto':
        settings.update(lr0=0.01, momentum=0.9)
    if args.match_steps:
        settings.update(nbs=args.batch)
    model = YOLO(args.model)
    # SageMaker copies this folder to S3 while the job runs, so TensorBoard can follow the training.
    try:
        board = yolo_tb.Writer(os.environ.get('TENSORBOARD_DIR', '/opt/ml/output/tensorboard'))
    except Exception as error:
        board = None
        print(f'TensorBoard is unavailable: {error}')

    def log_epoch(trainer):
        try:  # a logging problem must never end a billed training job
            board.row(yolo_tb.read_rows(Path(trainer.save_dir) / 'results.csv')[-1])
        except Exception as error:
            print(f'TensorBoard logging skipped: {error}')

    model.add_callback('on_fit_epoch_end', log_epoch)
    model.train(data=str(data / 'data.yaml'), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                cos_lr=True, warmup_epochs=args.warmup_epochs, close_mosaic=args.close_mosaic,
                patience=args.epochs, seed=args.seed, workers=4, project='/tmp/yolo_runs', name='run',
                exist_ok=True, **settings)
    run = Path(model.trainer.save_dir)
    for name in ('results.csv', 'args.yaml'):
        shutil.copy(run / name, output / name)
    # Ultralytics' plots; the validation images come from its "best" checkpoint. They show street scenes.
    for plot in [*run.glob('val_batch*.jpg'), *run.glob('*.png')]:
        shutil.copy(plot, output / plot.name)
        try:
            board.image(plot, args.epochs)
        except Exception as error:
            print(f'TensorBoard image skipped: {error}')
    if board:
        board.close()

    model_dir = Path(os.environ['SM_MODEL_DIR'])
    truth = yolo.coco_ground_truth(val)

    def score(checkpoint):
        """COCO metrics of one saved checkpoint, with a very low score threshold and 100 detections."""
        shutil.copy(run / 'weights' / f'{checkpoint}.pt', model_dir / f'yolo_{checkpoint}.pt')
        network = YOLO(str(model_dir / f'yolo_{checkpoint}.pt'))
        detections = []
        for image_id, frame in enumerate(val, 1):
            boxes = network.predict(source=str(frame['path']), imgsz=args.imgsz, conf=0.001, max_det=100,
                                    verbose=False)[0].boxes
            detections += yolo.coco_detections(image_id, boxes.xyxy.cpu().numpy(),
                                               boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy())
        return network, yolo.evaluate(truth, detections)

    # Headline result: the last checkpoint, so the validation set does not choose the model.
    final, result = score('last')
    print('PER_CLASS_METRICS ' + json.dumps(result))
    (output / 'eval_final.json').write_text(json.dumps(result, indent=2))
    # Also report Ultralytics' "best" checkpoint. It was picked on the validation set, so it is optimistic.
    _, best = score('best')
    print('BEST_CHECKPOINT_METRICS ' + json.dumps(best))
    (output / 'eval_best_checkpoint.json').write_text(json.dumps(best, indent=2))
    weights = model_dir / 'yolo_last.pt'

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
