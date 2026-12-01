#!/usr/bin/env python3
"""Check that the YOLO extension's COCO scoring matches the TF jobs: score an exported TF model with
it and compare with that job's mAP. Needs TensorFlow and pycocotools; free, runs on a CPU.

    python scripts/check_coco_eval.py --model backups/faster_rcnn_resnet50_model.tar.gz \
        --experiment faster_rcnn_resnet50
"""
import argparse
import json
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from urban_detection import yolo
from urban_detection.tfrecord import read_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--experiment', required=True)
    args = parser.parse_args()
    import tensorflow as tf
    folder = Path(tempfile.mkdtemp())
    with tarfile.open(args.model) as tar:
        for member in tar.getmembers():
            if member.isfile() and '..' not in Path(member.name).parts:
                tar.extract(member, folder)
    detect = tf.saved_model.load(str(folder / '1')).signatures['serving_default']
    frames = [yolo.read_frame(r) for p in sorted((ROOT / 'data/tfrecords/val').glob('*.tfrecord'))
              for r in read_records(p)]
    detections = []
    for image_id, frame in enumerate(frames, 1):
        image = tf.io.decode_image(frame['image'], channels=3, expand_animations=False)
        out = detect(input_tensor=image[None])
        count = int(out['num_detections'][0])
        for box, score, label in zip(out['detection_boxes'][0][:count].numpy(),
                                     out['detection_scores'][0][:count].numpy(),
                                     out['detection_classes'][0][:count].numpy().astype(int)):
            if label not in yolo.YOLO_INDEX:
                continue
            ymin, xmin, ymax, xmax = box * [frame['height'], frame['width'], frame['height'], frame['width']]
            detections += yolo.coco_detections(image_id, [(xmin, ymin, xmax, ymax)], [score],
                                               [yolo.YOLO_INDEX[label]])
        if image_id % 20 == 0:
            print(f'{image_id} of {len(frames)} images', flush=True)
    here = yolo.evaluate(yolo.coco_ground_truth(frames), detections)['summary']['Precision/mAP']
    job = json.loads((ROOT / f'experiments/{args.experiment}/job_output/eval_final.json').read_text())
    there = job['summary']['Precision/mAP']
    print(f'mAP here {here:.4f} | training job {there:.4f} | difference {abs(here - there):.4f}')


if __name__ == '__main__':
    main()
