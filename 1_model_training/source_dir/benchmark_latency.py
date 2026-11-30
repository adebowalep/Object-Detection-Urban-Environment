"""Time the exported SavedModel on validation images (batch size 1)."""
import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--saved_model', required=True)
    parser.add_argument('--records', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--num_images', type=int, default=50)
    parser.add_argument('--warmup', type=int, default=5)
    args = parser.parse_args()

    spec = {'image/encoded': tf.io.FixedLenFeature([], tf.string)}
    dataset = tf.data.TFRecordDataset(sorted(tf.io.gfile.glob(args.records)))
    images = []
    for record in dataset.take(args.num_images + args.warmup):
        encoded = tf.io.parse_single_example(record, spec)['image/encoded']
        images.append(tf.io.decode_image(encoded, channels=3, expand_animations=False)[None])

    detect = tf.saved_model.load(args.saved_model).signatures['serving_default']
    times = []
    for i, image in enumerate(images):
        start = time.perf_counter()
        outputs = detect(input_tensor=image)
        outputs['detection_scores'].numpy()  # wait for the GPU to finish
        if i >= args.warmup:
            times.append((time.perf_counter() - start) * 1000)

    size = sum(os.path.getsize(os.path.join(d, f))
               for d, _, files in os.walk(args.saved_model) for f in files)
    result = {
        'num_images': len(times),
        'latency_ms_mean': float(np.mean(times)),
        'latency_ms_p50': float(np.percentile(times, 50)),
        'latency_ms_p95': float(np.percentile(times, 95)),
        'saved_model_mb': round(size / 1e6, 2),
        'gpus': [tf.config.experimental.get_device_details(g).get('device_name')
                 for g in tf.config.list_physical_devices('GPU')],
        'note': 'Model forward pass and post-processing only, on the training instance.',
    }
    print('LATENCY ' + json.dumps(result))
    with open(args.output, 'w') as f:
        json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
