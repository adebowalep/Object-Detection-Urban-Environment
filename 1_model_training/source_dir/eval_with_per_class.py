"""Run model_main_tf2.py in evaluation mode and also save per-class AP.

The TF Object Detection API can only report per-class AP with a patched
pycocotools. This wrapper leaves the evaluation itself untouched: after the
standard COCO metrics are computed, it reads the same precision array and writes
the summary and per-class values to the JSON file named by PER_CLASS_OUT.
"""
import json
import os
import runpy

import numpy as np
from object_detection.metrics import coco_tools

_original = coco_tools.COCOEvalWrapper.ComputeMetrics


def _mean_valid(values):
    """COCO marks entries without ground truth as -1."""
    valid = values[values > -1]
    return float(valid.mean()) if valid.size else None


def compute_metrics_and_save(self, *args, **kwargs):
    summary, per_category = _original(self, *args, **kwargs)
    # precision axes: [IoU threshold, recall, category, area range, max detections]
    precision = self.eval['precision']
    iou50 = int(np.argmin(np.abs(self.params.iouThrs - 0.5)))
    iou75 = int(np.argmin(np.abs(self.params.iouThrs - 0.75)))
    per_class = {}
    for k, category_id in enumerate(self.params.catIds):
        name = self.GetCategory(category_id)['name']
        per_class[name] = {
            'AP': _mean_valid(precision[:, :, k, 0, -1]),
            'AP50': _mean_valid(precision[iou50, :, k, 0, -1]),
            'AP75': _mean_valid(precision[iou75, :, k, 0, -1]),
        }
    result = {'summary': {key: float(v) for key, v in summary.items()},
              'per_class': per_class}
    print('PER_CLASS_METRICS ' + json.dumps(result), flush=True)
    path = os.environ.get('PER_CLASS_OUT')
    if path:
        with open(path, 'w') as f:
            json.dump(result, f, indent=2)
    return summary, per_category


def without_wait(eval_continuously):
    """model_main_tf2.py waits 300 s between checkpoints, as it expects training to run
    alongside. Here each call evaluates one finished checkpoint, so that wait is billed idle time."""
    def run(*args, **kwargs):
        kwargs['wait_interval'] = 0
        return eval_continuously(*args, **kwargs)
    return run


if __name__ == '__main__':
    from object_detection import model_lib_v2

    coco_tools.COCOEvalWrapper.ComputeMetrics = compute_metrics_and_save
    model_lib_v2.eval_continuously = without_wait(model_lib_v2.eval_continuously)
    runpy.run_path('model_main_tf2.py', run_name='__main__')
