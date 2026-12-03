# Local demo

Upload an image, choose a model, see boxes, classes, scores and the inference time. It runs on your machine and
needs no SageMaker endpoint.

```bash
pip install -e ".[demo]"          # gradio, pillow, ultralytics (AGPL-3.0)
python app/app.py --models-dir models/
```

## Weights

The repository contains **no model weights**. The best YOLO26-medium weights are on [Hugging Face](https://huggingface.co/paragonadey/urbanvision-yolo26m-waymo) (research use only, Waymo terms). A hosted copy of this demo: [Hugging Face Space](https://huggingface.co/spaces/paragonadey/urbanvision-demo). Put your own in `models/` (git-ignored):

| File | Where it comes from | Loader |
|---|---|---|
| `*.pt` | `yolo_last.pt` inside the `model.tar.gz` of a finished run of `3_extensions/yolo/` | Ultralytics |
| a folder with `saved_model.pb` | the `1/` folder inside the `model.tar.gz` of a TensorFlow job | TensorFlow (needs `pip install tensorflow`) |

Weights trained on the Waymo Open Dataset carry its non-commercial terms. If you share them, include the notice
and a copy of the agreement (see [NOTICE.md](../NOTICE.md)).

Without weights the page opens, says that no model is available and has its button disabled. It never shows
example detections.

## What was verified

| Check | Result |
|---|---|
| Interface builds with and without models (`tests/test_app.py`) | automated, runs in CI |
| Drawing, counting, timing, input validation with a test-only stub detector | automated, runs in CI |
| Real YOLO26-medium weights (`yolo_last.pt` from the 1280 px run), Ultralytics 8.4.224, CPU: loaded, ran on one test frame, 22 vehicles and 29 pedestrians at score 0.25, the drawn image was inspected | done by hand on 2026-12-02, not in CI |
| TensorFlow SavedModel loader | **written but not run**: no TensorFlow in the verification environment |
| Video upload, side-by-side comparison | not implemented |

The time shown is wall clock for one call on your machine. It is not comparable with the benchmark latencies,
which were measured on a GPU instance.
