"""Local demo: upload an image, pick a model, see the detections.

    pip install -e ".[demo]"
    python app/app.py --models-dir models/

Put real weights in `models/` (see app/README.md). Without them the page says no model is available and offers
no button to run: it does not show example detections.
"""
import argparse
from pathlib import Path

from detectors import DEFAULT_THRESHOLD, discover, run

ROOT = Path(__file__).resolve().parents[1]
NOTICE = ('Models trained on the Waymo Open Dataset are for non-commercial use only and must not be used to operate '
          'a vehicle (waymo.com/open/terms). Research demo, not a safety system.')
NO_MODELS = ('No model weights found. Put YOLO `.pt` files or an extracted TensorFlow SavedModel folder in the models '
             'directory; see app/README.md for how to produce them. Nothing is shown until real weights are available.')


def build_app(factories: dict):
    """Gradio interface. `factories` maps a label to a function that loads the detector (loaded on first use)."""
    import gradio as gr
    loaded = {}

    def detect(image, model_name, threshold):
        if not factories:
            raise gr.Error(NO_MODELS)
        if model_name not in factories:
            raise gr.Error('Choose a model.')
        if image is None:
            raise gr.Error('Upload an image first.')
        if model_name not in loaded:
            loaded[model_name] = factories[model_name]()
        result = run(loaded[model_name], image, threshold)
        rows = [[d.label, round(d.score, 3), *(round(v) for v in d.box)] for d in sorted(result['detections'], key=lambda d: -d.score)]
        summary = ', '.join(f'{count} {name}' for name, count in result['counts'].items())
        timing = f"{result['seconds'] * 1000:.0f} ms for this call on this machine (not comparable with the benchmark latencies)"
        return result['annotated'], rows, f'{summary or "no detections"}\n{timing}'

    with gr.Blocks(title='UrbanVision demo') as app:
        gr.Markdown('# UrbanVision: vehicles, pedestrians, cyclists\n' + NOTICE)
        if not factories:
            gr.Markdown(f'**{NO_MODELS}**')
        with gr.Row():
            with gr.Column():
                image = gr.Image(label='Image', type='numpy')
                model = gr.Dropdown(sorted(factories), value=sorted(factories)[0] if factories else None, label='Model')
                threshold = gr.Slider(0.05, 0.95, value=DEFAULT_THRESHOLD, step=0.05,
                                      label='Score threshold (scores are not calibrated or comparable across models)')
                button = gr.Button('Detect', interactive=bool(factories))
            with gr.Column():
                output = gr.Image(label='Detections')
                text = gr.Textbox(label='Summary', lines=2)
                table = gr.Dataframe(headers=['class', 'score', 'x1', 'y1', 'x2', 'y2'], label='Boxes (pixels)')
        button.click(detect, [image, model, threshold], [output, table, text])
    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-dir', default=str(ROOT / 'models'))
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args(argv)
    build_app(discover(Path(args.models_dir))).launch(server_name='127.0.0.1', server_port=args.port)


if __name__ == '__main__':
    main()
