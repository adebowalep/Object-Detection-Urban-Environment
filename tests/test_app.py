"""The demo's logic, with a stub detector that exists only in this test file.

The stub returns boxes that the test itself defines, so these tests check drawing, counting and validation, not
detection quality.
"""
import numpy as np
import pytest

import detectors
from detectors import Detection


class Stub:
    name = 'stub'

    def predict(self, image, threshold):
        boxes = [Detection((10, 10, 50, 60), 'vehicle', 0.9), Detection((60, 20, 80, 90), 'pedestrian', 0.4),
                 Detection((5, 5, 20, 20), 'cyclist', 0.2)]
        return [d for d in boxes if d.score >= threshold]


@pytest.fixture
def image():
    return np.zeros((100, 120, 3), dtype=np.uint8)


def test_run_counts_and_threshold(image):
    result = detectors.run(Stub(), image, 0.3)
    assert result['counts'] == {'vehicle': 1, 'pedestrian': 1, 'cyclist': 0}
    assert result['seconds'] >= 0 and result['annotated'].shape == image.shape


def test_draw_changes_pixels_only_where_boxes_are(image):
    drawn = detectors.draw(image, [Detection((10, 10, 50, 60), 'vehicle', 0.9)])
    assert drawn.any() and not drawn[80:, 100:].any() and not np.shares_memory(drawn, image)
    assert not image.any()  # the input is not modified


def test_draw_without_detections_is_identity(image):
    assert (detectors.draw(image, []) == image).all()


@pytest.mark.parametrize('bad', [None, np.zeros((10, 10)), np.zeros((10, 10, 4))])
def test_run_rejects_non_rgb_input(bad):
    with pytest.raises(ValueError):
        detectors.run(Stub(), bad, 0.5)


def test_discover_finds_nothing_in_an_empty_or_missing_folder(tmp_path):
    assert detectors.discover(tmp_path) == {}
    assert detectors.discover(tmp_path / 'absent') == {}


def test_discover_lists_weights_without_loading_them(tmp_path):
    (tmp_path / 'a.pt').write_bytes(b'not real weights')
    found = detectors.discover(tmp_path)
    assert list(found) == ['a']  # loading is deferred, so no Ultralytics import and no parse of the file


def test_app_without_models_builds_and_says_so():
    pytest.importorskip('gradio')
    import app
    ui = app.build_app({})
    assert 'No model weights found' in str(ui.get_config_file())


def test_app_with_a_model_builds():
    pytest.importorskip('gradio')
    import app
    assert app.build_app({'stub': Stub}) is not None
