"""Software tests with made-up detections. They say nothing about model accuracy."""
import glob
import sys

import numpy as np
import pytest

from conftest import ROOT
from urban_detection import CATEGORY_INDEX, inference

sys.path.insert(0, str(ROOT / '2_run_inference'))
FRAMES = glob.glob(str(ROOT / 'data/test_video/*.png'))


def test_frames_sort_numerically():
    assert inference.sort_frames(['x/frame_10.png', 'x/frame_2.png', 'x/frame_1.png']) == \
        ['x/frame_1.png', 'x/frame_2.png', 'x/frame_10.png']
    with pytest.raises(ValueError):
        inference.sort_frames(['x/cover.png'])


@pytest.mark.skipif(not FRAMES, reason='data/test_video not present')
def test_real_test_frames():
    import cv2
    frames = inference.sort_frames(FRAMES)
    assert len(frames) == 100 and frames[0].endswith('frame_0.png') and frames[-1].endswith('frame_99.png')
    assert {cv2.imread(f).shape for f in frames} == {(640, 640, 3)}


def test_artifact_uri():
    good = 's3://bucket/prefix/job-1/output/model.tar.gz'
    assert inference.job_name_from_artifact(good) == 'job-1'
    for bad in ('', 'bucket/job/output/model.tar.gz', 's3://bucket/job/output/output.tar.gz'):
        with pytest.raises(ValueError):
            inference.validate_artifact_uri(bad)


def mock_response():
    return {'predictions': [{'detection_boxes': [[.1, .1, .4, .4], [.5, .5, .9, .9], [.2, .6, .3, .7], [0, 0, 1, 1]],
                             'detection_classes': [1.0, 4.0, 2.0, 3.0],
                             'detection_scores': [.9, .7, .2, .99]}]}


def test_response_parsing_drops_unused_class():
    boxes, classes, scores = inference.parse_prediction(mock_response())
    assert classes.tolist() == [1, 4, 2] and boxes.shape == (3, 4)
    assert inference.count_detections(classes, scores, 0.6) == {'vehicle': 1, 'pedestrian': 0, 'cyclist': 1}


def test_visualization_draws_boxes():
    import visualization_utils as viz
    boxes, classes, scores = inference.parse_prediction(mock_response())
    image = np.zeros((640, 640, 3), np.uint8)
    out = viz.visualize_boxes_and_labels_on_image_array(
        image, boxes, classes, scores, CATEGORY_INDEX, use_normalized_coordinates=True, min_score_thresh=0.6)
    assert out[64, 150].any() and not out[128, 400].any()  # drawn box, below-threshold box


@pytest.mark.parametrize('name,fourcc', [('a.avi', 'MJPG'), ('a.mp4', 'mp4v')])
def test_video_roundtrip(tmp_path, name, fourcc):
    frames = [np.full((640, 640, 3), i * 20, np.uint8) for i in range(10)]
    try:
        inference.write_video(frames, tmp_path / name, fourcc=fourcc)
    except RuntimeError as error:
        if fourcc == 'MJPG':  # the required AVI output must work
            raise
        pytest.skip(str(error))
    info = inference.verify_video(tmp_path / name, 10)
    assert (info['width'], info['height'], info['frames']) == (640, 640, 10)
    with pytest.raises(RuntimeError):
        inference.verify_video(tmp_path / name, 11)
