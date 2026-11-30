import sys

import numpy as np

from conftest import ROOT

sys.path.insert(0, str(ROOT / 'scripts'))
import diagnose_class as d  # noqa: E402


def test_scores_are_taken_from_overlapping_boxes_only():
    truth = np.array([[0.1, 0.1, 0.3, 0.3], [0.6, 0.6, 0.8, 0.8], [0.0, 0.0, 0.05, 0.05]])
    labels = [4, 4, 1]
    boxes = np.array([[0.1, 0.1, 0.3, 0.3], [0.4, 0.4, 0.5, 0.5]])
    scores = np.array([[0.7, 0.1, 0.0, 0.2], [0.0, 0.0, 0.0, 0.99]])  # columns are ids 1..4

    rows = d.inspect(truth, labels, boxes, scores, 4)

    assert rows[0] == {'vehicle': 0.7, 'pedestrian': 0.1, 'cyclist': 0.2}
    assert rows[1]['cyclist'] is None  # the confident box elsewhere does not count
    summary = d.summarise(rows, 4)
    assert summary['ground_truth_boxes'] == 2 and summary['with_an_overlapping_prediction'] == 1
    assert summary['max_best_cyclist_score'] == 0.2 and summary['cyclist_score_at_least_0.05'] == 1
    assert summary['cyclist_score_at_least_0.3'] == 0 and summary['another_class_scores_higher'] == 1


def test_background_column_is_skipped():
    scores = np.arange(10, dtype=float).reshape(2, 5)
    assert d.score_column(scores, 4).tolist() == [4.0, 9.0]
    assert d.score_column(scores[:, 1:], 4).tolist() == [4.0, 9.0]


def test_iou_of_identical_and_separate_boxes():
    box = np.array([0.0, 0.0, 0.5, 0.5])
    values = d.iou(box, np.array([box, [0.6, 0.6, 0.9, 0.9]]))
    assert values[0] == 1.0 and values[1] == 0.0
