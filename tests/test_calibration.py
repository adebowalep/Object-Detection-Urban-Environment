import ast
import json

import numpy as np
import pytest

from conftest import ROOT
from urban_detection import calibration as cal
from urban_detection import cli

BOX = [0.1, 0.1, 0.3, 0.3]
FAR = [0.6, 0.6, 0.9, 0.9]


def image(segment, truth, preds):
    """truth: list of (box, label); preds: list of (box, label, score)."""
    return {'id': segment, 'segment': segment,
            'truth_boxes': [t[0] for t in truth], 'truth_labels': [t[1] for t in truth],
            'boxes': [p[0] for p in preds], 'labels': [p[1] for p in preds], 'scores': [p[2] for p in preds]}


def test_match_pairs_the_most_confident_prediction_first_and_flags_duplicates():
    scores, hits, n = cal.match_image([BOX], [4], [BOX, BOX, FAR], [4, 4, 4], [0.5, 0.9, 0.8], 4)
    assert n == 1 and list(scores) == [0.9, 0.8, 0.5]
    assert list(hits) == [True, False, False]  # the 0.9 box takes the label; the duplicate and the far box are false alarms


def test_match_ignores_other_classes():
    scores, hits, n = cal.match_image([BOX], [2], [BOX], [4], [0.9], 4)
    assert n == 0 and list(hits) == [False]  # a cyclist prediction on a pedestrian is a cyclist false alarm
    assert cal.match_image([BOX], [4], [BOX], [2], [0.9], 4)[2] == 1


def test_overlap_below_half_is_a_miss():
    shifted = [0.1, 0.25, 0.3, 0.45]  # IoU 0.25 with BOX
    assert not cal.match_image([BOX], [4], [shifted], [4], [0.9], 4)[1][0]


def test_at_threshold_counts():
    images = [image('a', [(BOX, 4)], [(BOX, 4, 0.8), (FAR, 4, 0.3)]), image('b', [], [(FAR, 4, 0.7)])]
    pool = cal.collect(images, 4)
    low = cal.at_threshold(pool, 0.2)
    assert (low['tp'], low['fp'], low['fn']) == (1, 2, 0) and low['recall'] == 1 and low['precision'] == pytest.approx(1 / 3)
    assert low['false_alarms_per_image'] == 1.0
    high = cal.at_threshold(pool, 0.75)
    assert (high['tp'], high['fp'], high['fn']) == (1, 0, 0) and high['precision'] == 1
    none = cal.at_threshold(pool, 0.99)
    assert none['precision'] is None and none['recall'] == 0 and none['fn'] == 1


def test_best_f1_threshold_prefers_the_cut_between_hits_and_false_alarms():
    images = [image('a', [(BOX, 4)], [(BOX, 4, 0.8), (FAR, 4, 0.3)]),
              image('b', [(BOX, 4)], [(BOX, 4, 0.7), (FAR, 4, 0.2)])]
    pool = cal.collect(images, 4)
    chosen = cal.best_f1_threshold(pool)
    assert 0.35 <= chosen <= 0.7
    assert cal.at_threshold(pool, chosen)['f1'] == 1.0


def test_leave_one_segment_out_never_tunes_on_the_segment_it_scores():
    # Segments a, b agree (hits at 0.8, false alarms at 0.3); segment c is odd: its only hit scores 0.2.
    images = [image('a', [(BOX, 4)], [(BOX, 4, 0.8), (FAR, 4, 0.3)]),
              image('b', [(BOX, 4)], [(BOX, 4, 0.8), (FAR, 4, 0.3)]),
              image('c', [(BOX, 4)], [(BOX, 4, 0.2)])]
    result = cal.leave_one_segment_out(images, 4)
    assert set(result['thresholds_by_held_out_segment']) == {'a', 'b', 'c'}
    # c is scored with a threshold chosen on a and b (0.8): its low-scoring hit is missed.
    # a and b are scored with a threshold chosen on b+c or a+c (0.2): each keeps its 0.3 false alarm.
    assert (result['tp'], result['fn'], result['fp']) == (2, 1, 2)
    # Tuned on everything, c's hit is found: the same false alarms but one more hit. That is the optimism avoided.
    tuned_on_all = cal.at_threshold(cal.collect(images, 4), 0.2)
    assert (tuned_on_all['tp'], tuned_on_all['fp']) == (3, 2) and result['recall'] < tuned_on_all['recall']


def test_analyse_reports_every_class_even_when_one_is_absent():
    report = cal.analyse([image('a', [(BOX, 1)], [(BOX, 1, 0.9)])])
    assert set(report['classes']) == {'vehicle', 'pedestrian', 'cyclist'}
    assert report['classes']['cyclist']['labelled_boxes'] == 0
    assert report['classes']['cyclist']['best_f1_on_all_data']['recall'] is None
    assert report['classes']['vehicle']['best_f1_on_all_data']['f1'] == 1.0
    json.dumps(report)  # serialisable


def test_export_script_is_valid_python_and_keeps_output_out_of_git():
    ast.parse((ROOT / 'scripts' / 'export_predictions.py').read_text())
    assert 'backups/' in (ROOT / '.gitignore').read_text()


def test_calibrate_command_end_to_end(tmp_path, capsys):
    data = {'model': 'x', 'imgsz': 640, 'images': [image('a', [(BOX, 4)], [(BOX, 4, 0.8)]),
                                                   image('b', [(BOX, 2)], [(BOX, 2, 0.6), (FAR, 1, 0.5)])]}
    source, out = tmp_path / 'p.json', tmp_path / 'r.json'
    source.write_text(json.dumps(data))
    assert cli.main(['calibrate', '--predictions', str(source), '--output', str(out)]) == 0
    report = json.loads(out.read_text())
    assert report['images'] == 2 and report['segments'] == 2
    assert report['classes']['cyclist']['labelled_boxes'] == 1
    assert 'cyclist: 1 boxes' in capsys.readouterr().out
    assert np.isclose(report['classes']['pedestrian']['best_f1_on_all_data']['recall'], 1.0)
