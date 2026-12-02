import json

import numpy as np
import pytest

from conftest import ROOT
from urban_detection import failure_analysis as fa


def test_wilson_interval_known_values():
    low, high = fa.wilson_interval(1, 42)
    assert low == pytest.approx(0.0042, abs=1e-3) and high == pytest.approx(0.1232, abs=1e-3)
    assert fa.wilson_interval(0, 10)[0] == 0.0 and fa.wilson_interval(10, 10)[1] == 1.0


@pytest.mark.parametrize('args', [(1, 0), (5, 3), (-1, 3)])
def test_wilson_interval_rejects_impossible_counts(args):
    with pytest.raises(ValueError):
        fa.wilson_interval(*args)


def test_class_balance_on_the_measured_split():
    stats = json.loads((ROOT / 'reports' / 'dataset_stats.json').read_text())
    balance = fa.class_balance(stats)
    assert balance['train']['objects'] == {'vehicle': 27907, 'pedestrian': 8015, 'cyclist': 214}
    assert balance['val']['vehicle_to_cyclist_ratio'] == pytest.approx(5963 / 42)
    assert sum(balance['val']['share_of_objects'].values()) == pytest.approx(1.0)


def test_checkpoint_curve_is_ordered_by_checkpoint_index():
    curve = fa.checkpoint_curve(ROOT / 'experiments' / 'faster_rcnn_resnet50')
    assert [p['checkpoint'] for p in curve] == [1, 2, 3, 4, 5]
    assert curve[-1]['mAP'] == pytest.approx(0.1061, abs=1e-4) and 'step' not in curve[0]


def test_score_recall_counts_boxes_not_images():
    diagnosis = json.loads((ROOT / 'reports' / 'cyclist_diagnosis_faster_rcnn.json').read_text())
    recall = fa.score_recall(diagnosis)
    assert recall['val']['recall_at_0.6'] == pytest.approx(1 / 42)
    assert recall['train']['recall_at_0.6'] == pytest.approx(17 / 214)


def test_oversampling_raised_training_recall_but_not_validation_recall():
    """The finding behind 'memorisation': checked against both saved diagnoses, not asserted in prose."""
    base = fa.score_recall(json.loads((ROOT / 'reports' / 'cyclist_diagnosis_faster_rcnn.json').read_text()))
    over = fa.score_recall(json.loads((ROOT / 'reports' / 'cyclist_diagnosis_oversampled.json').read_text()))
    assert over['train']['count_at_0.6'] > 4 * base['train']['count_at_0.6']
    assert over['val']['count_at_0.6'] == base['val']['count_at_0.6'] == 1


def test_generalisation_gap_has_intervals():
    clip = json.loads((ROOT / 'outputs' / 'yolo_cyclist_clip_summary.json').read_text())
    gap = fa.generalisation_gap(clip)
    assert gap['val']['found_at_0.6'] == 6
    low, high = gap['val']['ci95_at_0.6']
    assert low < 6 / 42 < high and high - low > 0.15  # 42 boxes: the interval is wide


def test_box_sizes_buckets_and_empty_class():
    boxes = {'big': [[0.0, 0.0, 0.5, 0.5]],                      # 320 x 320 px: large
             'small': [[0.0, 0.0, 0.025, 0.025]] * 3,             # 16 x 16 px: small
             'none': []}
    sizes = fa.box_sizes(boxes)
    assert sizes['big']['share_large'] == 1.0 and sizes['big']['median_height_px'] == pytest.approx(320)
    assert sizes['small']['share_small'] == 1.0 and sizes['small']['count'] == 3
    assert sizes['none'] == {'count': 0}


def test_box_sizes_respects_image_size():
    sizes = fa.box_sizes({'a': np.array([[0.0, 0.0, 0.1, 0.2]])}, width=1000, height=500)
    assert sizes['a']['median_height_px'] == pytest.approx(50) and sizes['a']['median_width_px'] == pytest.approx(200)


def test_assemble_marks_unavailable_analysis_as_pending():
    result = fa.assemble()
    assert str(result['box_sizes']).startswith('pending')
    assert set(result['score_recall']) == {'efficientdet_d1', 'faster_rcnn_resnet50', 'faster_rcnn_resnet50_cyclist'}


def test_committed_analysis_is_current():
    committed = json.loads((ROOT / 'reports' / 'cyclist_analysis.json').read_text())
    assert committed == json.loads(json.dumps(fa.assemble()))


def test_segment_concentration_groups_frames_by_file():
    clip = {'splits': {'val': {}}, 'frames': [
        {'split': 'val', 'frame': 'a.tfrecord#0', 'labelled': 1, 'matched': 1},
        {'split': 'val', 'frame': 'a.tfrecord#1', 'labelled': 1, 'matched': 0},
        {'split': 'val', 'frame': 'b.tfrecord#0', 'labelled': 2, 'matched': 0},
        {'split': 'train', 'frame': 'c.tfrecord#0', 'labelled': 9, 'matched': 9}]}
    val = fa.segment_concentration(clip)['val']
    assert val['segments'] == 2
    assert val['by_segment'] == [{'frames': 2, 'labelled': 2, 'found': 1}, {'frames': 1, 'labelled': 2, 'found': 0}]


def test_validation_cyclists_come_from_four_segments():
    """Measured on the saved clip summaries; if this changes, the report text must change too."""
    clip = json.loads((ROOT / 'outputs' / 'yolo_cyclist_clip_summary.json').read_text())
    split = fa.segment_concentration(clip)
    assert split['val']['segments'] == 4 and split['train']['segments'] == 22
    assert sorted((s['labelled'] for s in split['val']['by_segment']), reverse=True) == [20, 11, 9, 2]
