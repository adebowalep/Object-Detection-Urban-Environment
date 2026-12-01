import numpy as np

from test_tfrecord import pb2  # noqa: F401  (fixture: real tf.train.Example wire format)
from urban_detection import cyclist_clip as clip


def record(labels, boxes, pb2):  # noqa: F811
    import struct
    ex = pb2.Example()
    ex.features.feature['image/object/class/label'].int64_list.value.extend(labels)
    for i, key in enumerate(('ymin', 'xmin', 'ymax', 'xmax')):
        ex.features.feature[f'image/object/bbox/{key}'].float_list.value.extend([b[i] for b in boxes])
    ex.features.feature['image/encoded'].bytes_list.value.append(b'jpeg')
    data = ex.SerializeToString()
    return struct.pack('<Q', len(data)) + b'crc1' + data + b'crc2'


def test_only_frames_with_the_class_and_only_its_boxes(pb2, tmp_path):  # noqa: F811
    path = tmp_path / 'a.tfrecord'
    path.write_bytes(record([1], [(0, 0, .5, .5)], pb2)
                     + record([1, 4], [(0, 0, .5, .5), (.5, .5, 1, 1)], pb2))
    (name, encoded, boxes), = clip.labelled_frames([path], 4)
    assert name == 'a.tfrecord#1' and encoded == b'jpeg'
    assert boxes.tolist() == [[.5, .5, 1, 1]]


def test_match_counts_each_label_once_and_needs_class_score_and_overlap():
    truth = [[0, 0, .5, .5]]
    boxes = [[0, 0, .5, .5], [0, 0, .5, .45], [.6, .6, .9, .9], [0, 0, .5, .5], [0, 0, .5, .5]]
    classes = np.array([4, 4, 4, 2, 4])
    scores = np.array([.9, .8, .7, .99, .6])  # the last is not above the threshold
    assert clip.match(truth, boxes, classes, scores, 4, .6) == {
        'labelled': 1, 'drawn': 3, 'matched': 1, 'unmatched': 2}


def test_every_validation_frame_is_shown_and_totals_include_hidden_training_frames():
    rows = [{'split': 'val', 'labelled': 1, 'matched': 0, 'unmatched': 0},
            {'split': 'train', 'labelled': 2, 'matched': 0, 'unmatched': 1},
            {'split': 'train', 'labelled': 1, 'matched': 1, 'unmatched': 0}]
    report = clip.summarise(rows, 4)
    assert report['val']['frames_shown'] == 1 and report['val']['cyclist_boxes_found'] == 0
    assert report['train']['frames_shown'] == 1 and report['train']['labelled_cyclist_boxes'] == 3
    assert report['train']['cyclist_detections_not_matching_a_label'] == 1


def test_banner_marks_the_top_without_changing_size_or_input():
    image = np.full((640, 640, 3), 200, dtype=np.uint8)
    marked = clip.add_banner(image, 'train', 4)
    assert marked.shape == image.shape and (image == 200).all()
    assert (marked[0] == 0).all() and (marked[:30] == 255).any() and (marked[100:] == 200).all()
