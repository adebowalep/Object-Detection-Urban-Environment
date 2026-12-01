import ast

import nbformat
import numpy as np

from conftest import ROOT
from test_tfrecord import pb2  # noqa: F401  (fixture: real tf.train.Example wire format)
from urban_detection import yolo

NOTEBOOK = ROOT / '3_extensions/yolo/1_yolo_benchmark.ipynb'


def test_labels_are_remapped_and_centred():
    lines = yolo.label_lines(np.array([[0.1, 0.2, 0.3, 0.6], [0.0, 0.0, 0.5, 0.5]]), [4, 1])
    assert lines[0] == '2 0.400000 0.200000 0.400000 0.200000'
    assert lines[1].startswith('0 ')


def test_ground_truth_and_detections_use_pixels_and_dataset_ids():
    frame = {'width': 640, 'height': 320, 'boxes': np.array([[0.5, 0.25, 1.0, 0.5]]), 'labels': [4],
             'area': [], 'is_crowd': []}
    truth = yolo.coco_ground_truth([frame])
    assert truth['annotations'][0]['bbox'] == [160.0, 160.0, 160.0, 160.0]
    assert truth['annotations'][0]['area'] == 25600.0 and truth['annotations'][0]['category_id'] == 4
    det = yolo.coco_detections(1, [(160, 160, 320, 320)], [0.9], [2])[0]
    assert det['category_id'] == 4 and det['bbox'] == [160.0, 160.0, 160.0, 160.0]


def test_conversion_writes_matching_images_and_labels(pb2, tmp_path):  # noqa: F811
    import struct
    example = pb2.Example()
    f = example.features.feature
    f['image/encoded'].bytes_list.value.append(b'\xff\xd8fake')
    f['image/width'].int64_list.value.append(640)
    f['image/height'].int64_list.value.append(640)
    for key, value in zip(('ymin', 'xmin', 'ymax', 'xmax'), (0.1, 0.1, 0.2, 0.2)):
        f[f'image/object/bbox/{key}'].float_list.value.append(value)
    f['image/object/class/label'].int64_list.value.append(2)
    data = example.SerializeToString()
    (tmp_path / 'a.tfrecord').write_bytes(struct.pack('<Q', len(data)) + b'0000' + data + b'0000')
    frames = yolo.convert_split(tmp_path, tmp_path / 'out', 'val')
    assert frames[0]['path'].name == 'val_000000.jpg' and frames[0]['path'].exists()
    assert (tmp_path / 'out/labels/val/val_000000.txt').read_text().startswith('1 0.150000')


def test_notebook_and_job_code_are_valid_and_guarded():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == 'code':
            ast.parse('\n'.join('pass' if line.startswith('%') else line for line in cell.source.split('\n')))
    assert 'CONFIRM_LAUNCH = False' in NOTEBOOK.read_text()
    for path in (ROOT / '3_extensions/yolo/source_dir/train.py', ROOT / 'scripts/check_coco_eval.py'):
        ast.parse(path.read_text())
