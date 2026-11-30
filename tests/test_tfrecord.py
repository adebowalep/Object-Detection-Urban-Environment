import importlib
import shutil
import struct
import subprocess
import sys

import pytest

from urban_detection.dataset import analyse_split, decode_frame
from urban_detection.tfrecord import parse_example, read_records

# Same wire format as tensorflow/core/example/{example,feature}.proto
PROTO = '''syntax = "proto3";
message BytesList { repeated bytes value = 1; }
message FloatList { repeated float value = 1 [packed = true]; }
message Int64List { repeated int64 value = 1 [packed = true]; }
message Feature { oneof kind { BytesList bytes_list = 1; FloatList float_list = 2; Int64List int64_list = 3; } }
message Features { map<string, Feature> feature = 1; }
message Example { Features features = 1; }
'''


@pytest.fixture(scope='module')
def pb2(tmp_path_factory):
    if not shutil.which('protoc'):
        pytest.skip('protoc not installed')
    folder = tmp_path_factory.mktemp('proto')
    (folder / 'tiny_example.proto').write_text(PROTO)
    subprocess.run(['protoc', 'tiny_example.proto', '--python_out=.'], cwd=folder, check=True)
    sys.path.insert(0, str(folder))
    yield importlib.import_module('tiny_example_pb2')
    sys.path.remove(str(folder))


def make_example(pb2, labels):
    import cv2
    import numpy as np
    ex = pb2.Example()
    f = ex.features.feature
    f['image/encoded'].bytes_list.value.append(cv2.imencode('.png', np.full((64, 64, 3), 10, np.uint8))[1].tobytes())
    f['image/object/class/label'].int64_list.value.extend(labels)
    for key, value in (('ymin', 0.1), ('xmin', 0.2), ('ymax', 0.6), ('xmax', 0.7)):
        f[f'image/object/bbox/{key}'].float_list.value.extend([value] * len(labels))
    f['negative'].int64_list.value.append(-5)
    return ex.SerializeToString()


def write(path, records):
    path.write_bytes(b''.join(struct.pack('<Q', len(r)) + b'\0' * 4 + r + b'\0' * 4 for r in records))


def test_parser_matches_protobuf(pb2, tmp_path):
    write(tmp_path / 'a.tfrecord', [make_example(pb2, [1, 4]), make_example(pb2, [])])
    records = list(read_records(tmp_path / 'a.tfrecord'))
    parsed = parse_example(records[0])
    assert parsed['image/object/class/label'] == [1, 4] and parsed['negative'] == [-5]
    assert parsed['image/object/bbox/xmax'] == pytest.approx([0.7, 0.7])
    image, boxes, labels = decode_frame(records[1])
    assert image.shape == (64, 64, 3) and boxes.shape == (0, 4) and labels == []
    summary = analyse_split([tmp_path / 'a.tfrecord'])['summary']
    assert summary['images'] == 2 and summary['class_ids'] == [1, 4]
    assert summary['objects_per_class'] == {'vehicle': 1, 'cyclist': 1}


def test_truncated_file_is_an_error(tmp_path):
    (tmp_path / 'bad.tfrecord').write_bytes(struct.pack('<Q', 100) + b'\0' * 10)
    with pytest.raises(ValueError):
        list(read_records(tmp_path / 'bad.tfrecord'))
