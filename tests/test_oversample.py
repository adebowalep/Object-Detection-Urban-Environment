import struct

from test_tfrecord import pb2  # noqa: F401  (fixture: real tf.train.Example wire format)
from urban_detection.oversample import framed_records, write_extra_copies
from urban_detection.tfrecord import parse_example, read_records


def test_only_matching_records_are_repeated_byte_for_byte(pb2, tmp_path):  # noqa: F811
    frames = []
    for labels in ([1], [1, 4], [2]):
        ex = pb2.Example()
        ex.features.feature['image/object/class/label'].int64_list.value.extend(labels)
        data = ex.SerializeToString()
        frames.append(struct.pack('<Q', len(data)) + b'crc1' + data + b'crc2')
    source = tmp_path / 'a.tfrecord'
    source.write_bytes(b''.join(frames))

    stats = write_extra_copies([source], tmp_path / 'extra', class_id=4, copies=4, shards=3)

    written = [frame for path in stats['files'] for frame, _ in framed_records(path)]
    assert written == [frames[1]] * 4  # checksums preserved
    assert all(4 in parse_example(r)['image/object/class/label'] for p in stats['files'] for r in read_records(p))
    assert stats['images_with_class'] == 1 and stats['extra_images'] == 4
    assert stats['share_after'] == 5 / 7
