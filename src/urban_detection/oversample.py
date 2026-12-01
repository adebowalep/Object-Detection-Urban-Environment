"""Repeat training records that contain a rare class. Training data only."""
import random
import struct
from pathlib import Path

from .tfrecord import parse_example


def framed_records(path):
    """Yield (frame, data): the record exactly as stored, checksums included, and its payload."""
    with open(path, 'rb') as f:
        while True:
            header = f.read(12)
            if not header:
                return
            if len(header) < 12:
                raise ValueError(f'Truncated TFRecord file: {path}')
            length = struct.unpack('<Q', header[:8])[0]
            body = f.read(length + 4)
            if len(body) < length + 4:
                raise ValueError(f'Truncated TFRecord file: {path}')
            yield header + body, body[:length]


def write_extra_copies(files, destination: Path, class_id: int, copies: int, shards: int = 8, seed: int = 0) -> dict:
    """Write `copies` extra copies of every record containing `class_id` into shuffled shard files.

    Frames are copied byte for byte, so their checksums stay valid."""
    matching, total = [], 0
    for path in files:
        for frame, data in framed_records(path):
            total += 1
            if class_id in parse_example(data).get('image/object/class/label', []):
                matching.append(frame)
    if not matching:
        raise ValueError(f'No record contains class {class_id}')
    extra = matching * copies
    random.Random(seed).shuffle(extra)
    destination.mkdir(parents=True, exist_ok=True)
    written = []
    for i in range(shards):
        target = destination / f'extra_class{class_id}_{i:02d}.tfrecord'
        target.write_bytes(b''.join(extra[i::shards]))
        written.append(target)
    return {'original_images': total, 'images_with_class': len(matching), 'extra_images': len(extra),
            'share_before': len(matching) / total,
            'share_after': (len(matching) + len(extra)) / (total + len(extra)), 'files': written}
