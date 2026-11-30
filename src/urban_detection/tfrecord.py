"""Minimal TFRecord / tf.train.Example reader, so the dataset can be analysed without TensorFlow."""
import struct

import numpy as np


def read_records(path):
    """Yield the raw bytes of each record. Checksums are not verified."""
    with open(path, 'rb') as f:
        while True:
            header = f.read(12)  # uint64 length + uint32 crc
            if not header:
                return
            if len(header) < 12:
                raise ValueError(f'Truncated TFRecord file: {path}')
            length = struct.unpack('<Q', header[:8])[0]
            data = f.read(length)
            if len(data) < length or len(f.read(4)) < 4:
                raise ValueError(f'Truncated TFRecord file: {path}')
            yield data


def _varint(buf, pos):
    result = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _fields(buf):
    """Yield (field number, wire type, value) for one protobuf message."""
    pos = 0
    while pos < len(buf):
        key, pos = _varint(buf, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _varint(buf, pos)
        elif wire == 2:
            size, pos = _varint(buf, pos)
            value, pos = buf[pos:pos + size], pos + size
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            value, pos = buf[pos:pos + size], pos + size
        else:
            raise ValueError(f'Unsupported protobuf wire type {wire}')
        yield number, wire, value


def _feature(buf):
    # Feature: 1 = BytesList, 2 = FloatList, 3 = Int64List; each stores its values in field 1.
    for kind, _, payload in _fields(buf):
        values = []
        for _, wire, value in _fields(payload):
            if kind == 1:
                values.append(bytes(value))
            elif kind == 2:
                values.extend(np.frombuffer(value, dtype='<f4').tolist())
            elif wire == 0:
                values.append(value)
            else:  # packed int64
                pos = 0
                while pos < len(value):
                    item, pos = _varint(value, pos)
                    values.append(item)
        if kind == 3:
            values = [v - (1 << 64) if v >= 1 << 63 else v for v in values]
        return values
    return []


def parse_example(data: bytes) -> dict:
    """Decode a serialized tf.train.Example into {feature name: list of values}."""
    result = {}
    for number, _, features in _fields(data):
        if number != 1:
            continue
        for _, _, entry in _fields(features):  # map<string, Feature>
            parts = {n: v for n, _, v in _fields(entry)}
            result[bytes(parts[1]).decode()] = _feature(parts.get(2, b''))
    return result
