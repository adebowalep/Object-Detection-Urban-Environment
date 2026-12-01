"""TensorBoard event files for the YOLO runs. Needs only the tensorboard package."""
import csv
import time
from pathlib import Path


def read_rows(results_csv) -> list:
    """Ultralytics' results.csv as a list of {column: number}."""
    with Path(results_csv).open() as f:
        return [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(f)]


class Writer:
    def __init__(self, log_dir):
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
        self.events = EventFileWriter(str(log_dir))

    def _add(self, step: int, **value):
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        self.events.add_event(Event(wall_time=time.time(), step=step,
                                    summary=Summary(value=[Summary.Value(**value)])))

    def row(self, row: dict):
        """One epoch: every column except the epoch number and the elapsed time."""
        for tag, value in row.items():
            if tag not in ('epoch', 'time'):
                self._add(int(row['epoch']), tag=tag, simple_value=value)
        self.events.flush()

    def image(self, path, step: int = 0):
        from tensorboard.compat.proto.summary_pb2 import Summary
        self._add(step, tag=f'images/{Path(path).stem}', image=Summary.Image(
            encoded_image_string=Path(path).read_bytes()))
        self.events.flush()

    def close(self):
        self.events.close()
