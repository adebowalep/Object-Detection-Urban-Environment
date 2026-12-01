#!/usr/bin/env python3
"""Write TensorBoard event files for a finished YOLO run from its results.csv. Free: nothing is retrained.

    python scripts/yolo_tensorboard.py 3_extensions/yolo/results/matched/output/results.csv logs/yolo_matched
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from urban_detection.yolo_tb import Writer, read_rows


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    source, target = sys.argv[1], Path(sys.argv[2])
    if target.exists() and any(target.iterdir()):
        raise SystemExit(f'{target} already has files; choose an empty folder.')
    rows = read_rows(source)
    writer = Writer(target)
    for row in rows:
        writer.row(row)
    writer.close()
    print(f'Wrote {len(rows)} epochs to {target}')


if __name__ == '__main__':
    main()
