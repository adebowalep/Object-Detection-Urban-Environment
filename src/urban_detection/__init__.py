"""Helpers for the urban object detection project.

Only the standard library is imported at module level (plus NumPy/OpenCV where
needed), so everything here can be tested without AWS or TensorFlow.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / 'experiments'
FIGURES = ROOT / 'reports' / 'figures'
OUTPUTS = ROOT / 'outputs'

# Class ids in the dataset label map. Id 3 is not used.
CATEGORY_INDEX = {
    1: {'id': 1, 'name': 'vehicle'},
    2: {'id': 2, 'name': 'pedestrian'},
    4: {'id': 4, 'name': 'cyclist'},
}
