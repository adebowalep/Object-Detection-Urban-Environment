#!/usr/bin/env python3
"""Regenerate reports/ and the README results block from measured results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from urban_detection.report import build_reports

build_reports()
