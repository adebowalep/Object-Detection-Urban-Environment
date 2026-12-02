"""Records and plans for controlled experiments.

A record says what was run, on what, with which settings and code. A plan is a proposed experiment that has not
been run: it carries `status: pending` and spending money on it needs the owner's explicit approval.
"""
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import ROOT

PLANS = ROOT / 'configs' / 'experiments'
STATUSES = ('pending', 'running', 'completed', 'rejected')
PLAN_FIELDS = ('name', 'status', 'priority', 'question', 'change', 'held_equal', 'base_run', 'expected_information',
               'cost_estimate_usd', 'cost_basis', 'reproducibility', 'relevance_to_cyclists', 'how_to_run')
PACKAGES = ('numpy', 'opencv-python-headless', 'pycocotools', 'ultralytics', 'torch', 'tensorflow', 'sagemaker', 'boto3')


def git_state(root: Path = ROOT) -> dict:
    """Commit and whether the working tree has uncommitted changes. Unknown outside a Git checkout."""
    def run(*args):
        return subprocess.run(['git', *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {'commit': run('rev-parse', 'HEAD'), 'dirty': bool(run('status', '--porcelain'))}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'dirty': None}


def software_versions() -> dict:
    versions = {'python': platform.python_version(), 'platform': platform.platform()}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def new_record(name: str, config: dict, seed: int | None, dataset: dict, hardware: dict | None = None) -> dict:
    """The fields every finished experiment should carry. Results and artifacts are added after the run."""
    return {
        'experiment': name, 'created': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'git': git_state(), 'software': software_versions(), 'config': config, 'seed': seed,
        'seed_note': None if seed is not None else 'not fixed',
        'dataset': dataset, 'hardware': hardware or {}, 'training_seconds': None, 'metrics': None, 'artifacts': [],
    }


def write_record(record: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=str) + '\n')
    return path


def validate_plan(plan: dict) -> list[str]:
    problems = [f'missing field: {name}' for name in PLAN_FIELDS if name not in plan]
    if plan.get('status') not in STATUSES:
        problems.append(f"status must be one of {STATUSES}")
    if isinstance(plan.get('change'), list):
        problems.append('change must name one factor, as a string; several changes at once cannot be separated')
    if plan.get('status') == 'completed' and not plan.get('result'):
        problems.append('a completed plan must record its result')
    if plan.get('status') == 'pending' and 'approval' not in str(plan.get('how_to_run', '')).lower():
        problems.append('a pending plan must say that running it needs the owner approval')
    return problems


def load_plans(folder: Path = PLANS) -> list[dict]:
    plans = [yaml.safe_load(path.read_text()) for path in sorted(folder.glob('*.yaml'))]
    return sorted(plans, key=lambda plan: plan['priority'])
