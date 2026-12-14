"""Resolve the local path to the external Semantic3D scans.

Set SEMANTIC3D_DIR to choose. Otherwise the first that exists of
  <repo>/data/semantic3d        (the default on a new machine)
  D:/datasets/semantic3d        (the original Windows laptop)
and <repo>/data/semantic3d if neither exists yet. Layout below it:
  raw/   *.7z archives as downloaded (download_semantic3d.py)
  npz/   5 cm voxel scans (prepare_semantic3d.py)
  geotr/ GeoTransformer inputs and outputs (run_experiments.py export, geotr_run.sh)
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def semantic3d_dir() -> Path:
    env = os.environ.get('SEMANTIC3D_DIR')
    if env:
        return Path(env)
    for cand in (REPO / 'data' / 'semantic3d', Path('D:/datasets/semantic3d')):
        if cand.exists():
            return cand
    return REPO / 'data' / 'semantic3d'
