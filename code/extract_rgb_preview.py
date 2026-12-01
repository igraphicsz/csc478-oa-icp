"""Extract a coloured subsample of a few Semantic3D scans, for figures only.

    python extract_rgb_preview.py [scan ...]

Reads   <data>/raw/<scan>_intensity_rgb.7z
Writes  <data>/preview/<scan>_rgb.npz with xyz (N, 3) float32 and rgb (N, 3) uint8:
        a 5 cm voxel subsample (first point per voxel) of the whole scan.
The unpacked text is deleted afterwards. Experiments never read these files.
"""
import sys
import time

import numpy as np
import pandas as pd
import py7zr

from oaicp.paths import semantic3d_dir

DATA = semantic3d_dir()
VOXEL = 0.05
SCANS = ['bildstein_station1', 'domfountain_station1', 'untermaederbrunnen_station1']


def extract(name):
    out = DATA / 'preview' / f'{name}_rgb.npz'
    if out.exists():
        return f'{name}: exists'
    t0 = time.time()
    archive = next((DATA / 'raw').glob(f'{name}_*intensity_rgb.7z'))
    tmp = DATA / 'tmp' / f'{name}_rgb'
    tmp.mkdir(parents=True, exist_ok=True)
    with py7zr.SevenZipFile(archive) as z:
        z.extractall(path=tmp)
    txt = next(tmp.glob('*.txt'))
    seen = {}
    xyz_parts, rgb_parts = [], []
    for df in pd.read_csv(txt, sep=' ', header=None, usecols=[0, 1, 2, 4, 5, 6],
                          chunksize=4_000_000, engine='c'):
        a = df.to_numpy()
        keys = np.floor(a[:, :3] / VOXEL).astype(np.int64)
        _, first = np.unique(keys, axis=0, return_index=True)
        xyz_parts.append(a[first, :3].astype(np.float32))
        rgb_parts.append(a[first, 3:6].astype(np.uint8))
    xyz = np.concatenate(xyz_parts); rgb = np.concatenate(rgb_parts)
    keys = np.floor(xyz / VOXEL).astype(np.int64)        # voxels split across chunks
    _, first = np.unique(keys, axis=0, return_index=True)
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, xyz=xyz[first], rgb=rgb[first])
    txt.unlink()
    tmp.rmdir()
    return f'{name}: {len(first):,} points in {time.time() - t0:.0f}s'


if __name__ == '__main__':
    for name in sys.argv[1:] or SCANS:
        print(extract(name), flush=True)
