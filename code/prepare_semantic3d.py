"""Convert Semantic3D scans (.7z of 'x y z intensity r g b' text) to voxel-
downsampled .npz files.

    python prepare_semantic3d.py [--voxel 0.05] [--jobs 4]

Reads   <data>/raw/*.7z   (<data>: see oaicp/paths.py; SEMANTIC3D_DIR overrides)
Writes  <data>/npz/<scan>_v<voxel cm>.npz  with
        points (M, 3) float32 in metres: the centroid of each occupied voxel,
        count  (M,)  int32: raw points per voxel.
The unpacked text (about 1-1.7 GB per scan) is deleted after conversion.
Coordinates are kept exactly as provided (the scanner's own frame, or a
common site frame if the dataset co-registered the stations).
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import py7zr

from oaicp.paths import semantic3d_dir

DATA = semantic3d_dir()
CHUNK = 4_000_000


def voxelize(xyz, voxel):
    keys = np.floor(xyz / voxel).astype(np.int64)
    uniq, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(uniq), 3))
    np.add.at(sums, inv.ravel(), xyz)
    return uniq, sums, cnt


def convert(args):
    archive, voxel = args
    name = archive.name.replace('_xyz_intensity_rgb.7z', '').replace('_intensity_rgb.7z', '')
    out = DATA / 'npz' / f'{name}_v{int(round(voxel * 100))}.npz'
    if out.exists():
        return f'{name}: exists'
    t0 = time.time()
    tmp = DATA / 'tmp' / name
    tmp.mkdir(parents=True, exist_ok=True)
    with py7zr.SevenZipFile(archive) as z:
        z.extractall(path=tmp)
    txt = next(tmp.glob('*.txt'))
    keys, sums, cnts, n_raw = [], [], [], 0
    for df in pd.read_csv(txt, sep=' ', header=None, usecols=[0, 1, 2],
                          dtype=np.float64, chunksize=CHUNK, engine='c'):
        xyz = df.to_numpy()
        n_raw += len(xyz)
        k, s, c = voxelize(xyz, voxel)
        keys.append(k); sums.append(s); cnts.append(c)
    K = np.concatenate(keys); S = np.concatenate(sums); C = np.concatenate(cnts)
    uniq, inv = np.unique(K, axis=0, return_inverse=True)
    inv = inv.ravel()
    tot = np.zeros((len(uniq), 3)); np.add.at(tot, inv, S)
    cnt = np.bincount(inv, weights=C).astype(np.int32)
    pts = (tot / cnt[:, None]).astype(np.float32)
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, points=pts, count=cnt, raw_points=n_raw, voxel=voxel)
    txt.unlink()
    tmp.rmdir()
    return f'{name}: {n_raw:,} raw -> {len(pts):,} voxels in {time.time() - t0:.0f}s'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--voxel', type=float, default=0.05)
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    archives = sorted((DATA / 'raw').glob('*.7z'))
    with Pool(a.jobs) as p:
        for msg in p.imap_unordered(convert, [(f, a.voxel) for f in archives]):
            print(msg, flush=True)
