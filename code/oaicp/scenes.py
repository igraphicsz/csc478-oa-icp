"""Controlled registration trials on Semantic3D outdoor scans (metres).

Semantic3D (Hackel et al., 2017) gives each terrestrial laser scan in its own
scanner frame; the stations of one site are not co-registered. A controlled
trial therefore cuts two *virtual stations* out of ONE real scan, so the true
pose is exact:

1. pick a scan (from the trial seed) and a centre point on it;
2. place two virtual stations on the horizontal plane, a baseline b apart
   around the centre; each keeps the real points within RANGE metres
   (horizontal) of its station, so the overlap is set by b;
3. sample N points independently from each region (no shared points), measure
   the true overlap xi_gt (nearest target point within 2 x median spacing, on
   the clean samples) and keep the trial only within 5 points of the bin;
4. add Gaussian noise (on top of the scanner's own), outliers in the source
   (half uniform in the enlarged box, half in three clusters), and
5. a known start pose: a yaw rotation (a levelled scanner) plus a small random
   tilt, about the source centroid, and a horizontal shift of 8% of the
   region's diagonal (the same fraction as the bunny's 2 cm).

The RMS success threshold uses each trial's own diagonal (Trial.diag).
"""
from dataclasses import dataclass, asdict
from functools import lru_cache
import os
from pathlib import Path
import zlib

import numpy as np
from scipy.spatial import cKDTree

from .geometry import rotation, random_unit
from .trials import Trial, overlap_mask, OVERLAP_TOL

from .paths import semantic3d_dir

DATA = semantic3d_dir() / 'npz'
SCANS = ['bildstein_station1', 'bildstein_station3', 'bildstein_station5',
         'domfountain_station1', 'domfountain_station2', 'domfountain_station3',
         'untermaederbrunnen_station1', 'untermaederbrunnen_station3']
# scans of three other sites from Semantic3D's test set: controlled pairs on
# scenes nothing was tuned or trained on (dataset 'semantic3d_test')
TEST_SCANS = ['marketplacefeldkirch_station1', 'marketplacefeldkirch_station4',
              'marketplacefeldkirch_station7', 'stgallencathedral_station1',
              'stgallencathedral_station3', 'stgallencathedral_station6',
              'castleblatten_station1', 'castleblatten_station5']
RANGE = 15.0          # m, horizontal range of a virtual station
MIN_REGION = 10000    # real points (10 cm voxels) a region must hold
TILT_DEG = 2.0
MAX_ATTEMPTS = 400


@dataclass(frozen=True)
class SceneSpec:
    overlap: float = 0.70
    outlier: float = 0.0
    noise: float = 0.02        # m, added to the scanner's own noise
    rot_deg: float = 15.0      # yaw
    n_points: int = 4000
    scans: tuple = tuple(SCANS)

    def key(self):
        items = sorted((k, v if isinstance(v, tuple) else round(float(v), 6))
                       for k, v in asdict(self).items())
        return zlib.crc32(repr(items).encode())


TRIAL_VOXEL = 0.10    # m: trials sample from a 10 cm voxel copy (memory: one per worker)


@lru_cache(maxsize=8)
def load_scan(name, voxel=TRIAL_VOXEL):
    """Points of a scan (5 cm voxels on disk), thinned to `voxel` (None: as
    stored), and a 2-D k-d tree for range queries."""
    pts = np.load(DATA / f'{name}_v5.npz')['points'].astype(np.float64)
    if voxel:
        _, idx = np.unique(np.floor(pts / voxel).astype(np.int64), axis=0, return_index=True)
        pts = pts[np.sort(idx)]
    return pts, cKDTree(pts[:, :2])


def _region(pts, tree2d, station):
    return np.asarray(tree2d.query_ball_point(station, RANGE), dtype=np.int64)


def _outliers(rng, n, box_lo, box_hi, diag):
    pad = 0.2 * (box_hi - box_lo)
    lo, hi = box_lo - pad, box_hi + pad
    n_uni = n // 2
    uni = rng.uniform(lo, hi, size=(n_uni, 3))
    n_cl = n - n_uni
    centres = rng.uniform(lo, hi, size=(3, 3))
    cl = centres[rng.integers(0, 3, size=n_cl)] + rng.normal(scale=0.032 * diag, size=(n_cl, 3))
    return np.vstack([uni, cl])


def make_scene_trial(spec: SceneSpec, seed: int) -> Trial:
    rng = np.random.default_rng([seed, spec.key()])
    scan = spec.scans[rng.integers(len(spec.scans))]
    pts, tree2d = load_scan(scan)
    n = spec.n_points
    # baseline b giving the target overlap for two discs of radius RANGE:
    # lens area / disc area = (2 acos(u) - 2u sqrt(1-u^2)) / pi, u = b / 2R
    us = np.linspace(0, 1, 2001)
    lens = (2 * np.arccos(us) - 2 * us * np.sqrt(1 - us ** 2)) / np.pi
    for attempt in range(MAX_ATTEMPTS):
        c = pts[rng.integers(len(pts)), :2]
        target = spec.overlap + rng.uniform(-0.04, 0.04)
        b = 2 * RANGE * us[np.argmin(np.abs(lens - target))]
        d = random_unit(rng)[:2]
        d /= np.linalg.norm(d)
        s_q, s_p = c - d * b / 2, c + d * b / 2
        iq, ip = _region(pts, tree2d, s_q), _region(pts, tree2d, s_p)
        if len(iq) < MIN_REGION or len(ip) < MIN_REGION:
            continue
        Qc = pts[rng.choice(iq, n, replace=False)]
        Pc = pts[rng.choice(ip, n, replace=False)]
        ov = overlap_mask(Pc, Qc)
        xi = float(ov.mean())
        if abs(xi - spec.overlap) <= OVERLAP_TOL:
            break
    else:
        raise RuntimeError(f'could not hit overlap bin {spec.overlap} (seed {seed})')

    lo = np.minimum(Pc.min(0), Qc.min(0))
    hi = np.maximum(Pc.max(0), Qc.max(0))
    diag = float(np.linalg.norm(Pc.max(0) - Pc.min(0)))
    Q = Qc + rng.normal(scale=spec.noise, size=Qc.shape)
    P_true = Pc + rng.normal(scale=spec.noise, size=Pc.shape)
    n_out = int(round(spec.outlier / (1 - spec.outlier) * n)) if spec.outlier > 0 else 0
    if n_out:
        P_true = np.vstack([P_true, _outliers(rng, n_out, Pc.min(0), Pc.max(0), diag)])
    genuine = np.zeros(len(P_true), bool); genuine[:n] = True
    overlapping = np.zeros(len(P_true), bool); overlapping[:n] = ov

    yaw = rotation([0, 0, 1], spec.rot_deg * rng.choice([-1, 1]))
    tilt = rotation(random_unit(rng), TILT_DEG)
    S = tilt @ yaw
    h = random_unit(rng); h[2] = 0; h /= np.linalg.norm(h)
    shift = 0.08 * diag * h
    cen = P_true[genuine].mean(0)
    P0 = (P_true - cen) @ S.T + cen + shift
    R_gt = S.T
    t_gt = cen - S.T @ (cen + shift)
    # express both clouds about the target centroid (numerically nicer, and
    # learned models expect clouds near the origin); the pose is unchanged
    o = Q.mean(0)
    P0, Q = P0 - o, Q - o
    t_gt = t_gt + R_gt @ o - o
    return Trial(spec, seed, P0, Q, genuine, overlapping, R_gt, t_gt, xi,
                 float(overlapping.mean()), (scan, round(b, 2)), diag=diag)


# ---------------------------------------------------------------- real cross-station pairs

REF = Path(__file__).resolve().parents[2] / 'results' / 'crossstation_ref.json'
CROSS_RANGE = 30.0     # m around each real scanner


@lru_cache(maxsize=1)
def reference_poses():
    import json
    return json.loads(REF.read_text())


@dataclass(frozen=True)
class CrossSpec:
    pair: str                  # 'src->tgt' key of crossstation_ref.json
    rot_deg: float = 15.0
    n_points: int = 4000

    def key(self):
        return zlib.crc32(repr((self.pair, round(float(self.rot_deg), 6), self.n_points)).encode())


def make_cross_trial(spec: CrossSpec, seed: int) -> Trial:
    """Two real stations of one site. The source is put into the target frame
    with the reference pose, then moved away by a known start pose (yaw +
    small tilt about its centroid, shift 8% of the diagonal). No synthetic
    noise or outliers: the scans' own noise, clutter and occlusions stay."""
    rng = np.random.default_rng([seed, spec.key()])
    src, tgt = spec.pair.split('->')
    T = np.asarray(reference_poses()['pairs'][spec.pair]['T'])
    ps, _ = load_scan(src)
    pt, _ = load_scan(tgt)
    ps = ps[np.linalg.norm(ps[:, :2], axis=1) < CROSS_RANGE]
    pt = pt[np.linalg.norm(pt[:, :2], axis=1) < CROSS_RANGE]
    Qc = pt[rng.choice(len(pt), spec.n_points, replace=False)]
    Pc = ps[rng.choice(len(ps), spec.n_points, replace=False)] @ T[:3, :3].T + T[:3, 3]
    ov = overlap_mask(Pc, Qc)
    diag = float(np.linalg.norm(Pc.max(0) - Pc.min(0)))
    yaw = rotation([0, 0, 1], spec.rot_deg * rng.choice([-1, 1]))
    S = rotation(random_unit(rng), TILT_DEG) @ yaw
    h = random_unit(rng); h[2] = 0; h /= np.linalg.norm(h)
    shift = 0.08 * diag * h
    cen = Pc.mean(0)
    P0 = (Pc - cen) @ S.T + cen + shift
    R_gt, t_gt = S.T, cen - S.T @ (cen + shift)
    o = Qc.mean(0)
    P0, Q = P0 - o, Qc - o
    t_gt = t_gt + R_gt @ o - o
    genuine = np.ones(len(P0), bool)
    return Trial(spec, seed, P0, Q, genuine, ov, R_gt, t_gt, float(ov.mean()),
                 float(ov.mean()), (src, tgt), diag=diag)
