"""Generate reproducible Stanford Bunny registration trials.

Each trial is two partial scans of the course bunny (code/data/icp_bunny.npz,
from the tutorial's tut/assets/; 8,000 points with normals, in cm) seen from
two viewpoints of a fixed grid:

1. pick a viewpoint pair whose overlap is near the target bin, keep the points
   whose normals face each virtual sensor (as in the tutorial's scene 4);
2. sample source P and target Q independently;
3. measure the true geometric overlap xi_gt on the clean samples and keep the
   trial only if it is within 5 percentage points of the bin, else try again;
4. add Gaussian noise to both clouds;
5. add outliers to the source (half uniform in an enlarged bounding box, half
   in a few tight clusters, standing in for background surfaces);
6. move the source by a known rigid motion (rotation about its centroid by
   rot_deg about a random axis, plus a shift of shift_cm in a random direction).

Everything is drawn from numpy.random.default_rng((seed, condition)), so a
trial is fully determined by its spec and seed, and every method sees the
same clouds.
"""
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path
import zlib

import numpy as np
from scipy.spatial import cKDTree

from .geometry import rotation, random_unit, fibonacci_sphere

BUNNY = Path(__file__).resolve().parents[1] / 'data' / 'icp_bunny.npz'

N_VIEWS = 64              # viewpoint grid size
FACING = 0.1              # a point is seen if n . v > FACING (tutorial's rule)
OVERLAP_TOL = 0.05        # keep trials within 5 points of the bin
OVERLAP_NN_FACTOR = 2.0   # overlap threshold = factor x median NN spacing of Q
MAX_ATTEMPTS = 400


@dataclass(frozen=True)
class TrialSpec:
    overlap: float = 0.70     # target geometric-overlap bin
    outlier: float = 0.0      # fraction of the final source cloud that is outliers
    noise: float = 0.05       # Gaussian noise std per coordinate, cm
    rot_deg: float = 15.0     # initial rotation error, degrees
    shift_cm: float = 2.0     # initial translation error, cm
    n_points: int = 1000      # genuine points per cloud

    def key(self):
        # numbers normalised so that 15 and 15.0 give the same trial
        items = sorted((k, round(float(v), 6)) for k, v in asdict(self).items())
        return zlib.crc32(repr(items).encode())


@dataclass
class Trial:
    spec: TrialSpec
    seed: int
    P: np.ndarray            # source at its start pose, genuine points then outliers
    Q: np.ndarray            # target (fixed)
    genuine: np.ndarray      # bool per source point
    overlapping: np.ndarray  # bool per source point: genuine and inside the overlap
    R_gt: np.ndarray         # true correction: R_gt p + t_gt puts P where it belongs
    t_gt: np.ndarray
    xi_gt: float             # geometric overlap of the genuine source points
    rho_gt: float            # usable ratio: overlapping points / all source points
    views: tuple             # (target view, source view) indices
    diag: float = None       # scale for the RMS success threshold (None: the bunny's)

    @property
    def P_true(self):
        return self.P @ self.R_gt.T + self.t_gt


@lru_cache(maxsize=1)
def bunny():
    d = np.load(BUNNY)
    pts, nrm = d['points'].astype(float), d['normals'].astype(float)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return pts, nrm


@lru_cache(maxsize=1)
def view_grid():
    """Viewpoints, visibility masks and the approximate overlap of each pair
    (fraction of the source view's visible points also seen by the target view)."""
    pts, nrm = bunny()
    V = fibonacci_sphere(N_VIEWS)
    vis = (nrm @ V.T) > FACING                       # (8000, N_VIEWS)
    inter = vis.T.astype(float) @ vis.astype(float)  # |vis_a & vis_b|
    approx = inter / vis.sum(0)[None, :]             # [a, b]: target a, source b
    return V, vis, approx


def bbox_diagonal():
    pts, _ = bunny()
    return float(np.linalg.norm(pts.max(0) - pts.min(0)))


def overlap_mask(P_clean, Q_clean):
    """Source points whose nearest target point is closer than
    OVERLAP_NN_FACTOR x the median nearest-neighbour spacing of Q."""
    tq = cKDTree(Q_clean)
    spacing = np.median(tq.query(Q_clean, k=2)[0][:, 1])
    d, _ = tq.query(P_clean)
    return d <= OVERLAP_NN_FACTOR * spacing


def _outliers(rng, n, pts):
    lo, hi = pts.min(0), pts.max(0)
    pad = 0.2 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    n_uni = n // 2
    uni = rng.uniform(lo, hi, size=(n_uni, 3))
    n_cl = n - n_uni
    if n_cl == 0:
        return uni
    k = 3
    centres = rng.uniform(lo, hi, size=(k, 3))
    which = rng.integers(0, k, size=n_cl)
    cl = centres[which] + rng.normal(scale=0.8, size=(n_cl, 3))
    return np.vstack([uni, cl])


def make_trial(spec: TrialSpec, seed: int) -> Trial:
    pts, _ = bunny()
    V, vis, approx = view_grid()
    rng = np.random.default_rng([seed, spec.key()])
    n = spec.n_points

    # candidate viewpoint pairs whose approximate overlap is near the bin
    a_idx, b_idx = np.nonzero(np.abs(approx - spec.overlap) < 0.10)
    if len(a_idx) == 0:
        raise ValueError(f'no viewpoint pair near overlap {spec.overlap}')
    for _ in range(MAX_ATTEMPTS):
        c = rng.integers(len(a_idx))
        a, b = a_idx[c], b_idx[c]
        ia, ib = np.nonzero(vis[:, a])[0], np.nonzero(vis[:, b])[0]
        Qc = pts[rng.choice(ia, min(n, len(ia)), replace=False)]
        Pc = pts[rng.choice(ib, min(n, len(ib)), replace=False)]
        ov = overlap_mask(Pc, Qc)
        xi = float(ov.mean())
        if abs(xi - spec.overlap) <= OVERLAP_TOL:
            break
    else:
        raise RuntimeError(f'could not hit overlap bin {spec.overlap} (seed {seed})')

    Q = Qc + rng.normal(scale=spec.noise, size=Qc.shape)
    P_true = Pc + rng.normal(scale=spec.noise, size=Pc.shape)

    n_out = int(round(spec.outlier / (1 - spec.outlier) * len(P_true))) if spec.outlier > 0 else 0
    if n_out:
        P_true = np.vstack([P_true, _outliers(rng, n_out, pts)])
    genuine = np.zeros(len(P_true), bool)
    genuine[:len(Pc)] = True
    overlapping = np.zeros(len(P_true), bool)
    overlapping[:len(Pc)] = ov

    # known start pose: P0 = S (P - c) + c + shift; the correction undoes it
    S = rotation(random_unit(rng), spec.rot_deg)
    shift = spec.shift_cm * random_unit(rng)
    cen = P_true[genuine].mean(0)
    P0 = (P_true - cen) @ S.T + cen + shift
    R_gt = S.T
    t_gt = cen - S.T @ (cen + shift)

    return Trial(spec, seed, P0, Q, genuine, overlapping, R_gt, t_gt,
                 xi, float(overlapping.mean()), (int(a), int(b)))
