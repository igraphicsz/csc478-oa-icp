"""Features of nearest-neighbour pairs for learned correspondence selection.

All features are scale-free (normalised by the target's median point spacing
or by the residual distribution), so a model trained on one dataset can be
applied to another. Per-cloud geometry (normals, eigenvalue shape, density)
is computed once and carried along with the pose.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

K_NEIGH = 20

FEATURE_NAMES = [
    'd_over_med', 'd_over_spacing', 'd_quantile', 'd_robust_z', 'second_ratio', 'mutual',
    'normal_cos', 'p2plane_frac',
    'p_lin', 'p_plan', 'p_scat', 'q_lin', 'q_plan', 'q_scat', 'plan_diff',
    'log_density_ratio', 'med_over_spacing', 'mutual_frac',
]


@dataclass
class CloudGeom:
    normals: np.ndarray     # (N, 3) unit, in the frame the cloud had when computed
    shape: np.ndarray       # (N, 3) linearity, planarity, scattering
    density: np.ndarray     # (N,) distance to the 10th neighbour
    spacing: float          # median nearest-neighbour distance


def cloud_geometry(X, k=K_NEIGH):
    k = min(k, len(X))
    tree = cKDTree(X)
    dist, idx = tree.query(X, k=k)
    nb = X[idx]                                     # (N, k, 3)
    c = nb - nb.mean(1, keepdims=True)
    C = np.einsum('nki,nkj->nij', c, c) / k
    w, V = np.linalg.eigh(C)                        # ascending eigenvalues
    w = np.maximum(w, 1e-12)
    l0, l1, l2 = w[:, 0], w[:, 1], w[:, 2]
    shape = np.stack([(l2 - l1) / l2, (l1 - l0) / l2, l0 / l2], 1)
    dens = dist[:, min(10, k - 1)]
    return CloudGeom(V[:, :, 0], shape, dens, float(np.median(dist[:, 1])))


def pair_features(Pk, d, j, ctx):
    """Features of the pairs (Pk[i], Q[j[i]]) at the current pose.

    ctx must hold 'Q' and 'tree_P' (source tree in its own frame), 'R', 't'
    (current pose); geometry is computed on first use and cached in ctx, with
    the pose at which the source geometry was computed ('R_geomP')."""
    Q = ctx['Q']
    R, t = ctx['R'], ctx['t']
    if 'geomQ' not in ctx:
        ctx['geomQ'] = cloud_geometry(Q)
        ctx['tree_Q2'] = cKDTree(Q)
    if 'geomP' not in ctx:
        ctx['geomP'] = cloud_geometry(Pk)
        ctx['R_geomP'] = R.copy()
    gP, gQ = ctx['geomP'], ctx['geomQ']
    s = gQ.spacing
    n = len(d)
    eps = 1e-12

    med = np.median(d)
    mad = 1.4826 * np.median(np.abs(d - med)) + eps
    rank = np.empty(n)
    rank[np.argsort(d, kind='stable')] = np.arange(n) / max(n - 1, 1)
    d2, _ = ctx['tree_Q2'].query(Pk, k=2)
    second = d / (d2[:, 1] + eps)

    back = (Q[j] - t) @ R                            # target points in the source frame
    _, ib = ctx['tree_P'].query(back)
    mutual = (ib == np.arange(n)).astype(float)

    nP = gP.normals @ (R @ ctx['R_geomP'].T).T       # source normals at the current pose
    nQ = gQ.normals[j]
    cosn = np.abs(np.einsum('ij,ij->i', nP, nQ))
    p2pl = np.abs(np.einsum('ij,ij->i', nQ, Pk - Q[j])) / (d + eps)

    sp, sq = gP.shape, gQ.shape[j]
    dens = np.log((gP.density + eps) / (gQ.density[j] + eps))
    F = np.column_stack([
        d / (med + eps), d / s, rank, (d - med) / mad, second, mutual,
        cosn, p2pl,
        sp[:, 0], sp[:, 1], sp[:, 2], sq[:, 0], sq[:, 1], sq[:, 2], sp[:, 1] - sq[:, 1],
        dens, np.full(n, med / s), np.full(n, mutual.mean()),
    ]).astype(np.float32)
    return F
