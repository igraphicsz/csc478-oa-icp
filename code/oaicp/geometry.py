"""Rigid-transform helpers shared by every method.

Conventions follow the CSC478 ICP tutorial (tut/icp_lib.py): points are in cm,
one point per row, so a cloud is an (N, 3) array, and a pose (R, t) moves a
point p to R p + t, which for a whole cloud is P @ R.T + t.
"""
import numpy as np


def rotation(axis, deg):
    """Rotation matrix about `axis` by `deg` degrees (Rodrigues' formula)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    th = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def random_unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def apply(P, R, t):
    return P @ R.T + t


def kabsch(P, Q):
    """(R, t) minimising sum_i ||R p_i + t - q_i||^2 over rotations: the
    centroid + SVD solution from lecture 6, with the reflection fix."""
    mp, mq = P.mean(0), Q.mean(0)
    W = (Q - mq).T @ (P - mp)                 # 3x3 cross-covariance
    U, _, Vt = np.linalg.svd(W)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, mq - R @ mp


def rotation_error_deg(R_est, R_gt):
    """Angle of R_est R_gt^T in degrees (proposal, eq. 12)."""
    c = (np.trace(R_est @ R_gt.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def fibonacci_sphere(n):
    """n roughly evenly spaced unit vectors (the fixed viewpoint grid)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
