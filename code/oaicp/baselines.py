"""Baselines added after the proposal review: kernel-based and probabilistic
registration, and Generalized ICP.

  welsch_icp   kernel-weighted ICP: IRLS with the Welsch (Gaussian-kernel)
               weight w = exp(-d^2 / (2 nu^2)), nu annealed from coarse to fine,
               as in Zhang, Yao and Deng, "Fast and Robust ICP" (TPAMI 2022),
               without its Anderson acceleration. Maximising sum_i w_i is the
               maximum-correntropy criterion.
  cpd          Coherent Point Drift, rigid (Myronenko and Song, TPAMI 2010):
               GMM centred on the moving set, EM, uniform outlier weight w.
               probreg implementation.
  kc           kernel correlation (Tsin and Kanade, ECCV 2004), the rigid case
               of the L2 distance between Gaussian mixtures (Jian and Vemuri,
               TPAMI 2011): maximise sum_ij exp(-||R p_i + t - q_j||^2 / s^2)
               over all pairs within 3s, by iteratively reweighted
               multiply-linked Procrustes, with s annealed coarse to fine.
               Our implementation (probreg's GMMReg did not move in our tests).
  gicp         Generalized ICP (Segal, Haehnel and Thrun, RSS 2009), Open3D.
  p2plane      point-to-plane ICP (Chen and Medioni 1992), Open3D.

Every function takes the source P and target Q in their trial frames (no
initial guess: the identity, like the other methods) and returns a
methods.Result. `scale` is a length that sets the method's distance parameters
(the bunny's are in cm, Semantic3D's in m): the median nearest-neighbour
spacing of Q.
"""
import time

import numpy as np
from scipy.spatial import cKDTree

from .methods import Result, MAX_ITER, TOL, MIN_PAIRS


def spacing(Q):
    return float(np.median(cKDTree(Q).query(Q, k=2)[0][:, 1]))


def _weighted_kabsch(P, Q, w):
    w = w / w.sum()
    mp, mq = w @ P, w @ Q
    W = ((Q - mq) * w[:, None]).T @ (P - mp)
    U, _, Vt = np.linalg.svd(W)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, mq - R @ mp


def welsch_icp(P, Q, nu_min_factor=3.0, anneal=0.5, record=False, **_):
    """nu starts at the median initial residual times 3 and halves whenever
    the pose stops moving at the current nu, down to nu_min_factor x spacing."""
    t0 = time.perf_counter()
    tree = cKDTree(Q)
    R, t = np.eye(3), np.zeros(3)
    d, _ = tree.query(P)
    nu_min = nu_min_factor * spacing(Q)
    nu = max(3.0 * float(np.median(d)), nu_min)
    history, it_total, prev = [], 0, None
    while True:
        for _ in range(MAX_ITER):
            it_total += 1
            Pk = P @ R.T + t
            d, j = tree.query(Pk)
            w = np.exp(-d ** 2 / (2 * nu ** 2))
            if (w > 1e-6).sum() < MIN_PAIRS:
                return Result(R, t, it_total, time.perf_counter() - t0, failed=True, history=history)
            dR, dt = _weighted_kabsch(Pk, Q[j], w)
            R, t = dR @ R, dR @ t + dt
            if record:
                history.append((R.copy(), t.copy(), np.nonzero(w > 0.5)[0]))
            err = float(np.sum(w * d ** 2) / w.sum())
            if prev is not None and abs(prev - err) <= TOL * max(prev, 1e-12):
                break
            prev = err
        if nu <= nu_min * (1 + 1e-9) or it_total > 4 * MAX_ITER:
            break
        nu, prev = max(nu * anneal, nu_min), None
    res = Result(R, t, it_total, time.perf_counter() - t0, history=history)
    d, _ = tree.query(P @ R.T + t)
    sel = np.nonzero(np.exp(-d ** 2 / (2 * nu ** 2)) > 0.5)[0]
    res.selected, res.rho_hat = sel, len(sel) / len(P)
    return res


def _probreg_result(P, tf, t0, iters):
    R = np.asarray(tf.rot)
    s = float(getattr(tf, 'scale', 1.0))
    t = np.asarray(tf.t)
    if abs(s - 1.0) > 1e-6:          # rigid in probreg may carry scale 1 only
        R = R * s
    return Result(R, t, iters, time.perf_counter() - t0)


def cpd(P, Q, w=0.3, maxiter=100, max_points=2000, seed=0, **_):
    """w: weight of the uniform outlier component (0 = no outliers)."""
    from probreg import cpd as _cpd
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    Ps = P if len(P) <= max_points else P[rng.choice(len(P), max_points, replace=False)]
    Qs = Q if len(Q) <= max_points else Q[rng.choice(len(Q), max_points, replace=False)]
    out = _cpd.registration_cpd(Ps, Qs, 'rigid', w=w, maxiter=maxiter, tol=1e-6, update_scale=True)
    tf = out.transformation
    # probreg's fixed-scale rigid CPD diverged in our tests, so the scale is
    # estimated (it stays within 1 +/- 0.02) and dropped: R, t are used as is
    res = Result(np.asarray(tf.rot), np.asarray(tf.t), maxiter, time.perf_counter() - t0)
    res.xi = float(tf.scale)
    return res


def gmmreg(P, Q, max_points=1000, seed=0, **_):
    from probreg import l2dist_regs
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    Ps = P if len(P) <= max_points else P[rng.choice(len(P), max_points, replace=False)]
    Qs = Q if len(Q) <= max_points else Q[rng.choice(len(Q), max_points, replace=False)]
    tf = l2dist_regs.registration_gmmreg(Ps, Qs, 'rigid')
    return _probreg_result(P, tf, t0, 0)


def _o3d(P, Q, kind, max_dist, knn=20):
    import open3d as o3d
    reg = o3d.pipelines.registration
    t0 = time.perf_counter()
    src, tgt = o3d.geometry.PointCloud(), o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(P)
    tgt.points = o3d.utility.Vector3dVector(Q)
    crit = reg.ICPConvergenceCriteria(relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=MAX_ITER * 2)
    if kind == 'gicp':
        for pc in (src, tgt):
            pc.estimate_covariances(o3d.geometry.KDTreeSearchParamKNN(knn))
        out = reg.registration_generalized_icp(
            src, tgt, max_dist, np.eye(4),
            reg.TransformationEstimationForGeneralizedICP(), crit)
    else:
        tgt.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn))
        out = reg.registration_icp(src, tgt, max_dist, np.eye(4),
                                   reg.TransformationEstimationPointToPlane(), crit)
    T = np.asarray(out.transformation)
    res = Result(T[:3, :3].copy(), T[:3, 3].copy(), MAX_ITER * 2, time.perf_counter() - t0)
    res.rho_hat = float(out.fitness)
    return res


def gicp(P, Q, max_dist_factor=10.0, **_):
    """max correspondence distance = factor x median NN spacing of Q
    (factor chosen on the development set)."""
    return _o3d(P, Q, 'gicp', max_dist_factor * spacing(Q))


def p2plane(P, Q, max_dist_factor=10.0, **_):
    return _o3d(P, Q, 'p2plane', max_dist_factor * spacing(Q))


def kc(P, Q, s_min_factor=2.0, anneal=0.5, max_points=2000, seed=0, record=False, **_):
    """Kernel correlation. s starts at the median initial NN residual and
    halves when the weighted error stops changing, down to
    s_min_factor x spacing."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    Ps = P if len(P) <= max_points else P[rng.choice(len(P), max_points, replace=False)]
    Qs = Q if len(Q) <= max_points else Q[rng.choice(len(Q), max_points, replace=False)]
    tq = cKDTree(Qs)
    R, t = np.eye(3), np.zeros(3)
    s_min = s_min_factor * spacing(Qs)
    s = max(float(np.median(tq.query(Ps)[0])), s_min)
    it, prev = 0, None
    history = []
    while True:
        for _ in range(MAX_ITER):
            it += 1
            Pk = Ps @ R.T + t
            M = cKDTree(Pk).sparse_distance_matrix(tq, 3 * s, output_type='ndarray')
            if len(M) < MIN_PAIRS:
                return Result(R, t, it, time.perf_counter() - t0, failed=True)
            i, j, dist = M['i'], M['j'], M['v']
            w = np.exp(-dist ** 2 / s ** 2)
            dR, dt = _weighted_kabsch(Pk[i], Qs[j], w)
            R, t = dR @ R, dR @ t + dt
            if record:
                history.append((R.copy(), t.copy(), None))
            score = float(w.sum())
            if prev is not None and abs(score - prev) <= TOL * max(prev, 1e-12):
                break
            prev = score
        if s <= s_min * (1 + 1e-9) or it > 4 * MAX_ITER:
            break
        s, prev = max(s * anneal, s_min), None
    return Result(R, t, it, time.perf_counter() - t0, history=history)
