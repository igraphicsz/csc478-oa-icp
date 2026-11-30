"""The registration methods compared in the project.

All methods share one loop (`_register`): nearest-neighbour matching with a
cKDTree, a correspondence-selection rule, the SVD (Kabsch) update, and the same
stopping rule (relative change of the selected pairs' mean squared error below
TOL, or MAX_ITER iterations, per pyramid level). Only the selection rule and
the optional pyramid differ, so correspondence selection is the experimental
variable (proposal, section 5.1).

Methods
  icp            all nearest-neighbour pairs (Besl and McKay)
  trimmed(xi)    keep the ceil(xi N) pairs with the smallest residuals (TrICP)
  auto_trimmed   TrICP with xi chosen by minimising psi(xi) = e(xi) / xi^(1+lambda)
                 over [0.3, 1] with a golden-section search, one full TrICP run
                 per evaluated xi (Chetverikov et al., 2005)
  auto_trimmed_inner
                 cheaper variant: psi minimised at every iteration over all
                 candidate xi from the sorted residuals (one run)
  oracle         TrICP with xi = the trial's true usable ratio rho_gt
  oa_icp         proposed: reciprocal pairs + median/MAD cutoff + 3-level pyramid
"""
from dataclasses import dataclass, field
import math
import time

import numpy as np
from scipy.spatial import cKDTree

from .geometry import kabsch

MAX_ITER = 50
TOL = 1e-5
MIN_PAIRS = 6
LAMBDA = 2.0
XI_RANGE = (0.3, 1.0)
MAD_SCALE = 1.4826
PYRAMID = (0.25, 0.5, 1.0)   # fraction of points kept per level


@dataclass
class Result:
    R: np.ndarray
    t: np.ndarray
    iters: int
    runtime: float                      # seconds
    failed: bool = False                # fewer than MIN_PAIRS pairs at some point
    rho_hat: float = float('nan')       # selected source points / all source points
    selected: np.ndarray = None         # indices of source points used in the last update
    xi: float = float('nan')            # trim ratio used (TrICP variants)
    rho_tau: float = float('nan')       # OA-ICP: fraction of all NN residuals <= tau
    history: list = field(default_factory=list)   # (R, t, selected) per iteration, if asked


# ---------------------------------------------------------------- selection rules
# Each rule gets the transformed source Pk, the NN distances d and indices j into
# Q, and a context; it returns the indices of the source points to keep.

def select_all(Pk, d, j, ctx):
    return np.arange(len(Pk))


def select_trim(xi):
    def rule(Pk, d, j, ctx):
        m = max(MIN_PAIRS, int(math.ceil(xi * len(d))))
        return np.argpartition(d, m - 1)[:m] if m < len(d) else np.arange(len(d))
    return rule


def best_xi(d, lo=XI_RANGE[0], hi=XI_RANGE[1], lam=LAMBDA):
    """argmin over xi in [lo, hi] of psi(xi) = e(xi) / xi^(1+lam), with e(xi)
    the mean squared residual of the ceil(xi N) smallest ones."""
    n = len(d)
    d2 = np.sort(d) ** 2
    m = np.arange(1, n + 1)
    e = np.cumsum(d2) / m
    xi = m / n
    ok = (xi >= lo - 1e-12) & (xi <= hi + 1e-12)
    psi = e[ok] / xi[ok] ** (1 + lam)
    return float(xi[ok][np.argmin(psi)])


def select_auto_inner(Pk, d, j, ctx):
    xi = best_xi(d)
    ctx['xi'] = xi
    return select_trim(xi)(Pk, d, j, ctx)


def select_mad(kappa, reciprocal):
    def rule(Pk, d, j, ctx):
        cand = np.arange(len(Pk))
        if reciprocal:
            # nearest source point of each matched target point: query the
            # target moved back into the source's own frame, so the source
            # tree is built once (rigid motions keep distances).
            R, t = ctx['R'], ctx['t']
            back = (ctx['Q'][j] - t) @ R           # R^T (q - t), row-wise
            _, i_back = ctx['tree_P'].query(back)
            cand = cand[i_back == cand]
        if len(cand) < MIN_PAIRS:
            return cand
        r = d[cand]
        m = np.median(r)
        s = MAD_SCALE * np.median(np.abs(r - m))
        tau = m + kappa * s
        ctx['rho_tau'] = float(np.mean(d <= tau))   # all NN pairs under the cutoff
        return cand[r <= tau]
    return rule


# ---------------------------------------------------------------- the shared loop

def _level(P, Q, R, t, rule, record, history, tree_Q=None, tree_P=None):
    tree_Q = tree_Q if tree_Q is not None else cKDTree(Q)
    ctx = {'Q': Q, 'tree_P': tree_P}
    prev = None
    sel = np.arange(len(P))
    it = 0
    for it in range(1, MAX_ITER + 1):
        Pk = P @ R.T + t
        d, j = tree_Q.query(Pk)
        ctx['R'], ctx['t'] = R, t
        sel = rule(Pk, d, j, ctx)
        if len(sel) < MIN_PAIRS:
            return R, t, it, sel, True, ctx
        dR, dt = kabsch(Pk[sel], Q[j[sel]])
        R, t = dR @ R, dR @ t + dt
        if record:
            history.append((R.copy(), t.copy(), sel.copy()))
        err = float(np.mean(d[sel] ** 2))
        if prev is not None and abs(prev - err) <= TOL * max(prev, 1e-12):
            break
        prev = err
    return R, t, it, sel, False, ctx


def _register(P, Q, rule, pyramid=(1.0,), needs_tree_P=False, record=False, seed=0):
    t0 = time.perf_counter()
    R, t = np.eye(3), np.zeros(3)
    rng = np.random.default_rng(seed)
    history, iters, failed, sel, ctx = [], 0, False, None, {}
    for frac in pyramid:
        if frac < 1.0:
            ip = np.sort(rng.choice(len(P), max(MIN_PAIRS, int(frac * len(P))), replace=False))
            iq = np.sort(rng.choice(len(Q), max(MIN_PAIRS, int(frac * len(Q))), replace=False))
            Pl, Ql = P[ip], Q[iq]
        else:
            ip, Pl, Ql = None, P, Q
        tree_P = cKDTree(Pl) if needs_tree_P else None
        h0 = len(history)
        R, t, it, sel, failed, ctx = _level(Pl, Ql, R, t, rule, record, history, tree_P=tree_P)
        if ip is not None:   # history keeps indices into the full source cloud
            history[h0:] = [(hR, ht, ip[hs]) for hR, ht, hs in history[h0:]]
        iters += it
        if failed:
            break
        if ip is not None:
            sel = ip[sel]
    runtime = time.perf_counter() - t0
    res = Result(R, t, iters, runtime, failed, history=history)
    if sel is not None and not failed and pyramid[-1] == 1.0:
        res.selected = sel
        res.rho_hat = len(sel) / len(P)
    res.xi = ctx.get('xi', float('nan'))
    if pyramid[-1] == 1.0 and not failed:
        res.rho_tau = ctx.get('rho_tau', float('nan'))
    return res


# ---------------------------------------------------------------- public methods

def icp(P, Q, record=False, **_):
    return _register(P, Q, select_all, record=record)


def trimmed(P, Q, xi, record=False, **_):
    res = _register(P, Q, select_trim(xi), record=record)
    res.xi = xi
    return res


def oracle(P, Q, rho_gt, record=False, **_):
    return trimmed(P, Q, max(rho_gt, 0.05), record=record)


def auto_trimmed(P, Q, record=False, tol=0.01, **_):
    """Outer golden-section search for xi; every evaluation is a full TrICP run
    from the initial pose, scored by psi(xi) at its final pose."""
    t0 = time.perf_counter()
    cache = {}

    def run(xi):
        xi = round(xi, 4)
        if xi not in cache:
            res = trimmed(P, Q, xi)
            d, _ = cKDTree(Q).query(P @ res.R.T + res.t)
            m = max(MIN_PAIRS, int(math.ceil(xi * len(d))))
            e = float(np.mean(np.sort(d)[:m] ** 2))
            cache[xi] = (e / xi ** (1 + LAMBDA), res)
        return cache[xi]

    g = (5 ** 0.5 - 1) / 2
    a, b = XI_RANGE
    c, d = b - g * (b - a), a + g * (b - a)
    while b - a > tol:
        if run(c)[0] < run(d)[0]:
            b, d = d, c
            c = b - g * (b - a)
        else:
            a, c = c, d
            d = a + g * (b - a)
    run(1.0)  # include the end point xi = 1 (plain ICP) as in a bounded search
    xi_best = min(cache, key=lambda x: cache[x][0])
    res = cache[xi_best][1]
    if record:
        res = trimmed(P, Q, xi_best, record=True)
    iters = sum(r.iters for _, r in cache.values())
    res.iters, res.runtime, res.xi = iters, time.perf_counter() - t0, xi_best
    res.selected = None
    res.rho_hat = xi_best
    return res


def auto_trimmed_inner(P, Q, record=False, **_):
    return _register(P, Q, select_auto_inner, record=record)


def oa_icp(P, Q, kappa=2.0, reciprocal=True, pyramid=True, record=False, seed=0, **_):
    levels = PYRAMID if pyramid else (1.0,)
    return _register(P, Q, select_mad(kappa, reciprocal), pyramid=levels,
                     needs_tree_P=reciprocal, record=record, seed=seed)


def mad_only(P, Q, kappa=2.0, **kw):
    return oa_icp(P, Q, kappa=kappa, reciprocal=False, pyramid=False, **kw)


# ---------------------------------------------------------------- learned selection (prototype)

def select_learned(model, thr=0.5, min_keep=MIN_PAIRS):
    """Keep pairs whose predicted inlier probability is >= thr (see
    docs/learned_selection.md). If fewer than min_keep pass, keep the
    min_keep most probable, so a poor start does not stop the run."""
    from .features import pair_features

    def rule(Pk, d, j, ctx):
        prob = model.predict_proba(pair_features(Pk, d, j, ctx))[:, 1]
        keep = np.nonzero(prob >= thr)[0]
        if len(keep) < min_keep:
            keep = np.argsort(-prob)[:min_keep]
        ctx['rho_tau'] = float(np.mean(prob >= thr))
        return keep
    return rule


def learned_icp(P, Q, model, thr=0.5, pyramid=True, record=False, seed=0, **_):
    levels = PYRAMID if pyramid else (1.0,)
    return _register(P, Q, select_learned(model, thr), pyramid=levels,
                     needs_tree_P=True, record=record, seed=seed)
