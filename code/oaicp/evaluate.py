"""Metrics (proposal, section 5.3) and the method table used by the experiments."""
import numpy as np

from . import methods as M
from .geometry import rotation_error_deg
from .trials import bbox_diagonal

ROT_OK_DEG = 5.0
RMS_OK_FRAC = 0.02           # of the bunny's (or the trial's) bounding-box diagonal
STRICT_ROT_DEG = 1.0         # a stricter second threshold, reported alongside
STRICT_RMS_FRAC = 0.005


def metrics(trial, res):
    P = trial.P[trial.genuine]
    est = P @ res.R.T + res.t
    true = P @ trial.R_gt.T + trial.t_gt
    rms = float(np.sqrt(((est - true) ** 2).sum(1).mean()))
    e_rot = rotation_error_deg(res.R, trial.R_gt)
    e_t = float(np.linalg.norm(res.t - trial.t_gt))
    diag = trial.diag if getattr(trial, 'diag', None) else bbox_diagonal()
    ok = (not res.failed) and e_rot < ROT_OK_DEG and rms < RMS_OK_FRAC * diag
    strict = (not res.failed) and e_rot < STRICT_ROT_DEG and rms < STRICT_RMS_FRAC * diag
    out = dict(e_rot=e_rot, e_t=e_t, rms=rms, success=bool(ok), strict=bool(strict), failed=bool(res.failed),
               iters=res.iters, runtime_ms=1000 * res.runtime,
               rho_hat=res.rho_hat, rho_gt=trial.rho_gt,
               rho_err=abs(res.rho_hat - trial.rho_gt), xi=res.xi,
               rho_tau=res.rho_tau, rho_tau_err=abs(res.rho_tau - trial.rho_gt),
               xi_gt=trial.xi_gt)
    if res.selected is not None and len(res.selected):
        good = trial.overlapping[res.selected]
        out['precision'] = float(good.mean())                     # selected that are usable
        out['recall'] = float(good.sum() / max(trial.overlapping.sum(), 1))
    else:
        out['precision'] = out['recall'] = float('nan')
    return out


def method_table(kappa, xi_fixed, gicp_factor=10.0, cpd_w=0.3, extended=True):
    """name -> callable(trial) for the main comparison. extended adds the
    kernel-based and GICP baselines requested in the proposal review."""
    from . import baselines as Bl
    t = {
        'ICP': lambda tr: M.icp(tr.P, tr.Q),
        'TrICP-fixed': lambda tr: M.trimmed(tr.P, tr.Q, xi_fixed),
        'TrICP-auto': lambda tr: M.auto_trimmed(tr.P, tr.Q),
        'TrICP-auto-inner': lambda tr: M.auto_trimmed_inner(tr.P, tr.Q),
        'TrICP-oracle': lambda tr: M.oracle(tr.P, tr.Q, tr.rho_gt),
        'OA-ICP': lambda tr: M.oa_icp(tr.P, tr.Q, kappa=kappa, seed=tr.seed),
    }
    if extended:
        t.update({
            'Welsch-ICP': lambda tr: Bl.welsch_icp(tr.P, tr.Q),
            'KC': lambda tr: Bl.kc(tr.P, tr.Q, seed=tr.seed),
            'CPD': lambda tr: Bl.cpd(tr.P, tr.Q, w=cpd_w, seed=tr.seed),
            'GICP': lambda tr: Bl.gicp(tr.P, tr.Q, max_dist_factor=gicp_factor),
            'P2Plane-ICP': lambda tr: Bl.p2plane(tr.P, tr.Q, max_dist_factor=gicp_factor),
        })
    return t


def ablation_table(kappa):
    return {
        'MAD': lambda tr: M.oa_icp(tr.P, tr.Q, kappa, reciprocal=False, pyramid=False),
        'MAD+recip': lambda tr: M.oa_icp(tr.P, tr.Q, kappa, reciprocal=True, pyramid=False),
        'MAD+pyramid': lambda tr: M.oa_icp(tr.P, tr.Q, kappa, reciprocal=False, pyramid=True, seed=tr.seed),
        # reciprocal pairs on the pyramid with the cutoff switched off
        'recip+pyramid': lambda tr: M.oa_icp(tr.P, tr.Q, float('inf'), seed=tr.seed),
        'OA-ICP': lambda tr: M.oa_icp(tr.P, tr.Q, kappa, seed=tr.seed),
    }
