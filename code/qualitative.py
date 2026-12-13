"""Qualitative figures and the ICP vs OA-ICP animation.

    python qualitative.py

Examples are picked from ../results/bunny/main.csv by rule (not by eye):
  success example  combined hard-15deg trial with the largest ICP rotation error
                   among those OA-ICP registers successfully;
  failure example  60-degree trial where OA-ICP fails and the MAD-only + pyramid
                   ablation succeeds, with the largest OA-ICP error.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from oaicp import methods as M
from oaicp.geometry import rotation_error_deg
from oaicp.trials import TrialSpec, make_trial
from run_experiments import DATASETS

COMBINED, BASE = DATASETS['bunny']['combined'], DATASETS['bunny']['base']
from analysis import COLORS, MARKERS, INK, MUTED, GRID, save, FIG, ROOT

RES = ROOT / 'results' / 'bunny'

KAPPA = json.loads((RES / 'tuning.json').read_text())['kappa']
TARGET_C, OUT_C, REJ_C = '#7d8794', INK, '#f5c3ad'
VIEW = dict(elev=15, azim=-70)


def pick():
    df = pd.read_csv(RES / 'main.csv')
    w = df.pivot_table(index=['factor', 'level', 'seed'], columns='method',
                       values=['e_rot', 'success'], aggfunc='first')
    hard = w.loc['combined', 'hard-15deg']
    ok = hard[hard[('success', 'OA-ICP')].astype(bool) & ~hard[('success', 'ICP')].astype(bool)]
    s_seed = int(ok[('e_rot', 'ICP')].idxmax())
    rot = w.loc['rot_deg', '60.0']
    bad = rot[~rot[('success', 'OA-ICP')].astype(bool) & rot[('success', 'abl:MAD+pyramid')].astype(bool)]
    f_seed = int(bad[('e_rot', 'OA-ICP')].idxmax())
    return s_seed, f_seed


def ax3d(fig, pos, title):
    ax = fig.add_subplot(*pos, projection='3d')
    ax.view_init(**VIEW)
    ax.set_title(title, fontsize=9, color=INK, loc='left')
    ax.set_axis_off()
    return ax


def draw(ax, tr, R, t, selected=None, lim=None):
    Q = tr.Q
    P = tr.P @ R.T + t
    ax.scatter(*Q.T, s=1.5, color=TARGET_C, alpha=0.6, lw=0)
    g = tr.genuine
    if selected is None:
        ax.scatter(*P[g].T, s=2.5, color=COLORS['ICP'], lw=0)
    else:
        keep = np.zeros(len(P), bool)
        keep[selected] = True
        ax.scatter(*P[g & ~keep].T, s=2.5, color=REJ_C, lw=0)
        ax.scatter(*P[g & keep].T, s=2.5, color=COLORS['OA-ICP'], lw=0)
    ax.scatter(*P[~g].T, s=4, color=OUT_C, marker='x', lw=0.5)
    c = Q.mean(0)
    r = lim or 8
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))


def legend_row(fig, y=0.02, all_pairs=True):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls='', marker='o', color=TARGET_C, label='target Q'),
         Line2D([], [], ls='', marker='o', color=COLORS['ICP'], label='source P (all pairs)'),
         Line2D([], [], ls='', marker='o', color=COLORS['OA-ICP'], label='source, accepted by OA-ICP'),
         Line2D([], [], ls='', marker='o', color=REJ_C, label='source, rejected'),
         Line2D([], [], ls='', marker='x', color=OUT_C, label='injected outlier')]
    if not all_pairs:
        h = [x for x in h if x.get_label() not in ('source P (all pairs)', 'injected outlier')]
    fig.legend(handles=h, loc='lower center', ncol=5, fontsize=8, bbox_to_anchor=(0.5, y))


def fig_example(seed):
    tr = make_trial(COMBINED['hard-15deg'], seed)
    a = M.icp(tr.P, tr.Q)
    b = M.oa_icp(tr.P, tr.Q, kappa=KAPPA, seed=seed)
    fig = plt.figure(figsize=(11, 3.9))
    for i, (R, t, sel, title) in enumerate([
            (np.eye(3), np.zeros(3), None, 'Start (50% overlap, 30% outliers, 15°)'),
            (a.R, a.t, None, f'ICP: $e_R$ = {rotation_error_deg(a.R, tr.R_gt):.1f}°'),
            (b.R, b.t, b.selected, f'OA-ICP: $e_R$ = {rotation_error_deg(b.R, tr.R_gt):.2f}°, '
                                    f'$\\hat\\rho$ = {b.rho_hat:.2f}')]):
        draw(ax3d(fig, (1, 3, i + 1), title), tr, R, t, sel)
    legend_row(fig)
    fig.subplots_adjust(left=0, right=1, top=0.92, bottom=0.1, wspace=0)
    save(fig, 'example_hard')
    return tr, a, b


def trace(res, tr):
    return [rotation_error_deg(R, tr.R_gt) for R, _, _ in res.history]


def fig_failure(seed):
    spec = TrialSpec(**{**BASE.__dict__, 'rot_deg': 60.0})
    tr = make_trial(spec, seed)
    runs = {
        'OA-ICP': M.oa_icp(tr.P, tr.Q, kappa=KAPPA, seed=seed, record=True),
        'MAD + pyramid (no reciprocal)': M.oa_icp(tr.P, tr.Q, kappa=KAPPA, reciprocal=False,
                                                  seed=seed, record=True),
        'TrICP oracle': M.oracle(tr.P, tr.Q, tr.rho_gt, record=True),
    }
    # the ablation and the oracle are not in the main palette: neutral inks, own markers
    cols = [COLORS['OA-ICP'], MUTED, INK]
    mk = [MARKERS['OA-ICP'], 'v', 'P']
    fig = plt.figure(figsize=(11, 3.4))
    ax = fig.add_subplot(1, 3, 1)
    for (name, r), c, m in zip(runs.items(), cols, mk):
        e = [60.0] + trace(r, tr)
        ax.plot(range(len(e)), e, color=c, lw=1.8, label=name, marker=m, ms=3.5, markevery=5)
    ax.axhline(5, color=MUTED, lw=1, ls='--')
    ax.text(1, 6.5, 'success threshold 5°', color=MUTED, fontsize=8)
    ax.set_xlabel('Iteration (all pyramid levels)')
    ax.set_ylabel('Rotation error (deg)')
    ax.legend(fontsize=8, loc='center right')
    ax.set_title('Initial rotation 60°: error per iteration', fontsize=9, loc='left', color=INK)
    oa = runs['OA-ICP']
    R0, t0, s0 = oa.history[0]
    draw(ax3d(fig, (1, 3, 2), f'OA-ICP, iteration 1: {len(s0)} pairs accepted'), tr, R0, t0, s0)
    draw(ax3d(fig, (1, 3, 3), f'OA-ICP, final: $e_R$ = {rotation_error_deg(oa.R, tr.R_gt):.0f}°'),
         tr, oa.R, oa.t, oa.selected)
    legend_row(fig, y=-0.02, all_pairs=False)
    fig.subplots_adjust(left=0.06, right=1, top=0.9, bottom=0.2, wspace=0.05)
    save(fig, 'failure_rot60')
    return {k: dict(e_rot=float(rotation_error_deg(v.R, tr.R_gt)), first_pairs=int(len(v.history[0][2])))
            for k, v in runs.items()}


def animation(seed):
    tr = make_trial(COMBINED['hard-15deg'], seed)
    a = M.icp(tr.P, tr.Q, record=True)
    b = M.oa_icp(tr.P, tr.Q, kappa=KAPPA, seed=seed, record=True)
    ha = [(np.eye(3), np.zeros(3), None)] + a.history
    hb = [(np.eye(3), np.zeros(3), None)] + b.history
    n = max(len(ha), len(hb)) + 12
    fig = plt.figure(figsize=(9, 4.4))
    axes = [ax3d(fig, (1, 2, 1), ''), ax3d(fig, (1, 2, 2), '')]
    legend_row(fig)
    fig.subplots_adjust(left=0, right=1, top=0.9, bottom=0.1, wspace=0)

    def frame(k):
        for ax, h, name in zip(axes, [ha, hb], ['ICP', 'OA-ICP']):
            R, t, sel = h[min(k, len(h) - 1)]
            ax.cla(); ax.set_axis_off(); ax.view_init(**VIEW)
            draw(ax, tr, R, t, sel if name == 'OA-ICP' else None)
            ax.set_title(f'{name}  iteration {min(k, len(h) - 1)}   '
                         f'$e_R$ = {rotation_error_deg(R, tr.R_gt):.1f}°', fontsize=10, loc='left')
        return []

    anim = FuncAnimation(fig, frame, frames=n, interval=180)
    anim.save(FIG / 'icp_vs_oaicp.gif', writer=PillowWriter(fps=6), dpi=90)
    plt.close(fig)


if __name__ == '__main__':
    s_seed, f_seed = pick()
    print('success example seed', s_seed, '| failure example seed', f_seed)
    fig_example(s_seed)
    print(json.dumps(fig_failure(f_seed), indent=1))
    animation(s_seed)
    print('done')
