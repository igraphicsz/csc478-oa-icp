"""Figures, LaTeX tables and headline numbers for one dataset.

    python analysis.py <bunny|semantic3d|semantic3d_test|cross>

Reads  ../results/<ds>/{main,timing,tuning,nocutoff}.csv
Writes ../figures/<ds>_*.pdf|png, ../report/tables/<ds>_*.tex,
       ../results/<ds>/numbers.json
Intervals are 95% percentile bootstrap intervals over trials (2,000
resamples); paired differences resample whole trials.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / 'figures', ROOT / 'report' / 'tables'
FIG.mkdir(exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# all methods, in table order; the first eight are plotted (validated palette order)
METHODS = ['OA-ICP', 'ICP', 'TrICP-auto', 'Welsch-ICP', 'KC', 'CPD', 'GICP', 'GeoTransformer',
           'TrICP-fixed', 'TrICP-auto-inner', 'TrICP-oracle', 'P2Plane-ICP']
PLOTTED = METHODS[:8]
COLORS = dict(zip(PLOTTED, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300',
                            '#6250d6', '#e34948']))
MARKERS = dict(zip(PLOTTED, ['o', 's', '^', 'D', 'v', 'P', 'X', '*']))
LABELS = {'OA-ICP': 'OA-ICP (ours)', 'ICP': 'ICP', 'TrICP-fixed': 'TrICP fixed',
          'TrICP-auto': 'TrICP auto (outer search)', 'TrICP-auto-inner': 'TrICP auto (per iter.)',
          'TrICP-oracle': 'TrICP oracle', 'Welsch-ICP': 'Welsch-kernel ICP', 'KC': 'Kernel correlation',
          'CPD': 'CPD', 'GICP': 'Generalized ICP', 'P2Plane-ICP': 'Point-to-plane ICP',
          'GeoTransformer': 'GeoTransformer (pretrained)'}
SHORT = {'OA-ICP': 'OA', 'ICP': 'ICP', 'TrICP-auto': 'TrA', 'Welsch-ICP': 'Wel', 'KC': 'KC',
         'CPD': 'CPD', 'GICP': 'GICP', 'GeoTransformer': 'GeoT', 'TrICP-fixed': 'TrF',
         'TrICP-auto-inner': 'TrAi', 'TrICP-oracle': 'TrO', 'P2Plane-ICP': 'P2Pl'}
ABLATION = ['abl:MAD', 'abl:MAD+pyramid', 'abl:MAD+recip', 'abl:recip+pyramid', 'OA-ICP']
ABL_LABELS = {'abl:MAD': 'MAD cutoff only', 'abl:MAD+pyramid': '+ pyramid',
              'abl:MAD+recip': '+ reciprocal', 'abl:recip+pyramid': 'reciprocal + pyramid, no cutoff',
              'OA-ICP': '+ reciprocal + pyramid (OA-ICP)'}
INK, MUTED, GRID = '#1f1f1e', '#6b6a64', '#e4e3de'
RNG = np.random.default_rng(0)
B = 2000
SPEC_COLS = ['spec_overlap', 'spec_outlier', 'spec_noise', 'spec_rot_deg', 'seed', 'method']

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': MUTED,
    'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'legend.frameon': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
})


def factors(ds):
    unit = 'cm' if ds == 'bunny' else 'm'
    return {'overlap': ('Geometric overlap (%)', lambda v: 100 * v),
            'outlier': ('Outlier rate (%)', lambda v: 100 * v),
            'noise': (f'Added noise std ({unit})', lambda v: v),
            'rot_deg': ('Initial rotation (deg)' if ds == 'bunny' else 'Initial yaw (deg)', lambda v: v)}


def boot_ci(x, stat=np.mean):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    idx = RNG.integers(0, len(x), size=(B, len(x)))
    s = x[idx].mean(1) if stat is np.mean else np.apply_along_axis(stat, 1, x[idx])
    return float(stat(x)), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def unique_trials(d):
    """The base condition appears in all four sweeps; count each trial once.
    A trial is identified by its spec (and, for real pairs, the pair) and seed."""
    cols = [c for c in SPEC_COLS + ['spec_pair'] if c in d.columns]
    return d.drop_duplicates(cols)


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf')
    fig.savefig(FIG / f'{name}.png')
    plt.close(fig)


def present(df, ms):
    have = set(df.method.unique())
    return [m for m in ms if m in have]


# ---------------------------------------------------------------- figures

def fig_sweeps(ds, df, metric, ylabel, stat, log=False):
    sw = df[df.experiment == 'sweep']
    F = factors(ds)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True)
    for ax, (factor, (xl, conv)) in zip(axes, F.items()):
        d = sw[sw.factor == factor]
        levels = sorted(d.lvn.unique())
        for m in present(df, PLOTTED):
            cis = [boot_ci(d[(d.lvn == lv) & (d.method == m)][metric], stat) for lv in levels]
            ys, lo, hi = (np.array([c[k] for c in cis]) for k in range(3))
            if metric in ('success', 'strict'):
                ys, lo, hi = 100 * ys, 100 * lo, 100 * hi
            x = [conv(v) for v in levels]
            ax.plot(x, ys, color=COLORS[m], marker=MARKERS[m], ms=5, lw=2.2 if m == 'OA-ICP' else 1.3,
                    label=LABELS[m], zorder=3 if m == 'OA-ICP' else 2,
                    markeredgecolor='white', markeredgewidth=0.7)
            if m == 'OA-ICP':
                ax.fill_between(x, lo, hi, color=COLORS[m], alpha=0.12, lw=0)
        ax.set_xlabel(xl)
        ax.set_xticks([conv(v) for v in levels])
        if log:
            ax.set_yscale('log')
    axes[0].set_ylabel(ylabel)
    if metric in ('success', 'strict'):
        axes[0].set_ylim(-3, 103)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.13), fontsize=8.5,
               handlelength=1.8, columnspacing=1.2)
    fig.tight_layout()
    save(fig, f'{ds}_{metric}_sweeps')


def fig_cross(df):
    """Real station pairs: success against initial yaw."""
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    levels = sorted(df.lvn.unique())
    for m in present(df, PLOTTED):
        ys = [100 * df[(df.lvn == lv) & (df.method == m)].success.mean() for lv in levels]
        ax.plot(levels, ys, color=COLORS[m], marker=MARKERS[m], ms=5,
                lw=2.2 if m == 'OA-ICP' else 1.3, label=LABELS[m], markeredgecolor='white')
    ax.set_xlabel('Initial yaw (deg)'); ax.set_ylabel('Success rate (%)'); ax.set_ylim(-3, 103)
    ax.set_xticks(levels)
    ax.legend(fontsize=7.5, loc='center left', bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    save(fig, 'cross_success')


def fig_runtime(ds, tm):
    exps = list(dict.fromkeys(tm.experiment))
    fig, axes = plt.subplots(1, len(exps), figsize=(5.2 * len(exps), 3.4), sharey=True, squeeze=False)
    order = present(tm, METHODS)[::-1]
    for ax, exp in zip(axes[0], exps):
        d = tm[tm.experiment == exp]
        for i, m in enumerate(order):
            c = boot_ci(d[d.method == m].runtime_ms, np.median)
            col = COLORS.get(m, MUTED)
            ax.plot([c[1], c[2]], [i, i], color=col, lw=2, solid_capstyle='round')
            ax.plot(c[0], i, marker=MARKERS.get(m, 'o'), color=col, ms=6, markeredgecolor='white')
            ax.text(c[2] * 1.15, i, f'{c[0]:.0f} ms', va='center', color=INK, fontsize=7.5)
        ax.set_xscale('log')
        ax.set_title(exp, fontsize=9, color=INK, loc='left')
        ax.set_xlabel('Median runtime per registration (ms, log)')
        ax.grid(axis='y', visible=False)
    axes[0][0].set_yticks(range(len(order)))
    axes[0][0].set_yticklabels([LABELS[m] for m in order])
    fig.tight_layout()
    save(fig, f'{ds}_runtime')


def fig_rho(ds, df):
    d = df[df.experiment == 'sweep']
    s = d[d.method == 'OA-ICP']
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.1), sharex=True, sharey=True)
    for ax, col, title in zip(axes, ['rho_hat', 'rho_tau'],
                              [r'OA-ICP $\hat\rho$ (accepted reciprocal pairs)',
                               r'$\hat\rho_\tau$ (all pairs under $\tau$)']):
        ok = s.success.astype(bool)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls='--')
        ax.scatter(s.rho_gt[ok], s[col][ok], s=9, color=COLORS['OA-ICP'], alpha=0.5, lw=0, label='success')
        ax.scatter(s.rho_gt[~ok], s[col][~ok], s=12, facecolor='none', edgecolor=INK, lw=0.6, label='failure')
        err = np.nanmedian(np.abs(s[col][ok] - s.rho_gt[ok]))
        ax.set_title(title, fontsize=9, loc='left', color=INK)
        ax.text(0.98, 0.04, f'median |error| = {err:.3f}', transform=ax.transAxes, ha='right', fontsize=8)
        ax.set_xlabel(r'True usable ratio $\rho_{gt}$')
        ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    axes[0].set_ylabel('Estimate'); axes[0].legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    save(fig, f'{ds}_rho')


# ---------------------------------------------------------------- tables

def level_str(ds, f, lv):
    if f in ('overlap', 'outlier'):
        return f'{100 * float(lv):.0f}\\%'
    if f == 'noise':
        return f'{float(lv):.2f} {"cm" if ds == "bunny" else "m"}'
    if f in ('rot_deg', 'cross'):
        return f'{float(lv):.0f}$^\\circ$'
    return {'hard-15deg': '15$^\\circ$', 'hard-30deg': '30$^\\circ$'}.get(lv, str(lv))


def table_success(ds, df):
    ms = present(df, METHODS)
    rows = []
    if ds == 'cross':
        groups = [('cross', lv) for lv in sorted(df.lvn.unique())]
    else:
        sw = df[df.experiment == 'sweep']
        groups = [(f, lv) for f in factors(ds) for lv in sorted(sw[sw.factor == f].lvn.unique())]
        groups += [('combined', lv) for lv in ['hard-15deg', 'hard-30deg']]
    name = {'overlap': 'Overlap', 'outlier': 'Outliers', 'noise': 'Noise', 'rot_deg': 'Rotation',
            'combined': 'Combined', 'cross': 'Yaw'}
    for f, lv in groups:
        if f == 'cross':
            d = df[df.lvn == lv]
        elif f == 'combined':
            d = df[(df.factor == 'combined') & (df.level == lv)]
        else:
            d = df[(df.factor == f) & (df.lvn == lv)]
        vals = {m: 100 * d[d.method == m].success.mean() for m in ms}
        best = max(v for k, v in vals.items() if k != 'TrICP-oracle')
        cells = [(f'\\textbf{{{vals[m]:.0f}}}' if m != 'TrICP-oracle' and vals[m] == best else f'{vals[m]:.0f}')
                 for m in ms]
        rows.append(f'{name[f]} & {level_str(ds, f, lv)} & ' + ' & '.join(cells) + r' \\')
    head = ' & '.join(SHORT[m] for m in ms)
    (TAB / f'{ds}_success.tex').write_text(
        '\\begin{tabular}{ll' + 'r' * len(ms) + '}\n\\toprule\nFactor & Level & ' + head
        + ' \\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n', encoding='utf-8')


def table_overall(ds, df, tm):
    d = unique_trials(df[df.experiment.isin(['sweep', 'cross'])])
    exp0 = tm.experiment.iloc[0] if tm is not None and len(tm) else None
    lines, out = [], {}
    for m in present(df, METHODS):
        s = d[d.method == m]
        succ, strict = boot_ci(s.success), boot_ci(s.strict)
        rot = boot_ci(s.e_rot, np.median)
        rt = (np.median(tm[(tm.method == m) & (tm.experiment == exp0)].runtime_ms)
              if tm is not None and m in set(tm.method) else np.median(s.runtime_ms))
        out[m] = dict(success=succ, strict=strict, med_rot=rot, runtime=float(rt))
        # Without a separate idle-machine timing run, the main run's times (many processes in
        # parallel) are not comparable with the other datasets, so the table shows none.
        rt_s = f'{rt:.0f}' if tm is not None else '--'
        lines.append(f'{LABELS[m]} & {100 * succ[0]:.0f} \\scriptsize[{100 * succ[1]:.0f}, {100 * succ[2]:.0f}] & '
                     f'{100 * strict[0]:.0f} & {rot[0]:.2f} & {rt_s} \\\\')
    (TAB / f'{ds}_overall.tex').write_text(
        '\\begin{tabular}{lrrrr}\n\\toprule\nMethod & Success (\\%) & Strict (\\%) & Median $e_R$ ($^\\circ$) & '
        'Runtime (ms) \\\\\n\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n', encoding='utf-8')
    return out


def table_ablation(ds, df):
    d = df[df.experiment.isin(['sweep', 'combined', 'cross'])]
    subsets = {'All': unique_trials(d)}
    if ds != 'cross':
        subsets.update({
            'Overlap $\\le$ 70\\%': d[(d.factor == 'overlap') & (d.lvn <= 0.7)],
            'Outliers $\\ge$ 20\\%': d[(d.factor == 'outlier') & (d.lvn >= 0.2)],
            'Rotation $\\ge$ 30$^\\circ$': d[(d.factor == 'rot_deg') & (d.lvn >= 30)],
            'Combined': d[d.factor == 'combined']})
    else:
        subsets['Yaw $\\ge$ 30$^\\circ$'] = d[d.lvn >= 30]
    lines, out = [], {}
    for m in ABLATION:
        cells = []
        for k, s in subsets.items():
            v = 100 * s[s.method == m].success.mean()
            cells.append(f'{v:.0f}')
            out.setdefault(m, {})[k] = v
        cells.append(f'{np.nanmedian(d[d.method == m].precision):.2f}')
        lines.append(f'{ABL_LABELS[m]} & ' + ' & '.join(cells) + r' \\')
    (TAB / f'{ds}_ablation.tex').write_text(
        '\\begin{tabular}{l' + 'r' * (len(subsets) + 1) + '}\n\\toprule\nVariant & ' + ' & '.join(subsets)
        + ' & Precision \\\\\n\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n', encoding='utf-8')
    return out


def paired(df, a, b, mask=None):
    """Paired difference in success, a - b, over distinct trials: the base
    condition appears in all four sweeps but is counted once."""
    d = df if mask is None else df[mask]
    key = [c for c in SPEC_COLS + ['spec_pair'] if c in d.columns and c != 'method']
    pa = d[d.method == a].drop_duplicates(key).set_index(key).success.astype(float)
    pb = d[d.method == b].drop_duplicates(key).set_index(key).success.astype(float)
    diff = (pa - pb.reindex(pa.index)).dropna().values
    return boot_ci(diff)


def main(ds):
    R = ROOT / 'results' / ds
    df = pd.read_csv(R / 'main.csv')
    if (R / 'nocutoff.csv').exists() and 'abl:recip+pyramid' not in set(df.method):
        # the no-cutoff ablation, run after main.csv (run_experiments.py <ds> nocutoff)
        df = pd.concat([df, pd.read_csv(R / 'nocutoff.csv')], ignore_index=True)
    df['lvn'] = pd.to_numeric(df.level, errors='coerce')
    if ds == 'cross':
        df['lvn'] = df.spec_rot_deg
    tm = pd.read_csv(R / 'timing.csv') if (R / 'timing.csv').exists() else None
    if tm is not None and 'GeoTransformer' in set(df.method):
        g = df[df.method == 'GeoTransformer']
        gt_rt = [dict(experiment=e, seed=0, method='GeoTransformer', runtime_ms=v, iters=0)
                 for e in tm.experiment.unique() for v in g.runtime_ms.values[:200]]
        tm = pd.concat([tm, pd.DataFrame(gt_rt)], ignore_index=True)
    if ds != 'cross':
        fig_sweeps(ds, df, 'success', 'Success rate (%)', np.mean)
        fig_sweeps(ds, df, 'e_rot', 'Median rotation error (deg)', np.median, log=True)
        fig_rho(ds, df)
    else:
        fig_cross(df)
    if tm is not None:
        fig_runtime(ds, tm)
    table_success(ds, df)
    numbers = dict(overall=table_overall(ds, df, tm), ablation=table_ablation(ds, df))
    mask_all = df.experiment.isin(['sweep', 'cross'])
    numbers['paired_vs_OA'] = {m: paired(df, 'OA-ICP', m, mask_all) for m in present(df, METHODS) if m != 'OA-ICP'}
    if (R / 'tuning.json').exists():
        numbers['tuning'] = json.loads((R / 'tuning.json').read_text())
    if 'scene' in df.columns:
        numbers['by_scene'] = (df[mask_all].groupby(['scene', 'method']).success.mean().unstack(0)
                               .round(3).to_dict())
    if ds == 'cross':
        # sites from Semantic3D's training set (also behind the synthetic pairs and the
        # tuning) against the test-set sites added later, which nothing was tuned on
        from crossstation import TRAIN_SITES
        d = unique_trials(df[mask_all])
        d['group'] = np.where(d.scene.str.split('_').str[0].isin(TRAIN_SITES), 'train sites', 'test sites')
        numbers['by_group'] = {g: {m: dict(success=boot_ci(s[s.method == m].success),
                                           strict=boot_ci(s[s.method == m].strict),
                                           pairs=int(s.spec_pair.nunique()))
                                   for m in present(df, METHODS)}
                               for g, s in d.groupby('group')}
    (R / 'numbers.json').write_text(json.dumps(numbers, indent=1))
    print(json.dumps(numbers['overall'], indent=0)[:3000])


if __name__ == '__main__':
    main(sys.argv[1])
