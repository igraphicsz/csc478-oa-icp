"""Figure, table and numbers for the self-supervised selection extension.

    python learned_analysis.py

Reads  ../results/{bunny,semantic3d,semantic3d_test}/learned/test.csv,
       ../results/semantic3d/learned/{cross.csv,teacher.csv}, the matching main.csv files
Writes ../figures/learned_success.pdf|png, ../report/tables/learned.tex,
       ../results/learned_numbers.json
Test trials: the start-rotation sweep and the two combined conditions (210 per controlled
dataset) and all 200 real station-pair trials; identical trials for every method.
"""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from analysis import ROOT, FIG, TAB, COLORS, MARKERS, MUTED, boot_ci, save  # also sets the style

R = ROOT / 'results'
SETS = [('bunny', 'Stanford Bunny', 'Initial rotation (deg)'),
        ('semantic3d', 'Semantic3D, controlled pairs', 'Initial yaw (deg)'),
        ('semantic3d_test', 'Semantic3D, unseen sites', 'Initial yaw (deg)'),
        ('cross', 'Semantic3D, real station pairs', 'Initial yaw (deg)')]
SSL, SSLR, GTR = 'Learned-ICP (SSL)', 'Learned-ICP (SSL)+refine', 'Learned-ICP (GT labels)+refine'
ROWS = ['OA-ICP', SSL, SSLR, GTR, 'GICP', 'KC', 'GeoTransformer']
LABELS = {'OA-ICP': 'OA-ICP (teacher)', SSL: 'Self-supervised selection',
          SSLR: 'Self-supervised + refine', GTR: 'Ground-truth labels + refine (reference)',
          'GICP': 'Generalized ICP', 'KC': 'Kernel correlation',
          'GeoTransformer': 'GeoTransformer (pretrained)'}
PLOT = ['OA-ICP', SSLR, GTR, 'GICP', 'KC', 'GeoTransformer']
STYLE = {**{m: dict(color=COLORS[m], marker=MARKERS[m]) for m in ['OA-ICP', 'GICP', 'KC', 'GeoTransformer']},
         SSLR: dict(color='#0f766e', marker='o'), GTR: dict(color=MUTED, marker='o', ls='--')}


def load(ds):
    """All methods on the test trials of one dataset, with a trial key and a start angle."""
    if ds == 'cross':
        learned = pd.read_csv(R / 'semantic3d' / 'learned' / 'cross.csv')
        base = pd.read_csv(R / 'cross' / 'main.csv')
        base['level'] = base.spec_rot_deg
    else:
        learned = pd.read_csv(R / ds / 'learned' / 'test.csv')
        base = pd.read_csv(R / ds / 'main.csv')
        base = base[base.factor.isin(['rot_deg', 'combined'])]
    d = pd.concat([base, learned], ignore_index=True)
    d = d[d.method.isin(ROWS)].copy()
    d['level'] = d.level.astype(str)
    d['key'] = d.factor.astype(str) + '|' + d.level + '|' + d.seed.astype(str)
    d = d.drop_duplicates(['key', 'method'])
    d['rot'] = pd.to_numeric(d.level, errors='coerce') if ds == 'cross' else \
        np.where(d.factor == 'rot_deg', pd.to_numeric(d.level, errors='coerce'), np.nan)
    return d


def paired(d, a, b):
    pa = d[d.method == a].set_index('key').success.astype(float)
    pb = d[d.method == b].set_index('key').success.astype(float)
    return boot_ci((pa - pb.reindex(pa.index)).dropna().values)


def fig_slide(data):
    """Larger two-panel version for the slides: the two test sets never used in training."""
    show = ['OA-ICP', SSLR, GTR, 'GICP']
    with plt.rc_context({'font.size': 13}):
        fig, axes = plt.subplots(1, 2, figsize=(9.8, 5.0), sharey=True)
        for ax, ds, title in zip(axes, ['semantic3d_test', 'cross'], ['Unseen sites', 'Real station pairs']):
            d = data[ds].dropna(subset=['rot'])
            levels = sorted(d.rot.unique())
            for m in show:
                ys = [100 * d[(d.rot == lv) & (d.method == m)].success.mean() for lv in levels]
                st = STYLE[m]
                ax.plot(levels, ys, color=st['color'], marker=st['marker'], ls=st.get('ls', '-'), ms=8,
                        lw=3.2 if m in ('OA-ICP', SSLR) else 1.8, label=LABELS[m], markeredgecolor='white')
            ax.set_title(title, fontsize=14); ax.set_xlabel('Initial yaw (deg)'); ax.set_xticks(levels)
            ax.set_ylim(-3, 103)
        axes[0].set_ylabel('Success rate (%)')
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc='lower center', ncol=2, fontsize=12, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        fig.savefig(FIG / 'learned_success_slide.png', transparent=True)
        plt.close(fig)


def main():
    data = {ds: load(ds) for ds, _, _ in SETS}
    numbers = {}

    # figure: success against the start angle (rotation sweep / real pairs)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.1), sharey=True)
    for ax, (ds, title, xl) in zip(axes, SETS):
        d = data[ds].dropna(subset=['rot'])
        levels = sorted(d.rot.unique())
        for m in PLOT:
            ys = [100 * d[(d.rot == lv) & (d.method == m)].success.mean() for lv in levels]
            st = STYLE[m]
            ax.plot(levels, ys, color=st['color'], marker=st['marker'], ls=st.get('ls', '-'), ms=5,
                    lw=2.4 if m in ('OA-ICP', SSLR) else 1.3, label=LABELS[m], markeredgecolor='white')
        ax.set_title(title, fontsize=9); ax.set_xlabel(xl); ax.set_xticks(levels); ax.set_ylim(-3, 103)
    axes[0].set_ylabel('Success rate (%)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, 'learned_success')

    # table: success (95% CI) / strict over all test trials of each dataset
    lines = []
    for m in ROWS:
        cells = []
        for ds, _, _ in SETS:
            s = data[ds][data[ds].method == m]
            c, st = boot_ci(s.success), 100 * s.strict.mean()
            cells.append(f'{100 * c[0]:.0f} \\scriptsize[{100 * c[1]:.0f}, {100 * c[2]:.0f}] & {st:.0f}')
            numbers.setdefault(ds, {})[m] = dict(success=c, strict=st / 100, n=int(len(s)))
        lines.append(f'{LABELS[m]} & ' + ' & '.join(cells) + r' \\')
    head = ' & '.join(f'\\multicolumn{{2}}{{c}}{{{t}}}' for t in
                      ['Bunny', 'S3D controlled', 'S3D unseen sites', 'S3D real pairs'])
    sub = ' & '.join(['Succ. & Strict'] * 4)
    (TAB / 'learned.tex').write_text(
        '\\begin{tabular}{l' + 'rr' * 4 + '}\n\\toprule\n & ' + head + ' \\\\\n'
        + '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n'
        'Method & ' + sub + ' \\\\\n\\midrule\n' + '\n'.join(lines)
        + '\n\\bottomrule\n\\end{tabular}\n', encoding='utf-8')

    # paired differences and per-condition numbers used in the text
    for ds, _, _ in SETS:
        d = data[ds]
        numbers[ds]['paired'] = {f'{a} - {b}': paired(d, a, b) for a, b in
                                 [(SSLR, 'OA-ICP'), (SSLR, 'GICP'), (SSL, 'OA-ICP'), (GTR, SSLR)]}
        numbers[ds]['by_condition'] = (100 * d.groupby(['factor', 'level', 'method']).success.mean()) \
            .round(0).unstack('method').reset_index().to_dict('records') if ds != 'cross' else \
            (100 * d.groupby(['level', 'method']).success.mean()).round(0).unstack('method').reset_index() \
            .to_dict('records')
    old = json.loads((R / 'learned_numbers.json').read_text()) if (R / 'learned_numbers.json').exists() else {}
    for ds in ('bunny', 'semantic3d'):
        t = pd.read_csv(R / ds / 'learned' / 'teacher.csv')
        a = t[t.accepted]
        numbers[ds]['teacher'] = dict(trials=len(t), accepted=int(len(a)),
                                      correct_of_accepted=float(a.true_success.mean()))
        labels = R / ds / 'learned' / 'labels_ssl.npz'    # not in git (large); learned_selection.py --stage labels
        if labels.exists():
            z = np.load(labels)
            numbers[ds]['teacher'].update(ssl_pairs=int(len(z['y'])), ssl_positive=float(z['y'].mean()))
        else:                                             # keep the counts from the last full run
            prev = old.get(ds, {}).get('teacher', {})
            numbers[ds]['teacher'].update({k: prev[k] for k in ('ssl_pairs', 'ssl_positive') if k in prev})
    fig_slide(data)
    (R / 'learned_numbers.json').write_text(json.dumps(numbers, indent=1, default=float))
    for ds, _, _ in SETS:
        print(ds, {k: [round(100 * x) for x in v] for k, v in numbers[ds]['paired'].items()})


if __name__ == '__main__':
    main()
