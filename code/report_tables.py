"""Combined tables for the 8-page conference version of the report.

    python report_tables.py

Run after analysis.py on all four datasets. Reads ../results/<dataset>/numbers.json and
../report/tables/<dataset>_ablation.tex (for the precision column), and writes
../report/tables/overall_all.tex   every method on the four benchmarks (success with 95% interval,
                                   strict success) and runtimes on the bunny and Semantic3D
../report/tables/ablation_all.tex  OA-ICP's components on the bunny, Semantic3D and the real pairs
"""
import json

from analysis import ROOT, TAB, METHODS, ABLATION

R = ROOT / 'results'
SETS = [('bunny', 'Bunny'), ('semantic3d', 'S3D controlled'), ('semantic3d_test', 'S3D unseen sites'),
        ('cross', 'S3D real pairs')]
LABELS = {'OA-ICP': 'OA-ICP (ours)', 'ICP': 'ICP', 'TrICP-fixed': 'TrICP fixed',
          'TrICP-auto': 'TrICP auto (outer)', 'TrICP-auto-inner': 'TrICP auto (per iter.)',
          'TrICP-oracle': 'TrICP oracle$^\\dagger$', 'Welsch-ICP': 'Welsch-kernel ICP',
          'KC': 'Kernel correlation', 'CPD': 'CPD', 'GICP': 'Generalized ICP',
          'P2Plane-ICP': 'Point-to-plane ICP', 'GeoTransformer': 'GeoTransformer (pretr.)'}
ORDER = ['ICP', 'TrICP-fixed', 'TrICP-auto', 'TrICP-auto-inner', 'TrICP-oracle', 'Welsch-ICP', 'KC',
         'CPD', 'P2Plane-ICP', 'GICP', 'GeoTransformer', 'OA-ICP']
ABL_LABELS = {'abl:MAD': 'MAD cutoff only', 'abl:MAD+pyramid': '+ pyramid',
              'abl:MAD+recip': '+ reciprocal', 'abl:recip+pyramid': 'OA-ICP, no cutoff',
              'OA-ICP': '+ both (OA-ICP)'}


def overall():
    nums = {ds: json.loads((R / ds / 'numbers.json').read_text())['overall'] for ds, _ in SETS}
    assert sorted(ORDER) == sorted(METHODS)
    best = {ds: max(v['success'][0] for v in nums[ds].values()) for ds, _ in SETS}
    lines = []
    for m in ORDER:
        cells = []
        for ds, _ in SETS:
            s, st = nums[ds][m]['success'], nums[ds][m]['strict'][0]
            v = f'{100 * s[0]:.0f}'
            if abs(s[0] - best[ds]) < 1e-9 and m != 'TrICP-oracle':
                v = f'\\textbf{{{v}}}'
            cells.append(f'{v} {{\\scriptsize[{100 * s[1]:.0f}, {100 * s[2]:.0f}]}} & {100 * st:.0f}')
        rt = [f"{nums[ds][m]['runtime']:.0f}" for ds in ('bunny', 'semantic3d')]
        if m == 'OA-ICP':
            lines.append('\\midrule')
        lines.append(f'{LABELS[m]} & ' + ' & '.join(cells) + ' & ' + ' & '.join(rt) + r' \\')
    head = ' & '.join(f'\\multicolumn{{2}}{{c}}{{{t}}}' for _, t in SETS)
    (TAB / 'overall_all.tex').write_text(
        '\\begin{tabular}{l' + 'rr' * 4 + 'rr}\n\\toprule\n & ' + head
        + ' & \\multicolumn{2}{c}{Runtime (ms)} \\\\\n'
        + '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\n'
        + 'Method & ' + ' & '.join(['Success & Strict'] * 4) + ' & Bunny & S3D \\\\\n\\midrule\n'
        + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n', encoding='utf-8')


def precision(ds):
    """Last column (median precision) of the ablation table written by analysis.py."""
    rows = {}
    for line in (TAB / f'{ds}_ablation.tex').read_text(encoding='utf-8').splitlines():
        if line.endswith('\\\\') and '&' in line and not line.startswith('Variant'):
            cells = [c.strip() for c in line[:-2].split('&')]
            rows[cells[0]] = cells[-1]
    return rows


def ablation():
    from analysis import ABL_LABELS as LONG
    sets = [('bunny', 'Bunny'), ('semantic3d', 'S3D controlled'), ('cross', 'S3D real pairs')]
    nums = {ds: json.loads((R / ds / 'numbers.json').read_text())['ablation'] for ds, _ in sets}
    prec = {ds: precision(ds) for ds, _ in sets}
    lines = []
    for m in ABLATION:
        cells = [f"{nums[ds][m]['All']:.0f} & {prec[ds][LONG[m]]}" for ds, _ in sets]
        lines.append(f'{ABL_LABELS[m]} & ' + ' & '.join(cells) + r' \\')
    head = ' & '.join(f'\\multicolumn{{2}}{{c}}{{{t}}}' for _, t in sets)
    (TAB / 'ablation_all.tex').write_text(
        '\\begin{tabular}{l' + 'rr' * 3 + '}\n\\toprule\n & ' + head + ' \\\\\n'
        + '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n'
        + 'Variant & ' + ' & '.join(['Succ. & Prec.'] * 3) + ' \\\\\n\\midrule\n'
        + '\n'.join(lines) + '\n\\bottomrule\n\\end{tabular}\n', encoding='utf-8')


if __name__ == '__main__':
    overall()
    ablation()
    print('wrote', TAB / 'overall_all.tex', 'and', TAB / 'ablation_all.tex')
