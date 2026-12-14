"""Run registration experiments and write per-trial results to ../results/<dataset>/.

    python run_experiments.py <dataset> <stage>

dataset  bunny        the course Stanford Bunny (cm)
         semantic3d   controlled pairs cut from Semantic3D scans (m)
         cross        real Semantic3D station pairs with reference poses (m)
         semantic3d_test  controlled pairs as 'semantic3d', cut from the scans
                      of three other sites (Semantic3D test set): unseen scenes
stage    tune     dev set (seeds 1000+): pick kappa, the fixed trim ratio,
                  the GICP / point-to-plane distance factor and CPD's w
         main     one-factor sweeps + combined-hard + ablation (test seeds)
         timing   runtimes, one process, no parallel load
         export   write the test trials for GeoTransformer (geotr_runner.py)
         nocutoff the 'reciprocal + pyramid, no cutoff' ablation alone, to
                  nocutoff.csv (for a main.csv written before it was added)
         all      tune, main, timing, export

Every method receives the same generated trial (same seed and spec). The
'cross' and 'semantic3d_test' datasets reuse the parameters tuned on
'semantic3d' (same sensor and scale), so their trials are never used for tuning.
"""
import argparse
import json
import os
import sys
import time
import warnings
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

from oaicp import methods as M
from oaicp import baselines as Bl
from oaicp.evaluate import metrics, method_table, ablation_table
from oaicp.trials import TrialSpec, make_trial
from oaicp.scenes import SceneSpec, make_scene_trial, CrossSpec, make_cross_trial, TEST_SCANS

ROOT = Path(__file__).resolve().parents[1]
from oaicp.paths import semantic3d_dir

GEO_DIR = semantic3d_dir() / 'geotr'

TEST_SEEDS = range(30)
DEV_SEEDS = range(1000, 1020)
KAPPAS = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0]
XIS = [0.5, 0.6, 0.7, 0.8, 0.9]
GICP_FACTORS = [2.0, 3.0, 5.0, 10.0, 20.0]
CPD_WS = [0.0, 0.05, 0.1, 0.3, 0.5]

DATASETS = {
    'bunny': dict(
        make=make_trial, Spec=TrialSpec,
        base=TrialSpec(overlap=0.70, outlier=0.0, noise=0.05, rot_deg=15.0),
        sweeps={'overlap': [0.30, 0.50, 0.70, 0.90], 'outlier': [0.0, 0.10, 0.20, 0.30, 0.40],
                'noise': [0.0, 0.05, 0.10, 0.20], 'rot_deg': [5.0, 15.0, 30.0, 45.0, 60.0]},
        combined={'hard-15deg': TrialSpec(overlap=0.50, outlier=0.30, noise=0.10, rot_deg=15.0),
                  'hard-30deg': TrialSpec(overlap=0.50, outlier=0.30, noise=0.10, rot_deg=30.0)},
        dev=[TrialSpec(overlap=o, outlier=r, noise=0.05, rot_deg=15.0)
             for o in (0.5, 0.7, 0.9) for r in (0.0, 0.2)],
        geotr='modelnet'),
    'semantic3d': dict(
        make=make_scene_trial, Spec=SceneSpec,
        base=SceneSpec(overlap=0.70, outlier=0.0, noise=0.02, rot_deg=15.0),
        sweeps={'overlap': [0.30, 0.50, 0.70, 0.90], 'outlier': [0.0, 0.10, 0.20, 0.30, 0.40],
                'noise': [0.0, 0.02, 0.05, 0.10], 'rot_deg': [5.0, 15.0, 30.0, 45.0, 60.0]},
        combined={'hard-15deg': SceneSpec(overlap=0.50, outlier=0.30, noise=0.05, rot_deg=15.0),
                  'hard-30deg': SceneSpec(overlap=0.50, outlier=0.30, noise=0.05, rot_deg=30.0)},
        dev=[SceneSpec(overlap=o, outlier=r, noise=0.02, rot_deg=15.0)
             for o in (0.5, 0.7, 0.9) for r in (0.0, 0.2)],
        geotr='kitti'),
}


def _on_scans(cfg, scans):
    """A copy of a scene dataset's protocol with every spec cut from `scans`."""
    s = lambda spec: SceneSpec(**{**asdict(spec), 'scans': tuple(scans)})
    return dict(cfg, base=s(cfg['base']), combined={k: s(v) for k, v in cfg['combined'].items()},
                dev=[], scans=tuple(scans))


DATASETS['semantic3d_test'] = _on_scans(DATASETS['semantic3d'], TEST_SCANS)
TUNED_ON = {'cross': 'semantic3d', 'semantic3d_test': 'semantic3d'}
SCENE_DATASETS = ('semantic3d', 'cross', 'semantic3d_test')


def cross_pairs():
    from oaicp.scenes import reference_poses
    ref = reference_poses()
    return [k for k, v in ref['pairs'].items() if v.get('verified')]


def results_dir(ds):
    d = ROOT / 'results' / ds
    d.mkdir(parents=True, exist_ok=True)
    return d


def params(ds):
    src = TUNED_ON.get(ds, ds)
    f = results_dir(src) / 'tuning.json'
    if not f.exists():
        sys.exit(f'run "python run_experiments.py {src} tune" first')
    return json.loads(f.read_text())


def make(ds, spec, seed):
    if ds == 'cross':
        return make_cross_trial(spec, seed)
    return DATASETS[ds]['make'](spec, seed)


def spec_cols(spec):
    return {f'spec_{k}': (v if not isinstance(v, tuple) else '|'.join(v)) for k, v in asdict(spec).items()
            if k != 'scans'}


# ---------------------------------------------------------------- workers

def _tune_task(args):
    ds, spec, seed = args
    tr = make(ds, spec, seed)
    rows = []
    for k in KAPPAS:
        rows.append(dict(param='kappa', value=k, **metrics(tr, M.oa_icp(tr.P, tr.Q, kappa=k, seed=seed))))
    for xi in XIS:
        rows.append(dict(param='xi', value=xi, **metrics(tr, M.trimmed(tr.P, tr.Q, xi))))
    for f in GICP_FACTORS:
        rows.append(dict(param='gicp_factor', value=f, **metrics(tr, Bl.gicp(tr.P, tr.Q, max_dist_factor=f))))
        rows.append(dict(param='p2plane_factor', value=f, **metrics(tr, Bl.p2plane(tr.P, tr.Q, max_dist_factor=f))))
    for w in CPD_WS:
        rows.append(dict(param='cpd_w', value=w, **metrics(tr, Bl.cpd(tr.P, tr.Q, w=w, seed=seed))))
    for r in rows:
        r.update(seed=seed, **spec_cols(spec))
    return rows


def _table(p):
    t = dict(method_table(p['kappa'], p['xi'], p['gicp_factor'], p['cpd_w']))
    t['P2Plane-ICP'] = lambda tr: Bl.p2plane(tr.P, tr.Q, max_dist_factor=p['p2plane_factor'])
    for name, f in ablation_table(p['kappa']).items():
        if name != 'OA-ICP':
            t['abl:' + name] = f
    return t


def _main_task(args):
    ds, experiment, factor, level, spec, seed, p = args
    tr = make(ds, spec, seed)
    rows = []
    for name, f in _table(p).items():
        m = metrics(tr, f(tr))
        rows.append(dict(experiment=experiment, factor=factor, level=level, seed=seed, method=name,
                         scene=str(tr.views[0]), **m, **spec_cols(spec)))
    return rows


def _run(fn, tasks, label):
    t0 = time.time()
    rows = []
    # Semantic3D workers each cache the scans (about 0.4 GB): cap them for 16 GB of RAM
    n = max(1, (os.cpu_count() or 2) - 2)
    if tasks and tasks[0][0] in SCENE_DATASETS:
        n = min(n, int(os.environ.get('S3D_WORKERS', 10)))
    n = min(n, int(os.environ.get('WORKERS', n)))   # e.g. to share the CPU with another run
    with Pool(n) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, tasks, chunksize=1), 1):
            rows.extend(r)
            if i % 50 == 0 or i == len(tasks):
                print(f'  {label}: {i}/{len(tasks)} trials, {time.time() - t0:.0f}s', flush=True)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- stages

def tune(ds):
    cfg = DATASETS[ds]
    tasks = [(ds, s, seed) for s in cfg['dev'] for seed in DEV_SEEDS]
    df = _run(_tune_task, tasks, f'{ds} tune')
    df.to_csv(results_dir(ds) / 'tuning.csv', index=False)
    summ = (df.groupby(['param', 'value'])
              .agg(success=('success', 'mean'), med_rot=('e_rot', 'median')).reset_index())
    print(summ.to_string(index=False))
    best = {}
    for p in summ.param.unique():
        s = summ[summ.param == p].sort_values(['success', 'med_rot'], ascending=[False, True])
        best[p] = float(s.iloc[0]['value'])
    best['dev_trials'] = len(tasks)
    (results_dir(ds) / 'tuning.json').write_text(json.dumps(best, indent=2))
    print('chosen:', best)


def test_tasks(ds, p):
    tasks = []
    if ds == 'cross':
        for pair in cross_pairs():
            for rot in (5.0, 15.0, 30.0, 45.0):
                spec = CrossSpec(pair=pair, rot_deg=rot)
                tasks += [(ds, 'cross', pair, rot, spec, seed, p) for seed in range(10)]
        return tasks
    cfg = DATASETS[ds]
    for factor, levels in cfg['sweeps'].items():
        for lv in levels:
            spec = cfg['Spec'](**{**asdict(cfg['base']), factor: lv})
            tasks += [(ds, 'sweep', factor, lv, spec, seed, p) for seed in TEST_SEEDS]
    for name, spec in cfg['combined'].items():
        tasks += [(ds, 'combined', 'combined', name, spec, seed, p) for seed in TEST_SEEDS]
    return tasks


def main(ds):
    p = params(ds)
    df = _run(_main_task, test_tasks(ds, p), f'{ds} main')
    df.to_csv(results_dir(ds) / 'main.csv', index=False)
    print('wrote', results_dir(ds) / 'main.csv', len(df), 'rows')


def _nocutoff_task(args):
    ds, experiment, factor, level, spec, seed, p = args
    tr = make(ds, spec, seed)
    f = ablation_table(p['kappa'])['recip+pyramid']
    return [dict(experiment=experiment, factor=factor, level=level, seed=seed, method='abl:recip+pyramid',
                 scene=str(tr.views[0]), **metrics(tr, f(tr)), **spec_cols(spec))]


def nocutoff(ds):
    df = _run(_nocutoff_task, test_tasks(ds, params(ds)), f'{ds} nocutoff')
    df.to_csv(results_dir(ds) / 'nocutoff.csv', index=False)
    print('wrote', results_dir(ds) / 'nocutoff.csv', len(df), 'rows')


def timing(ds):
    """Sequential runtimes: base and hard-15deg (cross: 15 deg), 20 seeds."""
    p = params(ds)
    table = _table(p)
    rows = []
    if ds == 'cross':
        groups = [('cross-15deg', CrossSpec(pair=pr, rot_deg=15.0)) for pr in cross_pairs()]
    else:
        groups = [('base', DATASETS[ds]['base']), ('hard-15deg', DATASETS[ds]['combined']['hard-15deg'])]
    for exp, spec in groups:
        for seed in range(20 if ds != 'cross' else 5):
            tr = make(ds, spec, seed)
            for name, f in table.items():
                if name.startswith('abl:'):
                    continue
                res = f(tr)
                rows.append(dict(experiment=exp.split('|')[0], seed=seed, method=name,
                                 runtime_ms=1000 * res.runtime, iters=res.iters))
        print('  timing:', exp, 'done', flush=True)
    pd.DataFrame(rows).to_csv(results_dir(ds) / 'timing.csv', index=False)


def export(ds):
    """Test trials as P<i>, Q<i> for geotr_runner.py, plus their keys. The
    bunny is scaled to ModelNet's unit sphere (the scale is undone later)."""
    GEO_DIR.mkdir(parents=True, exist_ok=True)
    p = params(ds)
    arrays, keys = {}, []
    for i, (_, experiment, factor, level, spec, seed, _) in enumerate(test_tasks(ds, p)):
        tr = make(ds, spec, seed)
        s = 1.0
        if ds == 'bunny':
            s = 1.0 / np.linalg.norm(tr.Q - tr.Q.mean(0), axis=1).max()
        arrays[f'P{i}'] = (tr.P * s).astype(np.float32)
        arrays[f'Q{i}'] = (tr.Q * s).astype(np.float32)
        keys.append(dict(i=i, experiment=experiment, factor=factor, level=level, seed=seed, scale=s))
    arrays['n'] = len(keys)
    np.savez(GEO_DIR / f'{ds}_in.npz', **arrays)
    pd.DataFrame(keys).to_csv(GEO_DIR / f'{ds}_keys.csv', index=False)
    print('exported', len(keys), 'pairs to', GEO_DIR / f'{ds}_in.npz')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset', choices=list(DATASETS) + ['cross'])
    ap.add_argument('stage', choices=['tune', 'main', 'timing', 'export', 'nocutoff', 'all'])
    a = ap.parse_args()
    if a.stage in ('tune', 'all') and a.dataset not in TUNED_ON:
        tune(a.dataset)
    if a.stage in ('main', 'all'):
        main(a.dataset)
    if a.stage == 'nocutoff':
        nocutoff(a.dataset)
    if a.stage in ('timing', 'all'):
        timing(a.dataset)
    if a.stage in ('export', 'all'):
        export(a.dataset)
