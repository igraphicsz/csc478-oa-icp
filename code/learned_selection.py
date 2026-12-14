"""Train and evaluate correspondence classifiers on the bunny and Semantic3D.

    python learned_selection.py [--dataset bunny|semantic3d|semantic3d_test] [--n-train 100]
                                [--stage all|labels|train|dev|dev_refine|test]

Design: ../docs/learned_selection.md. Stages:
  labels  run the OA-ICP teacher on training trials (seeds 2000+), keep the
          trials that pass self-checks (no ground truth), and label
          nearest-neighbour pairs at the teacher's iterates and at random
          perturbations of its pose. Also builds ground-truth labels (upper
          reference) from the same trials.
  train   gradient-boosting classifiers: 'ssl' (teacher labels) and 'gt'.
  dev     pick the probability threshold on dev seeds 1000-1019.
  dev_refine  compare the selected models with and without refinement.
  test    run Learned-ICP on test trials (rotation sweep and combined conditions) and compare
          with the stored results of the other methods on identical trials.
Writes ../results/<dataset>/learned/. For semantic3d the test also runs the
real station pairs (never used for training or tuning). semantic3d_test (unseen
sites) has only the test stage: it uses semantic3d's models and thresholds.
"""
import argparse
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
warnings.filterwarnings('ignore')

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier

from oaicp import methods as M
from oaicp.evaluate import metrics
from oaicp.features import pair_features
from oaicp.geometry import rotation, random_unit, rotation_error_deg
from oaicp.scenes import CrossSpec, make_cross_trial
from run_experiments import DATASETS, cross_pairs, TUNED_ON, SCENE_DATASETS

# dataset: set with --dataset (exported as LS_DATASET so worker processes see it)
DS = os.environ.get('LS_DATASET', 'bunny')
CFG = DATASETS[DS]
ROOT = Path(__file__).resolve().parents[1]
SRC = TUNED_ON.get(DS, DS)              # where the parameters, models and thresholds come from
OUT = ROOT / 'results' / DS / 'learned'
MODELS = ROOT / 'results' / SRC / 'learned'
TUNED = json.loads((ROOT / 'results' / SRC / 'tuning.json').read_text())
KAPPA = TUNED['kappa']
WORKERS = max(1, (os.cpu_count() or 2) - 2)
if DS in SCENE_DATASETS:                # each worker caches the scans (~0.4 GB)
    WORKERS = min(WORKERS, int(os.environ.get('S3D_WORKERS', 10)))

TRAIN_GRID = dict(overlap=[0.3, 0.5, 0.7, 0.9], outlier=[0.0, 0.1, 0.2, 0.3, 0.4],
                  noise=CFG['sweeps']['noise'])
N_PERTURB, N_ITERATES, PAIRS_PER_POSE = 10, 5, 300
POS_R, NEG_R = 2.0, 4.0            # label radii, in median point spacings
CHECK_ROT_DEG, CHECK_TRANS_FRAC = 1.0, 0.01


def make(spec, seed):
    if isinstance(spec, CrossSpec):
        return make_cross_trial(spec, seed)
    return CFG['make'](spec, seed)


def train_spec(seed):
    rng = np.random.default_rng([seed, 77])
    return CFG['Spec'](overlap=float(rng.choice(TRAIN_GRID['overlap'])),
                     outlier=float(rng.choice(TRAIN_GRID['outlier'])),
                     noise=float(rng.choice(TRAIN_GRID['noise'])),
                     rot_deg=float(rng.uniform(5, 60)))


def inverse(R, t):
    return R.T, -R.T @ t


def teacher(tr):
    """OA-ICP both ways and the self-checks. Returns (R*, t*, info)."""
    fwd = M.oa_icp(tr.P, tr.Q, kappa=KAPPA, seed=tr.seed, record=True)
    bwd = M.oa_icp(tr.Q, tr.P, kappa=KAPPA, seed=tr.seed)
    Rb, tb = inverse(bwd.R, bwd.t)                       # backward run, as P -> Q
    diag = float(np.linalg.norm(tr.Q.max(0) - tr.Q.min(0)))
    cons_rot = rotation_error_deg(fwd.R, Rb)
    cons_t = float(np.linalg.norm(fwd.t - tb)) / diag
    tq = cKDTree(tr.Q)
    s = float(np.median(tq.query(tr.Q, k=2)[0][:, 1]))
    n_sel = 0 if fwd.selected is None else len(fwd.selected)
    if n_sel:
        dsel, _ = tq.query(tr.P[fwd.selected] @ fwd.R.T + fwd.t)
        med_res = float(np.median(dsel)) / s
    else:
        med_res = np.inf
    ok = (not fwd.failed and cons_rot < CHECK_ROT_DEG and cons_t < CHECK_TRANS_FRAC
          and fwd.rho_hat >= 0.1 and n_sel >= 100 and med_res <= 2.0)
    m = metrics(tr, fwd)
    info = dict(accepted=bool(ok), cons_rot=cons_rot, cons_t=cons_t, rho_hat=fwd.rho_hat,
                n_sel=n_sel, med_res=med_res, true_success=m['success'], true_rot=m['e_rot'])
    return fwd, info, s


def label_poses(tr, R_star, t_star, iterates, rng):
    """Poses to label: some teacher iterates and random perturbations of T*."""
    poses = [(R, t) for R, t, _ in (iterates[i] for i in
             rng.choice(len(iterates), min(N_ITERATES, len(iterates)), replace=False))] if iterates else []
    Ps = tr.P @ R_star.T + t_star
    c = Ps.mean(0)
    diag = float(np.linalg.norm(tr.Q.max(0) - tr.Q.min(0)))
    for _ in range(N_PERTURB):
        S = rotation(random_unit(rng), rng.uniform(0, 60))
        shift = rng.uniform(0, 0.1) * diag * random_unit(rng)
        poses.append((S @ R_star, S @ (t_star - c) + c + shift))
    return poses


def make_rows(tr, R_star, t_star, iterates, s, rng):
    from oaicp.features import cloud_geometry
    tq = cKDTree(tr.Q)
    # geometry once per trial: source geometry in its own frame (pose = identity)
    base = {'Q': tr.Q, 'tree_P': cKDTree(tr.P), 'geomP': cloud_geometry(tr.P),
            'R_geomP': np.eye(3), 'geomQ': cloud_geometry(tr.Q), 'tree_Q2': tq}
    P_star = tr.P @ R_star.T + t_star
    rows = []
    for R, t in label_poses(tr, R_star, t_star, iterates, rng):
        Pk = tr.P @ R.T + t
        d, j = tq.query(Pk)
        ctx = dict(base, R=R, t=t)
        F = pair_features(Pk, d, j, ctx)
        e = np.linalg.norm(P_star - tr.Q[j], axis=1) / s   # pair error under T*
        y = np.where(e < POS_R, 1, np.where(e > NEG_R, 0, -1))
        keep = np.nonzero(y >= 0)[0]
        if len(keep) > PAIRS_PER_POSE:
            keep = rng.choice(keep, PAIRS_PER_POSE, replace=False)
        rows.append((F[keep], y[keep]))
    return rows


def _label_task(seed):
    tr = make(train_spec(seed), seed)
    rng = np.random.default_rng(seed)
    fwd, info, s = teacher(tr)
    out = {'info': dict(seed=seed, **info)}
    if info['accepted']:
        out['ssl'] = make_rows(tr, fwd.R, fwd.t, fwd.history, s, rng)
    rng = np.random.default_rng(seed)            # same poses for the GT reference
    out['gt'] = make_rows(tr, tr.R_gt, tr.t_gt, fwd.history, s, rng)
    return out


def stage_labels(n_train):
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = list(range(2000, 2000 + n_train))
    t0 = time.time()
    with Pool(WORKERS) as pool:
        res = pool.map(_label_task, seeds, chunksize=2)
    infos = pd.DataFrame([r['info'] for r in res])
    infos.to_csv(OUT / 'teacher.csv', index=False)
    for kind in ('ssl', 'gt'):
        parts = [rows for r in res if kind in r for rows in r[kind]]
        X = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
        np.savez_compressed(OUT / f'labels_{kind}.npz', X=X, y=y)
        print(f'{kind}: {len(y):,} pairs, {y.mean():.2f} positive', flush=True)
    acc = infos[infos.accepted]
    print(f'teacher: {len(acc)}/{len(infos)} trials accepted; of those, truly correct '
          f'{acc.true_success.mean():.2f} (teacher noise); {time.time() - t0:.0f}s', flush=True)


def stage_train():
    for kind in ('ssl', 'gt'):
        z = np.load(OUT / f'labels_{kind}.npz')
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31,
                                             early_stopping=True, validation_fraction=0.1,
                                             class_weight='balanced', random_state=0)
        t0 = time.time()
        clf.fit(z['X'], z['y'])
        joblib.dump(clf, OUT / f'model_{kind}.joblib')
        print(f'{kind}: trained on {len(z["y"]):,} pairs in {time.time() - t0:.0f}s, '
              f'{clf.n_iter_} trees, validation score {clf.validation_score_[-1]:.4f}', flush=True)


THRS = [0.3, 0.5, 0.7, 0.9]
_MODELS = {}


def _model(kind):
    if kind not in _MODELS:
        _MODELS[kind] = joblib.load(MODELS / f'model_{kind}.joblib')
    return _MODELS[kind]


def _eval_task(args):
    experiment, factor, level, spec, seed, variants = args
    tr = make(spec, seed)
    rows = []
    for name, kind, thr in variants:
        res = M.learned_icp(tr.P, tr.Q, _model(kind), thr=thr, seed=seed)
        if name.endswith('+refine'):
            # Refine in the transformed frame, then compose both poses.
            ref = M.oa_icp(tr.P @ res.R.T + res.t, tr.Q, kappa=KAPPA, pyramid=False, seed=seed)
            res.R, res.t = ref.R @ res.R, ref.R @ res.t + ref.t
            res.runtime += ref.runtime
            res.iters += ref.iters
            res.selected, res.rho_hat, res.failed = ref.selected, ref.rho_hat, ref.failed
        m = metrics(tr, res)
        rows.append(dict(experiment=experiment, factor=factor, level=level, seed=seed,
                         method=name, **m))
    return rows


def run(tasks):
    with Pool(WORKERS) as pool:
        return pd.DataFrame([r for rows in pool.imap_unordered(_eval_task, tasks) for r in rows])


def dev_tasks(variants):
    return [('dev', 'dev', 0, s, seed, variants) for s in CFG['dev'] for seed in range(1000, 1020)]


def stage_dev():
    """Threshold choice and the refine check on the dev set (one pass)."""
    variants = [(f'{k}@{t}', k, t) for k in ('ssl', 'gt') for t in THRS]
    df = run(dev_tasks(variants))
    df.to_csv(OUT / 'dev.csv', index=False)
    summ = df.groupby('method').agg(success=('success', 'mean'), strict=('strict', 'mean'),
                                    med_rot=('e_rot', 'median'))
    print(summ.round(3).to_string())
    best = {}
    for k in ('ssl', 'gt'):
        s = summ[summ.index.str.startswith(k)].sort_values(['success', 'med_rot'], ascending=[False, True])
        best[k] = float(s.index[0].split('@')[1])
    (OUT / 'thresholds.json').write_text(json.dumps(best))
    print('chosen thresholds:', best)


def stage_dev_refine():
    best = json.loads((OUT / 'thresholds.json').read_text())
    variants = [(f'{k}@{best[k]}', k, best[k]) for k in ('ssl', 'gt')]
    variants += [(f'{k}@{best[k]}+refine', k, best[k]) for k in ('ssl', 'gt')]
    df = run(dev_tasks(variants))
    df.to_csv(OUT / 'dev_refine.csv', index=False)
    print(df.groupby('method')[['success', 'strict']].mean().round(3).to_string())


SHOW = ['ICP', 'OA-ICP', 'Learned-ICP (SSL)', 'Learned-ICP (SSL)+refine', 'Learned-ICP (GT labels)',
        'Learned-ICP (GT labels)+refine', 'TrICP-auto', 'Welsch-ICP', 'KC', 'CPD', 'GICP',
        'GeoTransformer']


def summarise(df, base, name):
    allm = pd.concat([base, df], ignore_index=True)
    allm['level'] = allm.level.astype(str)
    sub = allm[allm.method.isin(SHOW)]
    t = sub.pivot_table(index=['factor', 'level'], columns='method', values='success', aggfunc='mean')
    t = (100 * t[[m for m in SHOW if m in t.columns]]).round(0)
    print(f'== {name}: success (%)')
    print(t.to_string())
    s = sub.groupby('method')[['success', 'strict']].mean().round(3)
    print(s.loc[[m for m in SHOW if m in s.index]].to_string())
    t.to_csv(OUT / f'{name}_summary.csv')


def stage_test():
    OUT.mkdir(parents=True, exist_ok=True)
    best = json.loads((MODELS / 'thresholds.json').read_text())
    variants = [('Learned-ICP (SSL)', 'ssl', best['ssl']), ('Learned-ICP (GT labels)', 'gt', best['gt']),
                ('Learned-ICP (SSL)+refine', 'ssl', best['ssl']),
                ('Learned-ICP (GT labels)+refine', 'gt', best['gt'])]
    tasks = []
    for lv in CFG['sweeps']['rot_deg']:
        spec = CFG['Spec'](**{**CFG['base'].__dict__, 'rot_deg': lv})
        tasks += [('sweep', 'rot_deg', lv, spec, seed, variants) for seed in range(30)]
    for name, spec in CFG['combined'].items():
        tasks += [('combined', 'combined', name, spec, seed, variants) for seed in range(30)]
    df = run(tasks)
    df.to_csv(OUT / 'test.csv', index=False)
    base = pd.read_csv(ROOT / 'results' / DS / 'main.csv')
    summarise(df, base[base.factor.isin(['rot_deg', 'combined'])], 'test')
    if DS == 'semantic3d':
        # real station pairs: never used for training or tuning (H6)
        tasks = []
        for pair in cross_pairs():
            for rot in (5.0, 15.0, 30.0, 45.0):
                spec = CrossSpec(pair=pair, rot_deg=rot)
                tasks += [('cross', pair, rot, spec, seed, variants) for seed in range(10)]
        dc = run(tasks)
        dc.to_csv(OUT / 'cross.csv', index=False)
        bc = pd.read_csv(ROOT / 'results' / 'cross' / 'main.csv')
        dc['factor'], bc['factor'] = 'yaw', 'yaw'
        dc['level'], bc['level'] = dc.level.astype(float), bc.spec_rot_deg.astype(float)
        summarise(dc, bc, 'cross')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='bunny', choices=['bunny', 'semantic3d', 'semantic3d_test'])
    ap.add_argument('--n-train', type=int, default=100)
    ap.add_argument('--stage', default='all',
                    choices=['all', 'labels', 'train', 'dev', 'dev_refine', 'test'])
    a = ap.parse_args()
    if a.dataset != DS:            # re-run with the dataset fixed for this and the worker processes
        import subprocess
        env = dict(os.environ, LS_DATASET=a.dataset)
        sys.exit(subprocess.call([sys.executable] + sys.argv, env=env))
    if DS in TUNED_ON and a.stage != 'test':
        sys.exit(f'{DS}: only the test stage (models come from {SRC})')
    if a.stage in ('all', 'labels'):
        stage_labels(a.n_train)
    if a.stage in ('all', 'train'):
        stage_train()
    if a.stage in ('all', 'dev'):
        stage_dev()
    if a.stage in ('all', 'dev_refine'):
        stage_dev_refine()
    if a.stage in ('all', 'test'):
        stage_test()
