"""Score GeoTransformer's poses and append them to ../results/<dataset>/main.csv.

    python merge_geotr.py <dataset>

Reads <data>/geotr/<dataset>_keys.csv and <dataset>_out.npz (written
by geotr_runner.py in WSL), regenerates each trial from its seed, and scores
the pose with the same metrics as every other method (method 'GeoTransformer').
Rows already present for GeoTransformer are replaced.
"""
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

from oaicp.evaluate import metrics
from oaicp.methods import Result
from run_experiments import GEO_DIR, test_tasks, params, make, results_dir, spec_cols


def main(ds):
    keys = pd.read_csv(GEO_DIR / f'{ds}_keys.csv')
    out = np.load(GEO_DIR / f'{ds}_out.npz')
    tasks = test_tasks(ds, params(ds))
    rows = []
    for k in keys.itertuples():
        _, experiment, factor, level, spec, seed, _ = tasks[k.i]
        tr = make(ds, spec, seed)
        T = out[f'T{k.i}']
        failed = not np.all(np.isfinite(T))
        R = np.eye(3) if failed else T[:3, :3]
        t = np.zeros(3) if failed else T[:3, 3] / k.scale
        res = Result(R, t, 0, float(out[f'runtime_ms{k.i}']) / 1000, failed=failed)
        rows.append(dict(experiment=experiment, factor=factor, level=level, seed=seed,
                         method='GeoTransformer', scene=str(tr.views[0]), **metrics(tr, res),
                         **spec_cols(spec)))
    f = results_dir(ds) / 'main.csv'
    df = pd.read_csv(f)
    df = df[df.method != 'GeoTransformer']
    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(f, index=False)
    g = pd.DataFrame(rows)
    print(f'{ds}: {len(g)} GeoTransformer rows, success {g.success.mean():.3f}, '
          f'median rot {g.e_rot.median():.2f} deg, failed {int(g.failed.sum())}')


if __name__ == '__main__':
    main(sys.argv[1])
