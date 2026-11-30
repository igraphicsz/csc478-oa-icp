"""Run pretrained GeoTransformer (Qin et al., CVPR 2022) on exported trials.

Runs inside WSL with the GeoTransformer virtualenv (see README):
    python geotr_runner.py <model: kitti|modelnet> <in.npz> <out.npz>

<in.npz> holds P<i>, Q<i> (source, target, float32) for i < n. The model is
global, so the start pose does not matter; it gets the same clouds as the
other methods. Clouds are voxel-downsampled at the model's first voxel size
(KITTI 0.3 m; ModelNet: none, unit-sphere scaling done by the exporter) and
neighbour limits are calibrated on these clouds, as the official loaders do.
Writes T<i> (4x4, source -> target) and runtime_ms<i>.
"""
import os
import sys
import time

import numpy as np
import torch

GEO = os.environ.get('GEOTR_DIR', os.path.expanduser('~/csc478/GeoTransformer'))
EXP = {'kitti': 'geotransformer.kitti.stage5.gse.k3.max.oacl.stage2.sinkhorn',
       'modelnet': 'geotransformer.modelnet.rpmnet.stage4.gse.k3.max.oacl.stage2.sinkhorn'}
WEIGHTS = {'kitti': 'geotransformer-kitti.pth.tar', 'modelnet': 'geotransformer-modelnet.pth.tar'}


def voxel_down(p, v):
    if not v:
        return p
    keys = np.floor(p / v).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return p[np.sort(idx)]


def main(kind, inp, out):
    sys.path.insert(0, os.path.join(GEO, 'experiments', EXP[kind]))
    sys.argv = [sys.argv[0]]
    from config import make_cfg
    from model import create_model
    from geotransformer.utils.data import (registration_collate_fn_stack_mode,
                                           calibrate_neighbors_stack_mode)
    from geotransformer.utils.torch import to_cuda, release_cuda

    cfg = make_cfg()
    v = cfg.backbone.init_voxel_size if kind == 'kitti' else None
    z = np.load(inp)
    n = int(z['n'])
    items = []
    for i in range(n):
        P = voxel_down(z[f'P{i}'].astype(np.float32), v)
        Q = voxel_down(z[f'Q{i}'].astype(np.float32), v)
        items.append({'ref_points': Q, 'src_points': P,
                      'ref_feats': np.ones((len(Q), 1), np.float32),
                      'src_feats': np.ones((len(P), 1), np.float32),
                      'transform': np.eye(4, dtype=np.float32)})
    nl = calibrate_neighbors_stack_mode(items, registration_collate_fn_stack_mode,
                                        cfg.backbone.num_stages, cfg.backbone.init_voxel_size,
                                        cfg.backbone.init_radius)
    model = create_model(cfg).cuda()
    sd = torch.load(os.path.join(GEO, 'weights', WEIGHTS[kind]), map_location='cuda')['model']
    model.load_state_dict(sd)
    model.eval()
    # resume: a CUDA error kills the process, so progress is saved every 25 pairs
    res = {'n': n, 'neighbor_limits': np.asarray(nl)}
    part = out + '.partial.npz'
    if os.path.exists(part):
        z0 = np.load(part)
        res.update({k: z0[k] for k in z0.files if k.startswith(('T', 'runtime_ms'))})
    for i, it in enumerate(items):
        if f'T{i}' in res:
            continue
        data = registration_collate_fn_stack_mode([it], cfg.backbone.num_stages,
                                                  cfg.backbone.init_voxel_size,
                                                  cfg.backbone.init_radius, nl)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                o = release_cuda(model(to_cuda(data)))
            T = o['estimated_transform']
            torch.cuda.synchronize()
        except RuntimeError as e:
            if 'CUDA' in str(e):
                np.savez(part, **res)
                # record this pair as failed so a restart moves past it
                res[f'T{i}'] = np.full((4, 4), np.nan); res[f'runtime_ms{i}'] = np.nan
                np.savez(part, **res)
                print(f'pair {i}: CUDA error, saved progress; restart to resume', flush=True)
                sys.exit(3)
            print(f'pair {i}: {type(e).__name__}: {e}', flush=True)
            T = np.full((4, 4), np.nan)
        except Exception as e:          # too few points for a stage, etc.
            print(f'pair {i}: {type(e).__name__}: {e}', flush=True)
            T = np.full((4, 4), np.nan)
        res[f'T{i}'] = T
        res[f'runtime_ms{i}'] = 1000 * (time.perf_counter() - t0)
        if i % 25 == 0:
            np.savez(part, **res)
            print(f'{i}/{n}', flush=True)
    np.savez(out, **res)
    if os.path.exists(part):
        os.remove(part)


if __name__ == '__main__':
    main(*sys.argv[1:4])
