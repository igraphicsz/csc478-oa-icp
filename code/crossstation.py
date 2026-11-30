"""Reference poses between real Semantic3D stations of the same site.

    python crossstation.py

Semantic3D gives every station in its own scanner frame, so real cross-station
pairs need a reference ("pseudo ground truth") pose. For each pair:
  1. crop both scans to RANGE_M metres (horizontal) from their scanner, voxel
     0.25 m, FPFH features (radius 1.25 m) and RANSAC matching (Open3D);
  2. refine with point-to-plane ICP on 0.10 m voxels, max correspondence
     distance 1.0 -> 0.5 -> 0.2 -> 0.1 m.
GICP is deliberately not used, since it is one of the evaluated methods.
Verification (written to ../results/crossstation_ref.json, key 'verified'):
  a. a site with three stations passes if its loop closes (T_13 equals
     T_12 T_23 within 0.1 deg and 5 cm): its 40 m poses are kept;
  b. any other pair is aligned again with a 120 m crop and two RANSAC seeds;
     if both agree (0.1 deg, 5 cm) the 120 m pose is kept, else the pair is
     excluded.
"""
import itertools
import json
import os
from pathlib import Path

import numpy as np
import open3d as o3d

from oaicp.scenes import load_scan
from oaicp.geometry import rotation_error_deg

reg = o3d.pipelines.registration
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'crossstation_ref.json'
RANGE_M = 40.0
SITES = {'bildstein': [1, 3, 5], 'domfountain': [1, 2, 3], 'untermaederbrunnen': [1, 3]}


AGREE_DEG, AGREE_M = 0.1, 0.05
WIDE_RANGE_M = 120.0


def cloud(name, voxel, range_m=None):
    pts, _ = load_scan(name, voxel=None)
    keep = np.linalg.norm(pts[:, :2], axis=1) < (range_m or RANGE_M)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[keep]))
    return pc.voxel_down_sample(voxel)


def fpfh(pc, voxel):
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2 * voxel, max_nn=30))
    f = reg.compute_fpfh_feature(pc, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * voxel, max_nn=100))
    return f


def align(src_name, tgt_name, seed=0, range_m=None):
    o3d.utility.random.seed(seed)
    v = 0.25
    s, t = cloud(src_name, v, range_m), cloud(tgt_name, v, range_m)
    fs, ft = fpfh(s, v), fpfh(t, v)
    ransac = reg.registration_ransac_based_on_feature_matching(
        s, t, fs, ft, True, 1.5 * v,
        reg.TransformationEstimationPointToPoint(False), 3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(1.5 * v)],
        reg.RANSACConvergenceCriteria(4_000_000, 0.9999))
    T = ransac.transformation
    s, t = cloud(src_name, 0.10, range_m), cloud(tgt_name, 0.10, range_m)
    for pc in (s, t):
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.5, max_nn=30))
    for d in (1.0, 0.5, 0.2, 0.1):
        icp = reg.registration_icp(s, t, d, T, reg.TransformationEstimationPointToPlane(),
                                   reg.ICPConvergenceCriteria(1e-7, 1e-7, 100))
        T = icp.transformation
    return np.asarray(T), dict(ransac_fitness=ransac.fitness, fitness=icp.fitness,
                               inlier_rmse=icp.inlier_rmse)


def differ(T1, T2):
    return rotation_error_deg(T1[:3, :3], T2[:3, :3]), float(np.linalg.norm(T1[:3, 3] - T2[:3, 3]))


def main():
    out = {'pairs': {}, 'loops': {}}
    for site, st in SITES.items():
        Ts = {}
        for a, b in itertools.combinations(st, 2):
            src, tgt = f'{site}_station{b}', f'{site}_station{a}'
            T, info = align(src, tgt)
            Ts[(b, a)] = T
            out['pairs'][f'{src}->{tgt}'] = dict(T=T.tolist(), range_m=RANGE_M, **info)
            print(f'{src} -> {tgt}: fitness {info["fitness"]:.3f}, inlier RMSE {info["inlier_rmse"]:.3f} m, '
                  f'RANSAC fitness {info["ransac_fitness"]:.3f}', flush=True)
        loop_ok = False
        if len(st) == 3:
            a, b, c = st
            T_cb = np.linalg.inv(Ts[(b, a)]) @ Ts[(c, a)]  # c -> b implied by the other two
            rot, trans = differ(Ts[(c, b)], T_cb)
            out['loops'][site] = dict(rot_deg=rot, trans_m=trans)
            loop_ok = rot < AGREE_DEG and trans < AGREE_M
            print(f'{site} loop closure: {rot:.4f} deg, {trans:.4f} m -> {"pass" if loop_ok else "fail"}', flush=True)
        for key, v in out['pairs'].items():
            if not key.startswith(site):
                continue
            if loop_ok:
                v.update(verified=True, check=f'loop closure {rot:.3f} deg / {1000 * trans:.1f} mm')
                continue
            src, tgt = key.split('->')
            T0, i0 = align(src, tgt, seed=0, range_m=WIDE_RANGE_M)
            T1, _ = align(src, tgt, seed=1, range_m=WIDE_RANGE_M)
            r, t = differ(T0, T1)
            ok = r < AGREE_DEG and t < AGREE_M
            if ok:
                v.update(T=T0.tolist(), range_m=WIDE_RANGE_M, **i0)
            v.update(verified=ok, check=f'{WIDE_RANGE_M:.0f} m crop, two RANSAC seeds differ by '
                                        f'{r:.3f} deg / {100 * t:.1f} cm' + ('' if ok else '; excluded'))
            print(f'{key}: {v["check"]}', flush=True)
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
