"""Reference poses between real Semantic3D stations of the same site.

    python crossstation.py [site ...]

With site names, only those sites are (re)computed and merged into the
existing ../results/crossstation_ref.json; without, every site in SITES.

Semantic3D gives every station in its own scanner frame, so real cross-station
pairs need a reference ("pseudo ground truth") pose. For each pair:
  1. crop both scans to RANGE_M metres (horizontal) from their scanner, voxel
     0.25 m, FPFH features (radius 1.25 m) and RANSAC matching (Open3D);
  2. refine with point-to-plane ICP on 0.10 m voxels, max correspondence
     distance 1.0 -> 0.5 -> 0.2 -> 0.1 m.
The test-set sites (marketplacefeldkirch, stgallencathedral, castleblatten)
use a different global step, since FPFH + RANSAC did not converge there:
  1'. a 4-DOF search for levelled scans: for every yaw (1 deg steps) the
      plan-view shift maximising the overlap of vertical structure (cells
      spanning > 2 m in height, 0.4 m grid, FFT correlation), height from
      the ground; the 4 best yaws (10 deg apart) are each refined with the
      same point-to-plane ICP on a 120 m crop. A three-station site takes
      the combination that closes its loop best (it must still close within
      0.1 deg / 5 cm, test a); a two-station site takes the best score.
GICP is deliberately not used, since it is one of the evaluated methods.
Verification (written to ../results/crossstation_ref.json, key 'verified'):
  a. a site with three stations passes if its loop closes (T_13 equals
     T_12 T_23 within 0.1 deg and 5 cm): its 40 m poses are kept;
  b. any other pair is aligned again with a 120 m crop and two RANSAC seeds;
     if both agree (0.1 deg, 5 cm) the 120 m pose is kept, else the pair is
     excluded. For a yaw-search pair the FPFH 120 m pose must agree with it.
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
SITES = {'bildstein': [1, 3, 5], 'domfountain': [1, 2, 3], 'untermaederbrunnen': [1, 3],
         # Semantic3D test set (download_semantic3d.py test): real pairs only
         'marketplacefeldkirch': [1, 4, 7], 'stgallencathedral': [1, 3, 6], 'castleblatten': [1, 5]}
TRAIN_SITES = ('bildstein', 'domfountain', 'untermaederbrunnen')   # also used for synthetic pairs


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


YAW_CELL = 0.4       # m, plan-view grid of vertical structure
YAW_RADIUS = 100.0   # m around each scanner
YAW_STEP = 1.0       # deg


def plan_cells(name, cell=YAW_CELL):
    """Plan-view grid of a scan within YAW_RADIUS: per occupied cell its (x, y)
    centre, lowest and highest point."""
    pts, _ = load_scan(name, voxel=None)
    pts = pts[np.linalg.norm(pts[:, :2], axis=1) < YAW_RADIUS]
    ij = np.floor(pts[:, :2] / cell).astype(np.int64) + 50_000
    u, inv = np.unique(ij[:, 0] * 100_000 + ij[:, 1], return_inverse=True)
    lo = np.full(len(u), np.inf); hi = np.full(len(u), -np.inf)
    np.minimum.at(lo, inv, pts[:, 2]); np.maximum.at(hi, inv, pts[:, 2])
    xy = (np.stack([u // 100_000, u % 100_000], 1) - 50_000 + 0.5) * cell
    return xy, lo, hi


def vertical_map(name, cell=YAW_CELL):
    """Cells whose points span more than 2 m in height: walls, trunks, poles.
    Slope-proof, unlike a fixed height band."""
    xy, lo, hi = plan_cells(name, cell)
    return xy[hi - lo > 2.0]


def _raster(xy, origin, n, cell):
    img = np.zeros((n, n), np.float32)
    ij = np.floor((xy - origin) / cell).astype(int)
    ok = (ij >= 0).all(1) & (ij < n).all(1)
    img[ij[ok, 0], ij[ok, 1]] = 1
    return img


def yaw_search(src_name, tgt_name, cell=YAW_CELL, step=YAW_STEP, k=4):
    """4-DOF global alignment of two levelled terrestrial scans: for every yaw,
    the plan-view translation maximising the overlap of vertical structure
    (FFT cross-correlation); height from the ground. Returns the k best poses
    (peaks more than 10 deg apart, best first) with their scores, since
    symmetric squares and facades give near-equal peaks 180 deg apart."""
    from scipy.spatial import cKDTree
    A, B = vertical_map(src_name, cell), vertical_map(tgt_name, cell)
    n = int(2 * YAW_RADIUS / cell)
    N = 2 * n
    o = np.array([-YAW_RADIUS, -YAW_RADIUS])
    FB = np.fft.rfft2(_raster(B, o, n, cell), s=(N, N))
    peaks = []
    for yaw in np.arange(0, 360, step):
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        Ar = A @ np.array([[c, s], [-s, c]])                # rows rotated by +yaw
        FA = np.fft.rfft2(_raster(Ar, o, n, cell), s=(N, N))
        corr = np.fft.irfft2(FB * np.conj(FA), s=(N, N))
        i = np.unravel_index(np.argmax(corr), corr.shape)
        shift = np.array([(i[0] + n) % N - n, (i[1] + n) % N - n]) * cell
        peaks.append((float(corr[i]), float(yaw), shift))
    peaks.sort(key=lambda p: -p[0])
    picked = []
    for p in peaks:
        if all(min(abs(p[1] - q[1]), 360 - abs(p[1] - q[1])) > 10 for q in picked):
            picked.append(p)
        if len(picked) == k:
            break
    xa, la, _ = plan_cells(src_name, 1.0)
    xb, lb, _ = plan_cells(tgt_name, 1.0)
    tree = cKDTree(xb)
    out = []
    for score, yaw, shift in picked:
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        T = np.eye(4)
        T[:2, :2] = [[c, -s], [s, c]]
        T[:2, 3] = shift
        d, j = tree.query(xa @ T[:2, :2].T + shift)
        near = d < 0.5
        T[2, 3] = float(np.median(lb[j[near]] - la[near]))
        out.append((T, score))
    return out


def refine(src_name, tgt_name, T, range_m=WIDE_RANGE_M):
    s, t = cloud(src_name, 0.10, range_m), cloud(tgt_name, 0.10, range_m)
    for pc in (s, t):
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.5, max_nn=30))
    for d in (2.0, 1.0, 0.5, 0.2, 0.1):
        icp = reg.registration_icp(s, t, d, T, reg.TransformationEstimationPointToPlane(),
                                   reg.ICPConvergenceCriteria(1e-7, 1e-7, 100))
        T = icp.transformation
    return np.asarray(T), dict(fitness=icp.fitness, inlier_rmse=icp.inlier_rmse)


def differ(T1, T2):
    return rotation_error_deg(T1[:3, :3], T2[:3, :3]), float(np.linalg.norm(T1[:3, 3] - T2[:3, 3]))


def align_yaw(src_name, tgt_name, k=4):
    """Refined poses of the k best yaw candidates, best score first."""
    out = []
    for rank, (T, score) in enumerate(yaw_search(src_name, tgt_name, k=k)):
        T, info = refine(src_name, tgt_name, T)
        out.append((T, dict(yaw_rank=rank, yaw_score=score, **info)))
    return out


def best_loop(cands, st):
    """Pick one candidate per pair of a three-station site so that the loop
    closes best; returns the chosen poses and the closure error."""
    a, b, c = st
    best = None
    for (Tba, ia), (Tca, ica), (Tcb, icb) in itertools.product(cands[(b, a)], cands[(c, a)], cands[(c, b)]):
        rot, trans = differ(Tcb, np.linalg.inv(Tba) @ Tca)
        if best is None or (rot / AGREE_DEG + trans / AGREE_M) < best[0]:
            best = (rot / AGREE_DEG + trans / AGREE_M, {(b, a): (Tba, ia), (c, a): (Tca, ica), (c, b): (Tcb, icb)})
    return best[1]


def main(sites):
    out = json.loads(OUT.read_text()) if OUT.exists() and sites != list(SITES) else {'pairs': {}, 'loops': {}}
    for site in sites:
        st = SITES[site]
        # training sites keep the FPFH route that produced the report's poses; the
        # test sites (larger, more symmetric) use the plan-view yaw search, which
        # reproduces the training sites' verified poses within 0.002 deg / 1 mm
        yaw_route = site not in TRAIN_SITES
        for k in [k for k in out['pairs'] if k.startswith(site + '_')]:
            del out['pairs'][k]
        Ts, chosen = {}, {}
        if yaw_route:
            cands = {(b, a): align_yaw(f'{site}_station{b}', f'{site}_station{a}')
                     for a, b in itertools.combinations(st, 2)}
            # three stations: the candidates that close the loop (checked below);
            # two stations: the best-scoring candidate (checked against FPFH)
            chosen = best_loop(cands, st) if len(st) == 3 else {k: v[0] for k, v in cands.items()}
        for a, b in itertools.combinations(st, 2):
            src, tgt = f'{site}_station{b}', f'{site}_station{a}'
            T, info = chosen[(b, a)] if yaw_route else align(src, tgt)
            Ts[(b, a)] = T
            out['pairs'][f'{src}->{tgt}'] = dict(T=T.tolist(), range_m=WIDE_RANGE_M if yaw_route else RANGE_M,
                                                 route='yaw search' if yaw_route else 'FPFH', **info)
            print(f'{src} -> {tgt}: fitness {info["fitness"]:.3f}, inlier RMSE {info["inlier_rmse"]:.3f} m',
                  flush=True)
        loop_ok = False
        if len(st) == 3:
            a, b, c = st
            T_cb = np.linalg.inv(Ts[(b, a)]) @ Ts[(c, a)]  # c -> b implied by the other two
            rot, trans = differ(Ts[(c, b)], T_cb)
            out['loops'][site] = dict(rot_deg=rot, trans_m=trans)
            loop_ok = rot < AGREE_DEG and trans < AGREE_M
            print(f'{site} loop closure: {rot:.4f} deg, {trans:.4f} m -> {"pass" if loop_ok else "fail"}', flush=True)
        for key, v in out['pairs'].items():
            if not key.startswith(site + '_'):
                continue
            if loop_ok:
                v.update(verified=True, check=f'loop closure {rot:.3f} deg / {1000 * trans:.1f} mm')
                continue
            src, tgt = key.split('->')
            T0, i0 = align(src, tgt, seed=0, range_m=WIDE_RANGE_M)
            if yaw_route:      # two independent routes must agree
                r, t = differ(T0, np.asarray(v['T']))
                ok = r < AGREE_DEG and t < AGREE_M
                v.update(verified=ok, check=f'yaw search and FPFH ({WIDE_RANGE_M:.0f} m) differ by '
                                            f'{r:.3f} deg / {100 * t:.1f} cm' + ('' if ok else '; excluded'))
            else:
                T1, _ = align(src, tgt, seed=1, range_m=WIDE_RANGE_M)
                r, t = differ(T0, T1)
                ok = r < AGREE_DEG and t < AGREE_M
                if ok:
                    v.update(T=T0.tolist(), range_m=WIDE_RANGE_M, **i0)
                v.update(verified=ok, check=f'{WIDE_RANGE_M:.0f} m crop, two RANSAC seeds differ by '
                                            f'{r:.3f} deg / {100 * t:.1f} cm' + ('' if ok else '; excluded'))
            print(f'{key}: {v["check"]}', flush=True)
        OUT.write_text(json.dumps(out, indent=1))     # after every site


if __name__ == '__main__':
    import sys
    main(sys.argv[1:] or list(SITES))
