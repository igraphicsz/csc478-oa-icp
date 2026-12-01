"""Pictures of the data for the slides: what a scan and a trial look like.

    python dataset_figures.py [bunny|sites|pairs|all]

Writes ../figures/data_*.png (transparent background). The point renderer is
a small z-buffered splatter with eye-dome lighting, so no OpenGL is needed.
Site renders need the coloured previews from extract_rgb_preview.py.
"""
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from oaicp.paths import semantic3d_dir
from oaicp.trials import TrialSpec, make_trial, bunny
from oaicp.scenes import (SceneSpec, load_scan, reference_poses, RANGE, MIN_REGION,
                          OVERLAP_TOL, MAX_ATTEMPTS, CROSS_RANGE, _region)
from oaicp.geometry import random_unit
from oaicp.trials import overlap_mask
from analysis import FIG

PREVIEW = semantic3d_dir() / 'preview'
BLUE, ORANGE, NAVY, GREY = (42, 120, 214), (235, 104, 52), (122, 72, 160), (178, 181, 186)
SLATE = (62, 74, 92)
SS = 2                      # supersampling factor


def look_at(eye, target, up=(0, 0, 1)):
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    f = target - eye; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return eye, np.stack([r, u, f])


def render(xyz, rgb, eye, target, size=(1200, 800), fov=40, splat=2.0, edl=1.0, ortho=None,
           up=(0, 0, 1)):
    """xyz (N,3), rgb (N,3) uint8 -> RGBA image. ortho: half-width in metres
    for an orthographic camera, else perspective with `fov` degrees."""
    W, H = size[0] * SS, size[1] * SS
    eye, B = look_at(eye, target, up)
    c = (xyz - eye) @ B.T                     # x right, y up, z forward
    keep = c[:, 2] > 1e-3
    c, rgb = c[keep], rgb[keep]
    if ortho:
        s = W / (2 * ortho)
        px, py = W / 2 + s * c[:, 0], H / 2 - s * c[:, 1]
        k = np.full(len(c), splat * SS)
    else:
        fpx = W / 2 / np.tan(np.radians(fov / 2))
        px, py = W / 2 + fpx * c[:, 0] / c[:, 2], H / 2 - fpx * c[:, 1] / c[:, 2]
        k = splat * SS * np.median(c[:, 2]) / c[:, 2]
    k = np.clip(np.round(k), 1, 8 * SS).astype(int)
    xi, yi, z = np.round(px).astype(int), np.round(py).astype(int), c[:, 2]
    lin, zz, idx = [], [], []
    ar = np.arange(len(z))
    for dx in range(-(k.max() // 2), k.max() - k.max() // 2):
        for dy in range(-(k.max() // 2), k.max() - k.max() // 2):
            m = (np.maximum(abs(dx), abs(dy)) * 2 < k)
            x, y = xi[m] + dx, yi[m] + dy
            ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            lin.append(y[ok] * W + x[ok]); zz.append(z[m][ok]); idx.append(ar[m][ok])
    lin, zz, idx = np.concatenate(lin), np.concatenate(zz), np.concatenate(idx)
    o = np.lexsort((zz, lin))
    first = np.r_[True, lin[o][1:] != lin[o][:-1]]
    pix, pt = lin[o][first], idx[o][first]
    depth = np.full(W * H, np.inf); depth[pix] = zz[o][first]
    img = np.zeros((W * H, 4)); img[pix, :3] = rgb[pt] / 255.0; img[pix, 3] = 1
    depth = depth.reshape(H, W); img = img.reshape(H, W, 4)
    if edl:                                   # eye-dome lighting on log depth
        ld = np.where(np.isfinite(depth), np.log(np.maximum(depth, 1e-6)), np.nan)
        far = np.nanmax(ld) + 0.5
        ldf = np.where(np.isnan(ld), far, ld)
        acc = np.zeros_like(ldf)
        for r in (1 * SS, 2 * SS):
            for dx, dy in ((r, 0), (-r, 0), (0, r), (0, -r)):
                nb = np.roll(np.roll(ldf, dy, 0), dx, 1)
                acc += np.maximum(0, ldf - nb)
        shade = np.exp(-edl * 60 * acc / 8)
        img[..., :3] *= shade[..., None]
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return im.resize(size, Image.LANCZOS)


def autocrop(im, pad=8):
    a = np.asarray(im)[..., 3]
    ys, xs = np.nonzero(a > 8)
    return im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0),
                    min(xs.max() + pad, im.width), min(ys.max() + pad, im.height)))


def save(im, name):
    autocrop(im).save(FIG / f'data_{name}.png')
    print('wrote', FIG / f'data_{name}.png', autocrop(im).size)


def lambert(normals, light=(0.4, -0.6, 0.7), base=(200, 205, 212)):
    l = np.asarray(light) / np.linalg.norm(light)
    s = 0.35 + 0.65 * np.abs(normals @ l)
    return (np.asarray(base)[None] * s[:, None]).astype(np.uint8)


# ---------------------------------------------------------------- figures

def fig_bunny():
    """The whole bunny, then one hard trial: target and source, outliers marked."""
    P, Nrm = bunny()
    cen = P.mean(0); ext = np.ptp(P, 0).max()
    eye = cen + ext * np.array([0.6, 0.5, 2.2])
    save(render(P, lambert(Nrm), eye, cen, size=(900, 900), fov=30, splat=5, edl=0.4,
                up=(0, 1, 0)), 'bunny')
    tr = make_trial(TrialSpec(overlap=0.50, outlier=0.30, noise=0.10, rot_deg=15.0), 0)
    Pt = tr.P_true
    xyz = np.vstack([tr.Q, Pt])
    col = np.vstack([np.tile(ORANGE, (len(tr.Q), 1)),
                     np.where(tr.genuine[:, None], BLUE, SLATE)]).astype(np.uint8)
    save(render(xyz, col, eye, cen, size=(900, 900), fov=34, splat=6, edl=0.2, up=(0, 1, 0)),
         'bunny_trial')


def _site(name, radius=45.0):
    z = np.load(PREVIEW / f'{name}_rgb.npz')
    xyz, rgb = z['xyz'].astype(np.float64), z['rgb']
    m = np.linalg.norm(xyz[:, :2], axis=1) < radius
    return xyz[m], rgb[m]


SITE_VIEWS = {   # scanner at the origin; camera azimuth (deg) and height chosen per site
    'bildstein_station1': (200, 1.0),
    'domfountain_station1': (30, 1.0),
    'untermaederbrunnen_station1': (120, 1.0),
}


def fig_sites():
    for name, (az, hf) in SITE_VIEWS.items():
        xyz, rgb = _site(name)
        ground = np.percentile(xyz[:, 2], 5)
        a = np.radians(az)
        tgt = np.array([0, 0, ground + 3])
        eye = tgt + np.array([np.cos(a) * 55, np.sin(a) * 55, 40 * hf])
        save(render(xyz, rgb, eye, tgt, size=(1400, 900), fov=55, splat=1.6, edl=0.5),
             f'site_{name.split("_")[0]}')


def _virtual_stations(spec, seed):
    """Re-run make_scene_trial's station draw (same random stream) to get the
    two virtual scanner positions of that trial."""
    from oaicp.scenes import make_scene_trial
    rng = np.random.default_rng([seed, spec.key()])
    scan = spec.scans[rng.integers(len(spec.scans))]
    pts, tree2d = load_scan(scan)
    us = np.linspace(0, 1, 2001)
    lens = (2 * np.arccos(us) - 2 * us * np.sqrt(1 - us ** 2)) / np.pi
    for _ in range(MAX_ATTEMPTS):
        c = pts[rng.integers(len(pts)), :2]
        target = spec.overlap + rng.uniform(-0.04, 0.04)
        b = 2 * RANGE * us[np.argmin(np.abs(lens - target))]
        d = random_unit(rng)[:2]; d /= np.linalg.norm(d)
        s_q, s_p = c - d * b / 2, c + d * b / 2
        iq, ip = _region(pts, tree2d, s_q), _region(pts, tree2d, s_p)
        if len(iq) < MIN_REGION or len(ip) < MIN_REGION:
            continue
        Qc = pts[rng.choice(iq, spec.n_points, replace=False)]
        Pc = pts[rng.choice(ip, spec.n_points, replace=False)]
        if abs(overlap_mask(Pc, Qc).mean() - spec.overlap) <= OVERLAP_TOL:
            tr = make_scene_trial(spec, seed)
            assert tr.views == (scan, round(b, 2))
            return scan, s_q, s_p
    raise RuntimeError


def oblique(az, elev, dist):
    a, e = np.radians(az), np.radians(elev)
    return dist * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def two_station_colours(xyz, cq, cp, r):
    in_q = np.linalg.norm(xyz[:, :2] - cq, axis=1) < r
    in_p = np.linalg.norm(xyz[:, :2] - cp, axis=1) < r
    col = np.tile(np.array(GREY, np.uint8), (len(xyz), 1))
    col[in_q] = ORANGE; col[in_p] = BLUE; col[in_q & in_p] = NAVY
    return col, in_q | in_p


def fig_pairs():
    # controlled: two 15 m discs cut from one scan (base spec, test seed 0)
    scan, sq, sp = _virtual_stations(SceneSpec(overlap=0.70, outlier=0.0, noise=0.02,
                                               rot_deg=15.0), 0)
    pts, _ = load_scan(scan, voxel=None)
    mid = (sq + sp) / 2
    near = np.linalg.norm(pts[:, :2] - mid, axis=1) < 32
    xyz = pts[near]
    col, _ = two_station_colours(xyz, sq, sp, RANGE)
    tgt = np.array([*mid, np.percentile(xyz[:, 2], 5)])
    print('virtual stations from', scan)
    save(render(xyz, col, tgt + oblique(-90, 55, 200), tgt, size=(1300, 1100), ortho=34, splat=1.2,
                edl=0.6), 'pair_virtual')
    # real: two stations of Domfountain in station 1's frame (verified pose)
    key = 'domfountain_station2->domfountain_station1'
    T = np.asarray(reference_poses()['pairs'][key]['T'])
    a, _ = load_scan('domfountain_station2', voxel=None)
    b, _ = load_scan('domfountain_station1', voxel=None)
    a = a[np.linalg.norm(a[:, :2], axis=1) < CROSS_RANGE] @ T[:3, :3].T + T[:3, 3]
    b = b[np.linalg.norm(b[:, :2], axis=1) < CROSS_RANGE]
    xyz = np.vstack([b, a])
    col = np.vstack([np.tile(ORANGE, (len(b), 1)), np.tile(BLUE, (len(a), 1))]).astype(np.uint8)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(xyz))          # interleave so neither cloud hides the other
    xyz, col = xyz[perm], col[perm]
    ground = np.percentile(xyz[:, 2], 5)
    low = xyz[:, 2] < ground + 12             # plan view: drop roofs and towers
    xyz, col = xyz[low], col[low]
    tgt = np.array([*(T[:2, 3] / 2), ground])
    save(render(xyz, col, tgt + [0, 0, 200], tgt, size=(1300, 1100), ortho=42, splat=1.2,
                edl=0.6, up=(0, 1, 0)), 'pair_real')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('bunny', 'all'):
        fig_bunny()
    if what in ('pairs', 'all'):
        fig_pairs()
    if what in ('sites', 'all'):
        fig_sites()
