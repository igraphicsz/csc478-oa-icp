"""Download the Semantic3D scans used in the project.

    python download_semantic3d.py [train|test|all]     (default all)

Semantic3D (Hackel et al., 2017), CC BY-NC-SA 3.0. The official site
(semantic3d.net, now archived at semantic3d.ethz.ch) links these files on an
ETH mirror. train: the eight training scans (1.8 GB; synthetic pairs and
real pairs). test: eight scans of three more multi-station sites from the
test set (2.2 GB; real pairs only, no labels needed). The .7z archives go to <data>/raw/ (see
oaicp/paths.py; set SEMANTIC3D_DIR to choose). Files already complete are
skipped; partial ones are resumed. Then run prepare_semantic3d.py.
"""
import sys
import urllib.request
from pathlib import Path

from oaicp.paths import semantic3d_dir

BASE = 'https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/'
SCANS = ['bildstein_station1', 'bildstein_station3', 'bildstein_station5',
         'domfountain_station1', 'domfountain_station2', 'domfountain_station3',
         'untermaederbrunnen_station1', 'untermaederbrunnen_station3']
# sizes in bytes of the files used for the report, to check the downloads
SIZES = {'bildstein_station1': 219277083, 'bildstein_station3': 178707603,
         'bildstein_station5': 197694049, 'domfountain_station1': 303676341,
         'domfountain_station2': 271970652, 'domfountain_station3': 249339848,
         'untermaederbrunnen_station1': 187506505, 'untermaederbrunnen_station3': 178379012}
# test-set scans of multi-station sites; some archives lack the '_xyz' in their name
TEST = {'marketplacefeldkirch_station1': ('', 187271567),
        'marketplacefeldkirch_station4': ('', 164449145),
        'marketplacefeldkirch_station7': ('', 164963325),
        'stgallencathedral_station1': ('', 240083302),
        'stgallencathedral_station3': ('', 232752937),
        'stgallencathedral_station6': ('', 233286416),
        'castleblatten_station1': ('', 260137643),
        'castleblatten_station5': ('_xyz', 748374008)}


def files(which):
    out = []
    if which in ('train', 'all'):
        out += [('training1', f'{s}_xyz_intensity_rgb.7z', SIZES[s]) for s in SCANS]
    if which in ('test', 'all'):
        out += [('testing1', f'{s}{x}_intensity_rgb.7z', n) for s, (x, n) in TEST.items()]
    return out


def fetch(folder, fname, size, out):
    have = out.stat().st_size if out.exists() else 0
    if have == size:
        print(f'{fname}: already complete')
        return
    req = urllib.request.Request(BASE + f'{folder}/{fname}',
                                 headers={'Range': f'bytes={have}-'} if have else {})
    with urllib.request.urlopen(req) as r, open(out, 'ab' if have else 'wb') as f:
        total = have + int(r.headers.get('Content-Length', 0))
        done = have
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            print(f'\r{fname}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB', end='', flush=True)
    print()
    if out.stat().st_size != size:
        sys.exit(f'{fname}: size {out.stat().st_size} != expected {size}; rerun to resume')


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    raw = semantic3d_dir() / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    print('downloading to', raw)
    for folder, fname, size in files(which):
        fetch(folder, fname, size, raw / fname)
    print('done; next: python prepare_semantic3d.py')
