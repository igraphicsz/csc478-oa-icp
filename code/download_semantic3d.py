"""Download the eight Semantic3D training scans used in the project.

    python download_semantic3d.py

Semantic3D (Hackel et al., 2017), CC BY-NC-SA 3.0. The official site
(semantic3d.net, now archived at semantic3d.ethz.ch) links these files on an
ETH mirror. About 1.8 GB of .7z archives go to <data>/raw/ (see
oaicp/paths.py; set SEMANTIC3D_DIR to choose). Files already complete are
skipped; partial ones are resumed. Then run prepare_semantic3d.py.
"""
import sys
import urllib.request
from pathlib import Path

from oaicp.paths import semantic3d_dir

BASE = 'https://share.phys.ethz.ch/~pf/semantic3d/data/point-clouds/training1/'
SCANS = ['bildstein_station1', 'bildstein_station3', 'bildstein_station5',
         'domfountain_station1', 'domfountain_station2', 'domfountain_station3',
         'untermaederbrunnen_station1', 'untermaederbrunnen_station3']
# sizes in bytes of the files used for the report, to check the downloads
SIZES = {'bildstein_station1': 219277083, 'bildstein_station3': 178707603,
         'bildstein_station5': 197694049, 'domfountain_station1': 303676341,
         'domfountain_station2': 271970652, 'domfountain_station3': 249339848,
         'untermaederbrunnen_station1': 187506505, 'untermaederbrunnen_station3': 178379012}


def fetch(name, out):
    url = BASE + f'{name}_xyz_intensity_rgb.7z'
    have = out.stat().st_size if out.exists() else 0
    if have == SIZES[name]:
        print(f'{name}: already complete')
        return
    req = urllib.request.Request(url, headers={'Range': f'bytes={have}-'} if have else {})
    with urllib.request.urlopen(req) as r, open(out, 'ab' if have else 'wb') as f:
        total = have + int(r.headers.get('Content-Length', 0))
        done = have
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            print(f'\r{name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB', end='', flush=True)
    print()
    if out.stat().st_size != SIZES[name]:
        sys.exit(f'{name}: size {out.stat().st_size} != expected {SIZES[name]}; rerun to resume')


if __name__ == '__main__':
    raw = semantic3d_dir() / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    print('downloading to', raw)
    for s in SCANS:
        fetch(s, raw / f'{s}_xyz_intensity_rgb.7z')
    print('done; next: python prepare_semantic3d.py')
