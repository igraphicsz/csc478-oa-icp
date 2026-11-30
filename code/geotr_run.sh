#!/bin/bash
# Run pretrained GeoTransformer on exported trials (Linux, or WSL on Windows).
#   bash geotr_run.sh <kitti|modelnet> <dataset>
# Needs: python run_experiments.py <dataset> export (writes <data>/geotr/<dataset>_in.npz)
# and a one-time setup: bash ../setup/setup_geotransformer.sh
#
# Environment (defaults in brackets):
#   GEOTR_DIR     GeoTransformer checkout       [~/csc478/GeoTransformer]
#   GEOTR_VENV    its virtualenv                [~/csc478/geotr-venv]
#   GEOTR_DATA    folder with <dataset>_in.npz  [$SEMANTIC3D_DIR/geotr, else <repo>/data/semantic3d/geotr,
#                                                else /mnt/d/datasets/semantic3d/geotr (the WSL laptop)]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
GEOTR_DIR="${GEOTR_DIR:-$HOME/csc478/GeoTransformer}"
GEOTR_VENV="${GEOTR_VENV:-$HOME/csc478/geotr-venv}"
if [ -z "$GEOTR_DATA" ]; then
  if [ -n "$SEMANTIC3D_DIR" ]; then GEOTR_DATA="$SEMANTIC3D_DIR/geotr"
  elif [ -d "$REPO/data/semantic3d/geotr" ]; then GEOTR_DATA="$REPO/data/semantic3d/geotr"
  else GEOTR_DATA=/mnt/d/datasets/semantic3d/geotr; fi
fi
source "$GEOTR_VENV/bin/activate"
# user-level libEGL for Open3D, if setup had to install it without sudo
if [ -d "$HOME/csc478/syslibs/root/usr/lib/x86_64-linux-gnu" ]; then
  export LD_LIBRARY_PATH="$HOME/csc478/syslibs/root/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
fi
export GEOTR_DIR
cd "$GEOTR_DIR"
# retry after a CUDA error (exit 3): the runner resumes from its saved progress
for attempt in 1 2 3 4 5 6 7 8; do
  set +e
  python "$HERE/geotr_runner.py" "$1" "$GEOTR_DATA/$2_in.npz" "$GEOTR_DATA/$2_out.npz"
  code=$?
  set -e
  [ $code -ne 3 ] && exit $code
  echo "restarting after CUDA error (attempt $attempt)"
done
exit 1
