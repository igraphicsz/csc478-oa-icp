#!/bin/bash
# One-time setup of pretrained GeoTransformer (Qin et al., CVPR 2022) on Linux
# with an NVIDIA GPU (also works in WSL2). No sudo, no CUDA toolkit needed.
#
#   bash setup/setup_geotransformer.sh            # installs into ~/csc478
#   GEOTR_HOME=/scratch/$USER/csc478 bash setup/setup_geotransformer.sh
#
# Needs: git, gcc/g++, python3.10+ with venv, an NVIDIA driver (nvidia-smi).
# Afterwards: export GEOTR_DIR=$GEOTR_HOME/GeoTransformer GEOTR_VENV=$GEOTR_HOME/geotr-venv
set -e
GEOTR_HOME="${GEOTR_HOME:-$HOME/csc478}"
COMMIT=e7a135af4c318ff3b8d7f6c963df094d7e4ea540   # the commit used for the report
PY="${PYTHON:-python3}"

mkdir -p "$GEOTR_HOME" && cd "$GEOTR_HOME"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || echo "WARNING: nvidia-smi failed"

if [ ! -d GeoTransformer ]; then
  git clone https://github.com/qinzheng93/GeoTransformer.git
fi
cd GeoTransformer
git checkout -q "$COMMIT"

# Patch 1: the C++ extension is CPU-only, so build it as a CppExtension (no nvcc needed).
sed -i 's/CUDAExtension/CppExtension/g' setup.py
# Patch 2: drop an unused CUDA runtime include that needs the CUDA toolkit headers.
sed -i 's|#include <ATen/cuda/CUDAContext.h>|// CPU-only build: CUDA header not needed|' \
  geotransformer/extensions/common/torch_helper.h

cd "$GEOTR_HOME"
[ -d geotr-venv ] || "$PY" -m venv geotr-venv
source geotr-venv/bin/activate
pip install -q --upgrade pip
# torch 2.1.2 + CUDA 11.8 runtime (bundled in the wheel; driver >= 520 required)
pip install -q torch==2.1.2 --index-url https://download.pytorch.org/whl/cu118
pip install -q numpy==1.26.4 scipy==1.15.3 tqdm coloredlogs easydict nibabel open3d==0.20.0 \
  scikit-learn einops tensorboardX ipdb matplotlib

cd GeoTransformer
python setup.py build develop > build.log 2>&1 || { tail -30 build.log; exit 1; }
python -c 'import torch, geotransformer.ext; print("extension OK; CUDA available:", torch.cuda.is_available())'

mkdir -p weights && cd weights
for w in kitti 3dmatch modelnet; do
  [ -f geotransformer-$w.pth.tar ] || curl -sSL -o geotransformer-$w.pth.tar \
    https://github.com/qinzheng93/GeoTransformer/releases/download/1.0.0/geotransformer-$w.pth.tar
done
ls -la

# Open3D needs libEGL. On most desktops it is installed; if this import fails and you have no
# sudo, fetch the packages as a user (this is what the laptop's WSL needed):
#   mkdir -p ~/csc478/syslibs/debs && cd ~/csc478/syslibs/debs
#   apt-get download libegl1 libglvnd0 libgl1 libglx0 libglx-mesa0 libegl-mesa0 libgbm1 \
#     libwayland-server0 libwayland-client0 libxcb-dri2-0 libxcb-dri3-0 libxcb-glx0 \
#     libxcb-present0 libxcb-sync1 libxcb-xfixes0 libxcb-randr0 libxshmfence1 libdrm2 \
#     libgl1-mesa-dri libglapi-mesa libgomp1
#   for f in *.deb; do dpkg -x "$f" ../root; done
# geotr_run.sh adds ~/csc478/syslibs/root/usr/lib/x86_64-linux-gnu to LD_LIBRARY_PATH if present.
python -c 'import open3d; print("open3d", open3d.__version__)' || \
  echo "WARNING: open3d import failed (libEGL?); see the comment above in this script"
echo "Done. export GEOTR_DIR=$GEOTR_HOME/GeoTransformer GEOTR_VENV=$GEOTR_HOME/geotr-venv"
