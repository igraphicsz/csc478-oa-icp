# Setting up on a new machine (Linux + NVIDIA GPU)

Everything below runs as a normal user (no sudo). Times are from the original laptop
(24 threads, 16 GB RAM, RTX 4060); a lab machine with more cores is faster.

## 1. Code and Python environment

```bash
git clone https://github.com/igraphicsz/csc478-oa-icp.git
cd csc478-oa-icp
python3 -m venv .venv && source .venv/bin/activate      # Python 3.10-3.12
pip install -r requirements.txt
```

The repo already contains every result used in the report (`results/<dataset>/main.csv`,
including GeoTransformer's), so figures and tables can be rebuilt right away, without data:

```bash
cd code
python analysis.py bunny        # also: semantic3d, cross  -> ../figures, ../report/tables
python qualitative.py           # bunny point-cloud figures and the ICP vs OA-ICP animation
```

## 2. Semantic3D data (about 1.8 GB download, 0.15 GB kept)

The data goes to `data/semantic3d/` in the repo (ignored by git). To put it elsewhere, e.g. a
scratch disk, `export SEMANTIC3D_DIR=/scratch/$USER/semantic3d` in every shell you use.

```bash
cd code
python download_semantic3d.py   # 8 .7z archives, resumable, sizes checked
python prepare_semantic3d.py    # unpack, 5 cm voxels -> data/semantic3d/npz (~10 min, ~10 GB temp)
```

`prepare_semantic3d.py` unpacks one scan at a time (1-1.7 GB of text each) and deletes it after
conversion; `--jobs 4` runs four at once, so keep about 7 GB free. The `.7z` files in `raw/` can be
deleted afterwards.

The reference poses for the real station pairs are in the repo (`results/crossstation_ref.json`).
`python crossstation.py` recomputes and re-verifies them (about 15 min); it should reproduce the
same five verified pairs.

## 3. Classical experiments

```bash
cd code
python run_experiments.py bunny all        # tune, main, timing, export  (~20 min)
python run_experiments.py semantic3d all   # (~45 min)
python run_experiments.py cross all        # uses semantic3d's tuned parameters (~15 min)
```

- Each stage writes `results/<dataset>/{tuning.csv,tuning.json,main.csv,timing.csv}` and overwrites
  what is there. Run single stages with `tune`, `main`, `timing` or `export` instead of `all`.
- Memory: every Semantic3D worker holds the eight scans (about 0.4 GB). The default is 10 workers;
  set `S3D_WORKERS=20` on a machine with 32 GB or more, lower it on less.
- `WORKERS=n` caps the number of worker processes for any dataset.
- Measure runtimes (`timing`) on an otherwise idle machine; the report's numbers were taken that way.
- On a Slurm cluster, wrap a command in a job, e.g.
  `sbatch -c 24 --mem=32G --wrap "cd code && python run_experiments.py semantic3d main"`.

## 4. GeoTransformer (GPU)

One-time setup (clones the exact commit used, applies the two small patches, installs torch 2.1.2
with CUDA 11.8 in its own virtualenv, builds the extension, downloads the released weights):

```bash
bash setup/setup_geotransformer.sh                       # installs into ~/csc478
# or: GEOTR_HOME=/scratch/$USER/csc478 bash setup/setup_geotransformer.sh
export GEOTR_DIR=~/csc478/GeoTransformer GEOTR_VENV=~/csc478/geotr-venv
```

Then, after `run_experiments.py <dataset> export`:

```bash
cd code
bash geotr_run.sh modelnet bunny        # ~2 min
bash geotr_run.sh kitti semantic3d      # ~3 min
bash geotr_run.sh kitti cross
python merge_geotr.py bunny             # adds 'GeoTransformer' rows to results/<dataset>/main.csv
python merge_geotr.py semantic3d
python merge_geotr.py cross
```

`geotr_run.sh` reads the exported pairs from `$SEMANTIC3D_DIR/geotr` (or `data/semantic3d/geotr`),
saves progress every 25 pairs and restarts itself after a CUDA error, so it can be rerun safely.
Note that `run_experiments.py <dataset> main` rewrites `main.csv` without GeoTransformer's rows, so run
`merge_geotr.py` again after it.

## 5. Report

The report source is not in this repo (kept on the laptop). Figures and tables are regenerated into
`figures/` and `report/tables/` by step 1.

## Troubleshooting

- `open3d` import fails with `libEGL.so.1` missing (headless machine, no sudo): see the comment at
  the end of `setup/setup_geotransformer.sh` for a user-level install.
- `CUDA error: unknown error` in GeoTransformer: `geotr_run.sh` resumes automatically; a pair that
  keeps failing is recorded as a failure (no pose).
- Line endings: shell scripts must have LF endings (`.gitattributes` enforces it). If one was edited
  on Windows and fails with `$'\r'`, run `sed -i 's/\r$//' file.sh`.
