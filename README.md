# Overlap-Aware Robust ICP (OA-ICP)

CSC478 term project, Harris, Peiqi Zuo (December 2026).

OA-ICP registers two point clouds without an overlap estimate. At each resolution it keeps
mutual nearest neighbours and rejects matches with large residuals. The cutoff depends on
the median and median absolute deviation of the current residuals.

We compare OA-ICP with eleven methods, including trimmed ICP variants, kernel correlation,
CPD, Welsch-kernel ICP, Generalized ICP, point-to-plane ICP and pretrained GeoTransformer.
For the learned variant, we train a classifier on matches labelled by OA-ICP and test it
with and without a final full-resolution refinement pass.

| Benchmark | Trials | What it tests |
|---|---|---|
| `bunny` | 600 | the course's Stanford Bunny, controlled overlap / outliers / noise / start pose |
| `semantic3d` | 600 | the same conditions on pairs cut from Semantic3D outdoor laser scans (3 sites) |
| `semantic3d_test` | 600 | the same 600 trials on 3 other Semantic3D sites, never used for tuning or training |
| `cross` | 200 | 5 real Semantic3D station pairs with verified reference poses |

Fixed seeds give each method the same point clouds and starting poses for a given trial.
Each controlled benchmark has 600 runs. The main comparison counts the shared baseline once
and excludes the combined conditions, leaving 450 distinct trials. The ablation includes
the combined conditions. The learned model uses the rotation sweep and combined conditions
(210 trials per controlled benchmark) and all 200 real-pair trials.

## 1. Layout

```
code/
  oaicp/                     the library (no scripts)
    geometry.py              rotations, SVD (Kabsch) rigid fit, rotation error
    trials.py                bunny trials: viewpoints, overlap, noise, outliers, start pose
    scenes.py                Semantic3D trials: controlled pairs and real station pairs
    methods.py               ICP, TrICP (fixed / auto / per-iteration / oracle), OA-ICP, Learned-ICP
    baselines.py             Welsch-kernel ICP, kernel correlation, CPD, GICP, point-to-plane ICP
    features.py              the 18 pair features used by the learned selection
    evaluate.py              success / strict success and error metrics, the method table
    paths.py                 where the Semantic3D data lives (SEMANTIC3D_DIR)
  run_experiments.py         all classical experiments: tune, main, timing, export, nocutoff
  download_semantic3d.py     download the Semantic3D scans
  prepare_semantic3d.py      unpack and voxelise them (5 cm)
  crossstation.py            reference poses for the real station pairs
  geotr_runner.py            pretrained GeoTransformer on exported trials (GPU)
  geotr_run.sh               wrapper that runs geotr_runner.py in its own environment
  merge_geotr.py             score GeoTransformer's poses into results/<dataset>/main.csv
  learned_selection.py       self-supervised learned correspondence selection
  analysis.py                report figures, tables and numbers for one benchmark
  learned_analysis.py        figure, table and numbers for the learned selection
  report_tables.py           combined tables for the 8-page (IROS-format) report
  qualitative.py             bunny example figures and the ICP vs OA-ICP animation
  dataset_figures.py         data pictures for the slides (not in the report)
  extract_rgb_preview.py     coloured scan previews for dataset_figures.py (not in the report)
  data/icp_bunny.npz         the course's bunny (8,000 points with normals, in cm)
setup/setup_geotransformer.sh  one-time GeoTransformer install (pinned commit, 2 patches, weights)
docs/learned_selection.md    design notes for the learned selection
results/                     every result used in the report (see section 5)
requirements.txt             Python packages, pinned
```

Not in the repository: the Semantic3D data (about 4 GB, downloaded in step 3.2) and the
learned-selection label files (`results/*/learned/labels_*.npz`, 15–47 MB each, rebuilt by step 3.5).


## 2. Requirements

- **Python 3.10–3.12** (we used 3.11): `pip install -r requirements.txt`. scikit-learn must be
  1.9.1 to load the saved learned models.
- **Classical methods and the learned selection:** CPU only. Any OS works. The report's runs used
  Windows 11 on a laptop with 24 threads and 16 GB RAM. Experiments run in parallel processes, so
  more cores means faster runs.
- **GeoTransformer only:** Linux or WSL2 with an NVIDIA GPU (driver ≥ 520). It gets its own
  virtualenv from `setup/setup_geotransformer.sh`; we used an RTX 4060 in WSL2.
- **Disk for Semantic3D:** 4 GB of downloads, about 10 GB of temporary space while preparing,
  0.35 GB kept.

```bash
cd csc478-oa-icp     # the unzipped submission, or a clone of github.com/igraphicsz/csc478-oa-icp (private)
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```


## 3. How to reproduce

There are two levels. Level A takes a minute and needs no data. Level B reruns everything.

### Level A: rebuild every figure, table and number in the report from the saved results

`results/` already holds the raw per-trial results of every method, including GeoTransformer's.
From them, these commands rebuild all of the report's figures, tables and numbers. This takes
about one minute and needs no data and no GPU.

```bash
cd code
python analysis.py bunny
python analysis.py semantic3d
python analysis.py semantic3d_test
python analysis.py cross
python learned_analysis.py
python qualitative.py
python report_tables.py     # the combined tables of the 8-page report
```

Outputs:
- figures go to `figures/` (`.pdf` and `.png`);
- LaTeX tables go to `report/tables/`;
- the numbers quoted in the text go to `results/<dataset>/numbers.json` and
  `results/learned_numbers.json`.

We checked that this rebuilds every table of the report exactly, byte for byte.

### Level B: rerun the experiments from scratch

Run the steps in this order. Each step overwrites the files it writes in `results/`. Times are for
the laptop above.

#### 3.1 Bunny (no download needed)

```bash
cd code
python run_experiments.py bunny all      # tune, main, timing, export   (~20 min)
```

#### 3.2 Semantic3D data

```bash
python download_semantic3d.py all        # 16 .7z archives, 4 GB; resumable, sizes checked
python prepare_semantic3d.py             # unpack + 5 cm voxels -> <data>/npz/   (~10 min per 8 scans)
```

- The data goes to `data/semantic3d/` in the repository. To put it elsewhere, set
  `SEMANTIC3D_DIR` in every shell you use.
- `download_semantic3d.py train` fetches only the 8 training-site scans (1.8 GB), which is enough
  for `semantic3d` and `cross`. `test` fetches the 8 scans of the unseen sites (2.2 GB).
- `prepare_semantic3d.py` unpacks one scan at a time (1–1.7 GB of text each) and deletes the text
  afterwards. The `.7z` files in `raw/` can be deleted after it finishes.

#### 3.3 Semantic3D experiments

```bash
python run_experiments.py semantic3d all        # tunes the parameters      (~45 min)
python run_experiments.py semantic3d_test all   # reuses semantic3d's parameters (no tuning)
python run_experiments.py cross all             # reuses semantic3d's parameters (~15 min)
```

The ablation row "OA-ICP, no cutoff" was added after the saved `main.csv` files were written. A new
`main` run includes it; for the saved results it is in `results/<dataset>/nocutoff.csv`, written by
`python run_experiments.py <dataset> nocutoff` (under a minute each), and `analysis.py` reads it.

The real station pairs need reference poses. They are already in `results/crossstation_ref.json`.
To recompute and re-verify them (about 15 min), run `python crossstation.py`; it should give the
same five verified pairs.

#### 3.4 GeoTransformer (Linux or WSL2, NVIDIA GPU)

```bash
bash ../setup/setup_geotransformer.sh       # once: installs into ~/csc478 (GEOTR_HOME to change)
export GEOTR_DIR=~/csc478/GeoTransformer GEOTR_VENV=~/csc478/geotr-venv

bash geotr_run.sh modelnet bunny            # ~2 min
bash geotr_run.sh kitti semantic3d          # ~3 min
bash geotr_run.sh kitti semantic3d_test
bash geotr_run.sh kitti cross
python merge_geotr.py bunny                 # adds 'GeoTransformer' rows to results/<dataset>/main.csv
python merge_geotr.py semantic3d
python merge_geotr.py semantic3d_test
python merge_geotr.py cross
```

- We use the authors' released weights without retraining: the KITTI model for Semantic3D and the
  ModelNet model for the bunny.
- `geotr_run.sh` reads the trials that `run_experiments.py <dataset> export` wrote. It saves
  progress every 25 pairs and restarts itself after a CUDA error, so it is safe to rerun.
- `run_experiments.py <dataset> main` rewrites `main.csv` without GeoTransformer's rows. Run
  `merge_geotr.py` again after it.

#### 3.5 Self-supervised learned selection

```bash
python learned_selection.py --dataset bunny --n-train 200          # ~10 min
python learned_selection.py --dataset semantic3d --n-train 200     # ~10 min; also tests the real pairs
python learned_selection.py --dataset semantic3d_test --stage test # uses semantic3d's model
```

Each run goes through the stages `labels`, `train`, `dev`, `dev_refine` and `test`; `--stage`
runs one of them.
`docs/learned_selection.md` gives the design. In short:
- OA-ICP is the teacher. It runs both ways on 200 training trials (seeds 2000–2199), and only
  trials that pass its self-checks are kept. No ground truth is used for training.
- A gradient-boosting classifier is trained on the resulting pair labels.
- Its probability threshold is picked on the development seeds.

#### 3.6 Figures, tables and numbers

These are the same commands as in Level A.


## 4. Where each part of the report comes from

| In the report | File | Made by |
|---|---|---|
| Fig. 1: one OA-ICP iteration | drawn in the LaTeX source (TikZ) | |
| Table I: all methods on the four benchmarks | `report/tables/overall_all.tex` | `report_tables.py` (after `analysis.py` on all four) |
| Fig. 2: success against overlap, outliers, noise, start rotation | `figures/{bunny,semantic3d}_success_sweeps.pdf` | `analysis.py bunny`, `analysis.py semantic3d` |
| Fig. 3: real station pairs | `figures/cross_success.pdf` | `analysis.py cross` |
| Fig. 4: failure example | `figures/failure_rot60.pdf` | `qualitative.py` |
| Table II: ablation | `report/tables/ablation_all.tex` | `report_tables.py` (the no-cutoff row from `nocutoff.csv`) |
| Table III and Fig. 5: learned selection | `report/tables/learned.tex`, `figures/learned_success.pdf` | `learned_analysis.py` |
| Numbers quoted in the text (with 95% bootstrap intervals) | `results/<dataset>/numbers.json`, `results/learned_numbers.json` | `analysis.py`, `learned_analysis.py` |
| Tuned parameters (Section IV) | `results/<dataset>/tuning.json` | `run_experiments.py <dataset> tune` |

`analysis.py` also writes material that is not in the 8-page report: per-benchmark tables
(`report/tables/<dataset>_{overall,success,ablation}.tex`), the unseen-sites sweep
(`figures/semantic3d_test_success_sweeps.pdf`), the runtime plot (`figures/semantic3d_runtime.pdf`)
and the overlap-estimate plot (`figures/bunny_rho.pdf`); `qualitative.py` also draws
`figures/example_hard.pdf`.

In the report's LaTeX project, the figures are in `figures/` and the tables are in `tables/` next to
`main.tex`. After rebuilding, copy the `.pdf` files from `figures/` and the `.tex` files from
`report/tables/` there.


## 5. Results files

| File | Content |
|---|---|
| `results/<dataset>/main.csv` | one row per trial and method: condition, seed, rotation / translation / RMS error, success, strict success, iterations, runtime, overlap estimates |
| `results/<dataset>/tuning.csv`, `tuning.json` | development-set search and the chosen parameters (κ, trim ratio, CPD w, GICP / point-to-plane distance factor) |
| `results/<dataset>/timing.csv` | sequential runtimes on an idle machine (not run for `semantic3d_test`) |
| `results/<dataset>/nocutoff.csv` | the same columns for the ablation "OA-ICP, no cutoff" (reciprocal pairs on the pyramid, no MAD cutoff) |
| `results/<dataset>/numbers.json` | the numbers quoted in the report |
| `results/crossstation_ref.json` | verified reference poses for the real station pairs |
| `results/<dataset>/learned/` | learned selection: teacher checks, dev / test results, trained models, thresholds |
| `results/learned_numbers.json` | the learned selection's numbers quoted in the report |


## 6. Protocol in brief

- **Seeds.** Every trial is generated from its seed and condition, and every method gets the same
  trial:
  - test trials use seeds 0–29 per condition;
  - parameter selection uses development seeds 1000–1019;
  - the learned selection trains on seeds 2000–2199.
- **Success.** A registration succeeds if its rotation error is below 5° and the RMS error of the
  source's genuine (non-outlier) points is below 2% of the bounding-box diagonal. Strict success uses 1° and 0.5%
  (`code/oaicp/evaluate.py`).
- **Determinism.** With the pinned package versions, rerunning a step should give the same
  per-trial errors and success flags. Runtimes depend on the machine. GeoTransformer on a GPU can
  differ in the last digits.


## 7. Settings and troubleshooting

| Variable | Effect |
|---|---|
| `SEMANTIC3D_DIR` | where the Semantic3D data lives (default `data/semantic3d/`) |
| `WORKERS` | maximum number of worker processes for any experiment |
| `S3D_WORKERS` | worker processes for Semantic3D (default 10; each holds the scans, about 0.4 GB) |
| `GEOTR_DIR`, `GEOTR_VENV`, `GEOTR_DATA` | GeoTransformer checkout, its virtualenv, its input folder |

- **Out of memory on Semantic3D:** lower `S3D_WORKERS`. On a machine with 32 GB or more, 20 is fine.
- **Runtimes:** measure them (`timing`) on an otherwise idle machine, as the report's were.
- **`open3d` fails with `libEGL.so.1` missing** (headless Linux without sudo): see the comment at
  the end of `setup/setup_geotransformer.sh` for a user-level install.
- **`CUDA error: unknown error` in GeoTransformer:** `geotr_run.sh` resumes automatically. A pair
  that keeps failing is recorded as a failure (no pose).
- **`$'\r': command not found`** in a shell script edited on Windows: run
  `sed -i 's/\r$//' file.sh`.
- **Slurm:** wrap a command in a job, for example
  `sbatch -c 24 --mem=32G --wrap "cd code && python run_experiments.py semantic3d main"`.


## 8. Data, third-party code and AI use

- **Stanford Bunny:** the course's tutorial data.
- **Semantic3D** (Hackel et al., 2017; CC BY-NC-SA 3.0), from the ETH mirror linked on
  https://semantic3d.ethz.ch/:
  - training scans bildstein 1/3/5, domfountain 1/2/3, untermaederbrunnen 1/3: the `semantic3d`
    and `cross` benchmarks;
  - test-set scans marketplacefeldkirch 1/4/7, stgallencathedral 1/3/6, castleblatten 1/5: the
    `semantic3d_test` benchmark.
- **GeoTransformer** (Qin et al., CVPR 2022): the authors' code at a pinned commit, with their
  released weights. It is installed by the setup script and not copied into this repository.
- **Libraries:** Open3D (GICP, point-to-plane ICP, FPFH / RANSAC) and probreg (CPD).
- **AI use:** Claude (Anthropic) helped with implementation, experiments, figures and writing.
  Codex (OpenAI) helped review the code and statistics and edit the report, comments and documentation.
