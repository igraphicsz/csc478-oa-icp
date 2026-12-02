# Direction 1: self-supervised learned correspondence selection (design)

Status: design written 30 Nov 2026; a small bunny prototype is implemented (section 11).

## 1. Motivation (from our own results)

OA-ICP selects correspondences with very high precision once it has converged (median precision
0.995 on the bunny, 0.96 on Semantic3D) but with low recall (about 0.5), and it fails when the start
pose is poor (bunny: 40% success at 45°, 3% at 60°; Semantic3D: 23% and 7%). The failure happens in
the first iterations, when the reciprocal test and the MAD cutoff, both hand-designed, keep few and
badly placed pairs (report, Fig. 7). Kernel methods survive poor starts because they keep many soft
pairs, but they are slow and imprecise.

Idea: use OA-ICP's own converged solutions as a free teacher. Every pair the teacher can explain at
its final pose is a positive example; every pair it cannot is a negative. A small classifier learns,
from local geometry only, which nearest-neighbour pairs are reliable **at any pose, including the poor
early ones**, and replaces the hand-designed cutoff. No human labels and no ground truth are used for
training.

This also answers the instructor's question on prior work: OA-ICP is a combination of known rules;
a selection rule learned without labels is a step beyond it, and differs from kernel methods by
learning the weights from data instead of fixing a Gaussian kernel.

## 2. Research questions and hypotheses

- **RQ:** Can a correspondence classifier trained only on a classical method's self-verified
  outputs make ICP robust to poor initial poses without losing OA-ICP's precision?
- **H4:** The learned selection raises success over OA-ICP at initial rotations ≥ 30°, on both
  datasets, without lowering strict success at ≤ 15°.
- **H5:** Self-supervised labels come within 5 points of the same model trained on ground-truth
  labels (an upper reference, not a deployable method).
- **H6:** A model trained on Semantic3D controlled pairs improves OA-ICP on the real station pairs
  (cross-domain transfer, no real pairs used in training).

As in the main study, hypotheses are kept in the report only if the measurements support them.

## 3. Data and splits (no leakage)

| Use | Bunny | Semantic3D |
|---|---|---|
| Training trials (teacher runs) | new seeds 2000-2499 | new seeds 2000-2499 |
| Model / threshold selection | dev seeds 1000-1019 (as before) | dev seeds 1000-1019 |
| Final test | test seeds 0-29 (unchanged) | test seeds 0-29; real pairs (200) |

- Training conditions: the same grid as the dev set plus harder cells (overlap 30-90%, outliers 0-40%,
  noise as in the sweeps, start rotation 5-60°), drawn at random per seed, so the model sees poor
  starts.
- Seed-level split only means the Semantic3D training pairs come from the same eight scans as the
  test pairs (different regions and samples). A stricter **scene-level** split is phase 2: download
  extra Semantic3D training scans that are not used in testing (e.g. `neugasse_station1`,
  `sg27_station1`, `sg28_station4` in `training1/`), train only on them, and report both. Note that
  the sg27/sg28 archives are named `<scan>_intensity_rgb.7z` (no `xyz_`), unlike the ones
  `download_semantic3d.py` fetches now, and are 160-280 million points each (larger downloads).
- The real station pairs are never used for training or selection.

## 4. Teacher and pseudo-labels

1. **Run the teacher.** On each training trial, run OA-ICP with the dataset's tuned κ (bunny 2.5,
   Semantic3D 12). Keep the final pose T*.
2. **Accept or reject the trial without ground truth.** A trial is used only if self-checks pass:
   - forward-backward consistency: register Q to P as well; the two poses must be inverse of each
     other within 1° and 1% of the cloud diagonal;
   - enough support: ρ̂ ≥ 0.1 and at least 100 accepted pairs;
   - low final residual: median accepted residual ≤ 2 × median point spacing of Q.
   Thresholds are fixed on the dev set. Log the acceptance rate and, since these are synthetic trials,
   the fraction of accepted trials that are actually correct (teacher noise), but never train on that.
3. **Label pairs at many poses, not only the final one.** For an accepted trial, sample poses around
   T*: the teacher's own iterates, plus random perturbations of T* with rotations of 0-60° and shifts up
   to 10% of the diagonal (this is what teaches early-iteration behaviour). At each pose, form the
   nearest-neighbour pairs (p_i, q_j). Label a pair **positive** if, under T*, p_i lies within
   2 × spacing of q_j (the same rule as the overlap measure), **negative** otherwise. Pairs whose
   source point has no target point within 4 × spacing under T* are negative with high confidence;
   pairs in between can be dropped as ambiguous.
4. **Ground-truth variant (H5 only).** The same procedure with T* replaced by the true pose and the
   trial accepted always. Used only as an upper reference.

Expected size: 500 trials × ~10 poses × 1,000-4,000 pairs ≈ 5-20 million pairs; subsample to about
2 million balanced by label and pose distance.

## 5. Features (per pair, all scale-free)

Computed at the current pose, using quantities the ICP loop has anyway or can compute once per cloud:

- residual d, normalised: d / median(d), d / median point spacing of Q, quantile of d among all pairs,
  (d − median) / MAD;
- reciprocity: whether the pair is mutual; distance to the second-nearest target point / d;
- surface agreement: angle between the transformed source normal and the target normal; point-to-plane
  part |n_q · (p − q)| / d;
- local shape (once per cloud, from 20 neighbours): planarity, linearity and scattering from the
  covariance eigenvalues, for p and q, and their differences;
- density: distance to the 10th neighbour at p and at q, and their ratio;
- global context of the iteration: median residual / spacing, fraction of mutual pairs, pyramid level.

Normals and shape features are computed once per cloud (Open3D, 20 neighbours) and rotated with the
pose, so the per-iteration cost stays one nearest-neighbour query plus feature arithmetic.

## 6. Model and how it enters ICP

- **Model:** `sklearn.ensemble.HistGradientBoostingClassifier` (fast, CPU, no feature scaling,
  scikit-learn 1.9 is installed). A small MLP is a later option. Calibrate probabilities on the dev
  set (isotonic) so the weights mean what they say.
- **Selection rule:** a new rule `select_learned(model, mode)` for the shared loop in
  `code/oaicp/methods.py`:
  - `mode='hard'`: keep pairs with p(inlier) ≥ θ (θ chosen on the dev set), solved with the existing
    SVD update;
  - `mode='soft'`: all pairs weighted by p(inlier) in a weighted SVD (`baselines._weighted_kabsch`
    already exists), with the same convergence rule.
  Keep the three-level pyramid so the comparison with OA-ICP changes only the selection.
- **Self-training (optional, round 2):** use the learned ICP as the teacher on new training seeds
  (2500-2999), retrain, and report whether a second round helps or drifts.

## 7. Evaluation

- Same test trials and metrics as the report (success, strict success, median rotation error,
  runtime), on bunny, Semantic3D controlled pairs and real pairs; paired comparisons with bootstrap
  intervals against OA-ICP, Welsch-kernel ICP, kernel correlation and GICP.
- Selection quality: precision and recall of the selected pairs against the true overlap, at
  iteration 1, 5 and final, and as a function of the start rotation. This is where H4 should show.
- Calibration: reliability diagram of p(inlier) on the dev set.
- Ablations: self-supervised vs ground-truth labels (H5); hard vs soft; without reciprocity features;
  without normal/shape features; labels from the final pose only vs from perturbed poses (tests
  whether pose augmentation is what helps early iterations); training on bunny and testing on
  Semantic3D, and the reverse.

## 8. Implementation plan

| File | What |
|---|---|
| `code/oaicp/features.py` | per-cloud normals/shape (once), per-pair features at a pose |
| `code/learned_selection.py` | `teacher` (run OA-ICP + self-checks), `label` (poses + pseudo-labels), `train`, `calibrate`; writes `results/<dataset>/learned/` (model `.joblib`, label stats, teacher acceptance and noise) |
| `code/oaicp/methods.py` | `select_learned` rule and `learned_icp(P, Q, model, mode, pyramid=True)` |
| `code/oaicp/evaluate.py` | add `Learned-ICP` (and the GT-label variant) to the method table when a model file exists |
| `code/run_experiments.py` | reuse `main` and `timing`; no change to the trial generators |

Order of work: features → teacher + labels on the bunny → train → plug into the loop → dev-set
check → Semantic3D → test set → ablations.

Compute: teacher runs are the main cost (OA-ICP takes 30-300 ms, ×2 for the consistency check):
about 5-10 min per dataset on 20 workers; feature extraction about as much; training a gradient
boosting model on 2 million rows takes a few minutes on CPU. Two days of work including evaluation
and writing, mostly on the CPU; no GPU needed.

## 9. Risks and how to see them

- **Teacher noise:** wrong but self-consistent teacher solutions (symmetric shapes, flat ground)
  create confidently wrong labels. Measure the accepted trials' true error on the synthetic data and
  report it; tighten the self-checks if it is high.
- **Learning the teacher's blind spots:** the model may only relearn OA-ICP's rule. The pose
  augmentation and the precision/recall-by-iteration analysis show whether it learned more.
- **Synthetic outliers:** the uniform and clustered outliers are easy to recognise by density; check
  the real station pairs (no synthetic outliers) before claiming robustness.
- **Overfitting to the eight scans:** the scene-level split in phase 2 answers this.

## 10. Related work to read and cite (check details before citing)

- Self-supervised learning from a robust classical estimator as teacher: H. Yang, W. Dong, L. Carlone,
  V. Koltun, "Self-supervised Geometric Perception", CVPR 2021 (pseudo-labels from robust registration
  to train descriptors; the closest idea).
- Learned inlier/outlier classification of correspondences, all **supervised**: C. Choy, W. Dong,
  V. Koltun, "Deep Global Registration", CVPR 2020; G. D. Pais et al., "3DRegNet", CVPR 2020;
  X. Bai et al., "PointDSC", CVPR 2021. Our difference: labels from a classical method's
  self-verified output instead of ground truth, and use inside a local ICP loop.
- Bootstrapping correspondences without labels from RGB-D video: M. El Banani and J. Johnson and
  colleagues, 2021 (UnsupervisedR&R; "Bootstrap Your Own Correspondences"); verify venues.
- Already cited in the report: robust kernel weighting (Zhang, Yao, Deng 2022; Tsin and Kanade 2004),
  adaptive thresholds (Zhang 1994; Masuda et al. 1996).

## 11. Prototype results (bunny, 30 Nov 2026)

Code: `code/oaicp/features.py`, `code/learned_selection.py`, `select_learned` / `learned_icp` in
`code/oaicp/methods.py`. Run: `python learned_selection.py --n-train 200` (all stages, about 10 min
on 22 workers). Outputs in `results/bunny/learned/` (label files are not in git; rerun `--stage labels`).

Scale of the demo: 200 training trials (seeds 2000-2199, random conditions, start rotation 5-60°),
hard selection only, no calibration, threshold from {0.3, 0.5, 0.7, 0.9} on the dev set (0.7 for both
models). Tested on the 210 bunny test trials of the rotation sweep and the combined conditions,
identical to the report's trials.

**Teacher.** The self-checks accepted 69 of 200 trials; 94% of those were truly correct (6% label
noise from wrong but self-consistent teacher solutions). Self-supervised labels: 310,500 pairs (23%
positive). Ground-truth reference labels from all 200 trials: 900,000 pairs (13% positive).

**Success rate (%) by start rotation, identical trials:**

| Start | OA-ICP | Learned (SSL) | Learned (SSL) + refine | Learned (GT) + refine | GICP | KC |
|---|---|---|---|---|---|---|
| 5° | 100 | 100 | 100 | 100 | 100 | 100 |
| 15° | 100 | 100 | 100 | 100 | 100 | 100 |
| 30° | 77 | 87 | 87 | 93 | 90 | 97 |
| 45° | 40 | 60 | 63 | 80 | 67 | 90 |
| 60° | 3 | 50 | 57 | 77 | 47 | 73 |
| combined 15° | 70 | 73 | 77 | 67 | 87 | 53 |
| combined 30° | 57 | 60 | 63 | 53 | 87 | 50 |

**Over these 210 trials** (success / strict success): OA-ICP 64 / 50; Learned (SSL) 76 / 16;
Learned (SSL) + refine 78 / 62; Learned (GT) + refine 81 / 68; GICP 82 / 68; KC 81 / 36.
Median rotation error: Learned (SSL) 1.35°, with refine 0.37°.

**Reading.**
- H4 is supported in this demo: learned selection makes OA-ICP's loop robust to poor starts
  (60°: 3% → 50-57%) without hurting small starts.
- On its own the learned rule is imprecise (strict 16%): it keeps looser pairs. A final OA-ICP pass at
  full resolution from the learned pose ("+ refine") restores precision (strict 62%, above OA-ICP's
  50%). This variant was added after seeing the first test results; the dev set confirms it
  (dev strict 0.47 → 0.88 for SSL), but it should be presented as post hoc.
- H5: self-supervised labels are 3 points below ground-truth labels overall with refine (78 vs 81),
  but 17-20 points below at 45-60°. Likely cause: the teacher only accepts trials it solved, which are
  the easier ones, so hard cases are under-represented in the self-supervised labels. Self-training
  rounds (section 6) target exactly this.
- Cost: about 1.4 s per registration against OA-ICP's 0.13 s (both from parallel runs), from
  per-iteration feature extraction and classifier calls in Python.

**Not done yet:** Semantic3D and the real pairs (H6), the full 600-trial test, calibration, soft
weights, ablations, and timing on an idle machine.

## 12. Prototype results (Semantic3D and real station pairs, 30 Nov 2026)

Run: `python learned_selection.py --dataset semantic3d --n-train 200` (about 10 min on 10 workers).
Same design as the bunny demo: 200 training trials (seeds 2000-2199, random conditions, yaw 5-60°),
threshold chosen on the Semantic3D dev set (0.7 for both models), OA-ICP teacher with κ = 12. Tested
on the 210 trials of the yaw sweep and combined conditions, and on all 200 real station-pair trials,
which were never used for training or tuning. Outputs: `results/semantic3d/learned/`.

**Teacher.** Self-checks accepted 58 of 200 trials, of which only 76% were truly correct: 24% teacher
noise, against 6% on the bunny. Outdoors, forward and backward runs can agree on the same wrong
solution (flat ground, repeated structure); in one trial they agreed to 2.3° while both were 53° off.
Self-supervised labels: 261,000 pairs. Ground-truth reference labels: 900,000 pairs.

**Controlled pairs, success (%), identical trials:**

| Start (yaw) | OA-ICP | Learned (SSL) | SSL + refine | GT + refine | GICP | KC | GeoTransformer |
|---|---|---|---|---|---|---|---|
| 5° | 80 | 87 | 87 | 93 | 87 | 90 | 100 |
| 15° | 67 | 93 | 93 | 97 | 93 | 80 | 100 |
| 30° | 53 | 77 | 77 | 73 | 83 | 80 | 93 |
| 45° | 23 | 57 | 57 | 60 | 57 | 57 | 97 |
| 60° | 7 | 53 | 53 | 43 | 20 | 47 | 100 |
| combined 15° | 40 | 53 | 53 | 57 | 77 | 43 | 63 |
| combined 30° | 30 | 40 | 43 | 50 | 80 | 40 | 80 |
| **all 210: success / strict** | 43 / 42 | 66 / 64 | 66 / 66 | 68 / 66 | 71 / 69 | 62 / 61 | 91 / 78 |

**Real station pairs, success (%) by start yaw (5 pairs × 10 seeds per cell):**

| Start (yaw) | OA-ICP | Learned (SSL) | SSL + refine | GT + refine | GICP | KC | GeoTransformer |
|---|---|---|---|---|---|---|---|
| 5° | 66 | 66 | 66 | 74 | 70 | 72 | 36 |
| 15° | 76 | 64 | 68 | 68 | 66 | 60 | 32 |
| 30° | 46 | 46 | 56 | 62 | 66 | 58 | 32 |
| 45° | 4 | 30 | 32 | 52 | 22 | 26 | 34 |
| **all 200: success / strict** | 48 / 46 | 52 / 51 | 56 / 55 | **64 / 64** | 56 / 56 | 54 / 51 | 34 / 17 |

Per pair, SSL + refine beats OA-ICP on the four Domfountain and Untermaederbrunnen pairs (e.g. 72 vs
52% on Untermaederbrunnen); on Bildstein 3→1 (13% overlap) every method is at 0-2%.

**Reading.**
- H4 holds outdoors as well: success at 45-60° rises from 7-23% to 53-57% on controlled pairs, and
  from 4% to 32% at 45° on real pairs. Unlike on the bunny, the learned rule is already precise on its
  own here (strict 64%), so the refine step adds little (66%).
- H5 (self-supervised vs ground-truth labels): 66 vs 68% on controlled pairs despite 24% teacher noise,
  but 56 vs 64% on the real pairs. Label noise matters most where the data differ from the training
  distribution.
- H6 (transfer to real pairs, no real pairs in training): partly supported. SSL + refine improves
  OA-ICP (48 → 56%) and ties GICP (56%); the ground-truth-label model reaches 64%, the best of all
  methods on real pairs. At a 15° start the learned rule is below OA-ICP (68 vs 76%).
- GICP still leads in the combined conditions (77-80%), and the pretrained GeoTransformer dominates
  controlled pairs (91%) but not real ones (34%).
- Cost: 2.5-3.4 s per registration (OA-ICP 0.3 s), from per-iteration features and classifier calls;
  measured in a parallel run, so indicative only.

**Caveats.** One run, 200 training trials, a coarse threshold grid; training and test pairs come from
the same eight scans (seed-level split, section 3), so the controlled-pair gains may be optimistic.
The real pairs are the cleaner test. Next: more training trials, self-training rounds to reduce teacher
bias toward easy cases, a stricter teacher check (e.g. agreement with a second method such as GICP),
and the scene-level split.

## 13. Unseen sites (Semantic3D test set, 1 Dec 2026)

`python learned_selection.py --dataset semantic3d_test --stage test`. Controlled pairs with the
`semantic3d` protocol cut from eight scans of three sites that nothing was trained or tuned on
(St. Gallen cathedral 1/3/6, Feldkirch market place 1/4/7, castle Blatten 1/5). Models and
thresholds are the `semantic3d` ones (trained on the three training sites), so this is the
scene-level split that section 12's caveats asked for. Same 210 trials per method (rotation sweep +
combined); the other methods' rows come from `results/semantic3d_test/main.csv`.

**Success (%) by start yaw (30 seeds per cell):**

| Start | OA-ICP | Learned (SSL) | SSL + refine | GT + refine | GICP | KC | GeoTransformer |
|---|---|---|---|---|---|---|---|
| 5° | 63 | 77 | 77 | 73 | 83 | 73 | 87 |
| 15° | 70 | 87 | 87 | 87 | 73 | 80 | 87 |
| 30° | 40 | 60 | 63 | 70 | 73 | 67 | 97 |
| 45° | 27 | 60 | 63 | 57 | 37 | 40 | 90 |
| 60° | 10 | 20 | 20 | 37 | 27 | 33 | 97 |
| combined 15° | 30 | 20 | 20 | 37 | 60 | 43 | 73 |
| combined 30° | 20 | 40 | 43 | 30 | 57 | 30 | 63 |
| **all 210: success / strict** | 37 / 36 | 52 / 51 | 53 / 53 | 56 / 54 | 59 / 54 | 52 / 51 | 85 / 71 |

**Reading.**
- The gain over OA-ICP transfers to unseen sites: 37 → 53% (seen sites: 43 → 66%), and at a 45°
  start 27 → 63%, ahead of GICP (37%) and KC (40%). The gap to GICP is 6 points (seen: 5).
- It shrinks at the extremes: at 60° the learned rule falls to 20% (seen: 53%), and in the combined
  condition at 15° it is below OA-ICP (20 vs 30%). Outliers and very poor starts on new scene types
  are where the classifier, trained on village streets, generalises least.
- Self-supervised vs ground-truth labels: 53 vs 56%, so teacher noise costs little here.
- GeoTransformer (KITTI weights) stays far ahead on controlled pairs (85%), as on the seen sites.

**Caveat.** The learned rows cover the rotation sweep and the combined conditions only, where OA-ICP
is weakest (37% here against 52% over all 600 unseen-site trials).
