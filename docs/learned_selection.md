# Direction 1: self-supervised learned correspondence selection (design)

Status: design, not implemented. Written 30 Nov 2026 after the main study.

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
