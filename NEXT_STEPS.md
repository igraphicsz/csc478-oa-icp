# Status and next steps (as of 1 Dec 2026)

## Where things stand

Done and in the report:

- Benchmarks: Stanford Bunny (600 trials), Semantic3D controlled pairs (600), Semantic3D real station
  pairs (200; 5 verified pairs, see `results/crossstation_ref.json`).
- Added 1 Dec, not yet in the report: Semantic3D controlled pairs on three unseen sites from the
  test set (`semantic3d_test`, 600 trials; St. Gallen cathedral, Feldkirch market place, castle
  Blatten), same protocol and seeds, parameters and learned models from `semantic3d` (no tuning).
- 12 methods on identical trials: ICP; TrICP fixed / auto (outer search) / auto (per iteration) /
  oracle; OA-ICP (+3 ablations); Welsch-kernel ICP; kernel correlation; CPD; Generalized ICP;
  point-to-plane ICP; pretrained GeoTransformer (KITTI model on Semantic3D, ModelNet on the bunny).
- Parameters tuned per dataset on dev seeds 1000-1019 (`results/<dataset>/tuning.json`):
  bunny kappa 2.5, xi 0.6, CPD w 0.05, GICP/P2Pl factor 2; Semantic3D kappa 12, xi 0.7, w 0.05,
  GICP 5, P2Pl 10. The real pairs reuse Semantic3D's.

Success rate (strict success in brackets):

| Method | Bunny | Semantic3D controlled | Unseen sites (controlled) | Real pairs |
|---|---|---|---|---|
| ICP | 15% (3) | 7% (4) | 7% (4) | 34% (0) |
| OA-ICP | 80% (70) | 56% (54) | 52% (49) | 48% (46) |
| TrICP auto (outer) | 88% (62) | 69% (61) | 57% (49) | 52% (26) |
| Kernel correlation | 89% (48) | 74% (71) | 61% (58) | 54% (51) |
| CPD | 76% (36) | 45% (42) | 38% (36) | 24% (18) |
| GICP | 90% (76) | 80% (78) | 69% (64) | 56% (56) |
| Point-to-plane ICP | 84% (64) | 78% (52) | 61% (39) | 58% (26) |
| GeoTransformer | 65% (3) | 95% (86) | 85% (75) | 34% (16) |

Main findings: OA-ICP fixes plain ICP but GICP beats it everywhere; kernel methods tolerate much
larger initial rotations; GeoTransformer is best on in-domain pairs and fails on real low-overlap
pairs; OA-ICP's MAD cutoff only helps on the clean bunny (outdoors kappa=12, i.e. barely active).
On unseen sites the other methods lose 7-17 points (GeoTransformer 10, GICP 11, KC 13, point-to-plane
17, CPD 7), OA-ICP 4 (56% -> 52%, confidence intervals [52, 61] and [47, 56] overlap); the ranking is unchanged (GeoTransformer, GICP, KC and
point-to-plane, TrICP auto, OA-ICP), and GICP's lead over OA-ICP shrinks from 24 to 17 points
(paired difference on the unseen sites: GICP - OA-ICP = 15 [11, 19] points of success).
Parameters tuned on the three training sites transfer less well to other sites for the
tuned baselines, which is a point in favour of OA-ICP's parameter-light rule.

## Still to do before submitting (not experiments)

1. Answer the instructor's question about LLM use (`reply_to_instructor.md`, on the laptop) and edit
   the "Use of AI tools" paragraph at the end of the report.
2. Check two statements against the papers: how Chetverikov et al. (2005) choose the trim ratio
   automatically (we used an outer golden-section search over full TrICP runs), and that the
   ModelNet protocol GeoTransformer was trained on limits rotations to 45 degrees.

## Experiments worth adding (in order of value for effort)

0. **Chosen next: self-supervised learned correspondence selection** (~2 days, CPU). Train a
   classifier on OA-ICP's own self-verified solutions (no ground truth) to predict which
   nearest-neighbour pairs are reliable at any pose, and use it in place of the MAD cutoff; aims at
   OA-ICP's failure at poor initial poses. Full design: [docs/learned_selection.md](docs/learned_selection.md).
   **Prototype done (bunny, Semantic3D, real pairs):** at 45-60° starts success rises from 3-23% to
   50-57%; on real station pairs 48% -> 56% (ground-truth-label reference 64%, best of all methods).
   On unseen sites (scene-level split, section 13) the gain holds: 37% -> 53% (GICP 59%), 27% -> 63%
   at 45 deg. Results in sections 11-13 of the design doc; next: more training data, self-training,
   a stricter teacher check.
1. **Learned global pose + local refinement** (~1 h). Start GICP and OA-ICP from GeoTransformer's
   pose instead of the identity, and score the composed pose. Tests whether local methods fix
   GeoTransformer's coarse rotation (0.34 deg median outdoors) and where it fails (real pairs).
   How: new script that loads `<data>/geotr/<dataset>_out.npz` and `_keys.csv` like
   `merge_geotr.py`, regenerates each trial, moves `tr.P` by the GeoTransformer pose, runs
   `baselines.gicp` / `methods.oa_icp`, composes `R = R_loc R_geo`, `t = R_loc t_geo + t_loc`, and
   appends rows with method names like `GeoT+GICP`.
2. **Loose-to-strict OA-ICP** (~1 h). Reciprocal test only on the finest pyramid level (MAD
   cutoff on the coarse levels). Targets OA-ICP's main failure, large initial rotations. Add a
   flag to `methods.oa_icp`, tune on the dev set first (`run_experiments.py <dataset> tune`), then
   report it as a new variant, not as a replacement, since the test set has been seen.
3. **OA-ICP selection with a better error metric** (~2 h). Point-to-plane update inside our shared
   loop (normals from 20 neighbours, linearised small-angle solve), with OA-ICP's selection rule.
   Answers whether the selection rule adds anything on top of a better metric.
4. **More real station pairs: tried 1 Dec, no usable pairs.** The test-set sites St. Gallen
   cathedral 1/3/6, Feldkirch market place 1/4/7 and castle Blatten 1/5 were downloaded
   (`download_semantic3d.py test`) and aligned with the FPFH route and with a new plan-view yaw
   search (`crossstation.yaw_search`; it reproduces the training sites' verified poses within
   0.002 deg / 1 mm). No pair passed: loop closures 0.18 deg / 0.84 m (Feldkirch) and
   1.19 deg / 34 m (St. Gallen), and Blatten's two routes disagree by 160 deg. Plan views show the
   stations barely overlap (different streets; inside vs outside a courtyard), refined fitness
   0.04-0.15, so these pairs are not usable as ground truth. The attempts are recorded in
   `results/crossstation_ref.json` with `verified: false`. The scans are used instead for
   controlled pairs on unseen sites (`semantic3d_test`). Left: sg27 (4 stations, 7.4 GB) and sg28
   (2 stations, 2.3 GB), same risk.
5. **Fine-tuning GeoTransformer on terrestrial scans** (days). Only if the course allows the time:
   training pairs from other Semantic3D scans, the KITTI config, a few epochs from the released
   weights.

## Things to know

- Trials are fully determined by (spec, seed); every method sees identical clouds. Changing a spec
  field changes the trial (the key normalises 15 vs 15.0).
- `results/crossstation_ref.manual.json` is the first, hand-checked version of the reference poses;
  the script version agrees with it (same 5 pairs; one pose differs by 0.005 deg / 3 mm).
- Our kernel correlation is our own implementation (probreg's GMMReg did not move); CPD is probreg's
  with a free scale (its fixed-scale mode diverged). Both are stated in the report.
- Runtimes mix Python (ours), C++ (Open3D) and GPU (GeoTransformer).
