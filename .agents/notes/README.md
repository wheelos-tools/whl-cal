# Agent notes

This directory contains dated investigations, experiment records, historical
runbooks, and temporary follow-ups. These files preserve evidence and context;
they are not the source of truth for current behavior. Verify commands,
interfaces, defaults, and conclusions against the current code and maintained
documentation before using them.

## Contents

- `datasets/`: dataset-specific inventories and screening.
- `reviews/`: dated algorithm and camera reviews.
- `lidar2imu/`, `lidar2lidar/`, `lidar2camera/`: module investigations.
- Root-level research files: cross-module studies, requirements, and timing
  evidence.
- `todos.md`, `verification_points.md`: open or historical follow-up lists.

For concise, current engineering guidance, use [`../knowledge/README.md`](../knowledge/README.md).

Paths under the gitignored `outputs/` directory refer to local run artifacts
and may not exist in a clean checkout.

## Current L2L experiment handoff

- [2026-11-24 Zhongce baseline A and data-expansion plan](lidar2lidar/2026-11-24_zhongce_baseline.md):
  refreshed three-static-window joint v2 research baseline, measured failure
  modes, structural counterexamples, and pending A/B/C data experiments.

## Current L2I experiment handoff

- [2026-12-17 Three-dataset validation, root causes, method comparison, and defaults](lidar2imu/2026-12-17_three_dataset_validation_and_defaults.md):
  cross-dataset benchmark on Zhongce (`win0 -> win3_clean`), Zhongji (`13` raw
  `.record` w/ static anchors `-> 153832`, plus `calibrate-dual-segments 12k`),
  and Hongqi (`4` train + `2` holdout); 6 regression root causes & fixes;
  `gril` vs `preint` vs `calibrate-dual-segments` trade-offs; parameter taxonomy;
  customer report / capture-guidance separation; and default solver selection
  (`gril` for dual-LiDAR, `preint` for single-LiDAR).
- [2026-12-12 Hongqi global diagnosis and SE(3) preintegration upgrade](lidar2imu/2026-12-12_hongqi_global_diagnosis_and_se3_preint.md):
  full 5-capture audit (`99.90%` scan recovery), `imu(dispatch - meas)`
  non-stationary `16–68.5 ms` clock drift proof, `Patchwork++` hood-contamination
  root cause, S-turn vs fast-loop comparison, and `SE(3)` preintegration
  benchmark (`0.53° / 0.058 m` spread).
