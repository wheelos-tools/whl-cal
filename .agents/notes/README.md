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

- [2026-12-30 Zhongji `1206` final `L2L / L2I / base_link2imu` results and `16 ms` cut-phase root cause](lidar2imu/2026-12-30_zhongji_1206_final_results.md):
  full 5-segment + unseen `153832` holdout results (`preint_freetau_ext`
  `base→imu X = -0.9004 m`, `blind = -0.9000 m`, `HO=accepted`),
  `_is_semantic_l2l_weak_support` fix, and systematic `+16.44 ± 0.69 ms`
  `cut_frame_num=3` frontend pose-time offset discovery.
- [2026-12-30 `preint_joint` fixes and `L2L / L2I / base_link2imu` expert diagnosis](lidar2imu/2026-12-30_preint_joint_fixes_and_l2l_l2i_imu2base_diagnosis.md):
  complete 7-item TDD fix ledger, 4-corner `L2L` gate audit, unseen
  `scans 300..600` `L2I` holdout table, `calibrate-imu2base` verification
  (`ground_depth_shift_m: 0.0`, `base→imu X = -0.911 m`), and prioritized
  expert recommendations.
- [2026-12-30 Zhongji 300-scan fair three-solver benchmark](lidar2imu/2026-12-30_three_solver_300_scan_fair_benchmark.md):
  post-review fix running real `preint_joint` vs `gril_v2` vs routed
  `dual_segments`, unified in-window 5-pillar diagnostics, constraint-difference
  disclosure, invalid prior artifacts excluded, and next-step recommendation.
- [2026-12-29 Local GRIL native full-frontend fix and 300-scan repeat verification](lidar2imu/2026-12-29_local_gril_native_full_frontend_fix.md):
  C++14 `std::clamp` to `std::min/max` fix, Eigen 3.3.7/Ceres 2.0.0 32-byte
  alignment rebuild, 24/24 native CTest pass, and identical real-canonical
  300-scan run1/run2 result/batch/full-trace hashes.
- [2026-12-29 Zhongji TDD benchmark, `15.7 ms` tau artifact root cause, and Stage 2 convergence](lidar2imu/2026-12-29_zhongji_tdd_tau_height_l2l_convergence.md):
  tape-measure verdict (`0.90 m` lateral IMU offset), `37 μs` hardware sync &
  `0.7–2.1 ms` valid-point centroid proof, 3-solver blinded comparison
  (`gril_v2` vs `preint` vs `dual_segments`), soft external-L2L Pareto curve,
  and opt-in `--shared-dual-tau`, `--imu-height-m`, `--external-l2l-yaml` fixes.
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
