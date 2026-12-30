# LiDAR-to-IMU decisions

- Native GRIL is the current algorithm baseline, but remains research-only; a
  completed run is not an accuracy claim.
- Single-LiDAR (`lidar2imu calibrate-segmented`), dual-LiDAR
  (`lidar2imu calibrate-dual-joint`), and general `1..N`-LiDAR
  (`lidar2imu calibrate-multi-joint`) all share continuous anomaly-aware
  segmentation (`lidar2imu/segmentation.py`), dropped-scan/clock-drift
  accounting, and the 5-pillar visual-first paradigm (`lidar2imu/evaluation/paradigm.py`,
  `calibration_report.html`, UTF-8 `customer_summary.yaml`, and isolated
  `diagnostics/` + `train_segments/` / `dual_segments/` intermediates).
- **Default solver split (verified across Hongqi, Zhongce, and Zhongji captures)**:
  - **CLI UX note**: `calibrate-segmented` (`--executable`) and
    `calibrate-dual-joint` (`--executable`, `--core-record-ingress`) auto-detect
    default repo binaries (or `GRIL_EXECUTABLE` / `GRIL_CORE_RECORD_INGRESS`),
    and `calibrate-dual-joint` accepts `--input` / `--holdout` shorthand for
    shared records. `calibrate-segmented` still keeps legacy frontend defaults
    (`equal_count`, `golden`, `200 Hz`, `package_reset`, `50 s`); align them
    only after full multi-dataset regression.
  - **Single-LiDAR (`calibrate-segmented`) defaults to `--solver-mode preint`**:
    windowed `SE(3)` IMU preintegration (`lidar2imu/algorithms/preint_calib.py`)
    avoids GRIL's noisy 2nd-order velocity differentiation and `Patchwork++`
    ground tilt, eliminating acc-bias saturation and cutting cross-segment
    spread ~6x on Hongqi (`0.99° / 0.116 m`).
  - **Dual-LiDAR (`calibrate-dual-joint`) defaults to `--solver-mode gril`**
    (`v2` 4-channel semantic L2L + anisotropic L2I factor graph + automatic
    `3–10 s` static-anchor coupling): achieves `1–3 cm` holdout static wall gap
    and `1–5 cm` L2L loop closure on both Zhongce (`win0 -> win3_clean`) and
    Zhongji (`13` raw `.record` captures `-> 153832`). `--solver-mode preint`
    remains available as an alternative/comparison backend.
  - **Legacy dual segmented pipeline (`calibrate-dual-segments`)** requires
    `odom_max_points_per_scan >= 12000` (4500 causes severe low-feature drift
    on trucks) and an externally supplied `L2L` prior.
- **Segmentation & preintegration invariants**:
  - `SegmentScreeningConfig.max_scan_overlap_s = 0.002` absorbs `<= 2 ms`
    hardware scan-timestamp jitter monotonically while still splitting on true
    overlaps; dual screening defaults to `min_eligible_duration_s = 12.0` and
    extracts `3–10 s` static-anchor windows separately for L2L/gravity coupling.
  - `preint_calib.py` requires `CubicSpline` IMU interpolation, `35 s` chunked
    `g_W` (for long-sequence odometry drift), empirical resting `g_est`,
    `±15 m` translation box bounds (trucks), physical `x_scale` normalization,
    and colored sparse finite differences (`approx_derivative`) converted to
    dense `tr_solver="exact"` SVD (avoiding SciPy `lsmr` stalling on
    ill-conditioned lever arms).
  - Dual-LiDAR `preint` coupling uses `2.5x / 2.0x` correlation scaling (never
    `8x / 6x` which weakens common-mode yaw) and pools yaw-excited segments
    jointly for `T_AB_init` before `v1/v2` matching.
- **Validation & release gating**:
  - Never rely on static dual-PCD overlap (hides common-mode bias `T_err`),
    low solver cost, or single-sensor EKF holdout alone; validate with
    `--holdout-a / --holdout-b` / `--holdout-segment` or
    `lidar2imu evaluate-dual-diagnostics` (5-pillar checks including pure-IMU
    turn submap sharpness and common-mode bias blur inflation).
  - Flat-road captures cannot independently observe `T_LI.z`; report `z_cm`
    as prior-anchored and require surveyed `imu_sensor_height` / `z_cm_prior_m`.
- On full-size passenger vehicles, GRIL's inherited small-bot `Patchwork++`
  range (`min_r=1.0, max_r=5.0`) fits ground planes onto vehicle hood/trunk
  returns (`~+9.8°` false pitch) and must exclude the chassis footprint
  (`min_r >= 3.5`).
- Weilan 0827 corrected-IMU is a provisional regression fixture, not ground
  truth. Its physical validation rejected the reported candidate, and the
  native/frozen rotation comparison still misses the documented equivalence
  gate.
- Preserve the frozen algorithm defaults on `run-native` / `run-native-batch`.
  Adapters must produce equivalent canonical datasets; quality evaluation stays
  post-run.
- Require full-frontend repeatability, observability, independent holdout, and
  physical evidence before promoting an extrinsic.

Use the [LiDAR-to-IMU quick start](../../docs/lidar2imu_quickstart.md) for
commands, [GRIL baseline](../../docs/lidar2imu/07_gril_baseline.md) for the
current input/algorithm contract, and the
[validation skill](../skills/gril-calib-validation/SKILL.md) for executable
checks. Detailed method comparisons are retained in
[research notes](../notes/lidar2imu_research.md), the
[2026-12-12 Hongqi global diagnosis](../notes/lidar2imu/2026-12-12_hongqi_global_diagnosis_and_se3_preint.md),
and the [2026-12-17 three-dataset validation & defaults summary](../notes/lidar2imu/2026-12-17_three_dataset_validation_and_defaults.md).
