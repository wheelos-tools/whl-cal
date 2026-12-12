# LiDAR-to-IMU decisions

- Native GRIL is the current algorithm baseline, but remains research-only; a
  completed run is not an accuracy claim.
- Single-LiDAR (`lidar2imu calibrate-segmented`), dual-LiDAR
  (`lidar2imu calibrate-dual-joint`), and general `1..N`-LiDAR
  (`lidar2imu calibrate-multi-joint`) all share continuous anomaly-aware
  segmentation (`lidar2imu/segmentation.py`), the unified `solve_preint_multi_lidar_joint`
  SE(3) preintegration (+ pairwise L2L) backend (`lidar2imu/algorithms/preint_calib.py`,
  `--solver-mode preint`), dropped-scan accounting, and the 5-pillar visual-first
  paradigm (`lidar2imu/evaluation/paradigm.py`, `lidar2imu/evaluation/visual_diagnostics.py`).
- On full-size passenger vehicles, GRIL's inherited small-bot `Patchwork++`
  range (`min_r=1.0, max_r=5.0`) fits ground planes onto vehicle hood/trunk
  returns (`~+9.8°` false pitch) and must exclude the chassis footprint
  (`min_r >= 3.5`), while GRIL's Butterworth second-derivative `dv_L/dt` amplifies
  `~0.4 m/s` EKF velocity jitter on slow S-turns.
- Windowed `SE(3)` IMU preintegration (3-point position second-difference +
  gyro coupling, `segment_calibration_plan.md` P2/P3) avoids differentiation and
  `Patchwork++` bias while keeping per-segment nuisance states (`tau_s`, `b_a,s`,
  `b_g,s`, `g_W,s`) and Schur-complement observability.
- Weilan 0827 corrected-IMU is a provisional regression fixture, not ground
  truth. Its physical validation rejected the reported candidate, and the
  native/frozen rotation comparison still misses the documented equivalence
  gate.
- Preserve the frozen algorithm defaults. Adapters must produce equivalent
  canonical datasets; quality evaluation stays post-run.
- Require full-frontend repeatability, observability, independent holdout, and
  physical evidence before promoting an extrinsic.

Use the [LiDAR-to-IMU quick start](../../docs/lidar2imu_quickstart.md) for
commands, [GRIL baseline](../../docs/lidar2imu/07_gril_baseline.md) for the
current input/algorithm contract, and the
[validation skill](../skills/gril-calib-validation/SKILL.md) for executable
checks. Detailed method comparisons are retained in
[research notes](../notes/lidar2imu_research.md) and the
[2026-12-12 Hongqi global diagnosis](../notes/lidar2imu/2026-12-12_hongqi_global_diagnosis_and_se3_preint.md).
