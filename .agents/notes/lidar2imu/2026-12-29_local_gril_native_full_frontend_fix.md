# 2026-12-29 Local `gril_native_full_frontend` fix and real-canonical repeat

## Goal

Fix and verify the local native complete frontend, including the batch solver,
for the `whl-cal` 300-scan Zhongji canonical window.

## Build blockers found

1. The host had Eigen `3.4.0`, while the repository requires pinned Eigen
   `3.3.7` for native equivalence. Reviewed Eigen `3.3.7` was cached locally
   and its three version macros were checked exactly.
2. Ceres was absent. Ceres `2.0.0` was built in the user cache.
3. Ceres and native source used mismatched Eigen alignment settings:
   `CMakeLists.txt` adds `EIGEN_MAX_ALIGN_BYTES=32`, while Ceres was initially
   built without it. Rebuilt Ceres with
   `-DEIGEN_MAX_ALIGN_BYTES=32 -fPIC`.
4. `FullFrontend.cpp:331` used C++17 `std::clamp` while the native targets are
   C++14. Replaced it with C++14-compatible
   `std::max(0.0F, std::min(delta_time, 0.1F))`.

## Verified native artifacts

Release executable:

- `third_party/gril_native/build/gril_native_full_frontend`
- SHA-256: `f2633b94d67a9a26ea03da665d518ebf75f8852c3b213dfec14f0ea35cf3ec4d`

Release batch executable:

- `third_party/gril_native/build/gril_native_batch`
- SHA-256: `d5574bbf8eb84b0fd5cb88bdabed7e1771b4f9ca67f65425fa6099ea3c2c6308`

Native CTest:

- `24/24` tests passed.

The ASan batch executable removed the original real-trace heap crash:

- before aligned Ceres rebuild: `double free or corruption (out)` after the
  first Ceres iteration;
- after aligned rebuild: `gril_native_batch` completed both rotation and
  full joint stages on the 300-scan trace.

## Real-canonical repeat

Canonical input:

- `.../zhongji/input_audit/left_front/dataset.yaml`
- SHA-256: `0816abb79766d76dc3d9ecc908fb91fd158364c9d02cee1231a931cf5e8ae547`
- window: first 300 scans
- stabilization: `ikd-rebuild=sync`, `cut-mode=equal_time`,
  `min-cut-points=400`, `odom-ground-mode=disabled`,
  `min-effective-features=30`, `ahrs-imu-hz=100`,
  `ahrs-dt-mode=continuous`, `eof-policy=calibrate`.

Two identical runs:

- `outputs/gril/zhongji_native_tdd/full_run1_300/`
- `outputs/gril/zhongji_native_tdd/full_run2_300/`

Result hash from both runs:

- `86007ebf35359e5eebb70fdea8bb110dc6a545726613c12ec9aabf472df15ed2`

Batch trace hash from both runs:

- `68171ae407f0e1f5c276d5969709ecd85e33d951b7f93a83b6767cb51c440f11`

Full frontend trace hash from both runs:

- `8bac1d2e4cf294388dec5ff886c32ee35435dfafbf6b9aee4555ddef45892c0b`

Native result:

```text
Rotation LiDAR to IMU (degree) = [0.106065, 0.039715, 137.088243]
Translation LiDAR to IMU (meter) = [-1.073859, 5.273463, 0.279632]
Time Lag IMU to LiDAR (second) = -0.013647
```

## Acceptance statement

The local native build is now functionally verified for:

- C++ compilation/linking;
- native CTest suite;
- batch solve completion without heap corruption;
- 300-scan real-canonical frontend/batch replay;
- identical result, batch trace, and frontend trace across two sync rebuilds.

This is reproducible software/build evidence, not independent physical
acceptance. Final extrinsic accuracy still requires holdout, survey/CAD, and
multi-window repeatability on the target 12.7 m vehicle.
