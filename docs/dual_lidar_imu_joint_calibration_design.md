---
audience: developer
stability: review-only
---

# Joint dual-LiDAR and IMU calibration

This document describes the joint-calibration design for two LiDARs mounted
on one platform. Treat method variants and historical run results as
experimental evidence, not as accuracy guarantees.

## Estimation model

For sensors A and B, estimate the LiDAR-to-IMU transforms
`T_IA` and `T_IB`, and the applicable time offsets. The relative transform is

```text
T_AB = inverse(T_IA) @ T_IB
```

Static LiDAR-to-LiDAR observations constrain relative geometry. IMU and
ground-related observations constrain the sensors relative to the IMU. The
combined problem can be viewed as:

- **Differential parameters:** the relative A-to-B transform, primarily
  constrained by LiDAR-to-LiDAR evidence.
- **Common-mode parameters:** the pair's pose relative to the IMU, constrained
  by motion and gravity-related evidence.
- **Timing:** per-sensor effective offsets unless the capture's clock contract
  justifies sharing an offset.

A static two-cloud overlay cannot expose every common-mode IMU error. Ground
height is weakly or unobservable during planar motion without an independent
height reference. Do not interpret a full-rank solver system or a small
relative-cloud residual as proof that all parameters are physically correct.

## Candidate method stages

The research design separates three levels of complexity:

1. **Factor-graph fusion:** combine per-sensor LiDAR-to-IMU results,
   LiDAR-to-LiDAR constraints, gravity/ground evidence, and explicitly
   identified physical priors in a consistent SE(3) tangent convention.
2. **Structured LiDAR registration:** use geometry-aware features and
   anisotropic information only when their correspondences and information
   matrices are validated. Feature counts are not counts of independent
   physical objects.
3. **Cross-time inertial refinement:** optionally use IMU preintegration and
   time-varying point-cloud geometry. This remains an experimental method and
   must be compared against the simpler baseline on identical inputs.

These stages do not imply that every parameter is observable or that each
variant is a separate ablation. Consult the current CLI help and source before
relying on a particular option.

## Data and execution boundaries

Keep the workflow in three layers:

1. **Extraction:** produce validated canonical datasets for both LiDARs and
   the IMU. Preserve native frames, sample ordering, point timing, clock
   provenance, and skip reasons.
2. **Algorithm:** run the selected solver with fixed input identities,
   configuration, and executable. Do not let post-run gates alter its
   behavior.
3. **Evaluation:** check input quality, relative geometry, common-mode
   observability, repeatability, non-overlapping windows, holdout behavior,
   and visual overlays.

For the executable workflow, see the
[dual-LiDAR quick start](dual_lidar_imu_quickstart.md); use
`lidar2imu calibrate-dual-joint --help` and
`lidar2imu evaluate-dual-diagnostics --help` for current options. The
[single-LiDAR quick start](lidar2imu_quickstart.md) covers native prerequisites.

## Acceptance evidence

Do not accept a result on solver convergence, static cloud alignment, or
registration fitness alone. Require:

- a valid input contract and correct transform direction for both sensors;
- healthy and reviewable relative-geometry constraints;
- repeatable solutions from identical runs and reasonable initializations;
- consistent results across distinct, sufficiently excited windows;
- independent holdout evidence for the parameters being claimed;
- visual review of overlays, residual distributions, and failure cases.

Mark missing or weakly observable degrees of freedom explicitly. A measured
height or mounting prior must retain its source and uncertainty; it is not
data-derived calibration evidence.

For stable output names and review ordering, use the
[calibration review guide](calibration_review_guide.md). For L2L information
and transform conventions, see the
[LiDAR-to-LiDAR design](lidar2lidar_design.md).
