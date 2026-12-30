---
audience: developer
stability: proposal
---

# LiDAR-to-IMU scope and mathematical model

This document is a research proposal for multi-session ground-vehicle
calibration. The implemented GRIL workflow remains the baseline; the proposal
does not imply that a continuous-time multi-session solver is available.

## Scope

The proposed estimator shares LiDAR-to-IMU extrinsics across compatible
sessions while keeping each session's trajectory, IMU biases, and any
session-specific effective clock offset separate. Initial scope includes
rotation, translation, timing, IMU biases, and explicitly modeled ground
constraints. Camera extrinsics, wheel odometry, online recalibration, and
LiDAR intrinsic calibration are out of scope.

The objective is not to force a six-degree-of-freedom answer. Use motion,
geometry, and independently measured priors as distinct information sources;
report parameters that are weakly observed, prior-dominated, or unobservable.

## Coordinate and trajectory model

Use `T_I_L` to map a point from LiDAR frame L into IMU frame I:

```text
p_I = R_I_L @ p_L + t_I_L
```

Here `t_I_L` is the LiDAR origin expressed in the IMU frame. Keep the inverse
transform explicit in outputs so downstream users do not need to infer its
direction. Convert between RFU and FLU conventions at a defined interface.

For each session k, model an independent continuous-time 3D trajectory
`T_Wk_Ik(t)`. Retain roll, pitch, yaw, and three-dimensional translation;
do not force the trajectory into SE(2) or impose a hard world-frame
`v_z = 0` constraint. Slopes, suspension motion, and road undulation must not
be absorbed into false extrinsic corrections.

## Measurements and shared state

The proposed global state contains the shared extrinsic `T_I_L`. Each session
has its own trajectory, gyro bias, accelerometer bias, and effective timing
parameters according to the capture's clock model. A session's local world
origin and yaw are gauge choices, not cross-session observations.

Candidate factors include IMU angular velocity and acceleration, LiDAR
geometry, ground tangential motion, an independently supported ground-height
measurement, and physical priors. Use complete Jacobians for the physical
models; factor names do not justify hiding parameter cross-coupling.

## Observability limits

- Static data can help initialize bias and gravity but cannot determine a
  complete extrinsic or time offset.
- Constant motion provides little timing information; time estimation needs
  changing, time-correlated signals.
- Horizontal lever arms need rotational motion or independent geometric
  information.
- Planar motion alone does not establish vertical lever-arm accuracy; retain
  the source and uncertainty of any height prior.
- Gyro Z-rate agreement alone does not determine yaw alignment.

These are model-design constraints, not acceptance thresholds. Evaluate the
actual input and parameter Jacobian for each capture.

## Proposed architecture

Keep the system in separate layers: canonical input and data-quality checks,
initialization and optimization, then observability and independent
evaluation. See [data and geometry](02_data_and_geometry.md),
[initialization and solver](03_initialization_and_solver.md), and
[validation and artifacts](04_validation_and_artifacts.md).
