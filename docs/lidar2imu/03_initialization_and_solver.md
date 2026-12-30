---
audience: developer
stability: proposal
---

# LiDAR-to-IMU initialization and solver design

The proposed initializer supplies a starting point for optimization; it must
not fabricate a complete calibration when the data is insufficient. The
implemented GRIL baseline and its defaults are documented separately in the
[GRIL baseline guide](07_gril_baseline.md).

## Initialization

- **Roll and pitch:** use stationary gravity and a reliable ground normal only
  when the ground's relationship to gravity is known. A road slope invalidates
  direct ground-normal-to-gravity alignment.
- **Yaw:** use verified motion correspondences, geometric evidence, or a
  multi-motion hand-eye initialization. Matching gyro Z components alone
  cannot determine a Z-axis rotation.
- **Time offset:** use changing, timestamped angular-rate or acceleration
  signals to form a bounded coarse estimate. Constant signals do not provide a
  unique offset; correlation is an initializer, not an accuracy result.
- **Translation:** retain independently measured mounting dimensions as
  explicitly uncertain priors. Use motion and geometry for refinement only
  when the data supports those degrees of freedom.

For continuous-time trajectory initialization, use stable numerical
factorization such as QR or SVD rather than explicitly inverting normal
equations. Update rotations on the SO(3) manifold.

## Proposed joint objective

The multi-session proposal shares the LiDAR-to-IMU transform while assigning
each session its own trajectory, bias terms, and clock parameters as justified
by its hardware timing model. Candidate residuals include:

- IMU gyro and accelerometer measurements;
- LiDAR surfel or other validated geometric observations;
- separate ground-motion and ground-height constraints;
- measured extrinsic, bias, and timing priors.

Whiten each residual from its measurement uncertainty and use robust losses
for outliers. Do not remove Jacobian columns merely to claim that parameters
are decoupled.

## Staged optimization

A practical research sequence is:

1. initialize timing and rotation from supported motion signals;
2. solve the well-supported rotational and horizontal parameters while
   tracking the effect of any fixed height prior;
3. release vertical translation only with a documented independent height
   reference or sufficiently informative geometry;
4. re-evaluate marginal observability, prior sensitivity, repeatability, and
   holdout prediction.

Fixing a parameter temporarily may improve numerical stability; it does not
prove that the remaining estimates are independent of it. Report sensitivity
to the fixed value.

## Solver choice

The proposal targets a sparse nonlinear least-squares solver with SE(3)
manifold updates and a sparse normal-equation method. Validate analytical
Jacobians against finite differences and synthetic known-truth cases before
using real captures. Do not copy solver or factor designs from a reference
project without checking that its data and frame assumptions match.

See [observability and validation](04_validation_and_artifacts.md) before
interpreting a converged solution.
