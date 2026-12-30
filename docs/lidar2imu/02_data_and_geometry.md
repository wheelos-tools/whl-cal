---
audience: developer
stability: proposal
---

# LiDAR-to-IMU data and geometry

This design note describes candidate preprocessing and geometric constraints
for the multi-session research proposal. It is not a description of a new
production pipeline.

## Input and provenance

Convert each source through a format adapter into the existing canonical
dataset contract. Preserve frame IDs, native sensor coordinates, timestamps,
point timing, ring indices, IMU samples, static transforms, and source
identity. Do not repair clocks, transform vectors, reorder samples, or filter
data in an adapter unless that behavior is part of an audited input contract.

Reject ambiguous units, coordinate frames, point-time references, and clock
provenance instead of guessing. Keep rejected-sample reasons reviewable.

## Ground constraints

A ground extractor may produce a local plane

```text
n_L.T @ x_L + d_L = 0
```

with its fit covariance, support, timestamp, and quality. A local ground
normal is not automatically the gravity direction: road slope and
cross-slope must be accounted for.

Keep two different constraints distinct:

- **Tangential motion:** the vehicle's motion relative to a trusted local
  ground patch is approximately tangent to that patch. Treat it as a soft
  factor and reduce its influence when the patch is unreliable or changing.
- **Ground height:** distance from the IMU origin to a ground plane can
  constrain vertical translation only when an independent height measurement
  or equivalent reference is available.

Neither factor alone guarantees six-degree-of-freedom observability. Preserve
the full physical Jacobians and report the influence of height priors.

## Non-ground geometry

Candidate non-ground features include local surfels and stable structural
edges. Associate them across time using explicit geometric and uncertainty
checks; whiten residuals using sensor and feature-fit uncertainty.

Ground and non-ground feature classes help manage noise and coverage. They do
not make their information matrices orthogonal. Avoid counting the same point
cloud evidence twice through both frontend odometry and a backend geometric
factor.

## Caching and segment selection

Caches may retain raw measurements and features expressed in native sensor
frames, together with source hashes, frame conventions, and clock metadata.
Treat trajectories and world-frame features as recomputable estimates, not
ground truth; invalidate them when their supporting assumptions change.

Select candidate segments in order:

1. reject corrupt, discontinuous, saturated, or poorly timed data;
2. summarize motion, ground, and geometric coverage;
3. compare how each segment contributes to marginalized parameter
   information.

Information gain is a selection aid, not proof of practical observability.
Retain segment identities, skip reasons, and holdout separation in the review
artifacts.
