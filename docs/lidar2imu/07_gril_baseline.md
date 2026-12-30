---
audience: user, developer
stability: stable
---

# GRIL baseline

GRIL is the native LiDAR-to-IMU baseline in this repository. Preserve its
input, frontend, synchronization, solver, and artifact boundaries when
comparing an adapter or algorithm change. A successful run is not an
independent accuracy verdict.

## Three-layer contract

1. **Extraction:** an offline adapter produces a validated
   `CanonicalDataset` and records its source, topics, frames, timestamps,
   point timing, ring mapping, and static transforms.
2. **Algorithm:** the native frontend and solver run on canonical data.
   Quality gates do not change solver execution.
3. **Evaluation:** inspect input quality, frontend stability, observability,
   repeatability, holdout behavior, and independent physical evidence.

The Apollo record adapter uses the minimum point timestamp as the canonical
LiDAR scan origin and stores per-point offsets relative to it. It separately
retains `measurement_time` as scan-end metadata when present. Verify IMU
measurement-time provenance per capture; do not infer it from a topic name
or substitute a host-publication timestamp.

## Frames and configuration

The reported rotation maps LiDAR coordinates into IMU coordinates. The
reported translation is the LiDAR origin expressed in the IMU frame. GRIL's
`trans_IL` configuration represents the opposite origin and must be converted
consistently:

```text
t_LI = -R_LI @ trans_IL
```

Check the source and destination frame names before composing transforms.
Treat configuration values as initialization or model inputs unless they
come from an independent measurement. Do not compare a result to its own
initialization as an accuracy test.

Sensor profiles are hardware-specific. Confirm scan-line count, point-time
format, mounting height, frame convention, and thresholds before reusing a
profile. Ring indices inferred from point order require separate validation.

## Repeatability and acceptance

For a research or release review, keep identical-input reruns in distinct
directories and compare the complete frontend as well as the final result.
Test initialization sensitivity, distinct non-overlapping windows, and
independent holdout behavior. For horizontal lever-arm claims, compare
against a bias-only model and check predictive performance on held-out
segments.

Use post-run quality gates to report data sufficiency, motion excitation,
parameter observability, repeatability, seed sensitivity, multi-window
consistency, and holdout behavior. A missing physical holdout limits the
result to review-only; weak observability may make it inconclusive.

See the [quick start](../lidar2imu_quickstart.md) for supported commands and
the [calibration review guide](../calibration_review_guide.md) for stable
artifacts.
