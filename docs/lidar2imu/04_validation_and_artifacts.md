---
audience: developer
stability: proposal
---

# LiDAR-to-IMU observability and validation

This proposal separates what the measurements establish from what priors or
solver constraints establish. Use the repository's implemented evaluation
commands for current runs; the methods below are design requirements, not
implemented feature claims.

## Data information and prior information

Keep the measurement-only information matrix distinct from the posterior
matrix that includes priors:

```text
H_data = J_data.T @ J_data
H_post = H_data + H_prior
```

A parameter may be numerically stable because of a prior while remaining
unobservable from sensor data. Record such parameters as prior-dominated
rather than data-calibrated.

When trajectories, biases, or other nuisance states are present, analyze
calibration information after marginalizing those states. Use a
rank-revealing method such as SVD or QR for singular systems; do not interpret
a raw, poorly conditioned Hessian as parameter certainty.

Normalize parameter scales before comparing singular values. A local
covariance approximation is conditional on the model and loss function; it is
not a substitute for repeatability, prior-sensitivity tests, or independent
holdout data.

## Parameter states

Report each parameter or weak direction as one of:

- `DATA_OBSERVED`: supported by the input measurements;
- `PRIOR_DOMINATED`: primarily determined by an explicit prior;
- `UNOBSERVABLE`: not sufficiently constrained by this capture;
- `FAILED`: the input, model, or solve failed a required check.

Explain the evidence source for each status. Do not combine data-only and
prior-based metrics into one unexplained confidence score.

## Required validation

Evaluate in this order:

1. **Input:** counts, ordering, frames, units, timing provenance, continuity,
   point-time validity, and sensor coverage.
2. **Per-sample quality:** accepted ratios, skip reasons, and the samples that
   dominate the result.
3. **Fit:** residual distributions, conditioning, and solver-boundary hits.
4. **Generalization:** identical-input reruns, initialization sensitivity,
   non-overlapping windows, and independent holdout prediction.
5. **Observability:** weak directions, prior contribution, and uncertainty.
6. **Visual review:** overlays, residual plots, trajectory comparisons, and
   representative failure cases.
7. **Decision:** accepted, review-only, rejected, or inconclusive with
   explicit reasons.

Synthetic tests should cover straight motion, turns, constant-signal timing
ambiguity, missing height references, slopes, duplicate data, and reversed
transform inputs. Synthetic self-consistency checks implementation math; it
does not validate a real capture.

## Stable review artifacts

Keep source identity, configuration, executable identity, input contract,
metrics, diagnostics, and visualizations tied to each run. Preserve
`metrics.yaml` and `diagnostics/` contracts where the module provides them;
do not replace missing evidence with a success-shaped default.

Use the [calibration review guide](../calibration_review_guide.md) for current
artifact names and the [LiDAR-to-IMU quick start](../lidar2imu_quickstart.md)
for the supported run path.
