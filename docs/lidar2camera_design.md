---
audience: developer
stability: stable
---

# LiDAR-to-camera calibration design

The reference workflow estimates the rigid transform between a LiDAR and a
camera from synchronized views of a calibration target. Keep data extraction,
optimization, and evaluation separate so rejected samples and their reasons
remain visible.

## Pipeline

1. Pair images and point clouds by capture identity and timestamp.
2. Detect image corners and extract the target plane from the point cloud.
3. Generate and compare plausible target-plane coordinate hypotheses across
   views; reject samples with weak image coverage or unreliable plane
   geometry.
4. Initialize the transform from consistent pose candidates and optimize
   reprojection residuals across the accepted views.
5. Evaluate per-view fit, leave-one-out behavior, image coverage, target
   geometry, pose diversity, and solution uncertainty.

Do not treat one plane fit, one attractive overlay, or optimizer convergence as
an accuracy result. A targetless path is experimental and requires separate
repeatability and uncertainty evidence before promotion.

## Review artifacts

Review the standardized input and extraction summaries first, followed by
`metrics.yaml`, the acceptance report, image-coverage and pose-diversity plots,
and per-view diagnostics. The report should preserve paired and accepted
counts, skip reasons, residual tails, and holdout behavior.

Use the [LiDAR-to-camera quick start](lidar2camera_quickstart.md) for the
supported CLI and configuration. See the
[calibration review guide](calibration_review_guide.md) for shared artifact
interpretation and acceptance guidance.

## Tuning guidance

Prefer better target visibility, broader image coverage, and more varied
depths and tilts over relaxing extraction gates. Change one threshold at a
time and compare runs on the same input. Confirm camera intrinsics and frame
directions independently before interpreting an estimated extrinsic.

The synthetic smoke test checks the runtime and optimizer path; it does not
validate a real sensor installation.
