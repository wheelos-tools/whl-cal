---
audience: developer
stability: stable
---

# Camera-to-camera calibration design

The reference workflow estimates one rigid transform between two cameras with
fixed intrinsics. It uses target observations, per-image pose candidates, a
joint reprojection fit, and holdout diagnostics.

## Pipeline

1. Pair images by filename stem and detect the configured target in both
   views.
2. Reject pairs with missing detections, poor image coverage, invalid pose
   estimates, or excessive reprojection error.
3. Resolve target-corner ordering where required and form a consensus initial
   transform.
4. Optimize the camera transform and per-pair target poses against both
   images' reprojection residuals.
5. Evaluate per-pair fit, leave-one-out behavior, repeatability, coverage,
   and pose diversity.

Supported targets are checkerboards, AprilGrids, and ChArUco boards. AprilGrid
or ChArUco is preferred for live capture because shared feature IDs reduce
corner-order ambiguity. Keep camera intrinsics, exposure, focus, and image
resolution fixed during a calibration run.

## Review contract

Review the accepted-pair ratio, final and per-pair reprojection errors,
holdout error, epipolar error, image coverage for both cameras, pose
diversity, and solution repeatability. A low aggregate RMS or successful
optimizer termination is not sufficient by itself.

The output includes the calibrated transform, metrics, standardized input and
data-quality summaries, acceptance report, per-pair reprojection records,
leave-one-out trials, coverage plots, and epipolar previews. See the
[calibration review guide](calibration_review_guide.md) for the review order
and the [camera-to-camera quick start](camera2camera_quickstart.md) for
commands and configuration.

## Capture guidance

Move the target through varied image locations, depths, and tilts. Avoid
collecting only near the image center or using pairs where one camera sees a
different target pose. For live capture, retain rejected-pair reasons and
confirm both views pass stability and coverage checks before saving a pair.

Use the synthetic smoke test for a runtime check; use independent captures
for repeatability and accuracy claims.
