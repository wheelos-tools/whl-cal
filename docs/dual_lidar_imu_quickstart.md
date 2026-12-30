---
audience: user
stability: review-only
---

# Dual-LiDAR and IMU quick start

Run the staged joint workflow for two LiDARs sharing an IMU. It prepares the
inputs, screens eligible segments, estimates the joint calibration, and writes
review artifacts. For Python, native-build, and Apollo record-ingress
prerequisites, follow the [single-LiDAR quick start](lidar2imu_quickstart.md).

## Run a joint calibration

Use the same capture path for both sensors when one record contains both
LiDAR topics. For separate recordings, provide matching input groups with
overlapping timestamps; A and B groups are paired in order. Provide an
independent holdout capture; do not reuse calibration segments.
Replace the example topics, channel counts, and configuration paths with
values verified for the capture and sensors.

```bash
CAPTURE=/data/calibration-capture
HOLDOUT=/data/independent-holdout

lidar2imu calibrate-dual-joint \
  --input-a "$CAPTURE" \
  --input-b "$CAPTURE" \
  --holdout-a "$HOLDOUT" \
  --holdout-b "$HOLDOUT" \
  --input-type record \
  --lidar-topic-a /your/lidar/a/topic \
  --lidar-topic-b /your/lidar/b/topic \
  --imu-topic /your/measurement-time/imu/topic \
  --scan-lines-a 32 \
  --scan-lines-b 32 \
  --gril-config-a /path/to/lidar_a.yaml \
  --gril-config-b /path/to/lidar_b.yaml \
  --executable third_party/gril_native/build/gril_native_full_frontend \
  --core-record-ingress tools/gril_record_core_reader/bazel-bin/record_ingress \
  --solver-mode gril \
  --mode v2 \
  --output-dir outputs/gril/example/dual
```

The channel counts above are examples, not sensor defaults. For ROS1 bags, set
`--input-type bag` and omit `--core-record-ingress`. The command accepts
repeatable `--input-a` and `--input-b` arguments for additional captures;
numbered record shards are grouped by capture stem.

`gril` is the default backend. `--solver-mode preint` selects the experimental
windowed preintegration backend and should be evaluated as a candidate against
the same inputs, holdout, and review criteria.

## Review the result

Start with `outputs/gril/example/dual/customer_summary.yaml`. A passing holdout
does not override failed or warning release gates: use the top-level
`verdict` and `release_ready` fields for the overall decision. The verdict in
`joint_calibration_result.yaml` has a narrower scope. Review
`calibration_report.html`, `metrics.yaml`, and the reported diagnostics before
using any transform.

For `base_link` transforms and transform-tree composition, continue with the
[vehicle-frame calibration guide](vehicle_frame_and_extrinsic_calibration.md).
For automated baseline comparison, daily CI, and external agent review, use
the [regression and agent validation guide](regression_ci_and_agent_validation.md).
