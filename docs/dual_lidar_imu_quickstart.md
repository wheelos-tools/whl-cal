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

When both LiDAR topics live in the same record, pass `--input` and `--holdout`
once. `record_ingress` and `gril_native_full_frontend` are auto-detected from
their default build paths (or set `GRIL_CORE_RECORD_INGRESS` /
`GRIL_EXECUTABLE`). Replace the example topics, channel counts, and configs
with verified values for your rig.

```bash
lidar2imu calibrate-dual-joint \
  --input /data/calibration-capture \
  --holdout /data/independent-holdout \
  --lidar-topic-a /your/lidar/a/topic \
  --lidar-topic-b /your/lidar/b/topic \
  --imu-topic /your/measurement-time/imu/topic \
  --scan-lines-a 32 \
  --scan-lines-b 32 \
  --gril-config-a /path/to/lidar_a.yaml \
  --gril-config-b /path/to/lidar_b.yaml \
  --output-dir outputs/gril/example/dual
```

The command defaults to `--solver-mode gril --mode v2` (4-channel semantic L2L
+ anisotropic L2I graph) with stabilized frontend defaults and free per-sensor
time offsets. Only a few optional flags are usually needed:

| Option | When to use |
| --- | --- |
| `--imu-height-m` / `--z-cm-prior-m` | Anchor vertical height on flat roads (otherwise `z_cm_observability` warns). |
| `--input-a` / `--input-b` (+ `--holdout-a` / `--holdout-b`) | Separate synchronized recordings per sensor instead of one shared record. |
| `--input-type bag` | Offline ROS1 bag input (no `record_ingress` required). |
| `--solver-mode preint` | Experimental windowed SE(3) preintegration candidate for comparison against default `gril` `v2`. |
| `--shared-dual-tau` | Advanced: lock `tau_A = tau_B` only when hardware sync and frontend timing justify it. |

Run `lidar2imu calibrate-dual-joint --help` for full engineering controls.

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
