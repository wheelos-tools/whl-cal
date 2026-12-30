---
audience: user, developer
stability: draft
---

# Vehicle frames and chained extrinsic calibration

This guide describes a frame hierarchy for a multi-sensor vehicle rig and a
calibration order that avoids circular dependencies. Treat the frame
convention as part of the interface: record it in configuration and verify
every transform direction before composition.

## Frame convention

For an Apollo-style RFU `base_link`, use `+X` right, `+Y` forward, and `+Z`
up. A ROS FLU frame uses `+X` forward, `+Y` left, and `+Z` up; convert
explicitly at the system boundary rather than changing frame labels.

Define `base_link` at a documented physical vehicle reference, such as the
ground projection of the geometric center. Define `imu_link`, each LiDAR
frame, and other sensor frames at their physical origins. Keep static sensor
transforms separate from dynamic localization transforms.

Using `T_A_B` to map coordinates from frame B into frame A:

```text
T_base_lidar = T_base_imu @ T_imu_lidar
T_base_camera = T_base_lidar @ T_lidar_camera
```

Check parent/child frame names and transform direction when loading or
exporting every edge. Do not infer a coordinate conversion from a renamed
`frame_id`.

## Recommended calibration order

1. **LiDAR-to-LiDAR:** estimate the rigid sensor rig from static scenes with
   sufficient shared geometry. Review loop consistency or multi-window
   repeatability.
2. **LiDAR-to-IMU:** estimate each LiDAR relative to the IMU using dynamic
   data, verified sensor timing, and independent holdout evidence.
3. **Vehicle-to-IMU:** define the vehicle reference using physical geometry,
   an independently measured IMU height, and separately reviewed heading
   evidence.
4. **Compose static transforms:** export a single acyclic transform tree from
   the reviewed edges. Apply each mounting correction exactly once.

For dual-LiDAR rigs, use the module's current command help and the
[LiDAR-to-IMU quick start](lidar2imu_quickstart.md). A generic command shape
is:

```bash
lidar2imu calibrate-imu2base \
  --imu-lidar-a-yaml /path/to/imu_lidar_a.yaml \
  --imu-lidar-b-yaml /path/to/imu_lidar_b.yaml \
  --l2l-dir /path/to/lidar_rig_extrinsics \
  --imu-height-m <measured-height-m> \
  --yaw-source auto \
  --output-dir outputs/imu2base/example
```

The measured height and the source of any heading or geometry prior must be
recorded. A configured transform or a solver's own estimate is not an
independent ground truth.

## Independent checks

- Compare gravity and a reliable static-ground normal only when their physical
  relationship is justified; road slope and cross-slope can separate them.
- Check forward and reverse motion separately when using heading or
  course-over-ground evidence.
- Review before/after point-cloud overlays and static-scene drift in the
  downstream frame.
- Confirm that localization does not apply the same lever arm or heading
  correction both in the estimator and in the exported transform tree.
- Keep holdout captures and physical measurements independent of solver
  initialization.

See the [workflow index](quickstart_index.md) and
[calibration review guide](calibration_review_guide.md) for module-specific
commands and review artifacts.
