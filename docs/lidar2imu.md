---
audience: user, developer
stability: stable
---

# LiDAR-to-IMU documentation

Use the [single-LiDAR quick start](lidar2imu_quickstart.md) for installation,
native builds, input preparation, and a first GRIL run. For two LiDARs sharing
an IMU, use the [dual-LiDAR quick start](dual_lidar_imu_quickstart.md). Use the
[calibration review guide](calibration_review_guide.md) to interpret outputs.

## Design and implementation

1. [Scope and mathematical model](lidar2imu/01_scope_and_model.md)
2. [Data and geometry](lidar2imu/02_data_and_geometry.md)
3. [Initialization and solver proposal](lidar2imu/03_initialization_and_solver.md)
4. [Observability and validation](lidar2imu/04_validation_and_artifacts.md)
5. [Research roadmap](lidar2imu/05_implementation_plan.md)
6. [Reference projects and reuse](lidar2imu/06_reference_projects.md)
7. [GRIL baseline](lidar2imu/07_gril_baseline.md)
8. [Module layout](lidar2imu/08_module_layout.md)

The scope, solver, and roadmap documents describe research proposals; they do
not claim those methods are implemented. Native GRIL is the current
single-LiDAR baseline. The [dual-LiDAR joint design](dual_lidar_imu_joint_calibration_design.md)
covers its method; the [ROS-free migration](gril_ros_free_migration.md) covers
equivalence requirements.

## Engineering boundaries

Keep source decoding, algorithm execution, and evaluation separate. Do not
let acceptance thresholds change solver execution. Report the source and
uncertainty of priors, and do not claim physical accuracy without independent
holdout or measurement evidence.
