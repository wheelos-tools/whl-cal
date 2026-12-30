# whl-cal

`whl-cal` is an offline calibration toolkit for camera and LiDAR systems. It
separates data extraction, calibration algorithms, and evaluation so inputs,
results, and review artifacts remain traceable.

## Quick start

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[all]"
```

Check the commands available for an installed module:

```bash
lidar2imu --help
lidar2lidar-auto --help
```

For a focused install, replace `.[all]` with the module extra, such as
`.[lidar2imu]` or `.[lidar2lidar]`.

**LiDAR-to-IMU note:** the Python extra does not build the native GRIL
executable or Apollo record-ingress tool. Follow the
[LiDAR-to-IMU quick start](docs/lidar2imu_quickstart.md) for native build
prerequisites and input preparation.

## Workflows

| Task | Start here |
| --- | --- |
| Camera intrinsic calibration | [Quick start](docs/camera_quickstart.md) |
| Camera-to-camera calibration | [Quick start](docs/camera2camera_quickstart.md) |
| LiDAR-to-camera calibration | [Quick start](docs/lidar2camera_quickstart.md) |
| LiDAR-to-LiDAR calibration | [Quick start](docs/lidar2lidar_quickstart.md) |
| LiDAR-to-IMU / GRIL calibration | [Quick start](docs/lidar2imu_quickstart.md) |
| Dual-LiDAR and IMU joint calibration | [Quick start](docs/dual_lidar_imu_quickstart.md) |
| Regression CI and agent validation | [Guide](docs/regression_ci_and_agent_validation.md) |
| Choosing and reviewing workflows | [Documentation index](docs/quickstart_index.md) |
| Interpreting calibration outputs | [Review guide](docs/calibration_review_guide.md) |

Use the module guide for supported commands and configuration. Do not treat
solver convergence, a low objective, or a single visualization as evidence of
calibration accuracy; review data quality, repeatability, holdout behavior,
observability, and independent physical checks.

## Project documentation

- [Data collection](docs/apollo_data_collection.md)
- [Calibration methodology](docs/calibration_methodology.md)
- [Documentation organization](docs/documentation_organization.md)

The repository is under active development. Experimental methods and design
proposals are identified in their documentation and are not release guarantees.
