---
audience: developer
stability: review-only
---

# Reference projects and reuse boundaries

External implementations are design references, not accuracy baselines. Pin
the upstream revision, input contract, dependencies, and license before
reusing code or comparing methods.

| Project | Useful reference | Boundary |
| --- | --- | --- |
| [GRIL-Calib](https://github.com/Taeyoung96/GRIL-Calib) | Ground-plane motion constraints and a ground-vehicle LiDAR-to-IMU baseline. | The upstream ROS program and this repository's native runner are different executables; require migration-equivalence evidence. |
| [LI-Calib](https://github.com/APRIL-ZJU/lidar_IMU_calib) | Continuous-time trajectory optimization and LiDAR geometry factors. | Check supported sensors, timing, and input assumptions before use. |
| [LI-Init](https://github.com/zfc-zfc/LiDAR_IMU_Init) | Initialization, motion excitation, and timing diagnostics. | A different frontend or data contract is not an independent accuracy win. |
| [OA-LICalib](https://github.com/APRIL-ZJU/OA-LICalib) | Observability-aware calibration and data selection. | Verify that the required observability implementation is present in the pinned checkout. |
| [Patchwork++](https://github.com/url-kaist/patchwork-plusplus) | Ground segmentation and ground/non-ground feature candidates. | It is a preprocessing component, not a calibration method. |
| [Kalibr](https://github.com/ethz-asl/kalibr) | Continuous-time modeling and calibration report practices. | Its core problem is not LiDAR-to-IMU ground-vehicle calibration. |
| SensorsCalibration | Manual alignment and visualization patterns. | Manual adjustment is not repeatable numerical accuracy evidence. |

## Reuse policy

1. Keep the repository's frozen GRIL workflow as the primary migration
   comparison.
2. Compare candidate methods on the same canonical input, sensor profile,
   holdout split, and evaluation contract.
3. Keep extraction components separate from calibration and evaluation.
4. Record upstream commit, license, dependency versions, and local changes.
5. Mark unsupported input or missing components as blocked; do not score them
   as successful or failed calibration results.

For repository-specific evidence, see
[ROS-free migration](../gril_ros_free_migration.md),
[GRIL baseline](07_gril_baseline.md), and the
[calibration review guide](../calibration_review_guide.md).
