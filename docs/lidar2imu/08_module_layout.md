---
audience: developer
stability: stable
---

# LiDAR-to-IMU module layout

The repository distribution is named `whl-cal`; LiDAR-to-IMU functionality
lives in the `lidar2imu` Python package. GRIL is an algorithm implementation
within that module, not a separate user-facing package.

```text
lidar2imu/
  adapters/       record, bag, and canonical input
  algorithms/     GRIL and calibration runners
  evaluation/     input checks, metrics, and review outputs
  reference/      frozen-reference identity and runner
  models.py       canonical data models
  dataset_io.py   canonical dataset serialization
  cli.py          command parsing and orchestration

tools/
  gril_record_core_reader/  Apollo record ingress
third_party/
  gril_native/              ROS-free native GRIL source and build
outputs/
  gril/                     local datasets, runs, and review artifacts
```

## Responsibilities

- Adapters decode source formats and preserve the canonical data contract;
  they do not choose solver behavior based on source type.
- Algorithms consume canonical inputs and do not decide whether a physical
  result is acceptable.
- Evaluation reads completed artifacts and reports diagnostics without
  modifying the solve.
- Reference code supports migration comparison; it is not a second production
  algorithm.
- Keep large datasets and run outputs out of version control.

Use the single `lidar2imu` CLI and its subcommands. Update the quick start and
relevant design contract when a supported command, input schema, or artifact
contract changes.
