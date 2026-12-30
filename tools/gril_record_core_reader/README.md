# Apollo record ingress for GRIL

`record_ingress` decodes Apollo `.record` LiDAR, IMU, and static-TF messages
through `wheelos_core::RecordReader`. It writes the versioned canonical
interchange consumed by the Python `lidar2imu` adapter. It does not run GRIL
or alter calibration behavior.

## Build

The Bazel target requires [Bazelisk](https://github.com/bazelbuild/bazelisk#installation)
(Bazel 8.8.1 is pinned in `.bazelversion`) and a local
`apollo-lite/pkgs/core` checkout that provides `wheelos_core`. That source is
not vendored in this repository:

```bash
APOLLO_LITE_CORE=/path/to/apollo-lite/pkgs/core
cd tools/gril_record_core_reader
bazelisk build --nocheck_visibility \
  --override_module=wheelos_core="$APOLLO_LITE_CORE" //:record_ingress
cd ../..
```

The local Core target exposes its protobuf factory as an internal API, which
this adapter consumes. Keep `--nocheck_visibility` scoped to this build; do not
set it globally.

The executable is written to
`tools/gril_record_core_reader/bazel-bin/record_ingress`.

## Use

Choose LiDAR and IMU topics from the capture's metadata, verify the IMU
measurement-time source, and use the physical LiDAR channel count. Then follow
the [LiDAR-to-IMU quick start](../../docs/lidar2imu_quickstart.md) to prepare
and audit the canonical input before calibration.

The interchange preserves LiDAR measurement time, publication headers, and
IMU publication evidence separately when available. Canonical scan origins
and per-point offsets follow the adapter's input contract. Do not substitute
host publication time for measurement time.

Apollo record input has no Python-decoding fallback in the `lidar2imu`
adapter. ROS1 bags use the separate offline `rosbags` adapter and do not
require this executable or a ROS runtime.
