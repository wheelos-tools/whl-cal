---
audience: user, developer
stability: stable
---

# LiDAR-to-IMU quick start

This guide prepares one Apollo record capture and runs the single-LiDAR native
GRIL baseline. For a two-LiDAR rig jointly calibrated to one IMU, use the
[dual-LiDAR quick start](dual_lidar_imu_quickstart.md). Use one continuous
capture at a time; do not mix unrelated sessions.

The workflow is offline. ROS is not required for Apollo record conversion or
ROS1 bag decoding. Live ROS topic subscription is not supported.

## 1. Install Python dependencies

Run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[lidar2imu,diagnostics]"
lidar2imu --help
```

`[diagnostics]` adds `matplotlib` for headless review figures; omit it only
for headless numeric-only runs. The Python extras do not build the C++
`record_ingress` tool or the native GRIL executable.

## 2. Build the record adapter and native executable

Apollo `.record` ingestion requires the external `wheelos_core` source; it is
not vendored here. Use a matching local `apollo-lite/pkgs/core` checkout and
[Bazelisk](https://github.com/bazelbuild/bazelisk#installation). The adapter
workspace pins Bazel 8.8.1 in `.bazelversion`.

```bash
APOLLO_LITE_CORE=/path/to/apollo-lite/pkgs/core
cd tools/gril_record_core_reader
bazelisk build --nocheck_visibility \
  --override_module=wheelos_core="$APOLLO_LITE_CORE" //:record_ingress
cd ../..
```

`--nocheck_visibility` is needed because the current Core checkout marks its
protobuf factory target internal, although the adapter uses that API. Keep the
flag scoped to this build command; do not add it to global Bazel settings.

For ROS1 bags or an existing canonical dataset, skip the record adapter build.
Build the native frontend with the supported C++14, Eigen, PCL, and Ceres
toolchain installed:

```bash
cmake -S third_party/gril_native -B third_party/gril_native/build \
  -DCMAKE_BUILD_TYPE=Release
cmake --build third_party/gril_native/build \
  --target gril_native_full_frontend_exec gril_native_batch -j2
ctest --test-dir third_party/gril_native/build --output-on-failure
```

The executable path is
`third_party/gril_native/build/gril_native_full_frontend`. The Python extra
does not install the native build dependencies. See
[`gril_ros_free_migration.md`](gril_ros_free_migration.md) for migration and
build constraints.

## 3. Convert one capture to canonical form

Set the input to one record file or a directory containing only its
continuous numbered shards. Select topics and scan-line count from the
capture's verified metadata and sensor specification; do not guess them from
topic names or reuse a profile for a different LiDAR.

```bash
SCAN_LINES=32 # example only; use this LiDAR's verified channel count
lidar2imu prepare \
  --input /path/to/one-capture \
  --input-type record \
  --core-record-ingress tools/gril_record_core_reader/bazel-bin/record_ingress \
  --lidar-topic /your/lidar/topic \
  --imu-topic /your/measurement-time/imu/topic \
  --scan-lines "$SCAN_LINES" \
  --output-dir outputs/gril/example/dataset
```

For ROS1 bags, use `--input-type bag` and omit `--core-record-ingress`.
This reads bag files offline; it does not start ROS.

Before calibration, inspect `dataset/input_contract.yaml` and confirm:

- the selected topics and frame IDs match the capture;
- LiDAR and IMU timestamps have known measurement-time provenance;
- scan ordering, continuity, point-time units, ring mapping, and scan-line
  count are valid;
- any supplied static-transform graph is resolved and its direction is known;
  if none is supplied, use a reviewed sensor-frame and mounting specification;
- no parser warnings or rejected samples remain unexplained.

`verdict: accepted` checks canonical input structure; it does not certify
calibration readiness, ring assignment, clock provenance, motion observability,
or extrinsic accuracy. Do not infer missing frame or mounting information from
the calibration result.

For Apollo LiDAR records, `measurement_time` is scan-end metadata; the adapter
uses the minimum per-point timestamp as the canonical scan origin and stores
point offsets relative to it. Do not replace measurement timestamps with host
publication headers. Re-audit this contract for every capture and adapter.

If any frame, unit, ring, or clock convention is ambiguous, stop and resolve
the input contract before running GRIL. Adapter equivalence is required when
changing an adapter or input path; see
[`lidar2imu/07_gril_baseline.md`](lidar2imu/07_gril_baseline.md).

## 4. Run native GRIL

Use a reviewed sensor configuration. The configuration, executable, and
canonical dataset must match the sensor and frames in the input contract.

```bash
lidar2imu run-native \
  --input outputs/gril/example/dataset \
  --input-type canonical \
  --config /path/to/reviewed-sensor-config.yaml \
  --executable third_party/gril_native/build/gril_native_full_frontend \
  --output-dir outputs/gril/example/run_01
```

`canonical` skips extraction only; it still runs the GRIL frontend and solver.
For a repeatability check, run the same dataset, configuration, executable,
and gap policy into separate directories. Do not select only the best run.

## 5. Review the result

Read `customer_summary.yaml` and `manifest.yaml`, then inspect the native
result and traces. Review the input contract, frontend stability, motion
excitation, parameter observability, repeatability, and independent holdout
evidence. The
[calibration review guide](calibration_review_guide.md) lists the artifacts
and acceptance criteria.

Post-run gates do not change solver behavior. A basic repeatability report can
be generated with:

```bash
lidar2imu evaluate-quality-gates \
  --run-dir outputs/gril/example/run_01 \
  --repeat-run-dir outputs/gril/example/run_02 \
  --repeat-run-dir outputs/gril/example/run_03 \
  --output outputs/gril/example/quality_gates.yaml
```

This command alone is not a release verdict: include distinct seed and
non-overlapping window runs plus an independent holdout trace for a complete
review. Solver success, low cost, or agreement with an initialization prior
does not establish physical accuracy.

## Further reading

- [GRIL baseline and frame conventions](lidar2imu/07_gril_baseline.md)
- [Dual-LiDAR quick start](dual_lidar_imu_quickstart.md)
- [Regression CI and agent validation](regression_ci_and_agent_validation.md)
- [Calibration review guide](calibration_review_guide.md)
- [Workflow index](quickstart_index.md)
