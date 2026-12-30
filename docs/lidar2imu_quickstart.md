---
audience: user, developer
stability: stable
---

# LiDAR-to-IMU quick start

This guide calibrates one LiDAR against an IMU using the recommended
segmented workflow (`calibrate-segmented`, default `--solver-mode preint`).
For two LiDARs sharing an IMU, use the
[dual-LiDAR quick start](dual_lidar_imu_quickstart.md).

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

## 3. Run single-LiDAR calibration (recommended default)

Select the capture topics, physical channel count, and reviewed sensor config.
Do not guess topics or channel counts from names or reuse another sensor's
profile. When built at the default paths in step 2, `record_ingress` and
`gril_native_full_frontend` are auto-detected (or override with
`--core-record-ingress` / `--executable`, or env vars
`GRIL_CORE_RECORD_INGRESS` / `GRIL_EXECUTABLE`).

```bash
SCAN_LINES=32 # example only; use this LiDAR's verified channel count
lidar2imu calibrate-segmented \
  --input /path/to/calibration-capture \
  --holdout-input /path/to/independent-holdout \
  --lidar-topic /your/lidar/topic \
  --imu-topic /your/measurement-time/imu/topic \
  --scan-lines "$SCAN_LINES" \
  --config /path/to/reviewed-sensor-config.yaml \
  --output-dir outputs/gril/example/single
```

`calibrate-segmented` automatically splits around gaps, screens segments,
runs the default `--solver-mode preint` windowed SE(3) IMU preintegration
backend, evaluates the holdout, and writes review artifacts. For flat-road
captures, pass `--imu-sensor-height <measured-m>` to anchor vertical height.
For ROS1 bags, add `--input-type bag`. Run `lidar2imu calibrate-segmented --help`
for advanced frontend options (note: `calibrate-segmented` currently retains
legacy frontend defaults unless overridden; see
`.agents/knowledge/lidar2imu_research.md`).

For Apollo LiDAR records, `measurement_time` is scan-end metadata; the adapter
uses the minimum per-point timestamp as the canonical scan origin and stores
point offsets relative to it. Do not replace measurement timestamps with host
publication headers.

## 4. Frozen GRIL equivalence baseline (optional)

Use `prepare` + `run-native` only for single-segment debugging or ROS-free
GRIL migration equivalence checks against the frozen baseline:

```bash
lidar2imu prepare \
  --input /path/to/one-capture \
  --input-type record \
  --lidar-topic /your/lidar/topic \
  --imu-topic /your/measurement-time/imu/topic \
  --scan-lines "$SCAN_LINES" \
  --output-dir outputs/gril/example/dataset

lidar2imu run-native \
  --input outputs/gril/example/dataset \
  --input-type canonical \
  --config /path/to/reviewed-sensor-config.yaml \
  --executable third_party/gril_native/build/gril_native_full_frontend \
  --output-dir outputs/gril/example/run_01
```

Inspect `dataset/input_contract.yaml` before running GRIL; `verdict: accepted`
checks canonical structure only, not ring accuracy, clock provenance,
observability, or extrinsic accuracy. Adapter equivalence rules are in
[`lidar2imu/07_gril_baseline.md`](lidar2imu/07_gril_baseline.md).

## 5. Review the result

For `calibrate-segmented`, open `customer_summary.yaml` and
`calibration_report.html` first, then inspect `review_figures/` and
`diagnostics/`. Do not treat solver convergence or a passing holdout alone as
`release_ready: true` when required gates warn.

For `run-native`, read `customer_summary.yaml`, `manifest.yaml`, and traces.
Post-run repeatability can be checked without altering solver behavior:

```bash
lidar2imu evaluate-quality-gates \
  --run-dir outputs/gril/example/run_01 \
  --repeat-run-dir outputs/gril/example/run_02 \
  --repeat-run-dir outputs/gril/example/run_03 \
  --output outputs/gril/example/quality_gates.yaml
```

Include distinct seed, window, and independent holdout runs for a complete
review. See the [calibration review guide](calibration_review_guide.md).

## Further reading

- [GRIL baseline and frame conventions](lidar2imu/07_gril_baseline.md)
- [Dual-LiDAR quick start](dual_lidar_imu_quickstart.md)
- [Regression CI and agent validation](regression_ci_and_agent_validation.md)
- [Calibration review guide](calibration_review_guide.md)
- [Workflow index](quickstart_index.md)
