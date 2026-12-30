---
audience: user, developer
stability: stable
---

# Calibration regression and agent validation

Use this workflow to audit calibration runs, detect metric or gate regressions
against a baseline, and hand structured reports to an external CLI agent or
daily CI job. For calibration prerequisites and capture setup, see the
[single-LiDAR quick start](lidar2imu_quickstart.md) and
[dual-LiDAR quick start](dual_lidar_imu_quickstart.md).

## 1. Unit regression checks

Install the Python test and visualization extras, then run the non-OpenCV test
suite:

```bash
python3 -m pip install -e ".[lidar2imu,lidar2lidar,diagnostics]" pytest
python3 -m pytest -q --ignore=tests/test_calibration_summaries.py tests/
```

Include `tests/test_calibration_summaries.py` when OpenCV (`cv2`) is installed.

## 2. Audit an existing run against a baseline

`tools/lidar2imu/compare_regression.py` supports both fresh
`calibrate-dual-joint` outputs (`metrics.yaml` + `diagnostics/`) and
consolidated review bundles (`debug/metrics.yaml` +
`debug/acceptance_report.yaml`).

```bash
scripts/ci/run_calibration_regression.sh \
  --mode audit \
  --candidate /path/to/candidate-run \
  --baseline /path/to/baseline-review \
  --output-dir outputs/regression/latest
```

Pass `--candidate-imu2base` or `--baseline-imu2base` when `imu2base_report.yaml`
lives in a sibling directory. Omit `--baseline` to run a standalone integrity
and logic-consistency audit.

## 3. Run dual-LiDAR calibration and compare

Run `calibrate-dual-joint` on frozen calibration and holdout captures, then
compare immediately against the baseline:

```bash
scripts/ci/run_calibration_regression.sh \
  --mode dual \
  --capture /data/calibration-capture \
  --holdout /data/independent-holdout \
  --baseline /path/to/baseline-review \
  --lidar-topic-a /your/lidar/a/topic \
  --lidar-topic-b /your/lidar/b/topic \
  --imu-topic /your/measurement-time/imu/topic \
  --scan-lines-a 32 \
  --scan-lines-b 32 \
  --gril-config-a /path/to/lidar_a.yaml \
  --gril-config-b /path/to/lidar_b.yaml \
  --solver-mode gril \
  --output-dir outputs/regression/daily
```

Set `PYTHON_BIN`, `LIDAR2IMU_BIN`, `GRIL_EXECUTABLE`, or `CORE_RECORD_INGRESS`
when binaries live outside default paths.

## 4. Launch an external agent for analysis

Use `--mode agent` to run the comparison, write `agent_validation_prompt.md`,
and pipe it to any external CLI agent configured via `AGENT_CMD` or
`--agent-cmd`:

```bash
scripts/ci/run_calibration_regression.sh \
  --mode agent \
  --candidate /path/to/candidate-run \
  --baseline /path/to/baseline-review \
  --output-dir outputs/regression/daily \
  --agent-cmd "your-agent-cli"
```

If `--agent-cmd` is omitted, the script writes the ready-to-run prompt to
`outputs/regression/daily/agent_validation_prompt.md` and preserves the
comparison exit code. Agents should follow
`.agents/skills/calibration-regression-ci/SKILL.md`.

## 5. Daily CI integration

`.github/workflows/calibration-regression.yml` runs nightly and on manual
dispatch:

- `unit-regression` runs the Python regression tests on `ubuntu-latest`.
- `data-regression` runs on a `self-hosted` runner when repository variable
  `CALIB_REGRESSION_ENABLED` is `true`, using `CALIB_*` variables for capture,
  holdout, baseline, topics, and configs, and uploads
  `regression_report.yaml` and `regression_summary.md`.

## 6. Checks, outputs, and exit codes

The comparator checks:

- **Artifact integrity:** `customer_summary.yaml`, `calibrated_tf.yaml`,
  `extrinsics/`, and `metrics.yaml` (flags relocated HTML paths as warnings).
- **Logic consistency:** `release_ready` must match across
  `customer_summary.yaml`, `metrics.final_acceptance`, and `metrics.summary`;
  `release_ready: true` cannot coexist with warning/failed required gates or a
  non-`accepted` verdict; `gate_counts` must match the `gates` list; and
  scoped `joint_calibration_result.verdict` (`common_mode_excitation_only`) is
  never treated as overall acceptance.
- **Gate and metric deltas:** coverage, dropped scans, healthy L2L edges,
  cross-segment spread, holdout pillars P1–P5, and `imu2base` z-coplanarity.
  Extrinsic and time-offset drift against the baseline are informational unless
  explicit drift flags are passed to `compare_regression.py`.

| Exit code | Status | Meaning |
| ---: | --- | --- |
| `0` | `pass` / `pass_with_warnings` | No regression or logic contradiction |
| `1` | `pass_with_warnings` | Strict mode (`--fail-on-warning`) |
| `2` | `regression` | Gate, holdout, coverage, or drift regression |
| `3` | `error` | Missing required artifact or logic contradiction |

Review `regression_report.yaml` and `regression_summary.md` alongside the
module artifacts described in the
[calibration review guide](calibration_review_guide.md).
