#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF' >&2
Usage:
  scripts/ci/run_calibration_regression.sh --mode audit [options]
  scripts/ci/run_calibration_regression.sh --mode dual [options]
  scripts/ci/run_calibration_regression.sh --mode agent [options]

Modes:
  audit  Validate an existing candidate directory (and optional baseline).
  dual   Run `lidar2imu calibrate-dual-joint` on collected captures, then compare.
  agent  Run audit/dual checks, then hand the structured report to AGENT_CMD.

Options:
  --candidate DIR            Existing candidate run or review bundle directory.
  --baseline DIR             Baseline run or review bundle directory.
  --output-dir DIR           Directory for regression_report.yaml and summary.md
                             (default: outputs/regression/latest).
  --capture DIR              Calibration capture directory (required for --mode dual).
  --holdout DIR              Independent holdout capture directory (required for --mode dual).
  --lidar-topic-a TOPIC      Sensor A LiDAR topic (required for --mode dual).
  --lidar-topic-b TOPIC      Sensor B LiDAR topic (required for --mode dual).
  --imu-topic TOPIC          Verified measurement-time IMU topic (required for --mode dual).
  --scan-lines-a N           Sensor A physical channel count (default: 32).
  --scan-lines-b N           Sensor B physical channel count (default: 32).
  --gril-config-a FILE       Sensor A GRIL config YAML (required for --mode dual).
  --gril-config-b FILE       Sensor B GRIL config YAML (required for --mode dual).
  --solver-mode MODE         gril | preint (default: gril).
  --input-type TYPE          record | bag | canonical (default: record).
  --run-tests                Run repository unit tests before comparing results.
  --fail-on-warning          Exit 1 on warnings in audit/comparison.
  --candidate-imu2base FILE  Optional imu2base_report.yaml for candidate.
  --baseline-imu2base FILE   Optional imu2base_report.yaml for baseline.
  --agent-cmd CMD            External agent command for --mode agent.
                             Executed with the generated prompt path appended
                             via stdin (supports flags via bash -c).
EOF
}

mode=""
candidate=""
baseline=""
candidate_imu2base=""
baseline_imu2base=""
output_dir="outputs/regression/latest"
capture=""
holdout=""
lidar_topic_a=""
lidar_topic_b=""
imu_topic=""
scan_lines_a="32"
scan_lines_b="32"
gril_config_a=""
gril_config_b=""
solver_mode="gril"
input_type="record"
run_tests=false
fail_on_warning=false
agent_cmd="${AGENT_CMD:-}"

while (($#)); do
  case "$1" in
    --mode) mode="${2:-}"; shift 2 ;;
    --candidate) candidate="${2:-}"; shift 2 ;;
    --baseline) baseline="${2:-}"; shift 2 ;;
    --candidate-imu2base) candidate_imu2base="${2:-}"; shift 2 ;;
    --baseline-imu2base) baseline_imu2base="${2:-}"; shift 2 ;;
    --output-dir) output_dir="${2:-}"; shift 2 ;;
    --capture) capture="${2:-}"; shift 2 ;;
    --holdout) holdout="${2:-}"; shift 2 ;;
    --lidar-topic-a) lidar_topic_a="${2:-}"; shift 2 ;;
    --lidar-topic-b) lidar_topic_b="${2:-}"; shift 2 ;;
    --imu-topic) imu_topic="${2:-}"; shift 2 ;;
    --scan-lines-a) scan_lines_a="${2:-}"; shift 2 ;;
    --scan-lines-b) scan_lines_b="${2:-}"; shift 2 ;;
    --gril-config-a) gril_config_a="${2:-}"; shift 2 ;;
    --gril-config-b) gril_config_b="${2:-}"; shift 2 ;;
    --solver-mode) solver_mode="${2:-}"; shift 2 ;;
    --input-type) input_type="${2:-}"; shift 2 ;;
    --run-tests) run_tests=true; shift ;;
    --fail-on-warning) fail_on_warning=true; shift ;;
    --agent-cmd) agent_cmd="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$mode" ]]; then
  usage
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
LIDAR2IMU_BIN="${LIDAR2IMU_BIN:-lidar2imu}"
EXECUTABLE="${GRIL_EXECUTABLE:-third_party/gril_native/build/gril_native_full_frontend}"
CORE_INGRESS="${CORE_RECORD_INGRESS:-tools/gril_record_core_reader/bazel-bin/record_ingress}"

mkdir -p "$output_dir"

if [[ "$run_tests" == true ]]; then
  "$PYTHON_BIN" -m pytest -q --ignore=tests/test_calibration_summaries.py tests/
fi

run_dual() {
  for req_var in capture holdout lidar_topic_a lidar_topic_b imu_topic gril_config_a gril_config_b; do
    if [[ -z "${!req_var}" ]]; then
      echo "Missing required argument for --mode dual: --${req_var//_/-}" >&2
      exit 2
    fi
  done
  candidate="${output_dir}/candidate"
  local cmd=(
    "$LIDAR2IMU_BIN" calibrate-dual-joint
    --input-a "$capture"
    --input-b "$capture"
    --holdout-a "$holdout"
    --holdout-b "$holdout"
    --input-type "$input_type"
    --lidar-topic-a "$lidar_topic_a"
    --lidar-topic-b "$lidar_topic_b"
    --imu-topic "$imu_topic"
    --scan-lines-a "$scan_lines_a"
    --scan-lines-b "$scan_lines_b"
    --gril-config-a "$gril_config_a"
    --gril-config-b "$gril_config_b"
    --executable "$EXECUTABLE"
    --solver-mode "$solver_mode"
    --mode v2
    --output-dir "$candidate"
  )
  if [[ "$input_type" == "record" ]]; then
    cmd+=(--core-record-ingress "$CORE_INGRESS")
  fi
  "${cmd[@]}"
}

run_compare() {
  if [[ -z "$candidate" ]]; then
    echo "Missing --candidate DIR" >&2
    exit 2
  fi
  local cmp_cmd=(
    "$PYTHON_BIN" tools/lidar2imu/compare_regression.py
    --candidate "$candidate"
    --output "${output_dir}/regression_report.yaml"
    --markdown-output "${output_dir}/regression_summary.md"
  )
  if [[ -n "$baseline" ]]; then
    cmp_cmd+=(--baseline "$baseline")
  fi
  if [[ -n "$candidate_imu2base" ]]; then
    cmp_cmd+=(--candidate-imu2base "$candidate_imu2base")
  fi
  if [[ -n "$baseline_imu2base" ]]; then
    cmp_cmd+=(--baseline-imu2base "$baseline_imu2base")
  fi
  if [[ "$fail_on_warning" == true ]]; then
    cmp_cmd+=(--fail-on-warning)
  fi
  "${cmp_cmd[@]}"
}

write_agent_prompt() {
  local prompt_file="${output_dir}/agent_validation_prompt.md"
  cat >"$prompt_file" <<EOF
Follow .agents/skills/calibration-regression-ci/SKILL.md.
Review the regression outputs generated under:
- Report YAML: ${output_dir}/regression_report.yaml
- Summary Markdown: ${output_dir}/regression_summary.md
- Candidate directory: ${candidate}
- Baseline directory: ${baseline:-none}

Tasks:
1. Confirm the verdict and verify there are no logic contradictions.
2. Separate data limitations (e.g., flat-road z nullspace, weak static L2L edges) from true algorithm regressions.
3. Recommend the smallest prioritized next action for iteration or recapture.
4. Do not print private filesystem paths or overwrite frozen baseline defaults.
EOF
  echo "$prompt_file"
}

case "$mode" in
  audit)
    run_compare
    ;;
  dual)
    run_dual
    run_compare
    ;;
  agent)
    if [[ -z "$candidate" ]]; then
      run_dual
    fi
    cmp_status=0
    run_compare || cmp_status=$?
    prompt_file="$(write_agent_prompt)"
    if [[ -n "$agent_cmd" ]]; then
      bash -c "$agent_cmd" <"$prompt_file"
    else
      echo "Agent prompt written to: $prompt_file"
      echo "Set AGENT_CMD (or --agent-cmd) to invoke your external CLI agent automatically."
    fi
    exit "$cmp_status"
    ;;
  *)
    echo "Unsupported mode: $mode" >&2
    usage
    exit 2
    ;;
esac
