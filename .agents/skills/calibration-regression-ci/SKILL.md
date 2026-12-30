---
name: calibration-regression-ci
description: Run and interpret calibration regression checks from an external CLI command or daily CI job. Use when validating a candidate calibration bundle or capture against a baseline, checking acceptance-logic consistency, separating data limits from solver regressions, and reporting prioritized recommendations.
---

# Calibration Regression CI

Use this skill when invoked externally (or by daily CI) to verify that a
calibration change does not degrade quality or break acceptance logic.

## Workflow

1. Run the wrapper script (or inspect the already-generated report):
   - Audit existing run: `scripts/ci/run_calibration_regression.sh --mode audit --candidate <dir> --baseline <dir> --output-dir <out>`
   - Full dual-LiDAR run + compare: `--mode dual` with capture, holdout, topics, and configs (see `docs/regression_ci_and_agent_validation.md`).
2. Read `<out>/regression_report.yaml` and `<out>/regression_summary.md` first.
3. Verify there are no `errors` (missing artifacts or logic contradictions such
   as `release_ready: true` with a warning/failed required gate, or mismatched
   `gate_counts`).
4. Never equate `joint_calibration_result.yaml` `verdict: accepted`
   (`common_mode_excitation_only`) or a passing holdout alone with overall
   `release_ready: true`.
5. When warnings or regressions appear, inspect only the relevant evidence:
   - `diagnostics/segment_ledger.csv` and `review_figures/*cross_segment_consistency.png` for per-segment instability;
   - `l2l_edges.yaml` and static wall slices for weak L2L coupling;
   - `imu2base_report.yaml` for corner LiDAR Z coplanarity and skipped cross-checks;
   - `z_cm_observability` for flat-road planar nullspace (requires surveyed height prior or vertical excitation).
6. Classify every issue explicitly as one of:
   - **logic/contract defect** (fix code or artifact generation),
   - **algorithm regression** (holdout/repeatability/edge metric degraded on fixed data),
   - **data/observability limitation** (e.g., flat road, few static anchors, skipped checks).
7. Output a concise report: verdict, exit code meaning, top deltas (P1–P5,
   spread, L2L edges, `imu2base`), and 1–3 prioritized next actions.

## Guardrails

- Do not include private filesystem paths or raw capture names in maintained
  docs, comments, or public summaries.
- Do not modify frozen baseline defaults or weaken acceptance thresholds to
  silence a regression.
- Do not treat agreement with an initialization prior or baseline extrinsics as
  ground-truth accuracy.
