#!/usr/bin/env python3
"""Compare a calibration run against a baseline and audit contract consistency.

Supports both raw `calibrate-dual-joint` / `calibrate-segmented` outputs
(`metrics.yaml` + `diagnostics/`) and consolidated review bundles
(`debug/metrics.yaml` + `debug/acceptance_report.yaml`).

Exit codes:
  0: pass or pass_with_warnings (unless --fail-on-warning)
  1: pass_with_warnings with --fail-on-warning
  2: regression detected relative to baseline
  3: missing required artifacts or internal logic contradiction
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from pathlib import Path
from typing import Any

import yaml

GATE_RANK = {"pass": 0, "warning": 1, "fail": 2}
EXIT_OK = 0
EXIT_WARNING_STRICT = 1
EXIT_REGRESSION = 2
EXIT_ERROR = 3


@dataclasses.dataclass(frozen=True)
class RegressionThresholds:
    max_wall_gap_delta_cm: float = 1.0
    min_blur_ratio: float = 1.15
    max_blur_ratio_drop: float = 0.10
    max_loop_rot_delta_deg: float = 0.25
    max_loop_trans_delta_cm: float = 2.0
    max_normal_delta_deg: float = 0.25
    max_tilt_bias_delta_deg: float = 0.25
    max_gyro_rmse_delta_rad_s: float = 0.005
    max_vel_gap_reduction_drop_pct: float = 5.0
    max_rot_spread_delta_deg: float = 0.5
    max_trans_xy_spread_delta_m: float = 0.10
    min_coverage_ratio: float = 0.90
    max_coverage_drop: float = 0.02
    max_dropped_scans_increase: int = 0
    max_healthy_l2l_drop: int = 0
    max_z_spread_delta_cm: float = 1.0
    max_extrinsic_rot_drift_deg: float | None = None
    max_extrinsic_trans_drift_m: float | None = None
    max_tau_drift_ms: float | None = None


def _load_yaml(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def _resolve_first(run_dir: Path, rel_paths: tuple[str, ...]) -> Path | None:
    for rel in rel_paths:
        cand = run_dir / rel
        if cand.exists():
            return cand
    return None


def _quat_angle_deg(q1: dict[str, Any], q2: dict[str, Any]) -> float | None:
    try:
        v1 = [float(q1[k]) for k in ("x", "y", "z", "w")]
        v2 = [float(q2[k]) for k in ("x", "y", "z", "w")]
    except (KeyError, TypeError, ValueError):
        return None
    n1 = math.sqrt(sum(c * c for c in v1))
    n2 = math.sqrt(sum(c * c for c in v2))
    if n1 == 0.0 or n2 == 0.0:
        return None
    dot = abs(sum((a / n1) * (b / n2) for a, b in zip(v1, v2)))
    dot = min(1.0, max(-1.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def _vec_diff_norm(v1: dict[str, Any], v2: dict[str, Any]) -> float | None:
    try:
        a = [float(v1[k]) for k in ("x", "y", "z")]
        b = [float(v2[k]) for k in ("x", "y", "z")]
    except (KeyError, TypeError, ValueError):
        return None
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _get_nested(data: dict[str, Any] | None, *keys: str) -> Any:
    cur: Any = data
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _extract_bundle(
    run_dir: Path, imu2base_override: Path | None = None
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    paths = {
        "customer_summary": _resolve_first(run_dir, ("customer_summary.yaml",)),
        "calibration_report_html": _resolve_first(
            run_dir, ("calibration_report.html",)
        ),
        "calibrated_tf": _resolve_first(run_dir, ("calibrated_tf.yaml",)),
        "extrinsics_dir": _resolve_first(run_dir, ("extrinsics",)),
        "metrics": _resolve_first(run_dir, ("metrics.yaml", "debug/metrics.yaml")),
        "acceptance_report": _resolve_first(
            run_dir,
            ("diagnostics/acceptance_report.yaml", "debug/acceptance_report.yaml"),
        ),
        "joint_result": _resolve_first(
            run_dir,
            ("joint_calibration_result.yaml", "debug/joint_calibration_result.yaml"),
        ),
        "imu2base_report": (
            imu2base_override.resolve()
            if imu2base_override is not None
            else _resolve_first(
                run_dir, ("imu2base_report.yaml", "debug/imu2base_report.yaml")
            )
        ),
        "debug_index": _resolve_first(run_dir, ("debug/debug_index.yaml",)),
    }
    docs = {
        name: _load_yaml(p)
        for name, p in paths.items()
        if p is not None and p.is_file() and p.suffix in {".yaml", ".yml"}
    }
    layout = (
        "review_bundle" if (run_dir / "debug/metrics.yaml").is_file() else "run_output"
    )

    metrics_doc = docs.get("metrics") or {}
    summary = metrics_doc.get("summary") or {}
    final_acc = metrics_doc.get("final_acceptance") or {}
    acc_doc = docs.get("acceptance_report") or final_acc
    joint_doc = docs.get("joint_result") or {}
    cs_doc = docs.get("customer_summary") or {}
    imu2base_doc = docs.get("imu2base_report") or {}
    tf_doc = docs.get("calibrated_tf") or {}

    gates_list = acc_doc.get("gates") if isinstance(acc_doc.get("gates"), list) else []
    gates: dict[str, dict[str, Any]] = {}
    for g in gates_list:
        if isinstance(g, dict) and g.get("name"):
            gates[str(g["name"])] = {
                "status": str(g.get("status", "unknown")).lower(),
                "severity": str(g.get("severity", "required")).lower(),
                "evidence": str(g.get("evidence", "")),
                "action": str(g.get("action", "")),
            }

    holdout = (
        _get_nested(metrics_doc, "fine_metrics", "holdout_validation")
        or joint_doc.get("holdout_validation")
        or {}
    )
    pillars = holdout.get("pillars") if isinstance(holdout, dict) else {}
    pillars = pillars if isinstance(pillars, dict) else {}
    spread = (
        summary.get("cross_segment_spread")
        or joint_doc.get("cross_segment_spread")
        or {}
    )

    loop_trans_m = _as_float(
        _get_nested(pillars, "l2l_cycle_consistency", "loop_translation_residual_m")
    )
    extracted_metrics: dict[str, float | None] = {
        "coverage_ratio": _as_float(summary.get("coverage_ratio_all_segments")),
        "dropped_scans": _as_float(summary.get("dropped_scans_count")),
        "healthy_l2l_edges": _as_float(summary.get("healthy_l2l_edges")),
        "segment_count": _as_float(summary.get("segment_count")),
        "sensor_a_rot_spread_deg": _as_float(spread.get("sensor_a_rot_spread_deg")),
        "sensor_a_trans_xy_spread_m": _as_float(
            spread.get("sensor_a_trans_xy_spread_m")
        ),
        "sensor_b_rot_spread_deg": _as_float(spread.get("sensor_b_rot_spread_deg")),
        "sensor_b_trans_xy_spread_m": _as_float(
            spread.get("sensor_b_trans_xy_spread_m")
        ),
        "p1_max_wall_gap_cm": _as_float(
            _get_nested(pillars, "static_dual_overlay", "max_abs_wall_gap_cm")
        ),
        "p2_common_mode_blur_ratio": _as_float(
            _get_nested(pillars, "turn_imu_submap", "common_mode_blur_inflation_ratio")
        ),
        "p3_loop_rot_deg": _as_float(
            _get_nested(pillars, "l2l_cycle_consistency", "loop_rotation_residual_deg")
        ),
        "p3_loop_trans_cm": loop_trans_m * 100.0 if loop_trans_m is not None else None,
        "p4_inter_lidar_normal_deg": _as_float(
            _get_nested(
                pillars, "gravity_ground_alignment", "inter_lidar_normal_median_deg"
            )
        ),
        "p4_tilt_bias_norm_deg": _as_float(
            _get_nested(
                pillars,
                "gravity_ground_alignment",
                "slope_cancelled_tilt_bias_norm_deg",
            )
        ),
        "p5_gyro_a_rmse_rad_s": _as_float(
            _get_nested(pillars, "three_curve_dynamics", "gyro_a_to_imu_rmse_rad_s")
        ),
        "p5_gyro_b_rmse_rad_s": _as_float(
            _get_nested(pillars, "three_curve_dynamics", "gyro_b_to_imu_rmse_rad_s")
        ),
        "p5_vel_gap_reduction_pct": _as_float(
            _get_nested(
                pillars, "three_curve_dynamics", "lever_arm_ab_vel_gap_reduction_pct"
            )
        ),
        "imu2base_lidar_z_spread_cm": _as_float(
            _get_nested(imu2base_doc, "checks", "lidar_z_spread_cm")
        ),
    }

    extrinsics: dict[str, dict[str, Any]] = {}
    for entry in tf_doc.get("extrinsics") or []:
        if not isinstance(entry, dict):
            continue
        child = str(entry.get("child_frame_id", ""))
        tr = entry.get("transform") or {}
        if child and isinstance(tr, dict):
            meta = entry.get("metrics") or {}
            extra = entry.get("metadata") or {}
            extrinsics[child] = {
                "parent_frame": str(
                    entry.get("header", {}).get(
                        "frame_id", tf_doc.get("base_frame", "")
                    )
                ),
                "translation": tr.get("translation") or {},
                "rotation": tr.get("rotation") or {},
                "time_offset_s": _as_float(
                    extra.get("time_offset_s") or meta.get("time_offset_s")
                ),
            }

    return {
        "run_dir": str(run_dir),
        "layout": layout,
        "paths": {k: str(v) if v is not None else None for k, v in paths.items()},
        "docs": docs,
        "customer_verdict": cs_doc.get("verdict"),
        "customer_release_ready": cs_doc.get("release_ready"),
        "metrics_release_ready": final_acc.get("release_ready"),
        "summary_release_ready": summary.get("release_ready"),
        "acceptance_status": acc_doc.get("status"),
        "joint_verdict": joint_doc.get("verdict"),
        "joint_verdict_scope": joint_doc.get("verdict_scope"),
        "solver_mode": joint_doc.get("solver_mode"),
        "selected_stage": summary.get("selected_stage")
        or joint_doc.get("selected_stage"),
        "holdout_verdict": (
            holdout.get("verdict") if isinstance(holdout, dict) else None
        ),
        "gates": gates,
        "metrics": extracted_metrics,
        "extrinsics": extrinsics,
        "imu2base_verdict": imu2base_doc.get("verdict") if imu2base_doc else None,
        "imu2base_gates": (
            imu2base_doc.get("gates")
            if isinstance(imu2base_doc.get("gates"), dict)
            else {}
        ),
    }


def _check_bundle_integrity(bundle: dict[str, Any]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    paths = bundle["paths"]
    for req in ("customer_summary", "calibrated_tf", "metrics"):
        if not paths.get(req):
            errors.append(f"missing_required_artifact:{req}")
    if not paths.get("calibration_report_html"):
        warnings.append("missing_optional_artifact:calibration_report_html")
    if not paths.get("extrinsics_dir"):
        errors.append("missing_required_artifact:extrinsics_dir")
    if not paths.get("acceptance_report"):
        warnings.append(
            "missing_artifact:acceptance_report.yaml "
            "(falling back to metrics.final_acceptance)"
        )

    cs_doc = bundle["docs"].get("customer_summary") or {}
    html_ref = cs_doc.get("customer_report_html")
    if isinstance(html_ref, str) and html_ref:
        ref_path = Path(html_ref)
        run_dir = Path(bundle["run_dir"])
        if not ref_path.is_file():
            warnings.append("stale_customer_report_html_path:target_missing")
        elif (
            run_dir not in ref_path.resolve().parents and ref_path.resolve() != run_dir
        ):
            warnings.append("relocated_bundle_html_path:points_outside_run_dir")

    cs_rr = bundle["customer_release_ready"]
    m_rr = bundle["metrics_release_ready"]
    s_rr = bundle["summary_release_ready"]
    rr_values = [v for v in (cs_rr, m_rr, s_rr) if v is not None]
    if len(set(rr_values)) > 1:
        errors.append(
            "logic_contradiction:release_ready_mismatch"
            f"(customer={cs_rr}, metrics={m_rr}, summary={s_rr})"
        )

    gates = bundle["gates"]
    req_problems = [
        name
        for name, g in gates.items()
        if g["severity"] == "required" and g["status"] in {"warning", "fail"}
    ]
    adv_problems = [
        name
        for name, g in gates.items()
        if g["severity"] == "advisory" and g["status"] in {"warning", "fail"}
    ]
    failures = [name for name, g in gates.items() if g["status"] == "fail"]

    if cs_rr is True:
        if bundle["customer_verdict"] != "accepted":
            errors.append(
                "logic_contradiction:release_ready_true_with_verdict="
                f"{bundle['customer_verdict']}"
            )
        if req_problems or failures:
            errors.append(
                "logic_contradiction:release_ready_true_with_gate_problems"
                f"(required={req_problems}, failed={failures})"
            )

    acc_doc = bundle["docs"].get("acceptance_report") or (
        bundle["docs"].get("metrics") or {}
    ).get("final_acceptance")
    if isinstance(acc_doc, dict) and isinstance(acc_doc.get("gate_counts"), dict):
        gc = acc_doc["gate_counts"]
        if gc.get("required_problem") is not None and int(
            gc["required_problem"]
        ) != len(req_problems):
            errors.append(
                "logic_contradiction:gate_counts.required_problem="
                f"{gc['required_problem']} != {len(req_problems)}"
            )
        if gc.get("advisory_problem") is not None and int(
            gc["advisory_problem"]
        ) != len(adv_problems):
            errors.append(
                "logic_contradiction:gate_counts.advisory_problem="
                f"{gc['advisory_problem']} != {len(adv_problems)}"
            )
        if gc.get("failure") is not None and int(gc["failure"]) != len(failures):
            errors.append(
                "logic_contradiction:gate_counts.failure="
                f"{gc['failure']} != {len(failures)}"
            )

    if (
        bundle["joint_verdict"] == "accepted"
        and bundle["joint_verdict_scope"] == "common_mode_excitation_only"
        and cs_rr is False
    ):
        warnings.append(
            "scoped_joint_verdict:joint_calibration_result.verdict=accepted covers "
            "common_mode_excitation_only, not overall release"
        )

    for gname, g in gates.items():
        if g["status"] == "fail":
            warnings.append(f"gate_fail:{gname}")
        elif g["status"] == "warning":
            warnings.append(f"gate_warning:{gname} ({g['severity']})")

    if bundle["imu2base_verdict"] and bundle["imu2base_verdict"] not in {
        "pass",
        "accepted",
    }:
        warnings.append(f"imu2base_verdict:{bundle['imu2base_verdict']}")
    for k, g in (bundle["imu2base_gates"] or {}).items():
        if isinstance(g, dict) and str(g.get("status", "")).upper() in {"WARN", "FAIL"}:
            warnings.append(
                f"imu2base_gate_{str(g['status']).lower()}:{k}={g.get('value')}"
            )

    return errors, warnings


def _compare_metric(
    name: str,
    base_val: float | None,
    cand_val: float | None,
    *,
    direction: str,
    max_regression: float,
    absolute_limit: float | None = None,
) -> dict[str, Any]:
    delta = (
        (cand_val - base_val)
        if (base_val is not None and cand_val is not None)
        else None
    )
    status = "unchanged"
    note = ""
    if cand_val is None:
        status = "missing" if base_val is not None else "unavailable"
    elif base_val is None:
        status = "new"
    elif direction == "lower":
        if delta > max_regression:
            status = "regression"
            note = f"increased by {delta:.4f} (> {max_regression:.4f})"
        elif delta < -max_regression:
            status = "improved"
            note = f"decreased by {-delta:.4f}"
    elif direction == "higher":
        if delta < -max_regression:
            status = "regression"
            note = f"dropped by {-delta:.4f} (> {max_regression:.4f})"
        elif delta > max_regression:
            status = "improved"
            note = f"increased by {delta:.4f}"

    if cand_val is not None and absolute_limit is not None:
        if direction == "higher" and cand_val < absolute_limit:
            status = "regression"
            note = (note + "; " if note else "") + f"below floor {absolute_limit:.4f}"
        elif direction == "lower" and cand_val > absolute_limit:
            status = "regression"
            note = (note + "; " if note else "") + f"above cap {absolute_limit:.4f}"

    return {
        "metric": name,
        "direction": direction,
        "baseline": round(base_val, 6) if base_val is not None else None,
        "candidate": round(cand_val, 6) if cand_val is not None else None,
        "delta": round(delta, 6) if delta is not None else None,
        "status": status,
        "note": note,
    }


def _build_recommendations(
    errors: list[str],
    warnings: list[str],
    regressions: list[str],
    cand: dict[str, Any],
) -> list[str]:
    recs: list[str] = []
    if errors:
        recs.append(
            "Fix missing artifacts or internal acceptance-logic contradictions "
            "before trusting or promoting any run."
        )
    if regressions:
        recs.append(
            "Investigate each regression against the frozen input/config/executable "
            "identity before merging or accepting the change."
        )
    gates = cand["gates"]
    if gates.get("cross_segment_consistency", {}).get("status") in {"warning", "fail"}:
        recs.append(
            "Inspect per-segment spread in diagnostics/segment_ledger.csv and "
            "review_figures/*cross_segment_consistency.png; check AHRS/gravity "
            "alignment, timing provenance, and identical-input frontend repeatability."
        )
    if gates.get("z_cm_observability", {}).get("status") == "warning":
        recs.append(
            "Vertical offset T_LI.z is planar-nullspace/prior-anchored on flat roads; "
            "pass a surveyed --imu-height-m / --z-cm-prior-m or add sloped/vertical "
            "excitation."
        )
    if gates.get("l2l_coupling_health", {}).get("status") in {"warning", "fail"} or (
        cand["metrics"].get("healthy_l2l_edges") is not None
        and cand["metrics"]["healthy_l2l_edges"] < 6
    ):
        recs.append(
            "Collect additional multi-angle static shared-FoV structural windows to "
            "raise healthy L2L edge support and tighten wall-gap residuals."
        )
    if cand["imu2base_verdict"] and cand["imu2base_verdict"] not in {
        "pass",
        "accepted",
    }:
        recs.append(
            "Review imu2base_report.yaml: verify corner LiDAR z-coplanarity and "
            "enable skipped cross-checks (ground-vs-gravity, GNSS heading/COG, "
            "straight-motion vs rectangle) when data supports them."
        )
    if any(w.startswith("relocated_bundle_html_path") for w in warnings):
        recs.append(
            "Rewrite or regenerate customer_summary.yaml when archiving a review "
            "bundle so customer_report_html stays relative to the bundle directory."
        )
    if not recs:
        recs.append(
            "No regressions or contract contradictions detected; "
            "continue monitoring daily runs."
        )
    return recs


def compare_runs(
    candidate_dir: Path,
    baseline_dir: Path | None = None,
    *,
    thresholds: RegressionThresholds = RegressionThresholds(),
    candidate_imu2base: Path | None = None,
    baseline_imu2base: Path | None = None,
) -> dict[str, Any]:
    cand = _extract_bundle(candidate_dir, imu2base_override=candidate_imu2base)
    errors, warnings = _check_bundle_integrity(cand)
    regressions: list[str] = []
    improvements: list[str] = []
    gate_deltas: list[dict[str, Any]] = []
    metric_deltas: list[dict[str, Any]] = []
    extrinsic_drifts: list[dict[str, Any]] = []
    base: dict[str, Any] | None = None

    if baseline_dir is not None:
        base = _extract_bundle(baseline_dir, imu2base_override=baseline_imu2base)
        base_errors, _ = _check_bundle_integrity(base)
        if base_errors:
            errors.extend([f"baseline:{e}" for e in base_errors])

        # Gate status transitions
        all_gate_names = sorted(set(base["gates"]) | set(cand["gates"]))
        for gname in all_gate_names:
            bg = base["gates"].get(gname)
            cg = cand["gates"].get(gname)
            b_status = bg["status"] if bg else "absent"
            c_status = cg["status"] if cg else "absent"
            sev = (cg or bg or {}).get("severity", "required")
            change = "unchanged"
            if bg and not cg:
                change = "regression"
                regressions.append(f"gate_removed:{gname}")
            elif not bg and cg:
                change = "new"
            elif b_status in GATE_RANK and c_status in GATE_RANK:
                if GATE_RANK[c_status] > GATE_RANK[b_status]:
                    if c_status == "fail" or sev == "required":
                        change = "regression"
                        regressions.append(
                            f"gate_regression:{gname} ({b_status}->{c_status})"
                        )
                    else:
                        change = "warning"
                        warnings.append(
                            f"advisory_gate_regression:{gname} ({b_status}->{c_status})"
                        )
                elif GATE_RANK[c_status] < GATE_RANK[b_status]:
                    change = "improved"
                    improvements.append(
                        f"gate_improved:{gname} ({b_status}->{c_status})"
                    )
            gate_deltas.append(
                {
                    "gate": gname,
                    "severity": sev,
                    "baseline": b_status,
                    "candidate": c_status,
                    "change": change,
                }
            )

        # Release-ready downgrade check
        if (
            base["customer_release_ready"] is True
            and cand["customer_release_ready"] is not True
        ):
            regressions.append("release_ready_downgraded:true->false")

        # Holdout verdict downgrade check
        hv_rank = {"accepted": 0, "review_only": 1, "inconclusive": 2, "rejected": 3}
        bhv = base.get("holdout_verdict")
        chv = cand.get("holdout_verdict")
        if bhv in hv_rank and chv in hv_rank and hv_rank[chv] > hv_rank[bhv]:
            regressions.append(f"holdout_verdict_regression:{bhv}->{chv}")
        elif bhv == "accepted" and chv is None:
            regressions.append("holdout_verdict_missing_in_candidate")

        # Metric comparisons
        specs = [
            (
                "coverage_ratio",
                "higher",
                thresholds.max_coverage_drop,
                thresholds.min_coverage_ratio,
            ),
            (
                "dropped_scans",
                "lower",
                float(thresholds.max_dropped_scans_increase),
                None,
            ),
            (
                "healthy_l2l_edges",
                "higher",
                float(thresholds.max_healthy_l2l_drop),
                None,
            ),
            (
                "sensor_a_rot_spread_deg",
                "lower",
                thresholds.max_rot_spread_delta_deg,
                None,
            ),
            (
                "sensor_a_trans_xy_spread_m",
                "lower",
                thresholds.max_trans_xy_spread_delta_m,
                None,
            ),
            (
                "sensor_b_rot_spread_deg",
                "lower",
                thresholds.max_rot_spread_delta_deg,
                None,
            ),
            (
                "sensor_b_trans_xy_spread_m",
                "lower",
                thresholds.max_trans_xy_spread_delta_m,
                None,
            ),
            ("p1_max_wall_gap_cm", "lower", thresholds.max_wall_gap_delta_cm, None),
            (
                "p2_common_mode_blur_ratio",
                "higher",
                thresholds.max_blur_ratio_drop,
                thresholds.min_blur_ratio,
            ),
            ("p3_loop_rot_deg", "lower", thresholds.max_loop_rot_delta_deg, None),
            ("p3_loop_trans_cm", "lower", thresholds.max_loop_trans_delta_cm, None),
            (
                "p4_inter_lidar_normal_deg",
                "lower",
                thresholds.max_normal_delta_deg,
                None,
            ),
            (
                "p4_tilt_bias_norm_deg",
                "lower",
                thresholds.max_tilt_bias_delta_deg,
                None,
            ),
            (
                "p5_gyro_a_rmse_rad_s",
                "lower",
                thresholds.max_gyro_rmse_delta_rad_s,
                None,
            ),
            (
                "p5_gyro_b_rmse_rad_s",
                "lower",
                thresholds.max_gyro_rmse_delta_rad_s,
                None,
            ),
            (
                "p5_vel_gap_reduction_pct",
                "higher",
                thresholds.max_vel_gap_reduction_drop_pct,
                None,
            ),
            (
                "imu2base_lidar_z_spread_cm",
                "lower",
                thresholds.max_z_spread_delta_cm,
                None,
            ),
        ]
        for key, direction, max_reg, abs_lim in specs:
            comp = _compare_metric(
                key,
                base["metrics"].get(key),
                cand["metrics"].get(key),
                direction=direction,
                max_regression=max_reg,
                absolute_limit=abs_lim,
            )
            metric_deltas.append(comp)
            if comp["status"] == "regression":
                regressions.append(f"metric_regression:{key} ({comp['note']})")
            elif comp["status"] == "improved":
                improvements.append(f"metric_improved:{key} ({comp['note']})")

        # Informational extrinsic drift (gated only if explicit thresholds are passed)
        for child in sorted(set(base["extrinsics"]) & set(cand["extrinsics"])):
            be = base["extrinsics"][child]
            ce = cand["extrinsics"][child]
            rot_deg = _quat_angle_deg(be["rotation"], ce["rotation"])
            trans_m = _vec_diff_norm(be["translation"], ce["translation"])
            tau_ms = (
                (ce["time_offset_s"] - be["time_offset_s"]) * 1000.0
                if (be["time_offset_s"] is not None and ce["time_offset_s"] is not None)
                else None
            )
            drift_status = "info"
            if (
                thresholds.max_extrinsic_rot_drift_deg is not None
                and rot_deg is not None
            ):
                if rot_deg > thresholds.max_extrinsic_rot_drift_deg:
                    drift_status = "regression"
                    regressions.append(f"extrinsic_rot_drift:{child}={rot_deg:.4f}deg")
            if (
                thresholds.max_extrinsic_trans_drift_m is not None
                and trans_m is not None
            ):
                if trans_m > thresholds.max_extrinsic_trans_drift_m:
                    drift_status = "regression"
                    regressions.append(f"extrinsic_trans_drift:{child}={trans_m:.4f}m")
            if thresholds.max_tau_drift_ms is not None and tau_ms is not None:
                if abs(tau_ms) > thresholds.max_tau_drift_ms:
                    drift_status = "regression"
                    regressions.append(f"extrinsic_tau_drift:{child}={tau_ms:.3f}ms")
            extrinsic_drifts.append(
                {
                    "child_frame": child,
                    "rotation_drift_deg": (
                        round(rot_deg, 5) if rot_deg is not None else None
                    ),
                    "translation_drift_m": (
                        round(trans_m, 5) if trans_m is not None else None
                    ),
                    "time_offset_delta_ms": (
                        round(tau_ms, 4) if tau_ms is not None else None
                    ),
                    "status": drift_status,
                }
            )

    if errors:
        status = "error"
    elif regressions:
        status = "regression"
    elif warnings:
        status = "pass_with_warnings"
    else:
        status = "pass"

    recommendations = _build_recommendations(errors, warnings, regressions, cand)

    return {
        "schema_version": 1,
        "status": status,
        "candidate": {
            "layout": cand["layout"],
            "solver_mode": cand["solver_mode"],
            "selected_stage": cand["selected_stage"],
            "customer_verdict": cand["customer_verdict"],
            "release_ready": cand["customer_release_ready"],
            "holdout_verdict": cand["holdout_verdict"],
            "joint_verdict": cand["joint_verdict"],
            "joint_verdict_scope": cand["joint_verdict_scope"],
            "imu2base_verdict": cand["imu2base_verdict"],
        },
        "baseline": (
            {
                "layout": base["layout"],
                "solver_mode": base["solver_mode"],
                "selected_stage": base["selected_stage"],
                "customer_verdict": base["customer_verdict"],
                "release_ready": base["customer_release_ready"],
                "holdout_verdict": base["holdout_verdict"],
            }
            if base is not None
            else None
        ),
        "errors": errors,
        "regressions": regressions,
        "warnings": warnings,
        "improvements": improvements,
        "gate_deltas": gate_deltas,
        "metric_deltas": metric_deltas,
        "extrinsic_drifts": extrinsic_drifts,
        "recommendations": recommendations,
    }


def render_markdown_summary(report: dict[str, Any]) -> str:
    cand = report["candidate"]
    lines = [
        "# Calibration Regression Summary",
        "",
        f"- **Status:** `{report['status']}`",
        f"- **Candidate verdict:** `{cand['customer_verdict']}` "
        f"(`release_ready: {cand['release_ready']}`)",
        f"- **Holdout verdict:** `{cand['holdout_verdict']}`",
        f"- **Stage / solver:** `{cand['selected_stage']}` / `{cand['solver_mode']}`",
        "",
    ]
    if report["errors"]:
        lines += ["## Errors", ""] + [f"- {e}" for e in report["errors"]] + [""]
    if report["regressions"]:
        lines += (
            ["## Regressions", ""] + [f"- {r}" for r in report["regressions"]] + [""]
        )
    if report["warnings"]:
        lines += ["## Warnings", ""] + [f"- {w}" for w in report["warnings"]] + [""]
    if report["improvements"]:
        lines += (
            ["## Improvements", ""] + [f"- {i}" for i in report["improvements"]] + [""]
        )
    if report["metric_deltas"]:
        lines += [
            "## Metric Comparison",
            "",
            "| Metric | Baseline | Candidate | Delta | Status |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
        for row in report["metric_deltas"]:
            if row["status"] == "unavailable":
                continue
            lines.append(
                f"| `{row['metric']}` | {row['baseline']} | {row['candidate']} | "
                f"{row['delta']} | `{row['status']}` |"
            )
        lines.append("")
    if report["extrinsic_drifts"]:
        lines += [
            "## Extrinsic Drift (Informational)",
            "",
            "| Frame | Rot (deg) | Trans (m) | Tau delta (ms) | Status |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
        for row in report["extrinsic_drifts"]:
            lines.append(
                f"| `{row['child_frame']}` | {row['rotation_drift_deg']} | "
                f"{row['translation_drift_m']} | {row['time_offset_delta_ms']} | "
                f"`{row['status']}` |"
            )
        lines.append("")
    lines += (
        ["## Recommendations", ""]
        + [f"- {r}" for r in report["recommendations"]]
        + [""]
    )
    return "\n".join(lines)


def exit_code_for_status(status: str, *, fail_on_warning: bool = False) -> int:
    if status == "error":
        return EXIT_ERROR
    if status == "regression":
        return EXIT_REGRESSION
    if status == "pass_with_warnings" and fail_on_warning:
        return EXIT_WARNING_STRICT
    return EXIT_OK


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Audit a calibration output bundle and compare it against a baseline."
        )
    )
    p.add_argument(
        "--candidate",
        type=Path,
        required=True,
        help="Candidate run or review directory.",
    )
    p.add_argument(
        "--baseline", type=Path, help="Optional baseline run or review directory."
    )
    p.add_argument(
        "--candidate-imu2base",
        type=Path,
        help="Optional imu2base_report.yaml for candidate.",
    )
    p.add_argument(
        "--baseline-imu2base",
        type=Path,
        help="Optional imu2base_report.yaml for baseline.",
    )
    p.add_argument(
        "--output", type=Path, help="Write structured YAML report to this path."
    )
    p.add_argument(
        "--markdown-output", type=Path, help="Write Markdown summary to this path."
    )
    p.add_argument(
        "--fail-on-warning", action="store_true", help="Exit 1 when warnings remain."
    )
    p.add_argument("--max-extrinsic-rot-drift-deg", type=float)
    p.add_argument("--max-extrinsic-trans-drift-m", type=float)
    p.add_argument("--max-tau-drift-ms", type=float)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    thresholds = RegressionThresholds(
        max_extrinsic_rot_drift_deg=args.max_extrinsic_rot_drift_deg,
        max_extrinsic_trans_drift_m=args.max_extrinsic_trans_drift_m,
        max_tau_drift_ms=args.max_tau_drift_ms,
    )
    report = compare_runs(
        args.candidate,
        args.baseline,
        thresholds=thresholds,
        candidate_imu2base=args.candidate_imu2base,
        baseline_imu2base=args.baseline_imu2base,
    )
    yaml_text = yaml.safe_dump(report, sort_keys=False, allow_unicode=True)
    md_text = render_markdown_summary(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(yaml_text, encoding="utf-8")
    if args.markdown_output is not None:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(md_text, encoding="utf-8")
    print(md_text)
    return exit_code_for_status(report["status"], fail_on_warning=args.fail_on_warning)


if __name__ == "__main__":
    sys.exit(main())
