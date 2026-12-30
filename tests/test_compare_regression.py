"""Unit tests for the calibration regression comparator."""

from __future__ import annotations

from pathlib import Path

import yaml

from tools.lidar2imu.compare_regression import (
    EXIT_ERROR,
    EXIT_OK,
    EXIT_REGRESSION,
    EXIT_WARNING_STRICT,
    compare_runs,
    exit_code_for_status,
)


def _write_bundle(
    root: Path,
    *,
    review_layout: bool = False,
    release_ready: bool = False,
    verdict: str = "review_required",
    cross_status: str = "warning",
    holdout_verdict: str = "accepted",
    wall_gap_cm: float = 5.0,
    blur_ratio: float = 1.30,
    loop_rot_deg: float = 0.32,
    loop_trans_m: float = 0.039,
    healthy_edges: int = 4,
    rot_spread_a: float = 2.7,
    summary_release_ready: bool | None = None,
    joint_verdict: str = "accepted",
    imu2base_verdict: str | None = None,
    z_spread_cm: float | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "extrinsics").mkdir(exist_ok=True)
    (root / "calibration_report.html").write_text("<html></html>", encoding="utf-8")

    gates = [
        {
            "name": "data_coverage_and_retention",
            "status": "pass",
            "severity": "required",
            "evidence": "",
            "action": "",
        },
        {
            "name": "l2l_coupling_health",
            "status": "pass",
            "severity": "required",
            "evidence": "",
            "action": "",
        },
        {
            "name": "common_mode_excitation",
            "status": "pass",
            "severity": "required",
            "evidence": "",
            "action": "",
        },
        {
            "name": "z_cm_observability",
            "status": "warning",
            "severity": "advisory",
            "evidence": "",
            "action": "",
        },
        {
            "name": "cross_segment_consistency",
            "status": cross_status,
            "severity": "required",
            "evidence": "",
            "action": "",
        },
        {
            "name": "independent_holdout",
            "status": "pass" if holdout_verdict == "accepted" else "warning",
            "severity": "required",
            "evidence": "",
            "action": "",
        },
    ]
    req_prob = sum(
        1
        for g in gates
        if g["severity"] == "required" and g["status"] in {"warning", "fail"}
    )
    adv_prob = sum(
        1
        for g in gates
        if g["severity"] == "advisory" and g["status"] in {"warning", "fail"}
    )
    fail_cnt = sum(1 for g in gates if g["status"] == "fail")

    acceptance = {
        "module": "lidar2imu_joint_dual_calib",
        "status": (
            "fail" if fail_cnt else ("warning" if (req_prob or adv_prob) else "pass")
        ),
        "release_ready": release_ready,
        "gate_counts": {
            "total": len(gates),
            "required_problem": req_prob,
            "advisory_problem": adv_prob,
            "failure": fail_cnt,
        },
        "gates": gates,
    }
    holdout = {
        "verdict": holdout_verdict,
        "pillars": {
            "static_dual_overlay": {"max_abs_wall_gap_cm": wall_gap_cm},
            "turn_imu_submap": {"common_mode_blur_inflation_ratio": blur_ratio},
            "l2l_cycle_consistency": {
                "loop_rotation_residual_deg": loop_rot_deg,
                "loop_translation_residual_m": loop_trans_m,
            },
            "gravity_ground_alignment": {
                "inter_lidar_normal_median_deg": 0.25,
                "slope_cancelled_tilt_bias_norm_deg": 0.59,
            },
            "three_curve_dynamics": {
                "gyro_a_to_imu_rmse_rad_s": 0.013,
                "gyro_b_to_imu_rmse_rad_s": 0.012,
                "lever_arm_ab_vel_gap_reduction_pct": 95.0,
            },
        },
    }
    metrics = {
        "schema_version": 1,
        "summary": {
            "selected_stage": "preint_joint",
            "segment_count": 5,
            "healthy_l2l_edges": healthy_edges,
            "coverage_ratio_all_segments": 1.0,
            "dropped_scans_count": 0,
            "cross_segment_spread": {
                "sensor_a_rot_spread_deg": rot_spread_a,
                "sensor_a_trans_xy_spread_m": 0.80,
                "sensor_b_rot_spread_deg": 3.70,
                "sensor_b_trans_xy_spread_m": 0.70,
            },
            "holdout_verdict": holdout_verdict,
            "release_ready": (
                release_ready
                if summary_release_ready is None
                else summary_release_ready
            ),
        },
        "fine_metrics": {"holdout_validation": holdout},
        "final_acceptance": acceptance,
    }
    joint = {
        "solver_mode": "preint",
        "selected_stage": "preint_joint",
        "verdict": joint_verdict,
        "verdict_scope": "common_mode_excitation_only",
        "holdout_validation": holdout,
    }
    cs = {
        "verdict": verdict,
        "release_ready": release_ready,
        "customer_report_html": str((root / "calibration_report.html").resolve()),
    }
    tf = {
        "base_frame": "imu",
        "extrinsics": [
            {
                "header": {"frame_id": "imu"},
                "child_frame_id": "left_front",
                "transform": {
                    "translation": {"x": 0.0, "y": 1.0, "z": 0.2},
                    "rotation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                },
                "metadata": {"time_offset_s": -0.02},
            }
        ],
    }

    (root / "customer_summary.yaml").write_text(yaml.safe_dump(cs), encoding="utf-8")
    (root / "calibrated_tf.yaml").write_text(yaml.safe_dump(tf), encoding="utf-8")
    target_dir = (root / "debug") if review_layout else root
    acc_dir = (root / "debug") if review_layout else (root / "diagnostics")
    target_dir.mkdir(exist_ok=True)
    acc_dir.mkdir(exist_ok=True)
    (target_dir / "metrics.yaml").write_text(yaml.safe_dump(metrics), encoding="utf-8")
    (target_dir / "joint_calibration_result.yaml").write_text(
        yaml.safe_dump(joint), encoding="utf-8"
    )
    (acc_dir / "acceptance_report.yaml").write_text(
        yaml.safe_dump(acceptance), encoding="utf-8"
    )
    if imu2base_verdict is not None:
        imu2base = {
            "verdict": imu2base_verdict,
            "checks": {"lidar_z_spread_cm": z_spread_cm},
            "gates": {
                "lidar_z_coplanarity_cm": {
                    "status": "WARN" if (z_spread_cm or 0.0) > 5.0 else "PASS",
                    "value": z_spread_cm,
                }
            },
        }
        (target_dir / "imu2base_report.yaml").write_text(
            yaml.safe_dump(imu2base), encoding="utf-8"
        )
    return root


def test_identical_cross_layout_passes_with_warnings(tmp_path: Path) -> None:
    base = _write_bundle(
        tmp_path / "base",
        review_layout=True,
        imu2base_verdict="needs_attention",
        z_spread_cm=5.09,
    )
    cand = _write_bundle(
        tmp_path / "cand",
        review_layout=False,
        imu2base_verdict="needs_attention",
        z_spread_cm=5.09,
    )
    report = compare_runs(cand, base)
    assert report["status"] == "pass_with_warnings"
    assert report["regressions"] == []
    assert report["errors"] == []
    assert exit_code_for_status(report["status"]) == EXIT_OK
    assert (
        exit_code_for_status(report["status"], fail_on_warning=True)
        == EXIT_WARNING_STRICT
    )
    # Scoped joint verdict must not be mistaken for overall release acceptance.
    assert report["candidate"]["release_ready"] is False
    assert any("scoped_joint_verdict" in w for w in report["warnings"])


def test_detects_gate_and_metric_regression(tmp_path: Path) -> None:
    base = _write_bundle(
        tmp_path / "base", cross_status="pass", wall_gap_cm=4.5, healthy_edges=6
    )
    cand = _write_bundle(
        tmp_path / "cand",
        cross_status="warning",
        wall_gap_cm=7.2,
        blur_ratio=1.05,
        loop_trans_m=0.09,
        healthy_edges=3,
    )
    report = compare_runs(cand, base)
    assert report["status"] == "regression"
    assert exit_code_for_status(report["status"]) == EXIT_REGRESSION
    joined = "\n".join(report["regressions"])
    assert "gate_regression:cross_segment_consistency" in joined
    assert "p1_max_wall_gap_cm" in joined
    assert "p2_common_mode_blur_ratio" in joined
    assert "p3_loop_trans_cm" in joined
    assert "healthy_l2l_edges" in joined


def test_detects_logic_contradictions(tmp_path: Path) -> None:
    cand = _write_bundle(
        tmp_path / "cand",
        release_ready=True,
        verdict="accepted",
        cross_status="warning",
        summary_release_ready=False,
    )
    report = compare_runs(cand)
    assert report["status"] == "error"
    assert exit_code_for_status(report["status"]) == EXIT_ERROR
    joined = "\n".join(report["errors"])
    assert "release_ready_mismatch" in joined
    assert "release_ready_true_with_gate_problems" in joined


def test_missing_required_files_errors(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    report = compare_runs(empty)
    assert report["status"] == "error"
    assert any("missing_required_artifact:metrics" in e for e in report["errors"])
