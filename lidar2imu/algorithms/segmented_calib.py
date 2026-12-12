"""Segmented LiDAR-to-IMU calibration and independent validation workflows.

The module contains the shared-paradigm GRIL/preintegration pipeline and the
multi-segment kinematic/static-anchor pipeline. Both retain independent
holdout, repeatability, and observability evaluation.
"""

from __future__ import annotations

import html
import math
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from common.evaluation import write_table_csv
from lidar2imu.algorithms.gril.config import load_algorithm_config
from lidar2imu.algorithms.gril.full_runner import NativeFullRunConfig, run_full_native
from lidar2imu.algorithms.gril.native_runner import write_native_config
from lidar2imu.algorithms.preint_calib import (
    PreintCalibConfig,
    evaluate_preint_holdout,
    solve_preint_multi_segment,
    write_preint_result_txt,
)
from lidar2imu.evaluation.frontend_trace import summarize_frontend_data_accounting
from lidar2imu.evaluation.paradigm import write_lidar2imu_paradigm_outputs
from lidar2imu.evaluation.quality_gates import (
    _project_so3,
    _rotation_error_deg,
    evaluate_holdout_trace,
    evaluate_run_quality_gates,
    parse_detailed_gril_result,
)
from lidar2imu.evaluation.visual_diagnostics import (
    evaluate_single_gravity_and_dynamics,
    evaluate_single_turn_imu_submap,
    render_single_visual_paradigm,
)
from lidar2imu.segmentation import SegmentScreeningConfig, prepare_segmented_inputs


@dataclass(frozen=True)
class SegmentedCalibConfig:
    gril_config: Path
    full_frontend_executable: Path
    multi_batch_executable: Path
    batch_executable: Path | None = None
    core_record_ingress: Path | None = None
    input_type: str = "record"
    lidar_topic: str = "/apollo/sensor/hesai/main_front/PointCloud2"
    imu_topic: str = "/apollo/sensor/gnss/imu"
    scan_lines: int = 40
    screening: SegmentScreeningConfig = SegmentScreeningConfig()
    # Native frontend stabilization & runtime controls (opt-in; golden defaults preserved)
    gap_policy: str = "golden"
    forward_gap_s: float | None = None
    configured_time_lag_s: float = 0.0
    ikd_rebuild: str = "sync"
    cut_mode: str = "equal_count"
    min_cut_points: int = 0
    cut_frame_num: int | None = None
    odom_ground_mode: str = "golden"
    min_effective_features: int = 0
    ahrs_imu_hz: int = 200
    ahrs_dt_mode: str = "package_reset"
    motion_start_min_speed_mps: float = 0.0
    motion_start_min_omega_rad_s: float = 0.0
    min_accum_duration_s: float = 0.0
    max_accum_duration_s: float = 0.0
    eof_policy: str = "fail"
    cleanup_native_input: bool = True
    # Optional batch solver / model overrides (applied only to derived effective YAML)
    imu_sensor_height: float | None = None
    normalize_butterworth_gain: bool | None = None
    world_frame_gravity_in_acc_cost: bool | None = None
    ground_plane_imu_to_ground: bool | None = None
    use_imu_angular_in_acc_cost: bool | None = None
    skip_secondary_acc_norm: bool | None = None
    acc_bias_bound_m_s2: float | None = None
    max_xcorr_lag_s: float | None = None
    max_time_lag_2_s: float | None = None
    share_time_offset: bool = True
    solver_mode: str = (
        "preint"  # "preint" (unified windowed SE(3) preintegration) or "gril"
    )
    reuse_frontend_runs_dir: Path | None = None


def _write_effective_gril_config(cfg: SegmentedCalibConfig, output_path: Path) -> Path:
    raw = yaml.safe_load(Path(cfg.gril_config).read_text())
    load_algorithm_config(cfg.gril_config)
    cal = dict(raw["calibration"])
    overrides = {
        "imu_sensor_height": cfg.imu_sensor_height,
        "normalize_butterworth_gain": cfg.normalize_butterworth_gain,
        "world_frame_gravity_in_acc_cost": cfg.world_frame_gravity_in_acc_cost,
        "ground_plane_imu_to_ground": cfg.ground_plane_imu_to_ground,
        "use_imu_angular_in_acc_cost": cfg.use_imu_angular_in_acc_cost,
        "skip_secondary_acc_norm": cfg.skip_secondary_acc_norm,
        "acc_bias_bound_m_s2": cfg.acc_bias_bound_m_s2,
        "max_xcorr_lag_s": cfg.max_xcorr_lag_s,
        "max_time_lag_2_s": cfg.max_time_lag_2_s,
    }
    for key, val in overrides.items():
        if val is not None:
            cal[key] = val
    raw["calibration"] = cal
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return output_path


def _run_segment_gril(
    seg: dict[str, Any],
    *,
    role: str,
    effective_yaml: Path,
    cfg: SegmentedCalibConfig,
    output_dir: Path,
    segment_id_override: str | None = None,
) -> dict[str, Any]:
    seg_id = segment_id_override or seg["segment_id"]
    dataset_manifest = Path(seg["dataset_manifest"])
    seg_root = output_dir / "runs" / role / seg_id
    run_dir = seg_root / "gril_run"
    screening = seg["screening"]

    row: dict[str, Any] = {
        "segment_id": seg_id,
        "role": role,
        "source": seg["source_label"],
        "dataset_manifest": str(dataset_manifest.resolve()),
        "raw_scans": screening["scan_count"],
        "retained_scans": screening["scan_count"],
        "dropped_scans": 0,
        "duration_s": screening["duration_s"],
        "left_turn_yaw_deg": screening["left_turn_yaw_deg"],
        "right_turn_yaw_deg": screening["right_turn_yaw_deg"],
        "max_abs_wz_rad_s": screening["max_abs_wz_rad_s"],
        "acc_xy_std_m_s2": screening["acc_xy_std_m_s2"],
        "imu_disp_minus_meas_med_ms": screening.get("imu_disp_minus_meas_med_ms", 0.0),
        "imu_disp_minus_meas_span_ms": screening.get(
            "imu_disp_minus_meas_span_ms", 0.0
        ),
        "eligible": bool(screening["eligible"]),
        "skip_reasons": list(screening["skip_reasons"]),
        "gril_status": "skipped_screening",
        "included_in_joint": False,
        "batch_trace_path": None,
        "result_path": None,
        "quality_gates_path": None,
        "single_rotation_xyz_deg": None,
        "single_translation_LI_m": None,
        "single_time_offset_s": None,
        "pre_motion_start_discarded_s": 0.0,
        "early_stop_truncated_s": 0.0,
        "ahrs_zeroed_cross_package_duration_s": 0.0,
        "batch_lidar_states": 0,
        "acc_bias_saturated_axes": [],
        "gate_state": "not_run",
        "gate_hard_failures": [],
    }

    if not screening["eligible"]:
        return row

    reused_dir = None
    if cfg.reuse_frontend_runs_dir is not None:
        cand = Path(cfg.reuse_frontend_runs_dir) / "runs" / role / seg_id / "gril_run"
        if (cand / "GRIL_batch_trace_v1.txt").is_file() and (
            cand / "GRIL_full_frontend_trace_v1.txt"
        ).is_file():
            reused_dir = cand

    if reused_dir is not None:
        source_run_dir = reused_dir
        row["gril_status"] = "completed"
    else:
        source_run_dir = run_dir
        run_cfg = NativeFullRunConfig(
            dataset=dataset_manifest,
            gril_config=effective_yaml,
            executable=cfg.full_frontend_executable,
            output_dir=run_dir,
            batch_executable=cfg.batch_executable,
            gap_policy=cfg.gap_policy,
            forward_gap_s=cfg.forward_gap_s,
            configured_time_lag_s=cfg.configured_time_lag_s,
            ikd_rebuild=cfg.ikd_rebuild,
            cut_mode=cfg.cut_mode,
            min_cut_points=cfg.min_cut_points,
            cut_frame_num=cfg.cut_frame_num,
            odom_ground_mode=cfg.odom_ground_mode,
            min_effective_features=cfg.min_effective_features,
            ahrs_imu_hz=cfg.ahrs_imu_hz,
            ahrs_dt_mode=cfg.ahrs_dt_mode,
            motion_start_min_speed_mps=cfg.motion_start_min_speed_mps,
            motion_start_min_omega_rad_s=cfg.motion_start_min_omega_rad_s,
            min_accum_duration_s=cfg.min_accum_duration_s,
            max_accum_duration_s=cfg.max_accum_duration_s,
            eof_policy=cfg.eof_policy,
            cleanup_native_input=cfg.cleanup_native_input,
        )
        try:
            run_full_native(run_cfg)
            row["gril_status"] = "completed"
        except subprocess.CalledProcessError:
            acct = summarize_frontend_data_accounting(
                run_dir, dataset_manifest=dataset_manifest
            )
            row.update(acct)
            row["gril_status"] = (
                "no_result_insufficient_data"
                if acct.get("insufficient_data_eof")
                else "failed_frontend"
            )
            row["gate_state"] = "failed"
            return row

    acct = summarize_frontend_data_accounting(
        source_run_dir, dataset_manifest=dataset_manifest
    )
    row.update(acct)

    batch_trace = source_run_dir / "GRIL_batch_trace_v1.txt"
    run_dir.mkdir(parents=True, exist_ok=True)
    single_res_path = run_dir / "GRIL_Calib_result.txt"
    single_report_path = run_dir / "single_batch_report.yaml"
    if cfg.solver_mode == "preint":
        preint_cfg = PreintCalibConfig(
            share_time_offset=True,
            max_acc_bias_m_s2=cfg.acc_bias_bound_m_s2 or 0.12,
        )
        single_report = solve_preint_multi_segment([batch_trace], preint_cfg)
        single_report_path.write_text(yaml.safe_dump(single_report, sort_keys=False))
        write_preint_result_txt(single_report, single_res_path)
    else:
        native_conf = run_dir / "gril_native.conf"
        write_native_config(effective_yaml, native_conf)
        subprocess.run(
            [
                str(cfg.multi_batch_executable.resolve()),
                "--trace",
                str(batch_trace.resolve()),
                "--config",
                str(native_conf.resolve()),
                "--output",
                str(single_res_path.resolve()),
                "--report",
                str(single_report_path.resolve()),
            ],
            check=True,
            cwd=run_dir,
        )
        single_report = yaml.safe_load(single_report_path.read_text()) or {}

    parsed = parse_detailed_gril_result(single_res_path)
    qg = evaluate_run_quality_gates(source_run_dir)
    qg_path = seg_root / "quality_gates.yaml"
    qg_path.write_text(yaml.safe_dump(qg, sort_keys=False))

    seg_rep = (single_report.get("segments") or [{}])[0]
    row["batch_trace_path"] = str(batch_trace.resolve())
    row["result_path"] = str(single_res_path.resolve())
    row["quality_gates_path"] = str(qg_path.resolve())
    row["single_rotation_xyz_deg"] = parsed["rotation_xyz_deg"]
    row["single_translation_LI_m"] = parsed["translation_LI_m"]
    row["single_time_offset_s"] = parsed["time_offset_s"]
    row["single_rotation_LI_matrix"] = parsed["rotation_LI_matrix"]
    row["acc_bias_saturated_axes"] = seg_rep.get("acc_bias_saturated_axes", [])
    row["gate_state"] = qg["state"]
    row["gate_hard_failures"] = qg["hard_failures"]
    row["gate_accum_duration_s"] = (
        qg.get("pillars", {})
        .get("data_sufficiency", {})
        .get("metrics", {})
        .get("accum_duration_s", screening["duration_s"])
    )
    row["single_weighted_acc_rms"] = seg_rep.get("weighted_acc_rms")
    row["single_weighted_ground_rms"] = seg_rep.get("weighted_ground_rms")
    row["single_weighted_gyro_rms"] = seg_rep.get("weighted_gyro_rms")
    return row


def run_segmented_calibration(
    *,
    train_inputs: list[tuple[Path, ...]],
    output_dir: Path,
    cfg: SegmentedCalibConfig,
    holdout_inputs: list[tuple[Path, ...]] | None = None,
    train_labels: list[str] | None = None,
    holdout_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Run full Stage 1 -> Stage 2 -> Stage 3 single-LiDAR segmented calibration."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_yaml = _write_effective_gril_config(
        cfg, output_dir / "effective_gril_config.yaml"
    )
    effective_native_conf = write_native_config(
        effective_yaml, output_dir / "gril_native.conf"
    )

    # Stage 1: Audit and segment training and optional independent holdout inputs
    train_ledger = prepare_segmented_inputs(
        train_inputs,
        input_type=cfg.input_type,
        lidar_topic=cfg.lidar_topic,
        imu_topic=cfg.imu_topic,
        scan_lines=cfg.scan_lines,
        output_dir=output_dir / "train_segments",
        core_record_ingress=cfg.core_record_ingress,
        config=cfg.screening,
        source_labels=train_labels,
    )
    holdout_ledger: dict[str, Any] | None = None
    if holdout_inputs:
        holdout_ledger = prepare_segmented_inputs(
            holdout_inputs,
            input_type=cfg.input_type,
            lidar_topic=cfg.lidar_topic,
            imu_topic=cfg.imu_topic,
            scan_lines=cfg.scan_lines,
            output_dir=output_dir / "holdout_segments",
            core_record_ingress=cfg.core_record_ingress,
            config=cfg.screening,
            source_labels=holdout_labels,
        )

    # Stage 2a: Run GRIL per eligible segment
    segment_rows: list[dict[str, Any]] = []
    for seg in train_ledger["segments"]:
        segment_rows.append(
            _run_segment_gril(
                seg,
                role="train",
                effective_yaml=effective_yaml,
                cfg=cfg,
                output_dir=output_dir,
            )
        )
    holdout_rows: list[dict[str, Any]] = []
    if holdout_ledger is not None:
        train_ids = {r["segment_id"] for r in segment_rows}
        for seg in holdout_ledger["segments"]:
            h_id = seg["segment_id"]
            if h_id in train_ids:
                h_id = f"holdout_{h_id}"
            train_ids.add(h_id)
            h_row = _run_segment_gril(
                seg,
                role="holdout",
                effective_yaml=effective_yaml,
                cfg=cfg,
                output_dir=output_dir,
                segment_id_override=h_id,
            )
            holdout_rows.append(h_row)
            segment_rows.append(h_row)

    train_completed = [
        r
        for r in segment_rows
        if r["role"] == "train"
        and r["gril_status"] == "completed"
        and r["batch_trace_path"] is not None
    ]
    if not train_completed:
        raise RuntimeError(
            "No eligible training segments completed GRIL preprocessing/batch trace."
        )

    # Stage 2b: Multi-segment shared-extrinsic joint solve
    joint_dir = output_dir / "joint_solve"
    joint_dir.mkdir(parents=True, exist_ok=True)
    joint_result_path = joint_dir / "GRIL_Calib_result.txt"
    joint_report_path = joint_dir / "multi_batch_report.yaml"

    train_traces = [Path(r["batch_trace_path"]) for r in train_completed]
    for r in train_completed:
        r["included_in_joint"] = True

    per_seg_time_spread_s = 0.0
    per_seg_time_report: dict[str, Any] | None = None
    if cfg.solver_mode == "preint":
        preint_cfg = PreintCalibConfig(
            share_time_offset=cfg.share_time_offset,
            max_acc_bias_m_s2=cfg.acc_bias_bound_m_s2 or 0.12,
        )
        joint_report = solve_preint_multi_segment(train_traces, preint_cfg)
        joint_report_path.write_text(yaml.safe_dump(joint_report, sort_keys=False))
        write_preint_result_txt(joint_report, joint_result_path)
        joint_parsed = parse_detailed_gril_result(joint_result_path)
        if len(train_completed) > 1:
            if cfg.share_time_offset:
                unshared_cfg = PreintCalibConfig(
                    share_time_offset=False,
                    max_acc_bias_m_s2=preint_cfg.max_acc_bias_m_s2,
                )
                per_seg_time_report = solve_preint_multi_segment(
                    train_traces, unshared_cfg
                )
                (joint_dir / "multi_batch_per_seg_time_report.yaml").write_text(
                    yaml.safe_dump(per_seg_time_report, sort_keys=False)
                )
            else:
                per_seg_time_report = joint_report
            taus = [
                float(s["effective_time_offset_s"])
                for s in (per_seg_time_report or {}).get("segments", [])
            ]
            if taus:
                per_seg_time_spread_s = float(max(taus) - min(taus))
    else:
        cmd = [str(cfg.multi_batch_executable.resolve())]
        for tr in train_traces:
            cmd.extend(["--trace", str(tr)])
        cmd.extend(
            [
                "--config",
                str(effective_native_conf.resolve()),
                "--output",
                str(joint_result_path.resolve()),
                "--report",
                str(joint_report_path.resolve()),
                "--share-time-offset",
                "1" if cfg.share_time_offset else "0",
            ]
        )
        subprocess.run(cmd, check=True, cwd=joint_dir)

        joint_parsed = parse_detailed_gril_result(joint_result_path)
        joint_report = yaml.safe_load(joint_report_path.read_text()) or {}

        if len(train_completed) > 1:
            unshared_res = joint_dir / "GRIL_Calib_result_per_seg_time.txt"
            unshared_rep = joint_dir / "multi_batch_per_seg_time_report.yaml"
            u_cmd = [str(cfg.multi_batch_executable.resolve())]
            for tr in train_traces:
                u_cmd.extend(["--trace", str(tr)])
            u_cmd.extend(
                [
                    "--config",
                    str(effective_native_conf.resolve()),
                    "--output",
                    str(unshared_res.resolve()),
                    "--report",
                    str(unshared_rep.resolve()),
                    "--share-time-offset",
                    "0",
                ]
            )
            subprocess.run(u_cmd, check=True, cwd=joint_dir)
            per_seg_time_report = yaml.safe_load(unshared_rep.read_text()) or {}
            taus = [
                float(s["effective_time_offset_s"])
                for s in per_seg_time_report.get("segments", [])
            ]
            if taus:
                per_seg_time_spread_s = float(max(taus) - min(taus))

    seg_tau_by_trace = {
        str(Path(s["trace"]).resolve()): float(s["effective_time_offset_s"])
        for s in joint_report.get("segments", [])
        if s.get("trace") and s.get("effective_time_offset_s") is not None
    }
    for r in train_completed:
        tr_key = str(Path(r["batch_trace_path"]).resolve())
        r["joint_time_offset_s"] = seg_tau_by_trace.get(
            tr_key, float(joint_parsed["time_offset_s"])
        )

    # Stage 3: Cross-segment spread & out-of-sample holdout validation
    max_seg_rot_spread = 0.0
    max_seg_trans_spread = 0.0
    max_seg_txy_spread = 0.0
    max_seg_time_spread = 0.0
    for i in range(len(train_completed)):
        for j in range(i + 1, len(train_completed)):
            ri = np.asarray(train_completed[i]["single_rotation_LI_matrix"])
            rj = np.asarray(train_completed[j]["single_rotation_LI_matrix"])
            ti = np.asarray(train_completed[i]["single_translation_LI_m"])
            tj = np.asarray(train_completed[j]["single_translation_LI_m"])
            max_seg_rot_spread = max(max_seg_rot_spread, _rotation_error_deg(ri, rj))
            max_seg_trans_spread = max(
                max_seg_trans_spread, float(np.linalg.norm(ti - tj))
            )
            max_seg_txy_spread = max(
                max_seg_txy_spread, float(np.linalg.norm(ti[:2] - tj[:2]))
            )
            max_seg_time_spread = max(
                max_seg_time_spread,
                abs(
                    float(train_completed[i]["single_time_offset_s"])
                    - float(train_completed[j]["single_time_offset_s"])
                ),
            )

    holdout_evaluations: list[dict[str, Any]] = []
    holdout_completed = [
        h
        for h in holdout_rows
        if h["gril_status"] == "completed" and h["batch_trace_path"]
    ]
    for idx_h, h in enumerate(holdout_completed):
        if cfg.solver_mode == "preint":
            pre_h = evaluate_preint_holdout(
                joint_parsed,
                Path(h["batch_trace_path"]),
                PreintCalibConfig(
                    share_time_offset=False,
                    max_acc_bias_m_s2=cfg.acc_bias_bound_m_s2 or 0.12,
                ),
            )
            h["joint_time_offset_s"] = pre_h["tau_aligned_s"]
            eval_res = dict(joint_parsed)
            if not cfg.share_time_offset:
                eval_res["time_offset_s"] = float(pre_h["tau_aligned_s"])
            kin_eval = evaluate_holdout_trace(eval_res, Path(h["batch_trace_path"]))
            holdout_evaluations.append(
                {
                    "segment_id": h["segment_id"],
                    "kinematic_holdout": kin_eval,
                    "preint_holdout": pre_h,
                    "bias_adapted_eval": {
                        "cost_final": None,
                        "weighted_acc_rms": pre_h["pos_vel_rms_m_s"],
                        "weighted_gyro_rms": pre_h["gyro_rms_rad_s"],
                        "weighted_ground_rms": None,
                        "acc_bias_saturated_axes": pre_h["acc_bias_saturated_axes"],
                    },
                }
            )
        else:
            eval_res = dict(joint_parsed)
            if not cfg.share_time_offset and h.get("single_time_offset_s") is not None:
                eval_res["time_offset_s"] = float(h["single_time_offset_s"])
                h["joint_time_offset_s"] = float(h["single_time_offset_s"])
            else:
                h["joint_time_offset_s"] = float(joint_parsed["time_offset_s"])
            # 1) Pure out-of-sample kinematic evaluation (fixed extrinsics + time + bias)
            kin_eval = evaluate_holdout_trace(eval_res, Path(h["batch_trace_path"]))
            # 2) Bias-adapted fixed-extrinsic evaluation under the exact joint residual model
            fixed_rep_path = joint_dir / f"holdout_{idx_h:02d}_fixed_report.yaml"
            fixed_res_path = joint_dir / f"holdout_{idx_h:02d}_fixed_result.txt"
            subprocess.run(
                [
                    str(cfg.multi_batch_executable.resolve()),
                    "--trace",
                    h["batch_trace_path"],
                    "--config",
                    str(effective_native_conf.resolve()),
                    "--output",
                    str(fixed_res_path.resolve()),
                    "--report",
                    str(fixed_rep_path.resolve()),
                    "--fixed-result",
                    str(joint_result_path.resolve()),
                ],
                check=True,
                cwd=joint_dir,
            )
            fixed_rep = yaml.safe_load(fixed_rep_path.read_text()) or {}
            fixed_seg = (fixed_rep.get("segments") or [{}])[0]
            holdout_evaluations.append(
                {
                    "segment_id": h["segment_id"],
                    "kinematic_holdout": kin_eval,
                    "bias_adapted_eval": {
                        "cost_final": fixed_rep.get("cost_final"),
                        "weighted_acc_rms": fixed_seg.get("weighted_acc_rms"),
                        "weighted_gyro_rms": fixed_seg.get("weighted_gyro_rms"),
                        "weighted_ground_rms": fixed_seg.get("weighted_ground_rms"),
                        "acc_bias_saturated_axes": fixed_seg.get(
                            "acc_bias_saturated_axes", []
                        ),
                    },
                }
            )

    # Combine data accounting across train + holdout captures
    t_acct = train_ledger["data_accounting"]
    h_acct = (
        holdout_ledger["data_accounting"]
        if holdout_ledger is not None
        else {
            "capture_count": 0,
            "total_source_scans": 0,
            "total_source_points": 0,
            "total_source_imu_samples": 0,
            "retained_in_segments_scans": 0,
            "retained_in_eligible_scans": 0,
            "dropped_scans_count": 0,
            "dropped_reason_counts": {},
            "dropped_scans": [],
        }
    )
    total_src_scans = t_acct["total_source_scans"] + h_acct["total_source_scans"]
    total_ret_scans = (
        t_acct["retained_in_segments_scans"] + h_acct["retained_in_segments_scans"]
    )
    total_elig_scans = (
        t_acct["retained_in_eligible_scans"] + h_acct["retained_in_eligible_scans"]
    )
    merged_reasons = dict(t_acct["dropped_reason_counts"])
    for k, v in h_acct["dropped_reason_counts"].items():
        merged_reasons[k] = merged_reasons.get(k, 0) + v

    combined_accounting = {
        "capture_count": t_acct["capture_count"] + h_acct["capture_count"],
        "segment_count": len(segment_rows),
        "train_eligible_segment_count": sum(
            1 for r in segment_rows if r["role"] == "train" and r["eligible"]
        ),
        "train_included_segment_count": len(train_completed),
        "holdout_segment_count": len(holdout_completed),
        "rejected_segment_count": sum(1 for r in segment_rows if not r["eligible"]),
        "total_source_scans": int(total_src_scans),
        "retained_in_segments_scans": int(total_ret_scans),
        "retained_in_eligible_scans": int(total_elig_scans),
        "dropped_scans_count": t_acct["dropped_scans_count"]
        + h_acct["dropped_scans_count"],
        "dropped_reason_counts": merged_reasons,
        "coverage_ratio_all_segments": round(
            total_ret_scans / max(1, total_src_scans), 6
        ),
        "coverage_ratio_eligible_segments": round(
            total_elig_scans / max(1, total_src_scans), 6
        ),
        "dropped_scans": t_acct["dropped_scans"] + h_acct["dropped_scans"],
    }

    # Aggregate observability and bias saturation from joint_report
    obs = joint_report.get("observability", {})
    rot_eigs = obs.get("rotation_hessian_eigenvalues", [0.0, 0.0, 0.0])
    sv3d = obs.get("translation_3d_singular_values", [0.0, 0.0, 0.0])
    svxy = obs.get("translation_xy_singular_values", [0.0, 0.0])
    joint_bias_sat = [
        {"segment": s.get("trace"), "axes": s.get("acc_bias_saturated_axes", [])}
        for s in joint_report.get("segments", [])
        if s.get("acc_bias_saturated_axes")
    ]
    total_ahrs_zeroed_s = sum(
        float(r.get("ahrs_zeroed_cross_package_duration_s") or 0.0)
        for r in train_completed
    )
    total_early_trunc_scans = sum(
        int(r.get("early_stop_truncated_scans") or 0) for r in train_completed
    )
    total_motion_discard_s = sum(
        float(r.get("pre_motion_start_discarded_s") or 0.0) for r in train_completed
    )

    # Combined motion excitation check across included training segments
    comb_left = sum(float(r["left_turn_yaw_deg"]) for r in train_completed)
    comb_right = sum(float(r["right_turn_yaw_deg"]) for r in train_completed)
    comb_max_wz = max(float(r["max_abs_wz_rad_s"]) for r in train_completed)
    comb_acc_std = max(float(r["acc_xy_std_m_s2"]) for r in train_completed)

    # Concise 5-pillar user-facing evaluation (aligned with dual joint paradigm);
    # deep engineering diagnostics are placed in diagnostics/analysis_details.yaml.
    data_cov_ok = (
        combined_accounting["coverage_ratio_all_segments"] >= 0.90
        and total_early_trunc_scans == 0
        and total_ahrs_zeroed_s <= 0.1
    )
    pooled_accum_s = sum(
        float(r.get("gate_accum_duration_s") or 0.0) for r in train_completed
    )
    pooled_states = sum(int(r.get("batch_lidar_states") or 0) for r in train_completed)

    def _seg_suff_passed(r: dict[str, Any]) -> bool:
        hf = [
            f
            for f in (r.get("gate_hard_failures") or [])
            if str(f).startswith("data_sufficiency.")
        ]
        if len(train_completed) >= 2:
            hf = [f for f in hf if f != "data_sufficiency.min_accum_duration"]
        return len(hf) == 0

    seg_suff_ok = (
        len(train_completed) >= 1
        and pooled_accum_s >= 60.0
        and pooled_states >= 900
        and all(_seg_suff_passed(r) for r in train_completed)
    )
    exc_ok = (
        min(comb_left, comb_right) >= 60.0
        and comb_max_wz >= 0.20
        and comb_acc_std >= 0.25
    )
    cross_spatial_ok = len(train_completed) < 2 or (
        max_seg_rot_spread <= 2.5 and max_seg_txy_spread <= 0.35
    )
    cross_time_ok = len(train_completed) < 2 or (
        max_seg_time_spread <= 0.015 and per_seg_time_spread_s <= 0.015
    )
    cross_seg_ok = cross_spatial_ok and (
        cross_time_ok if cfg.share_time_offset else True
    )
    bias_ok = len(joint_bias_sat) == 0
    obs_ok = min(rot_eigs) >= 5.0 and min(svxy) >= 1.5
    z_observable = min(sv3d) >= 0.5 and (
        cfg.solver_mode == "preint" or cfg.imu_sensor_height is not None
    )
    if holdout_evaluations:
        if cfg.solver_mode == "preint":
            holdout_ok = all(
                e["preint_holdout"]["pos_vel_rms_m_s"] <= 0.06
                and e["preint_holdout"]["gyro_rms_rad_s"] <= 0.05
                and e["preint_holdout"]["lever_arm_improved_holdout_pos"]
                for e in holdout_evaluations
            )
        else:
            holdout_ok = all(
                e["kinematic_holdout"]["acc_rmse_m_s2"] <= 0.80
                and e["kinematic_holdout"]["gyro_rmse_rad_s"] <= 0.08
                and e["kinematic_holdout"]["lever_arm_improved_holdout_acc"]
                for e in holdout_evaluations
            )
        holdout_status = "pass" if holdout_ok else "fail"
    else:
        holdout_status = "warning"

    # Compute intuitive visual-first dynamics, gravity & pure-IMU turn submap checks
    first_ds = yaml.safe_load(
        Path(train_ledger["segments"][0]["dataset_manifest"]).read_text()
    )
    frames = {
        "imu": str(first_ds["frames"]["imu"]),
        "lidar": str(first_ds["frames"]["lidar"]),
    }
    T_LI = np.eye(4, dtype=np.float64)
    T_LI[:3, :3] = _project_so3(
        np.asarray(joint_parsed["rotation_LI_matrix"], dtype=np.float64)
    )
    T_LI[:3, 3] = np.asarray(joint_parsed["translation_LI_m"], dtype=np.float64)

    coarse_metrics = {
        "solver_mode": cfg.solver_mode,
        "segment_count": len(segment_rows),
        "included_train_segments": len(train_completed),
        "holdout_segments": len(holdout_completed),
        "coverage_ratio_all_segments": combined_accounting[
            "coverage_ratio_all_segments"
        ],
        "dropped_scans_count": combined_accounting["dropped_scans_count"],
        "joint_rotation_xyz_deg": joint_parsed["rotation_xyz_deg"],
        "joint_translation_LI_m": joint_parsed["translation_LI_m"],
        "joint_time_offset_s": joint_parsed["time_offset_s"],
        "cross_segment_rotation_spread_deg": round(max_seg_rot_spread, 4),
        "cross_segment_translation_3d_spread_m": round(max_seg_trans_spread, 4),
        "cross_segment_translation_xy_spread_m": round(max_seg_txy_spread, 4),
        "cross_segment_time_spread_s": round(max_seg_time_spread, 6),
    }

    visual_entries = [
        {
            "segment_id": r["segment_id"],
            "dataset_manifest": r["dataset_manifest"],
            "batch_trace_path": r["batch_trace_path"],
            "time_offset_s": (
                r.get("joint_time_offset_s")
                if not cfg.share_time_offset
                else joint_parsed["time_offset_s"]
            ),
        }
        for r in (train_completed + holdout_completed)
    ]
    gd_preview, gd_plot_tmp = evaluate_single_gravity_and_dynamics(
        segment_entries=visual_entries, result=joint_parsed
    )
    submap_preview: dict[str, Any] = {}
    if gd_plot_tmp.get("dyn_best") is not None:
        submap_res = dict(joint_parsed)
        if gd_plot_tmp["dyn_best"].get("turn_time_offset_s") is not None:
            submap_res["time_offset_s"] = float(
                gd_plot_tmp["dyn_best"]["turn_time_offset_s"]
            )
        submap_preview, _ = evaluate_single_turn_imu_submap(
            dataset_manifest=gd_plot_tmp["dyn_best"]["turn_dataset_manifest"],
            batch_trace_path=gd_plot_tmp["dyn_best"]["turn_batch_trace"],
            result=submap_res,
            output_dir=output_dir,
        )

    gyro_rmse = float(gd_preview["dynamics"]["gyro_to_imu_rmse_rad_s"])
    grav_tilt_bias = float(gd_preview["gravity"]["slope_cancelled_tilt_bias_deg"])
    submap_thick = float(
        (submap_preview.get("calibrated") or {}).get("median_wall_thickness_cm", 0.0)
    )
    submap_zero = float(
        (submap_preview.get("zero_lever_zero_lag") or {}).get(
            "median_wall_thickness_cm", 0.0
        )
    )
    submap_ok = bool(
        submap_preview
        and (submap_preview.get("calibrated") or {}).get("planar_voxel_count", 0) > 0
        and submap_thick <= 8.0
    )

    gates = [
        {
            "name": "segment_coverage",
            "status": (
                "pass"
                if (data_cov_ok and seg_suff_ok and exc_ok)
                else ("fail" if not seg_suff_ok else "warning")
            ),
            "severity": "required",
            "evidence": (
                f"kept={combined_accounting['coverage_ratio_all_segments']*100:.1f}% "
                f"({len(train_completed)} train + {len(holdout_completed)} holdout), "
                f"dropped={combined_accounting['dropped_scans_count']}, "
                f"L/R={comb_left:.0f}°/{comb_right:.0f}°"
                + (
                    f", ahrs_drop={total_ahrs_zeroed_s:.1f}s"
                    if total_ahrs_zeroed_s > 0.1
                    else ""
                )
                + (
                    f", trunc={total_early_trunc_scans}"
                    if total_early_trunc_scans > 0
                    else ""
                )
            ),
            "action": "Check diagnostics/segment_ledger.csv and dropped_scans.csv.",
        },
        {
            "name": "cross_segment_consistency",
            "status": (
                "fail"
                if (len(train_completed) >= 2 and not cross_seg_ok)
                else (
                    "warning"
                    if (
                        len(train_completed) < 2
                        or (not cfg.share_time_offset and not cross_time_ok)
                    )
                    else "pass"
                )
            ),
            "severity": "required",
            "evidence": (
                f"ΔR={max_seg_rot_spread:.2f}°, Δt_xy={max_seg_txy_spread:.2f}m, "
                f"Δτ={max_seg_time_spread*1000:.1f}ms (per-seg={per_seg_time_spread_s*1000:.1f}ms)"
            ),
            "action": "Inspect fig1_segments_and_consistency.png for AHRS/clock/model drift.",
        },
        {
            "name": "dynamics_and_gravity",
            "status": (
                "pass"
                if (bias_ok and obs_ok and gyro_rmse <= 0.05 and grav_tilt_bias <= 3.0)
                else ("fail" if not bias_ok else "warning")
            ),
            "severity": "required",
            "evidence": (
                f"ω_rmse={gyro_rmse:.4f}rad/s, grav_bias={grav_tilt_bias:.2f}°, "
                f"bias_sat_segs={len(joint_bias_sat)}"
            ),
            "action": "Inspect fig3_dynamics_gravity_and_scorecard.png and bias bounds.",
        },
        {
            "name": "turn_imu_submap_sharpness",
            "status": "pass" if submap_ok else "warning",
            "severity": "required",
            "evidence": (
                f"wall_σ={submap_thick:.2f}cm (zero_lever={submap_zero:.2f}cm)"
                if submap_preview
                else "no_turn_submap"
            ),
            "action": "Open diagnostics/pointclouds/*.pcd and fig2_turn_imu_submap_sharpness.png.",
        },
        {
            "name": "independent_holdout",
            "status": holdout_status,
            "severity": "required",
            "evidence": (
                f"segs={len(holdout_evaluations)}"
                + (
                    (
                        f", pos_v_rms={max(e['preint_holdout']['pos_vel_rms_m_s'] for e in holdout_evaluations):.4f}m/s"
                        if cfg.solver_mode == "preint"
                        else f", acc_rmse={max(e['kinematic_holdout']['acc_rmse_m_s2'] for e in holdout_evaluations):.3f}m/s²"
                    )
                    if holdout_evaluations
                    else ""
                )
            ),
            "action": "Evaluate on independent unseen captures before vehicle deployment.",
        },
    ]
    coarse_metrics["statuses"] = {g["name"]: g["status"] for g in gates}
    coarse_metrics["turn_submap_wall_thickness_cm"] = round(submap_thick, 3)
    coarse_metrics["gyro_to_imu_rmse_rad_s"] = round(gyro_rmse, 5)
    coarse_metrics["ground_to_gravity_bias_deg"] = round(grav_tilt_bias, 3)

    fine_metrics = {
        "holdout_evaluations": holdout_evaluations,
        "submap_metrics": submap_preview,
        "gravity_and_dynamics": gd_preview,
    }
    analysis_details = {
        "effective_config": str(effective_yaml.resolve()),
        "observability": obs,
        "z_observable_3d": z_observable,
        "frontend_drop_summary": {
            "ahrs_zeroed_cross_package_duration_s": round(total_ahrs_zeroed_s, 4),
            "early_stop_truncated_scans": int(total_early_trunc_scans),
            "pre_motion_start_discarded_s": round(total_motion_discard_s, 4),
        },
        "joint_bias_saturated_segments": joint_bias_sat,
        "per_segment_time_diagnostic": per_seg_time_report,
        "joint_solve": joint_report,
        "data_accounting": combined_accounting,
        "train_captures": train_ledger["captures"],
        "holdout_captures": holdout_ledger["captures"] if holdout_ledger else [],
    }

    # Format segment_ledger rows cleanly for CSV/YAML
    ledger_rows = []
    for r in segment_rows:
        ledger_rows.append(
            {
                "segment_id": r["segment_id"],
                "role": r["role"],
                "source": r["source"],
                "raw_scans": r["raw_scans"],
                "retained_scans": r["retained_scans"],
                "dropped_scans": r["dropped_scans"],
                "duration_s": r["duration_s"],
                "left_turn_yaw_deg": r["left_turn_yaw_deg"],
                "right_turn_yaw_deg": r["right_turn_yaw_deg"],
                "max_abs_wz_rad_s": r["max_abs_wz_rad_s"],
                "acc_xy_std_m_s2": r["acc_xy_std_m_s2"],
                "imu_disp_minus_meas_med_ms": r.get("imu_disp_minus_meas_med_ms", 0.0),
                "imu_disp_minus_meas_span_ms": r.get(
                    "imu_disp_minus_meas_span_ms", 0.0
                ),
                "eligible": r["eligible"],
                "skip_reasons": ";".join(r["skip_reasons"]),
                "gril_status": r["gril_status"],
                "included_in_joint": r["included_in_joint"],
                "odometry_updates": r.get("odometry_updates", 0),
                "skipped_degenerate_features": r.get("skipped_degenerate_features", 0),
                "pre_motion_start_discarded_s": r["pre_motion_start_discarded_s"],
                "early_stop_truncated_s": r["early_stop_truncated_s"],
                "ahrs_zeroed_cross_package_duration_s": r[
                    "ahrs_zeroed_cross_package_duration_s"
                ],
                "batch_lidar_states": r["batch_lidar_states"],
                "gate_state": r["gate_state"],
                "acc_bias_saturated_axes": ",".join(r["acc_bias_saturated_axes"]),
                "single_rotation_xyz_deg": r["single_rotation_xyz_deg"],
                "single_translation_LI_m": r["single_translation_LI_m"],
                "single_time_offset_s": r["single_time_offset_s"],
            }
        )

    pre_verdict = (
        "rejected"
        if any(g["status"] == "fail" for g in gates)
        else (
            "accepted"
            if all(g["status"] == "pass" for g in gates)
            else "review_required"
        )
    )
    visual_out = render_single_visual_paradigm(
        output_dir=output_dir,
        segment_rows=ledger_rows,
        segment_entries=visual_entries,
        joint_result=joint_parsed,
        coarse_metrics=coarse_metrics,
        holdout_evaluations=holdout_evaluations,
        gates=gates,
        verdict=pre_verdict,
    )
    pcd_artifacts = [
        p
        for p in (
            submap_preview.get("calibrated_pcd"),
            submap_preview.get("zero_lever_pcd"),
            submap_preview.get("overlay_pcd"),
        )
        if p
    ]

    paradigm = write_lidar2imu_paradigm_outputs(
        output_dir=output_dir,
        module_name="lidar2imu_single_segmented",
        representation="multi_segment_gril_shared_extrinsics",
        frames=frames,
        extrinsics_list=[
            {
                "parent_frame": frames["imu"],
                "child_frame": frames["lidar"],
                "matrix": T_LI,
                "metadata": {
                    "time_offset_s": float(joint_parsed["time_offset_s"]),
                    "included_segments": len(train_completed),
                    "ahrs_dt_mode": cfg.ahrs_dt_mode,
                    "ahrs_imu_hz": cfg.ahrs_imu_hz,
                },
            }
        ],
        data_accounting=combined_accounting,
        segment_rows=ledger_rows,
        gates=gates,
        coarse_metrics=coarse_metrics,
        fine_metrics=fine_metrics,
        pass_recommendation="review_pcd_submap_before_vehicle_release",
        review_recommendation="inspect_visual_scorecard_and_holdout_before_use",
        fail_recommendation="reject_calibration_and_fix_diagnosed_root_causes",
        custom_plots=visual_out.get("figures", []),
        extra_visual_artifacts=pcd_artifacts,
        analysis_details=analysis_details,
    )
    write_table_csv(
        output_dir / "diagnostics" / "dropped_scans.csv",
        combined_accounting["dropped_scans"],
    )
    return {
        "paradigm": paradigm,
        "joint_result": joint_parsed,
        "joint_report": joint_report,
        "coarse_metrics": coarse_metrics,
        "holdout_evaluations": holdout_evaluations,
        "segment_ledger": ledger_rows,
    }
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as Rot

from lidar2imu.dataset_io import load_dataset
from lidar2imu.evaluation.quality_gates import (
    _interp_vec3,
    _project_so3,
    _rotation_error_deg,
    _skew,
    _zero_phase_smooth,
    parse_batch_trace_arrays,
)
from lidar2imu.evaluation.segment_diagnostics import (
    _FLAT_PC_TYPES,
    SegmentScreeningConfig as DiagnosticSegmentScreeningConfig,
    _discover_inputs,
    _extract_msg_timestamp_s,
    _files_cache_key,
    _fit_ground_and_vertical_stats,
    _inventory_record_channels,
    _render_html_document,
    _render_html_table,
    parse_flatbuffer_pointcloud,
    screen_segments,
)
from lidar2lidar.extrinsic_io import load_extrinsics_file, save_extrinsics_yaml
from lidar2lidar.record_adapter import Record
from lidar2lidar.record_utils import imu_payload


@dataclass(frozen=True)
class SegmentedCalibrationConfig:
    lidar_topic: str | None = None
    imu_topic: str | None = None
    pose_topic: str = "/apollo/localization/pose"
    holdout_segment: str | None = None
    external_extrinsic_yaml: Path | None = None
    initial_extrinsic_yaml: Path | None = None
    t_z_prior_m: float | None = None
    t_z_prior_sigma_m: float = 0.04
    reg_lambda: float = 1e-2
    odom_voxel_m: float = 0.35
    odom_max_points_per_scan: int = 12000
    preint_window_s: float = 1.5
    preint_stride_s: float = 0.5
    max_tau_search_s: float = 0.25
    tau_bounds_s: float = 0.25
    run_loso: bool = True
    run_sensitivity: bool = True
    run_seed_repeatability: bool = True
    recover_gap_windows: bool = False
    cache_dir: Path | None = None


def _filter_scan_xyz(
    xyz: np.ndarray,
    max_points: int,
    pt_dt: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    if len(xyz) == 0:
        return None
    r_xy = np.hypot(xyz[:, 0], xyz[:, 1])
    fin = (
        np.isfinite(xyz).all(axis=1)
        & (r_xy >= 2.2)
        & (r_xy <= 48.0)
        & (xyz[:, 2] >= -3.0)
        & (xyz[:, 2] <= 8.0)
    )
    if int(np.sum(fin)) < 60:
        return None
    pts = xyz[fin]
    dts = (
        pt_dt[fin]
        if pt_dt is not None and len(pt_dt) == len(xyz)
        else np.zeros(len(pts), dtype=np.float64)
    )
    if len(pts) > max_points:
        step = max(1, len(pts) // max_points)
        pts = pts[::step]
        dts = dts[::step]
    return pts, dts


def _read_segment_scans_and_imu(
    record_files: list[str],
    lidar_topic: str,
    imu_topic: str,
    *,
    max_points_per_scan: int = 12000,
    time_window_s: tuple[float, float] | None = None,
) -> dict[str, Any]:
    _, types = _inventory_record_channels(record_files)
    is_flat = types.get(lidar_topic, "") in _FLAT_PC_TYPES

    imu_rows: list[tuple[float, float, float, float, float, float, float]] = []
    scans_xyz: list[np.ndarray] = []
    scans_pt_dt: list[np.ndarray] = []
    scans_t_mid: list[float] = []
    lidar_frame = ""
    imu_frame = ""
    wanted = {imu_topic, lidar_topic}
    win_t0 = float(time_window_s[0]) if time_window_s is not None else None
    win_t1 = float(time_window_s[1]) if time_window_s is not None else None

    for rf in record_files:
        with Record(rf) as rec:
            raw_reader = getattr(rec._impl, "_reader", None)
            use_raw = raw_reader is not None and hasattr(raw_reader, "read_messages")
            iterator = (
                raw_reader.read_messages(0, 18446744073709551615)
                if use_raw
                else rec.read_messages(topics=wanted)
            )
            for item in iterator:
                if use_raw:
                    topic = str(item.topic)
                    if topic not in wanted:
                        continue
                    rec_ns = int(item.timestamp)
                    payload = item.message
                    if topic == lidar_topic and is_flat:
                        buf = (
                            payload
                            if isinstance(payload, (bytes, bytearray, memoryview))
                            else bytes(payload)
                        )
                        info = parse_flatbuffer_pointcloud(buf, with_points=True)
                        if not lidar_frame:
                            lidar_frame = info["frame_id"] or "lidar"
                        recs = info["records"]
                        if recs is None or len(recs) == 0:
                            continue
                        pre_step = max(1, len(recs) // (max_points_per_scan * 3))
                        if pre_step > 1:
                            recs = recs[::pre_step]
                        xyz = np.column_stack([recs["x"], recs["y"], recs["z"]]).astype(
                            np.float64
                        )
                        pt_ns = recs["timestamp"].astype(np.int64)
                        valid_pt = pt_ns > 0
                        if np.any(valid_pt):
                            t_mid = float(np.median(pt_ns[valid_pt]) * 1e-9)
                            raw_dt = np.clip(
                                pt_ns.astype(np.float64) * 1e-9 - t_mid, -0.15, 0.15
                            )
                        else:
                            t_end = (
                                info["measurement_time_s"]
                                if info["measurement_time_s"] > 0.0
                                else (
                                    info["header_timestamp_s"]
                                    if info["header_timestamp_s"] > 0.0
                                    else rec_ns * 1e-9
                                )
                            )
                            t_mid = t_end - 0.05
                            raw_dt = np.zeros(len(xyz), dtype=np.float64)
                        if win_t0 is not None and win_t1 is not None:
                            if t_mid < win_t0 or t_mid > win_t1:
                                continue
                        filtered = _filter_scan_xyz(
                            xyz, max_points_per_scan, pt_dt=raw_dt
                        )
                        if filtered is None:
                            continue
                        pts, pt_dt = filtered
                        scans_xyz.append(pts)
                        scans_pt_dt.append(pt_dt)
                        scans_t_mid.append(t_mid)
                        continue
                    msg = rec.decode_message(topic, payload)
                else:
                    topic, msg, rec_ns = item

                if msg is None or isinstance(msg, bytes):
                    continue
                if topic == imu_topic:
                    hdr = getattr(msg, "header", None)
                    if not imu_frame:
                        imu_frame = str(getattr(hdr, "frame_id", "") or "imu")
                    t_s = _extract_msg_timestamp_s(msg, rec_ns)
                    if win_t0 is not None and win_t1 is not None:
                        if t_s < win_t0 - 0.15 or t_s > win_t1 + 0.15:
                            continue
                    p = imu_payload(msg)
                    w, a = p.angular_velocity, p.linear_acceleration
                    imu_rows.append(
                        (
                            t_s,
                            float(w.x),
                            float(w.y),
                            float(w.z),
                            float(a.x),
                            float(a.y),
                            float(a.z),
                        )
                    )
                elif topic == lidar_topic and hasattr(msg, "point"):
                    if not lidar_frame:
                        lidar_frame = str(getattr(msg, "frame_id", "") or "lidar")
                    t_mid = _extract_msg_timestamp_s(msg, rec_ns) - 0.05
                    if win_t0 is not None and win_t1 is not None:
                        if t_mid < win_t0 or t_mid > win_t1:
                            continue
                    raw_pts = list(msg.point)
                    if not raw_pts:
                        continue
                    xyz = np.array(
                        [[pt.x, pt.y, pt.z] for pt in raw_pts], dtype=np.float64
                    )
                    filtered = _filter_scan_xyz(xyz, max_points_per_scan)
                    if filtered is None:
                        continue
                    pts, pt_dt = filtered
                    scans_xyz.append(pts)
                    scans_pt_dt.append(pt_dt)
                    scans_t_mid.append(t_mid)

    imu_arr = np.asarray(imu_rows, dtype=np.float64)
    order_i = np.argsort(imu_arr[:, 0])
    imu_arr = imu_arr[order_i]
    _, uniq_i = np.unique(imu_arr[:, 0], return_index=True)
    imu_arr = imu_arr[np.sort(uniq_i)]

    order_s = np.argsort(scans_t_mid)
    scans_t_mid = [scans_t_mid[i] for i in order_s]
    scans_xyz = [scans_xyz[i] for i in order_s]
    scans_pt_dt = [scans_pt_dt[i] for i in order_s]

    return {
        "lidar_frame": lidar_frame or "lidar",
        "imu_frame": imu_frame or "imu",
        "imu_t": imu_arr[:, 0],
        "imu_w": imu_arr[:, 1:4],
        "imu_a": imu_arr[:, 4:7],
        "scan_t": np.asarray(scans_t_mid, dtype=np.float64),
        "scans_xyz": scans_xyz,
        "scans_pt_dt": scans_pt_dt,
    }


def _read_canonical_scans_and_imu(
    dataset_path: Path,
    *,
    max_points_per_scan: int = 12000,
) -> dict[str, Any]:
    ds = load_dataset(dataset_path)
    scans_xyz: list[np.ndarray] = []
    scans_pt_dt: list[np.ndarray] = []
    scan_t: list[float] = []
    for idx in range(len(ds.lidar.scan_timestamps_ns)):
        s, e = int(ds.lidar.scan_offsets[idx]), int(ds.lidar.scan_offsets[idx + 1])
        pt_t_raw = ds.lidar.point_time_s[s:e].astype(np.float64)
        med_dt = float(np.median(pt_t_raw)) if len(pt_t_raw) else 0.05
        filtered = _filter_scan_xyz(
            ds.lidar.xyz[s:e].astype(np.float64),
            max_points_per_scan,
            pt_dt=pt_t_raw - med_dt,
        )
        if filtered is None:
            continue
        pts, pt_dt = filtered
        t_start = float(ds.lidar.scan_timestamps_ns[idx]) * 1e-9
        scans_xyz.append(pts)
        scans_pt_dt.append(pt_dt)
        scan_t.append(t_start + med_dt)
    return {
        "lidar_frame": ds.lidar.frame_id or "lidar",
        "imu_frame": ds.imu.frame_id or "imu",
        "imu_t": ds.imu.timestamps_ns.astype(np.float64) * 1e-9,
        "imu_w": ds.imu.angular_velocity.astype(np.float64),
        "imu_a": ds.imu.linear_acceleration.astype(np.float64),
        "scan_t": np.asarray(scan_t, dtype=np.float64),
        "scans_xyz": scans_xyz,
        "scans_pt_dt": scans_pt_dt,
    }


def _run_scan_to_submap_odometry(
    scan_t: np.ndarray,
    scans_xyz: list[np.ndarray],
    *,
    voxel_m: float = 0.35,
    imu_rot_deltas: list[np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Deterministic Open3D scan-to-local-submap point-to-plane ICP odometry."""
    import open3d as o3d

    n_scans = len(scans_xyz)
    if n_scans < 5:
        raise ValueError("Need at least 5 scans for LiDAR odometry")

    poses = np.zeros((n_scans, 4, 4), dtype=np.float64)
    poses[0] = np.eye(4, dtype=np.float64)
    fitness_arr = np.ones(n_scans, dtype=np.float64)
    rmse_arr = np.zeros(n_scans, dtype=np.float64)
    dt_med = float(np.median(np.diff(scan_t))) if n_scans > 1 else 0.1
    max_step_m = max(1.0, dt_med * 15.0)

    def _to_pcd(pts: np.ndarray):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd = pcd.voxel_down_sample(voxel_m)
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=25)
        )
        return pcd

    keyframe_world_pcds: list[Any] = []
    p0 = _to_pcd(scans_xyz[0])
    keyframe_world_pcds.append(p0)
    submap = o3d.geometry.PointCloud(p0)
    last_kf_pose = np.eye(4, dtype=np.float64)
    delta_prev = np.eye(4, dtype=np.float64)

    for idx in range(1, n_scans):
        src = _to_pcd(scans_xyz[idx])
        if len(src.points) < 40 or len(submap.points) < 60:
            poses[idx] = poses[idx - 1] @ delta_prev
            fitness_arr[idx] = 0.0
            continue
        init_pose = poses[idx - 1] @ delta_prev
        if imu_rot_deltas is not None and idx - 1 < len(imu_rot_deltas):
            init_pose = init_pose.copy()
            init_pose[:3, :3] = _project_so3(
                poses[idx - 1, :3, :3] @ imu_rot_deltas[idx - 1]
            )
        reg_coarse = o3d.pipelines.registration.registration_icp(
            src,
            submap,
            0.90,
            init_pose,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25),
        )
        reg_fine = o3d.pipelines.registration.registration_icp(
            src,
            submap,
            0.35,
            reg_coarse.transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25),
        )
        T_curr = np.array(reg_fine.transformation, dtype=np.float64, copy=True)
        T_curr[:3, :3] = _project_so3(T_curr[:3, :3])
        step_m = float(np.linalg.norm(T_curr[:3, 3] - poses[idx - 1, :3, 3]))
        if reg_fine.fitness < 0.25 or step_m > max_step_m:
            T_curr = init_pose.copy()
        delta_prev = np.linalg.inv(poses[idx - 1]) @ T_curr
        poses[idx] = T_curr
        fitness_arr[idx] = float(reg_fine.fitness)
        rmse_arr[idx] = float(reg_fine.inlier_rmse)

        kf_dist = float(np.linalg.norm(T_curr[:3, 3] - last_kf_pose[:3, 3]))
        kf_ang = _rotation_error_deg(last_kf_pose[:3, :3], T_curr[:3, :3])
        if kf_dist >= 0.6 or kf_ang >= 4.0:
            kf_w = o3d.geometry.PointCloud(src)
            kf_w.transform(T_curr)
            keyframe_world_pcds.append(kf_w)
            if len(keyframe_world_pcds) > 18:
                keyframe_world_pcds = keyframe_world_pcds[-18:]
            merged = o3d.geometry.PointCloud()
            for kfp in keyframe_world_pcds:
                merged += kfp
            submap = merged.voxel_down_sample(voxel_m)
            if not submap.has_normals():
                submap.estimate_normals(
                    o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=25)
                )
            last_kf_pose = T_curr.copy()

    # Smooth trajectory using edge-preserving Savitzky-Golay (no zero-padding bias)
    dt_s = float(np.median(np.diff(scan_t)))
    rotvecs = Rot.from_matrix(poses[:, :3, :3]).as_rotvec()
    for i in range(1, len(rotvecs)):
        if np.linalg.norm(rotvecs[i] - rotvecs[i - 1]) > math.pi:
            alt = rotvecs[i] - 2.0 * math.pi * rotvecs[i] / max(
                1e-9, np.linalg.norm(rotvecs[i])
            )
            if np.linalg.norm(alt - rotvecs[i - 1]) < np.linalg.norm(
                rotvecs[i] - rotvecs[i - 1]
            ):
                rotvecs[i] = alt

    sg_win = min(9, n_scans if n_scans % 2 == 1 else n_scans - 1)
    sg_v_win = min(5, n_scans if n_scans % 2 == 1 else n_scans - 1)
    if sg_win >= 5:
        pos_smooth = savgol_filter(
            poses[:, :3, 3],
            window_length=sg_win,
            polyorder=2,
            deriv=0,
            axis=0,
            mode="interp",
        )
        vel_w = savgol_filter(
            pos_smooth,
            window_length=sg_v_win,
            polyorder=2,
            deriv=1,
            delta=dt_s,
            axis=0,
            mode="interp",
        )
        acc_w = savgol_filter(
            pos_smooth,
            window_length=sg_win,
            polyorder=2,
            deriv=2,
            delta=dt_s,
            axis=0,
            mode="interp",
        )
        rv_sm = savgol_filter(
            rotvecs,
            window_length=sg_win,
            polyorder=2,
            deriv=0,
            axis=0,
            mode="interp",
        )
    else:
        pos_smooth = poses[:, :3, 3].copy()
        vel_w = np.gradient(pos_smooth, dt_s, axis=0)
        acc_w = np.gradient(vel_w, dt_s, axis=0)
        rv_sm = rotvecs.copy()

    R_sm = np.empty_like(poses[:, :3, :3])
    for i in range(n_scans):
        R_sm[i] = Rot.from_rotvec(rv_sm[i]).as_matrix()

    w_l = np.zeros((n_scans, 3), dtype=np.float64)
    for i in range(1, n_scans - 1):
        dR = R_sm[i - 1].T @ R_sm[i + 1]
        w_l[i] = Rot.from_matrix(_project_so3(dR)).as_rotvec() / max(
            1e-4, float(scan_t[i + 1] - scan_t[i - 1])
        )
    w_l[0] = w_l[1]
    w_l[-1] = w_l[-2]
    if sg_win >= 5:
        w_l = savgol_filter(
            w_l, window_length=sg_win, polyorder=2, deriv=0, axis=0, mode="interp"
        )

    return {
        "lid_t": scan_t,
        "lid_R": R_sm,
        "lid_p": pos_smooth,
        "lid_v": vel_w,
        "lid_a_w": acc_w,
        "lid_w": w_l,
        "fitness": fitness_arr,
        "rmse": rmse_arr,
        "dt_med": np.array([dt_s]),
    }


def _extract_ground_normals_from_scans(
    scans_xyz: list[np.ndarray],
    sample_indices: list[int],
) -> np.ndarray:
    normals: list[np.ndarray] = []
    for idx in sample_indices:
        if 0 <= idx < len(scans_xyz):
            st = _fit_ground_and_vertical_stats(scans_xyz[idx])
            if st.get("ground_ok"):
                normals.append(np.asarray(st["normal_lidar"], dtype=np.float64))
    return np.asarray(normals, dtype=np.float64) if normals else np.zeros((0, 3))


def _estimate_coarse_tau_across_segments(
    dyn_states: list[dict[str, Any]],
    max_tau_s: float,
) -> float:
    """Bounded xcorr preferring lever-arm-invariant angular rate when available."""
    lags = np.arange(-max_tau_s, max_tau_s + 0.001, 0.004, dtype=np.float64)
    scores_w = np.zeros_like(lags)
    scores_a = np.zeros_like(lags)
    w_total = 0.0
    a_total = 0.0

    for seg in dyn_states:
        lid_t = seg["lid_t"]
        if len(lid_t) < 25:
            continue
        t_eval = lid_t[3:-3]
        imu_t = seg["imu_t"]
        w_imu_sm = _zero_phase_smooth(seg["imu_w"], window=9)
        w_lid_norm = np.linalg.norm(seg["lid_w"][3:-3], axis=1)
        a_lid_local = _zero_phase_smooth(
            np.einsum("nji,nj->ni", seg["lid_R"][3:-3], seg["lid_a_w"][3:-3]),
            window=7,
        )
        a_lid_norm = np.linalg.norm(a_lid_local[:, :2], axis=1)

        # Angular rate norm correlation (strictly invariant to lever arm t_IL)
        if np.std(w_lid_norm) > 0.02:
            dl = w_lid_norm - np.mean(w_lid_norm)
            w_weight = float(np.sum((dl / 0.02) ** 2))
            w_total += w_weight
            for li, tau in enumerate(lags):
                wi = _interp_vec3(
                    imu_t, w_imu_sm, t_eval + tau, require_within_bounds=False
                )
                di = np.linalg.norm(wi, axis=1)
                di -= np.mean(di)
                denom = float(np.sqrt(np.sum(di**2) * np.sum(dl**2)))
                if denom > 1e-12:
                    scores_w[li] += w_weight * float(np.sum(di * dl) / denom)

        # Planar dynamic linear acceleration norm fallback (for straight-only datasets)
        if np.std(a_lid_norm) > 0.15:
            a_imu_sm = _zero_phase_smooth(seg["imu_a"], window=9)
            a_imu_dyn = a_imu_sm - np.median(a_imu_sm, axis=0, keepdims=True)
            dl_a = a_lid_norm - np.mean(a_lid_norm)
            a_weight = float(np.sum((dl_a / 0.50) ** 2))
            a_total += a_weight
            for li, tau in enumerate(lags):
                ai = _interp_vec3(
                    imu_t, a_imu_dyn, t_eval + tau, require_within_bounds=False
                )
                di_a = np.linalg.norm(ai[:, :2], axis=1)
                di_a -= np.mean(di_a)
                denom = float(np.sqrt(np.sum(di_a**2) * np.sum(dl_a**2)))
                if denom > 1e-12:
                    scores_a[li] += a_weight * float(np.sum(di_a * dl_a) / denom)

    if w_total > 1e-6:
        return float(lags[int(np.argmax(scores_w))])
    if a_total > 1e-6:
        return float(lags[int(np.argmax(scores_a))])
    return 0.0


def _solve_initial_rotation(
    dyn_states: list[dict[str, Any]],
    static_anchors: list[dict[str, Any]],
    tau_s: float,
    bg_0: np.ndarray,
    R_LI_seed: np.ndarray,
) -> np.ndarray:
    """Joint SO(3) rotation solve combining gyro, static ground-gravity, and accel."""
    u_g_list: list[tuple[np.ndarray, np.ndarray]] = []
    for st in static_anchors:
        if len(st["ground_normals"]) > 0 and np.linalg.norm(st["gravity_imu"]) > 7.0:
            n_l = np.mean(st["ground_normals"], axis=0)
            n_l /= max(1e-9, float(np.linalg.norm(n_l)))
            u_g = st["gravity_imu"] / np.linalg.norm(st["gravity_imu"])
            u_g_list.append((n_l, u_g))

    # Build angular-rate pairs and dynamic planar acceleration pairs
    w_pairs_L: list[np.ndarray] = []
    w_pairs_I: list[np.ndarray] = []
    a_pairs_L: list[np.ndarray] = []
    a_pairs_I: list[np.ndarray] = []
    for seg in dyn_states:
        t_eval = seg["lid_t"][3:-3]
        if len(t_eval) < 5:
            continue
        w_imu = _interp_vec3(
            seg["imu_t"],
            _zero_phase_smooth(seg["imu_w"], window=9) - bg_0,
            t_eval + tau_s,
            require_within_bounds=False,
        )
        w_lid = seg["lid_w"][3:-3]
        w_pairs_L.append(w_lid)
        w_pairs_I.append(w_imu)

        if len(t_eval) > 10:
            a_imu_sm = _zero_phase_smooth(seg["imu_a"], window=9)
            g_ref = (
                static_anchors[0]["gravity_imu"]
                if static_anchors
                else np.median(a_imu_sm, axis=0)
            )
            a_imu_dyn = _interp_vec3(
                seg["imu_t"],
                a_imu_sm - g_ref[None, :],
                t_eval + tau_s,
                require_within_bounds=False,
            )
            a_lid_loc = np.einsum(
                "nji,nj->ni", seg["lid_R"][3:-3], seg["lid_a_w"][3:-3]
            )
            a_lid_loc = a_lid_loc - np.median(a_lid_loc, axis=0, keepdims=True)
            a_imu_dyn = a_imu_dyn - np.median(a_imu_dyn, axis=0, keepdims=True)
            # Retain samples with real horizontal acceleration (>= 0.25 m/s^2)
            active = np.linalg.norm(a_lid_loc[:, :2], axis=1) >= 0.25
            if np.any(active):
                a_pairs_L.append(a_lid_loc[active])
                a_pairs_I.append(a_imu_dyn[active])

    wL = np.vstack(w_pairs_L) if w_pairs_L else np.zeros((0, 3))
    wI = np.vstack(w_pairs_I) if w_pairs_I else np.zeros((0, 3))
    aL = np.vstack(a_pairs_L) if a_pairs_L else np.zeros((0, 3))
    aI = np.vstack(a_pairs_I) if a_pairs_I else np.zeros((0, 3))

    def _res(phi: np.ndarray) -> np.ndarray:
        R_LI = Rot.from_rotvec(phi).as_matrix() @ R_LI_seed
        chunks: list[np.ndarray] = []
        if len(wL):
            chunks.append(((wL @ R_LI.T) - wI).ravel() / 0.025)
        if len(aL):
            chunks.append((((aL @ R_LI.T) - aI)[:, :2]).ravel() / 0.35)
        for n_l, u_g in u_g_list:
            chunks.append(15.0 * (R_LI @ n_l - u_g))
        if not chunks:
            return np.zeros(3, dtype=np.float64)
        return np.concatenate(chunks)

    # Test 4 yaw restarts (+0, +90, +180, -90 deg) to escape 180-deg local minima
    best_sol = None
    for dyaw in (0.0, 90.0, 180.0, -90.0):
        R_try = Rot.from_euler("z", dyaw, degrees=True).as_matrix() @ R_LI_seed
        phi_try = Rot.from_matrix(R_try @ R_LI_seed.T).as_rotvec()
        sol = least_squares(_res, phi_try, loss="huber", f_scale=2.0, max_nfev=100)
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol

    assert best_sol is not None
    return _project_so3(Rot.from_rotvec(best_sol.x).as_matrix() @ R_LI_seed)


def _build_preintegration_windows(
    seg: dict[str, Any],
    *,
    window_s: float,
    stride_s: float,
) -> list[dict[str, Any]]:
    """Build IMU preintegration windows inside one continuous segment."""
    lid_t = seg["lid_t"]
    imu_t = seg["imu_t"]
    if len(lid_t) < 10 or len(imu_t) < 30:
        return []
    dt_l = float(np.median(np.diff(lid_t)))
    win_steps = max(3, int(round(window_s / max(0.02, dt_l))))
    stride_steps = max(1, int(round(stride_s / max(0.02, dt_l))))
    windows: list[dict[str, Any]] = []
    for i0 in range(2, max(3, len(lid_t) - win_steps - 2), stride_steps):
        i1 = i0 + win_steps
        t0 = float(lid_t[i0])
        t1 = float(lid_t[i1])
        if t0 - 0.30 < imu_t[0] or t1 + 0.30 > imu_t[-1]:
            continue
        windows.append(
            {
                "i0": i0,
                "i1": i1,
                "t0": t0,
                "t1": t1,
                "dt": t1 - t0,
                "R_WL0": seg["lid_R"][i0],
                "R_WL1": seg["lid_R"][i1],
                "v_WL0": seg["lid_v"][i0],
                "v_WL1": seg["lid_v"][i1],
                "w_L0": seg["lid_w"][i0],
                "w_L1": seg["lid_w"][i1],
            }
        )
    return windows


def _tangent_basis_s2(unit_vec: np.ndarray) -> np.ndarray:
    u = np.asarray(unit_vec, dtype=np.float64)
    u = u / max(1e-12, float(np.linalg.norm(u)))
    ref = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(u[0]) < 0.8
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    b1 = np.cross(u, ref)
    b1 /= max(1e-12, float(np.linalg.norm(b1)))
    b2 = np.cross(u, b1)
    b2 /= max(1e-12, float(np.linalg.norm(b2)))
    return np.column_stack([b1, b2])


def _integrate_imu_dv_with_jac(
    imu_t: np.ndarray,
    imu_w: np.ndarray,
    imu_a: np.ndarray,
    t0: float,
    t1: float,
    tau_s: float,
    bg: np.ndarray,
    ba: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Preintegrate (dR, dv, J_ba, J_bg, j_tau) over [t0 + tau, t1 + tau]."""
    ts0 = t0 + tau_s
    ts1 = t1 + tau_s
    n_steps = max(10, int(round((t1 - t0) * 100.0)) + 1)
    grid = np.linspace(ts0, ts1, n_steps)
    ws = _interp_vec3(imu_t, imu_w, grid, require_within_bounds=False) - bg
    fs = _interp_vec3(imu_t, imu_a, grid, require_within_bounds=False) - ba
    R_curr = np.eye(3, dtype=np.float64)
    dv = np.zeros(3, dtype=np.float64)
    J_ba = np.zeros((3, 3), dtype=np.float64)
    J_bg = np.zeros((3, 3), dtype=np.float64)
    J_R_bg = np.zeros((3, 3), dtype=np.float64)
    for k in range(n_steps - 1):
        dt = float(grid[k + 1] - grid[k])
        w_mid = 0.5 * (ws[k] + ws[k + 1])
        f_mid = 0.5 * (fs[k] + fs[k + 1])
        dv += R_curr @ f_mid * dt
        J_ba -= R_curr * dt
        J_bg -= (R_curr @ _skew(f_mid) @ J_R_bg) * dt
        dR = Rot.from_rotvec(w_mid * dt).as_matrix()
        J_R_bg = dR.T @ J_R_bg - np.eye(3, dtype=np.float64) * dt
        R_curr = R_curr @ dR
    # Exact Leibniz time-shift sensitivity d(dv)/d(tau)
    j_tau = R_curr @ fs[-1] - fs[0] - np.cross(ws[0], dv)
    return R_curr, dv, J_ba, J_bg, j_tau


def _solve_multi_segment_joint(
    dyn_states: list[dict[str, Any]],
    static_anchors: list[dict[str, Any]],
    *,
    R_LI_init: np.ndarray,
    t_IL_init: np.ndarray,
    tau_init: float,
    bg_0: np.ndarray,
    cfg: SegmentedCalibrationConfig,
    fix_tau: float | None = None,
    reg_lambda: float | None = None,
) -> dict[str, Any]:
    """Joint multi-segment optimization with linearized preintegration."""
    if not dyn_states:
        raise ValueError("Need at least one dynamic segment to solve")

    lam = cfg.reg_lambda if reg_lambda is None else float(reg_lambda)
    t_z_anchor = (
        float(cfg.t_z_prior_m)
        if cfg.t_z_prior_m is not None
        else float(-(R_LI_init @ t_IL_init)[2])
    )

    K = len(dyn_states)
    seg_windows: list[list[dict[str, Any]]] = []
    g_W_inits: list[np.ndarray] = []
    g_W_bases: list[np.ndarray] = []
    imu_w_smoothed: list[np.ndarray] = []
    imu_a_smoothed: list[np.ndarray] = []
    imu_w_grad: list[np.ndarray] = []
    g_mag = (
        float(np.linalg.norm(static_anchors[0]["gravity_imu"]))
        if static_anchors and np.linalg.norm(static_anchors[0]["gravity_imu"]) > 7.0
        else 9.81
    )
    for seg in dyn_states:
        wins = _build_preintegration_windows(
            seg, window_s=cfg.preint_window_s, stride_s=cfg.preint_stride_s
        )
        seg_windows.append(wins)
        w_sm = _zero_phase_smooth(seg["imu_w"], window=7)
        a_sm = _zero_phase_smooth(seg["imu_a"], window=7)
        dt_i = (
            float(np.median(np.diff(seg["imu_t"]))) if len(seg["imu_t"]) > 1 else 0.01
        )
        imu_w_smoothed.append(w_sm)
        imu_a_smoothed.append(a_sm)
        imu_w_grad.append(np.gradient(w_sm, max(1e-4, dt_i), axis=0))
        a_mean_i = np.median(seg["imu_a"], axis=0)
        g_w0 = seg["lid_R"][0] @ (R_LI_init.T @ (-a_mean_i))
        g_w0 = g_w0 / max(1e-6, float(np.linalg.norm(g_w0))) * g_mag
        g_W_inits.append(g_w0)
        g_W_bases.append(_tangent_basis_s2(g_w0))

    u_g_list: list[tuple[np.ndarray, np.ndarray]] = []
    for st in static_anchors:
        if len(st["ground_normals"]) > 0 and np.linalg.norm(st["gravity_imu"]) > 7.0:
            n_l = np.mean(st["ground_normals"], axis=0)
            n_l /= max(1e-9, float(np.linalg.norm(n_l)))
            u_g = st["gravity_imu"] / np.linalg.norm(st["gravity_imu"])
            u_g_list.append((n_l, u_g))

    has_free_tau = fix_tau is None
    tau_dim = 1 if has_free_tau else 0
    x_curr = np.zeros(6 + tau_dim + 8 * K, dtype=np.float64)
    x_curr[3:6] = t_IL_init
    if has_free_tau:
        x_curr[6] = tau_init

    lb = np.full_like(x_curr, -np.inf)
    ub = np.full_like(x_curr, np.inf)
    lb[0:3], ub[0:3] = -0.8, 0.8
    lb[3:6], ub[3:6] = -12.0, 12.0
    if has_free_tau:
        lb[6], ub[6] = -cfg.tau_bounds_s, cfg.tau_bounds_s
    base = 6 + tau_dim
    for k in range(K):
        off = base + 8 * k
        lb[off : off + 2], ub[off : off + 2] = -0.35, 0.35
        lb[off + 2 : off + 5], ub[off + 2 : off + 5] = -0.60, 0.60
        lb[off + 5 : off + 8], ub[off + 5 : off + 8] = -0.05, 0.05

    def _unpack(x: np.ndarray, R_base: np.ndarray):
        R_LI = _project_so3(Rot.from_rotvec(x[0:3]).as_matrix() @ R_base)
        t_IL = x[3:6]
        tau = float(x[6]) if has_free_tau else float(fix_tau)
        per_seg = []
        for k in range(K):
            off = base + 8 * k
            g_tilt = x[off : off + 2]
            R_g = Rot.from_rotvec(g_W_bases[k] @ g_tilt).as_matrix()
            g_W = R_g @ g_W_inits[k]
            ba_k = x[off + 2 : off + 5]
            bg_k = bg_0 + x[off + 5 : off + 8]
            per_seg.append((g_W, ba_k, bg_k))
        return R_LI, t_IL, tau, per_seg

    R_base = R_LI_init.copy()
    sol = None
    for outer in range(6):
        _, _, tau_ref, per_seg_ref = _unpack(x_curr, R_base)
        precomp: list[dict[str, Any]] = []
        for k, seg in enumerate(dyn_states):
            _, ba_ref, bg_ref = per_seg_ref[k]
            t_eval = seg["lid_t"][3:-3]
            w_imu_ref = _interp_vec3(
                seg["imu_t"],
                imu_w_smoothed[k],
                t_eval + tau_ref,
                require_within_bounds=False,
            )
            dw_imu_dt = _interp_vec3(
                seg["imu_t"],
                imu_w_grad[k],
                t_eval + tau_ref,
                require_within_bounds=False,
            )
            wins = seg_windows[k]
            if wins:
                dv0 = np.zeros((len(wins), 3), dtype=np.float64)
                Jba = np.zeros((len(wins), 3, 3), dtype=np.float64)
                Jbg = np.zeros((len(wins), 3, 3), dtype=np.float64)
                jtau = np.zeros((len(wins), 3), dtype=np.float64)
                for wi, win in enumerate(wins):
                    dR_c, dv_c, jb_a, jb_g, _ = _integrate_imu_dv_with_jac(
                        seg["imu_t"],
                        seg["imu_w"],
                        seg["imu_a"],
                        win["t0"],
                        win["t1"],
                        tau_ref,
                        bg_ref,
                        ba_ref,
                    )
                    # Evaluate j_tau on smoothed endpoints to avoid vibration damping
                    f0_s = (
                        _interp_vec3(
                            seg["imu_t"],
                            imu_a_smoothed[k],
                            np.array([win["t0"] + tau_ref]),
                            require_within_bounds=False,
                        )[0]
                        - ba_ref
                    )
                    f1_s = (
                        _interp_vec3(
                            seg["imu_t"],
                            imu_a_smoothed[k],
                            np.array([win["t1"] + tau_ref]),
                            require_within_bounds=False,
                        )[0]
                        - ba_ref
                    )
                    w0_s = (
                        _interp_vec3(
                            seg["imu_t"],
                            imu_w_smoothed[k],
                            np.array([win["t0"] + tau_ref]),
                            require_within_bounds=False,
                        )[0]
                        - bg_ref
                    )
                    dv0[wi] = dv_c
                    Jba[wi] = jb_a
                    Jbg[wi] = jb_g
                    jtau[wi] = dR_c @ f1_s - f0_s - np.cross(w0_s, dv_c)
                R_WL0 = np.asarray([w["R_WL0"] for w in wins], dtype=np.float64)
                R_WL1 = np.asarray([w["R_WL1"] for w in wins], dtype=np.float64)
                v_WL0 = np.asarray([w["v_WL0"] for w in wins], dtype=np.float64)
                v_WL1 = np.asarray([w["v_WL1"] for w in wins], dtype=np.float64)
                w_L0 = np.asarray([w["w_L0"] for w in wins], dtype=np.float64)
                w_L1 = np.asarray([w["w_L1"] for w in wins], dtype=np.float64)
                dt_w = np.asarray([w["dt"] for w in wins], dtype=np.float64)[:, None]
            else:
                dv0 = np.zeros((0, 3))
                Jba = np.zeros((0, 3, 3))
                Jbg = np.zeros((0, 3, 3))
                jtau = np.zeros((0, 3))
                R_WL0 = R_WL1 = np.zeros((0, 3, 3))
                v_WL0 = v_WL1 = w_L0 = w_L1 = np.zeros((0, 3))
                dt_w = np.zeros((0, 1))
            precomp.append(
                {
                    "lid_w": seg["lid_w"][3:-3],
                    "w_imu_ref": w_imu_ref,
                    "dw_imu_dt": dw_imu_dt,
                    "ba_ref": ba_ref,
                    "bg_ref": bg_ref,
                    "dv0": dv0,
                    "Jba": Jba,
                    "Jbg": Jbg,
                    "jtau": jtau,
                    "R_WL0": R_WL0,
                    "R_WL1": R_WL1,
                    "v_WL0": v_WL0,
                    "v_WL1": v_WL1,
                    "w_L0": w_L0,
                    "w_L1": w_L1,
                    "dt_w": dt_w,
                }
            )

        def _residuals(x: np.ndarray) -> np.ndarray:
            R_LI, t_IL, tau, per_seg = _unpack(x, R_base)
            dtau = tau - tau_ref
            chunks: list[np.ndarray] = []

            for n_l, u_g in u_g_list:
                chunks.append((R_LI @ n_l - u_g) / 0.02)

            for k in range(K):
                pc = precomp[k]
                g_W, ba_k, bg_k = per_seg[k]
                w_imu = pc["w_imu_ref"] + dtau * pc["dw_imu_dt"]
                w_res = (pc["lid_w"] @ R_LI.T) - (w_imu - bg_k)
                chunks.append(w_res.ravel() / 0.025)

                if len(pc["dv0"]):
                    dba = ba_k - pc["ba_ref"]
                    dbg = bg_k - pc["bg_ref"]
                    dv_imu = (
                        pc["dv0"]
                        + np.einsum("wij,j->wi", pc["Jba"], dba)
                        + np.einsum("wij,j->wi", pc["Jbg"], dbg)
                        + dtau * pc["jtau"]
                    )
                    v_i1_w = pc["v_WL1"] + np.einsum(
                        "wij,wj->wi", pc["R_WL1"], np.cross(pc["w_L1"], t_IL)
                    )
                    v_i0_w = pc["v_WL0"] + np.einsum(
                        "wij,wj->wi", pc["R_WL0"], np.cross(pc["w_L0"], t_IL)
                    )
                    dv_local = np.einsum(
                        "wji,wj->wi",
                        pc["R_WL0"],
                        v_i1_w - v_i0_w - pc["dt_w"] * g_W[None, :],
                    )
                    dv_lid = dv_local @ R_LI.T
                    chunks.append((dv_imu - dv_lid).ravel() / 0.15)

                chunks.append(x[base + 8 * k : base + 8 * k + 2] / 0.25)
                chunks.append(ba_k / 0.25)
                chunks.append(x[base + 8 * k + 5 : base + 8 * k + 8] / 0.015)

            T_LI = -(R_LI @ t_IL)
            chunks.append(
                np.array([(T_LI[2] - t_z_anchor) / max(1e-3, cfg.t_z_prior_sigma_m)])
            )
            if lam > 0.0:
                chunks.append(math.sqrt(lam) * (t_IL[:2] - t_IL_init[:2]))
            return np.concatenate(chunks)

        prev_t = x_curr[3:6].copy()
        sol = least_squares(
            _residuals,
            x_curr,
            bounds=(lb, ub),
            loss="huber",
            f_scale=2.0,
            max_nfev=80,
        )
        R_base = _project_so3(Rot.from_rotvec(sol.x[0:3]).as_matrix() @ R_base)
        dt_step = float(np.linalg.norm(sol.x[3:6] - prev_t))
        dtau_step = abs(float(sol.x[6]) - tau_ref) if has_free_tau else 0.0
        drot_step = float(np.linalg.norm(sol.x[0:3]))
        x_curr = sol.x.copy()
        x_curr[0:3] = 0.0
        if outer >= 1 and dtau_step < 3e-4 and dt_step < 1e-3 and drot_step < 1e-3:
            break

    assert sol is not None
    R_LI_opt, t_IL_opt, tau_opt, per_seg_opt = _unpack(x_curr, R_base)
    T_LI_opt = -(R_LI_opt @ t_IL_opt)
    T_I_L = np.eye(4, dtype=np.float64)
    T_I_L[:3, :3] = R_LI_opt
    T_I_L[:3, 3] = T_LI_opt

    # Schur-complement marginalized 6x6 / 7x7 covariance on shared globals
    J = sol.jac
    g_dim = 6 + tau_dim
    H = J.T @ J
    H_gg = H[:g_dim, :g_dim]
    H_gn = H[:g_dim, g_dim:]
    H_nn = H[g_dim:, g_dim:]
    if H_nn.size > 0:
        H_marg = (
            H_gg - H_gn @ np.linalg.pinv(H_nn + 1e-6 * np.eye(H_nn.shape[0])) @ H_gn.T
        )
    else:
        H_marg = H_gg
    cov_g = np.linalg.pinv(0.5 * (H_marg + H_marg.T) + 1e-6 * np.eye(g_dim))
    std_rot_deg = [
        float(math.degrees(math.sqrt(max(0.0, cov_g[i, i])))) for i in range(3)
    ]
    std_t_m = [float(math.sqrt(max(0.0, cov_g[i, i]))) for i in range(3, 6)]
    std_tau_ms = float(math.sqrt(max(0.0, cov_g[6, 6])) * 1e3) if has_free_tau else 0.0

    return {
        "T_I_L": T_I_L,
        "R_LI": R_LI_opt,
        "T_LI": T_LI_opt,
        "t_IL": t_IL_opt,
        "tau_s": tau_opt,
        "rpy_xyz_deg": [
            float(v) for v in Rot.from_matrix(R_LI_opt).as_euler("xyz", degrees=True)
        ],
        "per_segment_biases": [
            {
                "segment_id": dyn_states[k]["segment_id"],
                "acc_bias_m_s2": [float(v) for v in per_seg_opt[k][1]],
                "gyro_bias_rad_s": [float(v) for v in per_seg_opt[k][2]],
            }
            for k in range(K)
        ],
        "posterior_std": {
            "rotation_deg": std_rot_deg,
            "translation_m": std_t_m,
            "time_offset_ms": std_tau_ms,
        },
        "solver": {
            "success": bool(sol.success),
            "cost": float(sol.cost),
            "nfev": int(sol.nfev),
        },
    }


def _evaluate_holdout_segment(
    solution: dict[str, Any],
    holdout_seg: dict[str, Any],
    bg_0: np.ndarray,
) -> dict[str, Any]:
    """Evaluate gyro, velocity-preintegration, and pure-IMU point-cloud thickness."""
    R_LI = solution["R_LI"]
    t_IL = solution["t_IL"]
    T_LI = solution["T_LI"]
    tau = float(solution["tau_s"])

    t_eval = holdout_seg["lid_t"][3:-3]
    w_imu = _interp_vec3(
        holdout_seg["imu_t"],
        _zero_phase_smooth(holdout_seg["imu_w"], window=7) - bg_0,
        t_eval + tau,
        require_within_bounds=False,
    )
    w_lid = holdout_seg["lid_w"][3:-3]
    gyro_rmse_cal = float(
        np.sqrt(np.mean(np.sum((w_lid @ R_LI.T - w_imu) ** 2, axis=1)))
    )
    gyro_rmse_id = float(np.sqrt(np.mean(np.sum((w_lid - w_imu) ** 2, axis=1))))

    wins = _build_preintegration_windows(holdout_seg, window_s=1.5, stride_s=0.5)
    g_mag = 9.81
    a_med = np.median(holdout_seg["imu_a"], axis=0)
    g_W = holdout_seg["lid_R"][0] @ (R_LI.T @ (-a_med))
    g_W = g_W / max(1e-6, float(np.linalg.norm(g_W))) * g_mag
    ba_0 = np.zeros(3, dtype=np.float64)

    dv_cal_errs: list[float] = []
    dv_null_errs: list[float] = []
    for win in wins:
        _, dv_imu, _, _, _ = _integrate_imu_dv_with_jac(
            holdout_seg["imu_t"],
            holdout_seg["imu_w"],
            holdout_seg["imu_a"],
            win["t0"],
            win["t1"],
            tau,
            bg_0,
            ba_0,
        )
        v_i1_cal = win["v_WL1"] + win["R_WL1"] @ np.cross(win["w_L1"], t_IL)
        v_i0_cal = win["v_WL0"] + win["R_WL0"] @ np.cross(win["w_L0"], t_IL)
        dv_cal = R_LI @ (win["R_WL0"].T @ (v_i1_cal - v_i0_cal - g_W * win["dt"]))
        dv_null = R_LI @ (
            win["R_WL0"].T @ (win["v_WL1"] - win["v_WL0"] - g_W * win["dt"])
        )
        dv_cal_errs.append(float(np.linalg.norm(dv_imu - dv_cal)))
        dv_null_errs.append(float(np.linalg.norm(dv_imu - dv_null)))

    dv_cal_rmse = (
        float(np.sqrt(np.mean(np.square(dv_cal_errs)))) if dv_cal_errs else 0.0
    )
    dv_null_rmse = (
        float(np.sqrt(np.mean(np.square(dv_null_errs)))) if dv_null_errs else 0.0
    )
    dv_cal_med = float(np.median(dv_cal_errs)) if dv_cal_errs else 0.0
    dv_null_med = float(np.median(dv_null_errs)) if dv_null_errs else 0.0
    dv_improve_pct = (
        float(100.0 * (dv_null_rmse - dv_cal_rmse) / dv_null_rmse)
        if dv_null_rmse > 1e-6
        else 0.0
    )
    dv_med_improve_pct = (
        float(100.0 * (dv_null_med - dv_cal_med) / dv_null_med)
        if dv_null_med > 1e-6
        else 0.0
    )

    # Pure-IMU short-window point-cloud deskew wall thickness check
    wall_sigma_cal_cm = None
    wall_sigma_zero_cm = None
    scans_xyz = holdout_seg.get("scans_xyz")
    if scans_xyz and len(holdout_seg["lid_t"]) >= 25:
        # Select most active 2.4s window
        best_i0 = 0
        best_score = -1.0
        span_scans = min(len(holdout_seg["lid_t"]) - 2, 24)
        for i in range(0, max(1, len(holdout_seg["lid_t"]) - span_scans)):
            dR = holdout_seg["lid_R"][i].T @ holdout_seg["lid_R"][i + span_scans]
            ang = float(np.degrees(Rot.from_matrix(_project_so3(dR)).magnitude()))
            if ang > best_score:
                best_score = ang
                best_i0 = i
        i1 = min(len(holdout_seg["lid_t"]) - 1, best_i0 + span_scans)
        t0, t1 = float(holdout_seg["lid_t"][best_i0]), float(holdout_seg["lid_t"][i1])

        def _deskew_thickness(
            R_use: np.ndarray, T_use: np.ndarray, t_il_use: np.ndarray, tau_use: float
        ) -> tuple[float | None, np.ndarray | None, np.ndarray | None]:
            pts_world: list[np.ndarray] = []
            # Integrate short IMU poses relative to t0
            mask = (holdout_seg["imu_t"] >= t0 + tau_use - 0.1) & (
                holdout_seg["imu_t"] <= t1 + tau_use + 0.1
            )
            ts = holdout_seg["imu_t"][mask]
            if len(ts) < 10:
                return None, None, None
            ws = holdout_seg["imu_w"][mask] - bg_0
            fs = holdout_seg["imu_a"][mask]
            rots = np.zeros((len(ts), 3, 3))
            rots[0] = np.eye(3)
            for k in range(len(ts) - 1):
                dt_k = ts[k + 1] - ts[k]
                w_mid = 0.5 * (ws[k] + ws[k + 1])
                rots[k + 1] = rots[k] @ Rot.from_rotvec(w_mid * dt_k).as_matrix()
            acc_w = np.einsum("nij,nj->ni", rots, fs)
            v_spec = np.zeros((len(ts), 3))
            for k in range(len(ts) - 1):
                v_spec[k + 1] = v_spec[k] + 0.5 * (acc_w[k] + acc_w[k + 1]) * (
                    ts[k + 1] - ts[k]
                )
            v_i0 = R_use @ (
                holdout_seg["lid_R"][best_i0].T @ holdout_seg["lid_v"][best_i0]
                + np.cross(holdout_seg["lid_w"][best_i0], t_il_use)
            )
            dR_01 = holdout_seg["lid_R"][best_i0].T @ holdout_seg["lid_R"][i1]
            v_i1 = (R_use @ dR_01 @ R_use.T) @ (
                R_use
                @ (
                    holdout_seg["lid_R"][i1].T @ holdout_seg["lid_v"][i1]
                    + np.cross(holdout_seg["lid_w"][i1], t_il_use)
                )
            )
            g_eff = (v_i1 - v_i0 - v_spec[-1]) / max(1e-3, float(ts[-1] - ts[0]))
            vel = v_i0[None, :] + v_spec + np.outer(ts - ts[0], g_eff)
            pos = np.zeros((len(ts), 3))
            for k in range(len(ts) - 1):
                pos[k + 1] = pos[k] + 0.5 * (vel[k] + vel[k + 1]) * (ts[k + 1] - ts[k])
            rv = Rot.from_matrix(rots).as_rotvec()

            for si in range(best_i0, i1 + 1):
                t_s = float(holdout_seg["lid_t"][si]) + tau_use
                rv_s = np.array([np.interp(t_s, ts, rv[:, ax]) for ax in range(3)])
                p_s = np.array([np.interp(t_s, ts, pos[:, ax]) for ax in range(3)])
                R_s = Rot.from_rotvec(rv_s).as_matrix()
                pts_s = scans_xyz[si]
                if len(pts_s) > 4000:
                    pts_s = pts_s[:: max(1, len(pts_s) // 4000)]
                p_i = pts_s @ R_use.T + T_use
                pts_world.append(p_i @ R_s.T + p_s)

            cloud = np.vstack(pts_world)
            z_gnd_est = float(np.percentile(cloud[:, 2], 10))
            vert = cloud[
                (cloud[:, 2] > z_gnd_est + 0.40) & (cloud[:, 2] < z_gnd_est + 3.2)
            ]
            if len(vert) < 60:
                return None, vert, None
            vox = np.floor(vert / 0.75).astype(np.int64)
            order = np.lexsort((vox[:, 2], vox[:, 1], vox[:, 0]))
            sv = vox[order]
            sp = vert[order]
            diffs = np.any(np.diff(sv, axis=0) != 0, axis=1)
            bounds = np.concatenate([[0], np.where(diffs)[0] + 1, [len(sp)]])
            sigmas: list[float] = []
            best_center: np.ndarray | None = None
            best_cnt = 0
            for s, e in zip(bounds[:-1], bounds[1:]):
                cnt = int(e - s)
                if cnt < 20:
                    continue
                blk = sp[s:e]
                cov = np.cov((blk - blk.mean(axis=0)).T)
                evals, evecs = np.linalg.eigh(cov)
                if (
                    evals[2] > 1e-4
                    and (evals[1] - evals[0]) / evals[2] > 0.35
                    and abs(evecs[2, 0]) < 0.35
                ):
                    sigmas.append(math.sqrt(max(0.0, float(evals[0]))) * 100.0)
                    if cnt > best_cnt:
                        best_cnt = cnt
                        best_center = blk.mean(axis=0)
            return (float(np.median(sigmas)) if sigmas else None), vert, best_center

        wall_sigma_cal_cm, vert_cal, best_wall_center = _deskew_thickness(
            R_LI, T_LI, t_IL, tau
        )
        wall_sigma_zero_cm, vert_zero, _ = _deskew_thickness(
            R_LI, np.zeros(3), np.zeros(3), 0.0
        )
    else:
        vert_cal = vert_zero = best_wall_center = None

    return {
        "holdout_segment_id": holdout_seg["segment_id"],
        "evaluated_windows": int(len(wins)),
        "gyro_rmse_calibrated_rad_s": round(gyro_rmse_cal, 5),
        "gyro_rmse_identity_rad_s": round(gyro_rmse_id, 5),
        "vel_preint_rmse_calibrated_m_s": round(dv_cal_rmse, 4),
        "vel_preint_rmse_zero_lever_m_s": round(dv_null_rmse, 4),
        "vel_preint_improvement_pct": round(dv_improve_pct, 2),
        "vel_preint_median_err_calibrated_m_s": round(dv_cal_med, 4),
        "vel_preint_median_err_zero_lever_m_s": round(dv_null_med, 4),
        "vel_preint_median_improvement_pct": round(dv_med_improve_pct, 2),
        "deskew_wall_thickness_calibrated_cm": wall_sigma_cal_cm,
        "deskew_wall_thickness_zero_lever_cm": wall_sigma_zero_cm,
        "_plot_data": {
            "t_rel": t_eval - t_eval[0],
            "w_imu_z": w_imu[:, 2],
            "w_lid_cal_z": (w_lid @ R_LI.T)[:, 2],
            "w_lid_id_z": w_lid[:, 2],
            "vert_cal": vert_cal,
            "vert_zero": vert_zero,
            "best_wall_center": best_wall_center,
        },
    }


def _render_validation_plot(
    loso_rows: list[dict[str, Any]],
    sens_rows: list[dict[str, Any]],
    holdout_metrics: dict[str, Any] | None,
    output_dir: Path,
) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax_loso, ax_sens) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=150)

    if loso_rows:
        ids = [r["omitted_segment_id"][-8:] for r in loso_rows]
        txy = [r["delta_t_xy_m"] * 100.0 for r in loso_rows]
        drot = [r["delta_rot_deg"] for r in loso_rows]
        xp = np.arange(len(ids))
        ax_loso.bar(xp - 0.17, txy, width=0.34, color="#386cb0", label="Δt_xy (cm)")
        ax_l2 = ax_loso.twinx()
        ax_l2.bar(xp + 0.17, drot, width=0.34, color="#d95f02", label="ΔRot (deg)")
        ax_loso.set_xticks(xp)
        ax_loso.set_xticklabels(ids, rotation=20, ha="right", fontsize=8)
        ax_loso.set_ylabel("Translation XY Shift (cm)", color="#386cb0")
        ax_l2.set_ylabel("Rotation Shift (deg)", color="#d95f02")
        ax_loso.set_title("Leave-One-Segment-Out (LOSO) Stability")
        ax_loso.grid(True, axis="y", alpha=0.3)
    else:
        ax_loso.text(0.5, 0.5, "LOSO skipped (< 2 train segments)", ha="center")
        ax_loso.axis("off")

    if sens_rows:
        tau_rows = [r for r in sens_rows if r["sweep"] == "tau_ms"]
        if tau_rows:
            dts = [r["value"] for r in tau_rows]
            shifts = [r["delta_t_xy_m"] * 100.0 for r in tau_rows]
            ax_sens.plot(dts, shifts, "o-", color="#1b9e77", lw=2.0)
            ax_sens.set_xlabel("Perturbed Time Offset Δτ (ms)")
            ax_sens.set_ylabel("Induced Lever-Arm Shift Δt_xy (cm)")
            ho_txt = ""
            if holdout_metrics:
                ho_pct = holdout_metrics["vel_preint_improvement_pct"]
                ho_txt = f"\nHoldout Δv improve={ho_pct:.1f}%"
            ax_sens.set_title("Time-Offset Perturbation Sensitivity" + ho_txt)
            ax_sens.grid(True, alpha=0.3)
    else:
        ax_sens.text(0.5, 0.5, "Sensitivity skipped", ha="center")
        ax_sens.axis("off")

    fig.tight_layout()
    out_p = diag_dir / "fig4_validation_loso_holdout.png"
    fig.savefig(out_p)
    plt.close(fig)
    return str(out_p.resolve())


def _render_holdout_diagnostic_plot(
    holdout_metrics: dict[str, Any] | None,
    output_dir: Path,
) -> str | None:
    if holdout_metrics is None or "_plot_data" not in holdout_metrics:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    pd = holdout_metrics["_plot_data"]
    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax_pc, ax_gyro) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    vc = pd.get("vert_cal")
    vz = pd.get("vert_zero")
    center = pd.get("best_wall_center")
    if vc is not None and vz is not None and len(vc) > 20:
        if center is not None:
            cx, cy = float(center[0]), float(center[1])
            mc = (np.abs(vc[:, 0] - cx) <= 6.0) & (np.abs(vc[:, 1] - cy) <= 6.0)
            mz = (np.abs(vz[:, 0] - cx) <= 6.0) & (np.abs(vz[:, 1] - cy) <= 6.0)
            vc_sub = vc[mc] if int(np.sum(mc)) >= 20 else vc
            vz_sub = vz[mz] if int(np.sum(mz)) >= 20 else vz
        else:
            vc_sub, vz_sub = vc, vz
        sig_zero = holdout_metrics.get("deskew_wall_thickness_zero_lever_cm", 0)
        sig_cal = holdout_metrics.get("deskew_wall_thickness_calibrated_cm", 0)
        ax_pc.scatter(
            vz_sub[::2, 0],
            vz_sub[::2, 1],
            s=3.5,
            c="#d95f02",
            alpha=0.45,
            label=f"Zero Lever/Lag (σ={sig_zero:.2f} cm)",
        )
        ax_pc.scatter(
            vc_sub[::2, 0],
            vc_sub[::2, 1],
            s=3.5,
            c="#1b9e77",
            alpha=0.65,
            label=f"Calibrated (σ={sig_cal:.2f} cm)",
        )
        ax_pc.set_aspect("equal", adjustable="datalim")
        ax_pc.set_xlabel("Local I0 X (m)")
        ax_pc.set_ylabel("Local I0 Y (m)")
        ax_pc.set_title(
            f"Holdout Pure-IMU Deskewed Wall ({holdout_metrics['holdout_segment_id']})"
        )
        ax_pc.legend(loc="best", fontsize=8)
        ax_pc.grid(True, alpha=0.3)
    else:
        ax_pc.text(0.5, 0.5, "No Holdout point cloud available", ha="center")
        ax_pc.axis("off")

    tr = pd["t_rel"]
    rmse_cal = holdout_metrics["gyro_rmse_calibrated_rad_s"]
    rmse_id = holdout_metrics["gyro_rmse_identity_rad_s"]
    dv_imp = holdout_metrics["vel_preint_improvement_pct"]
    ax_gyro.plot(tr, pd["w_imu_z"], "k-", lw=2.0, label="IMU ω_z")
    ax_gyro.plot(
        tr,
        pd["w_lid_cal_z"],
        color="#1b9e77",
        ls="--",
        lw=1.6,
        label=f"Calibrated LiDAR ω_z (RMSE={rmse_cal:.4f})",
    )
    ax_gyro.plot(
        tr,
        pd["w_lid_id_z"],
        color="#999999",
        ls=":",
        lw=1.2,
        label=f"Identity Seed (RMSE={rmse_id:.4f})",
    )
    ax_gyro.set_xlabel("Holdout Time (s)")
    ax_gyro.set_ylabel("Yaw Angular Velocity ω_z (rad/s)")
    ax_gyro.set_title(f"Holdout Motion Alignment (Δv improve={dv_imp:.1f}%)")
    ax_gyro.grid(True, alpha=0.3)
    ax_gyro.legend(loc="best", fontsize=8)

    fig.tight_layout()
    out_p = diag_dir / "fig5_holdout_diagnostics.png"
    fig.savefig(out_p)
    plt.close(fig)
    return str(out_p.resolve())


def _build_result_usability(
    *,
    screen_report: dict[str, Any],
    nominal: dict[str, Any],
    holdout_metrics: dict[str, Any] | None,
    loso_rows: list[dict[str, Any]],
    seed_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    blocks = screen_report["combined_observability"]["parameter_blocks"]
    pstd = nominal["posterior_std"]
    max_loso_xy = max((r["delta_t_xy_m"] for r in loso_rows), default=0.0)
    max_loso_rot = max((r["delta_rot_deg"] for r in loso_rows), default=0.0)
    max_seed_rot = max((r["delta_rot_deg"] for r in seed_rows), default=0.0)
    max_seed_xy = max((r["delta_t_xy_m"] for r in seed_rows), default=0.0)
    ho_ok = (
        holdout_metrics is not None
        and holdout_metrics["gyro_rmse_calibrated_rad_s"]
        <= holdout_metrics["gyro_rmse_identity_rad_s"]
        and holdout_metrics["vel_preint_improvement_pct"] > 0.0
    )

    rp_usable = (
        blocks["roll_pitch"]["status"] == "DATA_OBSERVED"
        and max(pstd["rotation_deg"][:2]) <= 0.5
        and max_seed_rot <= 0.5
    )
    yaw_usable = (
        blocks["yaw"]["status"] == "DATA_OBSERVED"
        and pstd["rotation_deg"][2] <= 0.5
        and max_loso_rot <= 0.5
        and ho_ok
    )
    xy_usable = (
        blocks["translation_xy"]["status"] == "DATA_OBSERVED"
        and max(pstd["translation_m"][:2]) <= 0.08
        and max_loso_xy <= 0.10
        and max_seed_xy <= 0.05
        and ho_ok
    )
    tau_usable = (
        blocks["time_offset"]["status"] == "DATA_OBSERVED"
        and pstd["time_offset_ms"] <= 2.0
    )

    per_dof = {
        "roll_pitch": {
            "usability": "usable" if rp_usable else "review_only",
            "status_zh": "可用" if rp_usable else "待复核",
            "posterior_1sigma_deg": [round(v, 3) for v in pstd["rotation_deg"][:2]],
            "explanation_zh": (
                "由静态重力/地面法向与转向角速度共同锁定，"
                f"1σ={max(pstd['rotation_deg'][:2]):.2f}°"
            ),
        },
        "yaw": {
            "usability": "usable" if yaw_usable else "review_only",
            "status_zh": "可用" if yaw_usable else "谨慎使用（需复核）",
            "posterior_1sigma_deg": round(pstd["rotation_deg"][2], 3),
            "loso_max_rot_deg": round(max_loso_rot, 3),
            "explanation_zh": (
                f"当前后验 1σ={pstd['rotation_deg'][2]:.2f}°、"
                f"LOSO 最大旋转漂移 {max_loso_rot:.2f}°；"
                + (
                    "满足使用要求"
                    if yaw_usable
                    else "主要靠动态加速度/速度对齐，建议补充转弯加减速耦合"
                )
            ),
        },
        "translation_xy": {
            "usability": "usable" if xy_usable else "review_only",
            "status_zh": "可用" if xy_usable else "暂不建议直接发布（需补采）",
            "posterior_1sigma_m": [round(v, 3) for v in pstd["translation_m"][:2]],
            "loso_max_xy_m": round(max_loso_xy, 3),
            "explanation_zh": (
                f"后验 1σ={max(pstd['translation_m'][:2]):.3f} m、"
                f"LOSO 剔除单段最大漂移 {max_loso_xy:.3f} m；"
                + (
                    "跨段稳定可用"
                    if xy_usable
                    else "受限于较低转向角加速度，需补采蛇形/转弯加减速或联合双雷达 L2L"
                )
            ),
        },
        "translation_z": {
            "usability": "prior_anchored",
            "status_zh": "先验主导（需物理量测）",
            "posterior_1sigma_m": round(pstd["translation_m"][2], 3),
            "explanation_zh": (
                "平地运动对 t_z 物理不可观，结果由传入先验（或默认0）"
                "与静态地面锚定，请核对 CAD/卷尺实测高度"
            ),
        },
        "time_offset": {
            "usability": "usable" if tau_usable else "review_only",
            "status_zh": "可用" if tau_usable else "弱可观（待复核）",
            "posterior_1sigma_ms": round(pstd["time_offset_ms"], 3),
            "explanation_zh": (
                f"估算 τ={nominal['tau_s']*1e3:.2f} ms "
                f"(1σ={pstd['time_offset_ms']:.2f} ms)；"
                + (
                    "角加速度激励充足"
                    if tau_usable
                    else "α_z 能量不足，请补充高角加速度蛇形转向"
                )
            ),
        },
    }
    if rp_usable and yaw_usable and xy_usable and tau_usable:
        overall = "usable_candidate"
        overall_zh = (
            "全部水平与姿态/时间参数均可信（t_z 需配合物理先验），"
            "可用于下发前最终物理复核"
        )
    elif rp_usable:
        overall = "partial_usable_review_only"
        overall_zh = (
            "Roll/Pitch 与旋转主趋势可用；水平杆臂与时间偏移仍受激励不足影响"
            "（LOSO 偏移较大），当前仅作 review-only，建议按提示补采后再定版"
        )
    else:
        overall = "unusable_recollect_required"
        overall_zh = "当前数据不足以支撑可靠外参，请先按提示补采"

    return {
        "overall": overall,
        "overall_zh": overall_zh,
        "per_dof": per_dof,
    }


def _write_calibration_review_artifacts(
    report: dict[str, Any],
    screen_report: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    res = report["result"]
    usability = report["result_usability"]
    ho = report["validation"].get("holdout")
    loso = report["validation"].get("leave_one_segment_out", [])
    rpy_r = [round(v, 4) for v in res["rotation_xyz_deg"]]
    t_r = [round(v, 4) for v in res["translation_LI_m"]]

    md_lines = [
        "# LiDAR2IMU 分段标定与验证报告",
        "",
        f"- **综合结论**：`{report['verdict']}` / `{usability['overall']}`",
        f"- **说明**：{usability['overall_zh']}",
        f"- **外参结果 (`{report['frames']['lidar']} -> {report['frames']['imu']}`)**：",
        f"  - Rotation XYZ (deg): `{rpy_r}`",
        f"  - Translation LI (m): `{t_r}`",
        f"  - Time Offset (s): `{res['time_offset_s']:.6f}`",
        "",
        "## 1. 各自由度可用性评估",
        "",
        "| 参数块 | 状态 | 后验 1σ | 说明 |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for k, u in usability["per_dof"].items():
        sig = u.get(
            "posterior_1sigma_deg",
            u.get("posterior_1sigma_m", u.get("posterior_1sigma_ms", "")),
        )
        md_lines.append(
            f"| `{k}` | **{u['status_zh']}** | `{sig}` | {u['explanation_zh']} |"
        )

    md_lines.extend(["", "## 2. 分段数据合格性摘要", ""])
    md_lines.append("| 分段 ID | 结论 | 角色 | 说明 |")
    md_lines.append("| :--- | :--- | :--- | :--- |")
    for seg in screen_report["segments"]:
        role = seg.get("role_zh", seg["classification"])
        md_lines.append(
            f"| `{seg['segment_id']}` | {seg.get('qualified_status', '')} "
            f"| {role} | {seg.get('reason_zh', '')} |"
        )

    if ho:
        md_lines.extend(
            [
                "",
                "## 3. Holdout 物理验证",
                f"- Holdout 分段：`{ho['holdout_segment_id']}`",
                f"- 陀螺 RMSE：`{ho['gyro_rmse_calibrated_rad_s']}` vs "
                f"单位阵 `{ho['gyro_rmse_identity_rad_s']} rad/s`",
                f"- 速度预积分 RMSE 改善：**`{ho['vel_preint_improvement_pct']}%`** "
                f"(`{ho['vel_preint_rmse_zero_lever_m_s']} -> "
                f"{ho['vel_preint_rmse_calibrated_m_s']} m/s`)",
                "- 纯 IMU 去畸变墙面厚度："
                f"**`{ho['deskew_wall_thickness_zero_lever_cm']} -> "
                f"{ho['deskew_wall_thickness_calibrated_cm']} cm`**",
            ]
        )
    if loso:
        md_lines.extend(["", "## 4. 留一法 (LOSO) 稳定性", ""])
        md_lines.append("| 剔除分段 | 类型 | ΔRot (°) | Δt_xy (m) | Δτ (ms) |")
        md_lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for r in loso:
            md_lines.append(
                f"| `{r['omitted_segment_id']}` | {r['omitted_class']} | "
                f"{r['delta_rot_deg']} | {r['delta_t_xy_m']} | {r['delta_tau_ms']} |"
            )

    md_lines.extend(["", "## 5. 补采建议", ""])
    for act in report["recommendations"]["actions"]:
        md_lines.append(
            f"- **[{act['priority'].upper()}] {act['maneuver_type']}**: "
            f"{act['details']} ({act['expected_metric_improvement']})"
        )

    md_path = output_dir / "calibration_summary.md"
    md_path.write_text("\n".join(md_lines))

    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    html_path = diag_dir / "calibration_review.html"

    dof_rows = [
        [
            html.escape(k),
            f"<b>{html.escape(u['status_zh'])}</b>",
            html.escape(
                str(
                    u.get(
                        "posterior_1sigma_deg",
                        u.get("posterior_1sigma_m", u.get("posterior_1sigma_ms", "")),
                    )
                )
            ),
            html.escape(u["explanation_zh"]),
        ]
        for k, u in usability["per_dof"].items()
    ]
    seg_rows = [
        [
            html.escape(s["segment_id"]),
            f"<b>{html.escape(s.get('qualified_status', ''))}</b>",
            html.escape(s.get("role_zh", "")),
            html.escape(s.get("reason_zh", "")),
        ]
        for s in screen_report["segments"]
    ]
    loso_rows_html = [
        [
            html.escape(r["omitted_segment_id"]),
            html.escape(r["omitted_class"]),
            str(r["delta_rot_deg"]),
            str(r["delta_t_xy_m"]),
            str(r["delta_tau_ms"]),
        ]
        for r in loso
    ]
    plot_tags = []
    for p_str in (
        report["validation"].get("holdout_plot"),
        report["validation"].get("validation_plot"),
        *(screen_report.get("plots") or []),
    ):
        if p_str and Path(p_str).is_file():
            rel = Path(p_str).resolve()
            try:
                src = rel.relative_to(diag_dir.resolve())
            except ValueError:
                src = Path("..") / rel.relative_to(output_dir.resolve())
            plot_tags.append(
                f'<div><img src="{src.as_posix()}" '
                'style="max-width:100%;margin-top:12px;"/></div>'
            )

    ho_html = (
        f"<p>Holdout <code>{html.escape(ho['holdout_segment_id'])}</code>: "
        f"Gyro RMSE={ho['gyro_rmse_calibrated_rad_s']} rad/s | "
        f"Vel Preint Improve=<b>{ho['vel_preint_improvement_pct']}%</b> | "
        f"Deskew Wall Thickness=<b>{ho['deskew_wall_thickness_zero_lever_cm']} "
        f"&rarr; {ho['deskew_wall_thickness_calibrated_cm']} cm</b></p>"
        if ho
        else "<p>Holdout 未提供</p>"
    )
    body = (
        "<h1>LiDAR2IMU 分段标定与诊断评审报告</h1>\n"
        f"<p>综合结论: <b>{html.escape(report['verdict'])}</b> — "
        f"{html.escape(usability['overall_zh'])}</p>\n"
        f"<p><b>Result</b>: R_LI_xyz_deg={rpy_r} | T_LI_m={t_r} | "
        f"tau={res['time_offset_s']:.6f}s</p>\n"
        "<h2>1. 各自由度可用性</h2>\n"
        + _render_html_table(["参数块", "状态", "后验 1σ", "说明"], dof_rows)
        + f"\n<h2>2. Holdout 独立验证效果</h2>\n{ho_html}\n"
        + "<h2>3. 留一法 (LOSO) 稳定性</h2>\n"
        + _render_html_table(
            ["剔除分段", "类型", "ΔRot (°)", "Δt_xy (m)", "Δτ (ms)"],
            loso_rows_html,
        )
        + "\n<h2>4. 各分段合格性说明</h2>\n"
        + _render_html_table(["分段", "结论", "角色", "说明"], seg_rows)
        + f"\n<h2>5. 诊断可视化</h2>\n{''.join(plot_tags)}"
    )
    html_path.write_text(
        _render_html_document("LiDAR2IMU Segmented Calibration Review", body)
    )
    return md_path, html_path


def _deskew_scans_and_refine_odom(
    dyn_state: dict[str, Any],
    *,
    record_files: list[str],
    canonical_path: Path | None,
    lidar_topic: str,
    imu_topic: str,
    R_LI: np.ndarray,
    tau_s: float,
    bg_0: np.ndarray,
    voxel_m: float = 0.35,
    max_points_per_scan: int = 4500,
    time_window_s: tuple[float, float] | None = None,
    cache_dir: Path | None = None,
    keep_scans: bool = True,
) -> dict[str, Any]:
    """Point-wise IMU scan deskewing + IMU-rotation-seeded ICP odometry."""
    key_files = [str(canonical_path)] if canonical_path is not None else record_files
    win_tag = (
        f"|{time_window_s[0]:.3f}-{time_window_s[1]:.3f}"
        if time_window_s is not None
        else ""
    )
    rpy_tag = "_".join(
        f"{int(round(a))}" for a in Rot.from_matrix(R_LI).as_euler("xyz", degrees=True)
    )
    tau_tag = int(round(tau_s * 1e2))
    key = _files_cache_key(
        key_files,
        f"{lidar_topic}|{imu_topic}|{voxel_m:.4f}{win_tag}|{rpy_tag}|{tau_tag}|dsk1",
    )
    npz_path = (cache_dir / f"dsk_{key}.npz") if cache_dir else None
    if npz_path and npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as z:
            scans_xyz = None
            if keep_scans and "scan_offsets" in z and "scan_points" in z:
                offs = np.asarray(z["scan_offsets"], dtype=np.int64)
                pts = np.asarray(z["scan_points"], dtype=np.float64)
                scans_xyz = [pts[int(a) : int(b)] for a, b in zip(offs[:-1], offs[1:])]
            return {
                **dyn_state,
                "lid_t": np.asarray(z["lid_t"], dtype=np.float64),
                "lid_R": np.asarray(z["lid_R"], dtype=np.float64),
                "lid_p": np.asarray(z["lid_p"], dtype=np.float64),
                "lid_v": np.asarray(z["lid_v"], dtype=np.float64),
                "lid_a_w": np.asarray(z["lid_a_w"], dtype=np.float64),
                "lid_w": np.asarray(z["lid_w"], dtype=np.float64),
                "dt_med": np.asarray(z["dt_med"], dtype=np.float64),
                "scans_xyz": scans_xyz,
                "scans_pt_dt": None,
                "deskew_refined": True,
            }

    read_max = min(max_points_per_scan, 4500)
    raw_d = None
    if dyn_state.get("scans_pt_dt") is not None and dyn_state.get("scans_xyz"):
        scans_raw = dyn_state["scans_xyz"]
        scans_dt = dyn_state["scans_pt_dt"]
        scan_t = dyn_state["lid_t"]
    elif canonical_path is not None:
        raw_d = _read_canonical_scans_and_imu(
            canonical_path, max_points_per_scan=read_max
        )
        scans_raw, scans_dt, scan_t = (
            raw_d["scans_xyz"],
            raw_d["scans_pt_dt"],
            raw_d["scan_t"],
        )
    else:
        raw_d = _read_segment_scans_and_imu(
            record_files,
            lidar_topic,
            imu_topic,
            max_points_per_scan=read_max,
            time_window_s=time_window_s,
        )
        scans_raw, scans_dt, scan_t = (
            raw_d["scans_xyz"],
            raw_d["scans_pt_dt"],
            raw_d["scan_t"],
        )

    del raw_d
    gc_needed = len(scans_raw) > 200
    imu_t = dyn_state["imu_t"]
    imu_w_sm = _zero_phase_smooth(dyn_state["imu_w"], window=7) - bg_0
    w_i_scans = _interp_vec3(
        imu_t, imu_w_sm, scan_t + tau_s, require_within_bounds=False
    )
    w_l_scans = w_i_scans @ R_LI

    lid_t_prev = dyn_state["lid_t"]
    v_wl_at_t = np.column_stack(
        [np.interp(scan_t, lid_t_prev, dyn_state["lid_v"][:, ax]) for ax in range(3)]
    )
    deskewed_scans: list[np.ndarray] = []
    imu_rot_deltas: list[np.ndarray] = []
    for idx in range(len(scans_raw)):
        pts = scans_raw[idx]
        dts = scans_dt[idx]
        k_prev = int(np.argmin(np.abs(lid_t_prev - scan_t[idx])))
        v_l = dyn_state["lid_R"][k_prev].T @ v_wl_at_t[idx]
        w_l = w_l_scans[idx]
        if float(np.max(np.abs(dts))) > 1e-4 and len(pts) > 0:
            # Rodrigues rotation of each point back to scan midpoint t_mid
            ang = np.linalg.norm(w_l) * dts
            if float(np.linalg.norm(w_l)) > 1e-6:
                u = w_l / float(np.linalg.norm(w_l))
                uxp = np.cross(u, pts)
                udotp = (pts @ u)[:, None] * u[None, :]
                ca = np.cos(ang)[:, None]
                sa = np.sin(ang)[:, None]
                p_rot = pts * ca + uxp * sa + udotp * (1.0 - ca)
            else:
                p_rot = pts
            pts_dsk = p_rot + np.outer(dts, v_l)
        else:
            pts_dsk = pts
        deskewed_scans.append(pts_dsk)
        if idx > 0:
            t_a = float(scan_t[idx - 1]) + tau_s
            t_b = float(scan_t[idx]) + tau_s
            grid = np.linspace(t_a, t_b, 12)
            wg = _interp_vec3(imu_t, imu_w_sm, grid, require_within_bounds=False)
            R_inc = np.eye(3, dtype=np.float64)
            for k in range(len(grid) - 1):
                R_inc = (
                    R_inc
                    @ Rot.from_rotvec(
                        0.5 * (wg[k] + wg[k + 1]) * (grid[k + 1] - grid[k])
                    ).as_matrix()
                )
            imu_rot_deltas.append(_project_so3(R_LI.T @ R_inc @ R_LI))

    odom = _run_scan_to_submap_odometry(
        scan_t,
        deskewed_scans,
        voxel_m=voxel_m,
        imu_rot_deltas=imu_rot_deltas,
    )
    compact_scans = [
        sc_pts[:: max(1, len(sc_pts) // 4000)].astype(np.float64)
        for sc_pts in deskewed_scans
    ]
    del scans_raw, scans_dt, deskewed_scans
    if gc_needed:
        import gc

        gc.collect()
    refined = {
        **dyn_state,
        **odom,
        "scans_xyz": compact_scans if keep_scans else None,
        "scans_pt_dt": None,
        "deskew_refined": True,
    }
    if npz_path is not None:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        offs = [0]
        chunks = []
        for sub_pts in compact_scans:
            sub_f32 = sub_pts.astype(np.float32)
            chunks.append(sub_f32)
            offs.append(offs[-1] + len(sub_f32))
        np.savez(
            npz_path,
            lid_t=refined["lid_t"],
            lid_R=refined["lid_R"],
            lid_p=refined["lid_p"],
            lid_v=refined["lid_v"],
            lid_a_w=refined["lid_a_w"],
            lid_w=refined["lid_w"],
            dt_med=refined["dt_med"],
            scan_offsets=np.asarray(offs, dtype=np.int64),
            scan_points=(
                np.vstack(chunks) if chunks else np.zeros((0, 3), dtype=np.float32)
            ),
        )
    return refined


def _load_or_build_segment_bundle(
    *,
    sid: str,
    classification: str,
    embedded_static: list[Any],
    record_files: list[str],
    canonical_path: Path | None = None,
    lidar_topic: str,
    imu_topic: str,
    cfg: SegmentedCalibrationConfig,
    cache_dir: Path | None,
    time_window_s: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Load cached segment states/odometry or extract and cache on first run."""
    key_files = [str(canonical_path)] if canonical_path is not None else record_files
    win_tag = (
        f"|{time_window_s[0]:.3f}-{time_window_s[1]:.3f}"
        if time_window_s is not None
        else ""
    )
    key = _files_cache_key(
        key_files, f"{lidar_topic}|{imu_topic}|{cfg.odom_voxel_m:.4f}{win_tag}|v2"
    )
    npz_path = (cache_dir / f"seg_{key}.npz") if cache_dir else None
    meta_path = (cache_dir / f"seg_{key}.yaml") if cache_dir else None

    if npz_path and meta_path and npz_path.is_file() and meta_path.is_file():
        meta = yaml.safe_load(meta_path.read_text()) or {}
        with np.load(npz_path, allow_pickle=False) as z:
            scans_xyz = None
            scans_pt_dt = None
            if "scan_offsets" in z and "scan_points" in z:
                offs = np.asarray(z["scan_offsets"], dtype=np.int64)
                pts = np.asarray(z["scan_points"], dtype=np.float64)
                scans_xyz = [pts[int(a) : int(b)] for a, b in zip(offs[:-1], offs[1:])]
                if "scan_pt_dt" in z:
                    dts = np.asarray(z["scan_pt_dt"], dtype=np.float64)
                    scans_pt_dt = [
                        dts[int(a) : int(b)] for a, b in zip(offs[:-1], offs[1:])
                    ]
            dyn_state = None
            if "lid_t" in z and len(z["lid_t"]) > 0:
                dyn_state = {
                    "segment_id": sid,
                    "classification": classification,
                    "imu_t": np.asarray(z["imu_t"], dtype=np.float64),
                    "imu_w": np.asarray(z["imu_w"], dtype=np.float64),
                    "imu_a": np.asarray(z["imu_a"], dtype=np.float64),
                    "lid_t": np.asarray(z["lid_t"], dtype=np.float64),
                    "lid_R": np.asarray(z["lid_R"], dtype=np.float64),
                    "lid_p": np.asarray(z["lid_p"], dtype=np.float64),
                    "lid_v": np.asarray(z["lid_v"], dtype=np.float64),
                    "lid_a_w": np.asarray(z["lid_a_w"], dtype=np.float64),
                    "lid_w": np.asarray(z["lid_w"], dtype=np.float64),
                    "dt_med": np.asarray(z["dt_med"], dtype=np.float64),
                    "scans_xyz": scans_xyz,
                    "scans_pt_dt": scans_pt_dt,
                }
            static_anchor = None
            if "gravity_imu" in z and len(z["gravity_imu"]) == 3:
                static_anchor = {
                    "segment_id": sid,
                    "gravity_imu": np.asarray(z["gravity_imu"], dtype=np.float64),
                    "ground_normals": np.asarray(z["ground_normals"], dtype=np.float64),
                }
            return {
                "lidar_frame": meta.get("lidar_frame", "lidar"),
                "imu_frame": meta.get("imu_frame", "imu"),
                "bg_sample": (
                    np.asarray(z["bg_sample"], dtype=np.float64)
                    if "bg_sample" in z and len(z["bg_sample"]) == 3
                    else None
                ),
                "static_anchor": static_anchor,
                "dyn_state": dyn_state,
            }

    if canonical_path is not None:
        raw_data = _read_canonical_scans_and_imu(
            canonical_path, max_points_per_scan=cfg.odom_max_points_per_scan
        )
    else:
        raw_data = _read_segment_scans_and_imu(
            record_files,
            lidar_topic,
            imu_topic,
            max_points_per_scan=cfg.odom_max_points_per_scan,
            time_window_s=time_window_s,
        )

    bg_sample = None
    static_anchor = None
    if classification == "STATIC_ANCHOR" or embedded_static:
        imu_t_raw = raw_data["imu_t"]
        t0_raw = float(imu_t_raw[0])
        w_norm = np.linalg.norm(raw_data["imu_w"], axis=1)
        a_med_raw = np.median(raw_data["imu_a"], axis=0)
        stat_m = (w_norm <= 0.025) & (
            np.linalg.norm(raw_data["imu_a"] - a_med_raw, axis=1) <= 0.25
        )
        if classification != "STATIC_ANCHOR" and embedded_static:
            in_win = np.zeros(len(imu_t_raw), dtype=bool)
            for ew in embedded_static:
                in_win |= (imu_t_raw - t0_raw >= float(ew["rel_start_s"])) & (
                    imu_t_raw - t0_raw <= float(ew["rel_end_s"])
                )
            stat_m &= in_win
        if int(np.sum(stat_m)) >= 30:
            bg_sample = np.median(raw_data["imu_w"][stat_m], axis=0)
            grav_i = np.median(raw_data["imu_a"][stat_m], axis=0)
            sample_idx = np.linspace(
                0,
                max(0, len(raw_data["scans_xyz"]) - 1),
                num=min(5, len(raw_data["scans_xyz"])),
                dtype=int,
            ).tolist()
            g_norms = _extract_ground_normals_from_scans(
                raw_data["scans_xyz"], sample_idx
            )
            static_anchor = {
                "segment_id": sid,
                "gravity_imu": grav_i,
                "ground_normals": g_norms,
            }

    dyn_state = None
    if classification in {"TURN_BIDIR", "TURN_ASYM", "STRAIGHT_ACCEL"}:
        odom = _run_scan_to_submap_odometry(
            raw_data["scan_t"],
            raw_data["scans_xyz"],
            voxel_m=cfg.odom_voxel_m,
        )
        dyn_state = {
            "segment_id": sid,
            "classification": classification,
            "imu_t": raw_data["imu_t"],
            "imu_w": raw_data["imu_w"],
            "imu_a": raw_data["imu_a"],
            "scans_xyz": raw_data["scans_xyz"],
            "scans_pt_dt": raw_data.get("scans_pt_dt"),
            **odom,
        }

    if cache_dir is not None and npz_path is not None and meta_path is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        arrays_to_save: dict[str, Any] = {}
        if bg_sample is not None:
            arrays_to_save["bg_sample"] = bg_sample
        if static_anchor is not None:
            arrays_to_save["gravity_imu"] = static_anchor["gravity_imu"]
            arrays_to_save["ground_normals"] = static_anchor["ground_normals"]
        if dyn_state is not None:
            arrays_to_save.update(
                {
                    "imu_t": dyn_state["imu_t"],
                    "imu_w": dyn_state["imu_w"],
                    "imu_a": dyn_state["imu_a"],
                    "lid_t": dyn_state["lid_t"],
                    "lid_R": dyn_state["lid_R"],
                    "lid_p": dyn_state["lid_p"],
                    "lid_v": dyn_state["lid_v"],
                    "lid_a_w": dyn_state["lid_a_w"],
                    "lid_w": dyn_state["lid_w"],
                    "dt_med": dyn_state["dt_med"],
                }
            )
            offs = [0]
            chunks = []
            dt_chunks = []
            dts_src = dyn_state.get("scans_pt_dt")
            for idx_sc, sc_pts in enumerate(dyn_state["scans_xyz"]):
                step_c = max(1, len(sc_pts) // 4000)
                sub_pts = sc_pts[::step_c].astype(np.float32)
                chunks.append(sub_pts)
                if dts_src is not None and idx_sc < len(dts_src):
                    dt_chunks.append(dts_src[idx_sc][::step_c].astype(np.float32))
                offs.append(offs[-1] + len(sub_pts))
            arrays_to_save["scan_offsets"] = np.asarray(offs, dtype=np.int64)
            arrays_to_save["scan_points"] = (
                np.vstack(chunks) if chunks else np.zeros((0, 3), dtype=np.float32)
            )
            if dt_chunks:
                arrays_to_save["scan_pt_dt"] = np.concatenate(dt_chunks)
        np.savez(npz_path, **arrays_to_save)
        meta_path.write_text(
            yaml.safe_dump(
                {
                    "lidar_frame": raw_data["lidar_frame"],
                    "imu_frame": raw_data["imu_frame"],
                },
                sort_keys=False,
            )
        )

    return {
        "lidar_frame": raw_data["lidar_frame"],
        "imu_frame": raw_data["imu_frame"],
        "bg_sample": bg_sample,
        "static_anchor": static_anchor,
        "dyn_state": dyn_state,
    }


def _load_T_I_L_from_yaml(path: Path) -> np.ndarray:
    mat, parent_f, child_f, _, _ = load_extrinsics_file(str(path))
    if "imu" in child_f.lower() and "imu" not in parent_f.lower():
        mat = np.linalg.inv(mat)
    return mat


def calibrate_segments(
    inputs: list[Path],
    output_dir: Path,
    cfg: SegmentedCalibrationConfig = SegmentedCalibrationConfig(),
    *,
    batch_traces: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Run multi-segment screening, joint calibration, and validation."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (
        Path(cfg.cache_dir)
        if cfg.cache_dir is not None
        else (output_dir / "segment_cache")
    )

    initial_R_LI = np.eye(3, dtype=np.float64)
    initial_T_LI = np.zeros(3, dtype=np.float64)
    if cfg.initial_extrinsic_yaml is not None:
        mat0 = _load_T_I_L_from_yaml(cfg.initial_extrinsic_yaml)
        initial_R_LI = _project_so3(mat0[:3, :3])
        initial_T_LI = mat0[:3, 3]

    screen_cfg = DiagnosticSegmentScreeningConfig(
        lidar_topic=cfg.lidar_topic,
        imu_topic=cfg.imu_topic,
        pose_topic=cfg.pose_topic,
        initial_R_LI=initial_R_LI,
        recover_gap_windows=cfg.recover_gap_windows,
    )
    with tempfile.TemporaryDirectory(prefix="l2i-cal-seg-") as tmp_root:
        kind, items = _discover_inputs(inputs, Path(tmp_root))
        screen_inputs = (
            list(dict.fromkeys(Path(sc["record_files"][0]).parent for sc in items))
            if kind == "record"
            else items
        )
        screen_report = screen_segments(
            screen_inputs,
            output_dir / "screening",
            screen_cfg,
            cache_dir=cache_dir,
        )
        by_id: dict[str, Any] = {}
        by_files: dict[tuple[str, ...], Any] = {}
        canon_by_id: dict[str, Path] = {}
        if kind == "record":
            for sc in items:
                by_id[sc["scene_id"]] = sc
                by_files[tuple(sorted(sc["record_files"]))] = sc
        else:
            for item in items:
                p_c = Path(item)
                sid_c = p_c.stem if p_c.is_file() else p_c.name
                canon_by_id[sid_c] = p_c

        static_anchors: list[dict[str, Any]] = []
        dyn_states: list[dict[str, Any]] = []
        lidar_frame_out = "lidar"
        imu_frame_out = "imu"
        bg_samples: list[np.ndarray] = []

        for seg_meta in screen_report["segments"]:
            if not seg_meta["usable_for_calibration"]:
                continue
            sid = seg_meta["segment_id"]
            l_topic = seg_meta["clock_and_contract"]["lidar_topic"]
            i_topic = seg_meta["clock_and_contract"]["imu_topic"]

            if batch_traces and sid in batch_traces:
                arrays = parse_batch_trace_arrays(batch_traces[sid])
                dt_m = (
                    float(np.median(np.diff(arrays["lid_t"])))
                    if len(arrays["lid_t"]) > 1
                    else 0.033
                )
                state = {
                    "segment_id": sid,
                    "classification": seg_meta["classification"],
                    "imu_t": arrays["imu_t"],
                    "imu_w": arrays["imu_w"],
                    "imu_a": arrays["imu_a"],
                    "lid_t": arrays["lid_t"],
                    "lid_R": arrays["lid_R"],
                    "lid_p": arrays["lid_p"],
                    "lid_v": arrays["lid_v"],
                    "lid_a_w": np.gradient(
                        _zero_phase_smooth(arrays["lid_v"], 7), dt_m, axis=0
                    ),
                    "lid_w": arrays["lid_w"],
                    "dt_med": np.array([dt_m]),
                    "scans_xyz": None,
                }
                dyn_states.append(state)
                w_norm_bt = np.linalg.norm(arrays["imu_w"], axis=1)
                stat_bt = w_norm_bt <= 0.025
                if int(np.sum(stat_bt)) >= 20 and len(arrays["ground_normal"]) > 0:
                    bg_samples.append(np.median(arrays["imu_w"][stat_bt], axis=0))
                    grav_bt = np.median(arrays["imu_a"][stat_bt], axis=0)
                    static_anchors.append(
                        {
                            "segment_id": sid,
                            "gravity_imu": grav_bt,
                            "ground_normals": arrays["ground_normal"][:10],
                        }
                    )
                continue

            if kind == "record":
                lookup_id = seg_meta.get("parent_segment_id", sid)
                matched = by_id.get(lookup_id) or by_files.get(
                    tuple(sorted(seg_meta["source_files"]))
                )
                if matched is None:
                    continue
                rec_files_arg = matched["record_files"]
                canon_arg = None
            else:
                canon_arg = canon_by_id.get(sid)
                if canon_arg is None:
                    continue
                rec_files_arg = []

            tw = seg_meta.get("time_window_s")
            tw_arg = (float(tw[0]), float(tw[1])) if tw else None
            bundle = _load_or_build_segment_bundle(
                sid=sid,
                classification=seg_meta["classification"],
                embedded_static=seg_meta.get("embedded_static_anchors", []),
                record_files=rec_files_arg,
                canonical_path=canon_arg,
                lidar_topic=l_topic,
                imu_topic=i_topic,
                cfg=cfg,
                cache_dir=cache_dir,
                time_window_s=tw_arg,
            )
            lidar_frame_out = bundle["lidar_frame"]
            imu_frame_out = bundle["imu_frame"]
            if bundle["bg_sample"] is not None:
                bg_samples.append(bundle["bg_sample"])
            if bundle["static_anchor"] is not None:
                static_anchors.append(bundle["static_anchor"])
            if bundle["dyn_state"] is not None:
                dyn_states.append(bundle["dyn_state"])

    if not dyn_states:
        raise RuntimeError(
            "No usable dynamic segments available for calibration; "
            "review screening/recommendations.yaml"
        )

    bg_0 = np.median(np.vstack(bg_samples), axis=0) if bg_samples else np.zeros(3)

    # Split Holdout vs Train segments without ever stripping the sole turn segment
    holdout_seg = None
    if cfg.holdout_segment:
        for idx, seg in enumerate(dyn_states):
            if seg["segment_id"] == cfg.holdout_segment:
                holdout_seg = dyn_states.pop(idx)
                break
        if holdout_seg is None:
            raise ValueError(
                f"Requested holdout segment not found: {cfg.holdout_segment}"
            )
    elif len(dyn_states) >= 3:
        bidir_turns = [
            i for i, s in enumerate(dyn_states) if s["classification"] == "TURN_BIDIR"
        ]
        all_turns = [
            i
            for i, s in enumerate(dyn_states)
            if s["classification"] in {"TURN_BIDIR", "TURN_ASYM"}
        ]
        straights = [
            i
            for i, s in enumerate(dyn_states)
            if s["classification"] == "STRAIGHT_ACCEL"
        ]
        if len(bidir_turns) >= 2:
            holdout_seg = dyn_states.pop(bidir_turns[-1])
        elif len(all_turns) >= 2:
            holdout_seg = dyn_states.pop(all_turns[-1])
        elif len(straights) >= 2:
            holdout_seg = dyn_states.pop(straights[-1])

    tau_0 = _estimate_coarse_tau_across_segments(dyn_states, cfg.max_tau_search_s)
    R_LI_0 = _solve_initial_rotation(
        dyn_states, static_anchors, tau_0, bg_0, initial_R_LI
    )
    t_IL_0 = -(R_LI_0.T @ initial_T_LI)

    nominal = _solve_multi_segment_joint(
        dyn_states,
        static_anchors,
        R_LI_init=R_LI_0,
        t_IL_init=t_IL_0,
        tau_init=tau_0,
        bg_0=bg_0,
        cfg=cfg,
    )

    # Independent Validation Suite (Item 4)
    # 4a) Holdout validation
    holdout_metrics = (
        _evaluate_holdout_segment(nominal, holdout_seg, bg_0)
        if holdout_seg is not None
        else None
    )

    # 4b) Leave-One-Segment-Out (LOSO)
    loso_rows: list[dict[str, Any]] = []
    if cfg.run_loso and len(dyn_states) >= 2:
        for i in range(len(dyn_states)):
            sub = [s for j, s in enumerate(dyn_states) if j != i]
            sol_i = _solve_multi_segment_joint(
                sub,
                static_anchors,
                R_LI_init=nominal["R_LI"],
                t_IL_init=nominal["t_IL"],
                tau_init=nominal["tau_s"],
                bg_0=bg_0,
                cfg=cfg,
            )
            loso_rows.append(
                {
                    "omitted_segment_id": dyn_states[i]["segment_id"],
                    "omitted_class": dyn_states[i]["classification"],
                    "delta_rot_deg": round(
                        _rotation_error_deg(nominal["R_LI"], sol_i["R_LI"]), 4
                    ),
                    "delta_t_xy_m": round(
                        float(np.linalg.norm(nominal["T_LI"][:2] - sol_i["T_LI"][:2])),
                        4,
                    ),
                    "delta_t_z_m": round(
                        float(abs(nominal["T_LI"][2] - sol_i["T_LI"][2])), 4
                    ),
                    "delta_tau_ms": round(
                        float(abs(nominal["tau_s"] - sol_i["tau_s"]) * 1e3), 3
                    ),
                }
            )

    # 4c) Perturbation & Seed Repeatability
    seed_rows: list[dict[str, Any]] = []
    if cfg.run_seed_repeatability:
        for label, d_yaw, d_t in (
            ("yaw_plus_20deg", 20.0, np.array([0.3, -0.3, 0.0])),
            ("yaw_minus_20deg", -20.0, np.array([-0.3, 0.3, 0.0])),
        ):
            R_p = Rot.from_euler("z", d_yaw, degrees=True).as_matrix() @ nominal["R_LI"]
            R_p_init = _solve_initial_rotation(
                dyn_states, static_anchors, tau_0, bg_0, R_p
            )
            sol_p = _solve_multi_segment_joint(
                dyn_states,
                static_anchors,
                R_LI_init=R_p_init,
                t_IL_init=nominal["t_IL"] + d_t,
                tau_init=tau_0,
                bg_0=bg_0,
                cfg=cfg,
            )
            seed_rows.append(
                {
                    "seed_label": label,
                    "delta_rot_deg": round(
                        _rotation_error_deg(nominal["R_LI"], sol_p["R_LI"]), 4
                    ),
                    "delta_t_xy_m": round(
                        float(np.linalg.norm(nominal["T_LI"][:2] - sol_p["T_LI"][:2])),
                        4,
                    ),
                    "delta_tau_ms": round(
                        float(abs(nominal["tau_s"] - sol_p["tau_s"]) * 1e3), 3
                    ),
                }
            )

    # 4d) Sensitivity sweeps (tau perturbation & regularization lambda)
    sens_rows: list[dict[str, Any]] = []
    if cfg.run_sensitivity:
        for dt_ms in (-10.0, -5.0, 0.0, 5.0, 10.0):
            sol_t = _solve_multi_segment_joint(
                dyn_states,
                static_anchors,
                R_LI_init=nominal["R_LI"],
                t_IL_init=nominal["t_IL"],
                tau_init=nominal["tau_s"],
                bg_0=bg_0,
                cfg=cfg,
                fix_tau=nominal["tau_s"] + dt_ms * 1e-3,
            )
            sens_rows.append(
                {
                    "sweep": "tau_ms",
                    "value": dt_ms,
                    "delta_rot_deg": round(
                        _rotation_error_deg(nominal["R_LI"], sol_t["R_LI"]), 4
                    ),
                    "delta_t_xy_m": round(
                        float(np.linalg.norm(nominal["T_LI"][:2] - sol_t["T_LI"][:2])),
                        4,
                    ),
                    "cost": round(sol_t["solver"]["cost"], 4),
                }
            )
        for mult in (0.1, 1.0, 10.0):
            sol_l = _solve_multi_segment_joint(
                dyn_states,
                static_anchors,
                R_LI_init=nominal["R_LI"],
                t_IL_init=nominal["t_IL"],
                tau_init=nominal["tau_s"],
                bg_0=bg_0,
                cfg=cfg,
                reg_lambda=cfg.reg_lambda * mult,
            )
            sens_rows.append(
                {
                    "sweep": "lambda_mult",
                    "value": mult,
                    "delta_rot_deg": round(
                        _rotation_error_deg(nominal["R_LI"], sol_l["R_LI"]), 4
                    ),
                    "delta_t_xy_m": round(
                        float(np.linalg.norm(nominal["T_LI"][:2] - sol_l["T_LI"][:2])),
                        4,
                    ),
                }
            )

    # 4e) Optional external reference (CAD / total-station) read-only check
    external_ref_diff = None
    if cfg.external_extrinsic_yaml is not None:
        mat_ext = _load_T_I_L_from_yaml(cfg.external_extrinsic_yaml)
        ext_rpy = Rot.from_matrix(_project_so3(mat_ext[:3, :3])).as_euler(
            "xyz", degrees=True
        )
        external_ref_diff = {
            "reference_path": str(cfg.external_extrinsic_yaml.resolve()),
            "rotation_error_deg": round(
                _rotation_error_deg(mat_ext[:3, :3], nominal["R_LI"]), 4
            ),
            "rpy_diff_deg": [
                round(float(a - b), 4) for a, b in zip(nominal["rpy_xyz_deg"], ext_rpy)
            ],
            "translation_diff_xyz_m": [
                round(float(a - b), 4) for a, b in zip(nominal["T_LI"], mat_ext[:3, 3])
            ],
            "planar_translation_diff_m": round(
                float(np.linalg.norm(nominal["T_LI"][:2] - mat_ext[:2, 3])), 4
            ),
        }

    val_plot = _render_validation_plot(
        loso_rows, sens_rows, holdout_metrics, output_dir
    )
    holdout_plot = _render_holdout_diagnostic_plot(holdout_metrics, output_dir)
    holdout_clean = (
        {k: v for k, v in holdout_metrics.items() if k != "_plot_data"}
        if holdout_metrics is not None
        else None
    )

    # Export standardized extrinsic YAML
    ext_dir = output_dir / "extrinsics"
    ext_dir.mkdir(parents=True, exist_ok=True)
    ext_path = ext_dir / f"{imu_frame_out}_{lidar_frame_out}_extrinsics.yaml"
    save_extrinsics_yaml(
        str(ext_path),
        parent_frame=imu_frame_out,
        child_frame=lidar_frame_out,
        matrix=nominal["T_I_L"],
        metadata={
            "method": "multi_segment_kinematic_v1",
            "time_offset_s": float(nominal["tau_s"]),
            "train_segments": [s["segment_id"] for s in dyn_states],
            "holdout_segment": holdout_seg["segment_id"] if holdout_seg else None,
        },
    )

    result_usability = _build_result_usability(
        screen_report=screen_report,
        nominal=nominal,
        holdout_metrics=holdout_clean,
        loso_rows=loso_rows,
        seed_rows=seed_rows,
    )
    rec_verdict = screen_report["recommendations"]["verdict"]
    verdict = "review_only"
    if (
        rec_verdict == "sufficient"
        and holdout_clean is not None
        and holdout_clean["vel_preint_improvement_pct"] > 5.0
        and (not loso_rows or max(r["delta_t_xy_m"] for r in loso_rows) <= 0.10)
    ):
        verdict = "accepted_candidate"

    report = {
        "schema_version": 1,
        "module": "lidar2imu_segmented_calib",
        "verdict": verdict,
        "release_ready": False,
        "frames": {"imu": imu_frame_out, "lidar": lidar_frame_out},
        "extrinsic_yaml": str(ext_path.resolve()),
        "train_segments": [s["segment_id"] for s in dyn_states],
        "static_anchor_segments": [a["segment_id"] for a in static_anchors],
        "result": {
            "rotation_xyz_deg": nominal["rpy_xyz_deg"],
            "translation_LI_m": [float(v) for v in nominal["T_LI"]],
            "translation_IL_m": [float(v) for v in nominal["t_IL"]],
            "time_offset_s": float(nominal["tau_s"]),
            "posterior_std": nominal["posterior_std"],
            "solver": nominal["solver"],
        },
        "result_usability": result_usability,
        "screening_verdict": rec_verdict,
        "recommendations": screen_report["recommendations"],
        "validation": {
            "holdout": holdout_clean,
            "leave_one_segment_out": loso_rows,
            "seed_repeatability": seed_rows,
            "sensitivity": sens_rows,
            "external_reference_comparison": external_ref_diff,
            "validation_plot": val_plot,
            "holdout_plot": holdout_plot,
        },
    }
    md_path, html_path = _write_calibration_review_artifacts(
        report, screen_report, output_dir
    )
    report["summary_markdown"] = str(md_path.resolve())
    report["html_report"] = str(html_path.resolve())
    (output_dir / "segmented_calibration_report.yaml").write_text(
        yaml.safe_dump(report, sort_keys=False)
    )
    return report
