"""Segmented single-LiDAR-to-IMU calibration following the shared paradigm.

Stages:
1. Extraction & screening (`audit_and_segment_dataset` / `prepare_segmented_inputs`)
2. Per-segment GRIL frontend + multi-segment shared-extrinsic solve (`gril_native_multi_batch`)
3. Paradigm evaluation (`quality_gates`, frontend drop accounting, cross-segment spread,
   independent holdout, and `common/evaluation.py` artifacts)
"""

from __future__ import annotations

import subprocess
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
