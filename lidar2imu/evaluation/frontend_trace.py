"""Numerical equivalence reporting for GRIL frontend traces."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def compare_frontend_traces(
    reference_path: Path,
    candidate_path: Path,
    *,
    epsilon_multiplier: float = 16.0,
) -> dict[str, Any]:
    machine_epsilon = sys.float_info.epsilon
    absolute_tolerance = machine_epsilon
    relative_tolerance = epsilon_multiplier * machine_epsilon
    numeric_values = 0
    inexact_values = 0
    max_absolute_error = 0.0
    max_relative_error = 0.0
    inexact_by_record: dict[str, int] = {}

    with reference_path.open() as reference, candidate_path.open() as candidate:
        for line_number, lines in enumerate(
            itertools.zip_longest(reference, candidate), start=1
        ):
            reference_line, candidate_line = lines
            if reference_line is None or candidate_line is None:
                return {
                    "verdict": "different",
                    "reason": f"trace length differs at line {line_number}",
                }
            reference_tokens = reference_line.split()
            candidate_tokens = candidate_line.split()
            if (
                len(reference_tokens) != len(candidate_tokens)
                or not reference_tokens
                or reference_tokens[0] != candidate_tokens[0]
            ):
                return {
                    "verdict": "different",
                    "reason": f"trace structure differs at line {line_number}",
                }
            record = reference_tokens[0]
            for token_index, (reference_token, candidate_token) in enumerate(
                zip(reference_tokens[1:], candidate_tokens[1:]), start=1
            ):
                try:
                    reference_value = float(reference_token)
                    candidate_value = float(candidate_token)
                except ValueError:
                    if reference_token != candidate_token:
                        return {
                            "verdict": "different",
                            "reason": (
                                "trace token differs at "
                                f"line {line_number}, token {token_index}"
                            ),
                        }
                    continue

                numeric_values += 1
                absolute_error = abs(reference_value - candidate_value)
                scale = max(abs(reference_value), abs(candidate_value))
                relative_error = (
                    absolute_error / scale if scale > 0.0 else absolute_error
                )
                max_absolute_error = max(max_absolute_error, absolute_error)
                max_relative_error = max(max_relative_error, relative_error)
                if absolute_error > 0.0:
                    inexact_values += 1
                    inexact_by_record[record] = inexact_by_record.get(record, 0) + 1
                if absolute_error > (absolute_tolerance + relative_tolerance * scale):
                    return {
                        "verdict": "different",
                        "reason": (
                            "numeric value differs beyond floating-point bound at "
                            f"line {line_number}, token {token_index}"
                        ),
                        "absolute_error": absolute_error,
                        "relative_error": relative_error,
                    }

    return {
        "verdict": "equivalent",
        "comparison": "IEEE-754 double roundoff bound",
        "machine_epsilon": machine_epsilon,
        "epsilon_multiplier": epsilon_multiplier,
        "numeric_values": numeric_values,
        "inexact_values": inexact_values,
        "inexact_by_record": inexact_by_record,
        "max_absolute_error": max_absolute_error,
        "max_relative_error": max_relative_error,
    }


def summarize_frontend_data_accounting(
    run_dir: Path,
    *,
    dataset_manifest: Path | None = None,
) -> dict[str, Any]:
    """Audit internal GRIL frontend/batch retention and dropped-data sources."""
    run_dir = Path(run_dir)
    trace_path = run_dir / "GRIL_full_frontend_trace_v1.txt"
    batch_trace_path = run_dir / "GRIL_batch_trace_v1.txt"
    manifest_path = run_dir / "manifest.yaml"

    manifest = (
        yaml.safe_load(manifest_path.read_text()) if manifest_path.is_file() else {}
    ) or {}
    if dataset_manifest is None and (manifest.get("input") or {}).get("dataset"):
        dataset_manifest = Path(manifest["input"]["dataset"])
    dataset_meta = (
        yaml.safe_load(Path(dataset_manifest).read_text())
        if dataset_manifest is not None and Path(dataset_manifest).is_file()
        else {}
    ) or {}
    source_scans = (dataset_meta.get("counts") or {}).get("lidar_scans")
    source_imu = (dataset_meta.get("counts") or {}).get("imu_samples")

    imu_events = 0
    lidar_events = 0
    packages = 0
    odometry_updates = 0
    skipped_map_not_ready = 0
    skipped_degenerate_features = 0
    calibration_pushes = 0
    forward_gap_resets = 0
    imu_rollbacks = 0
    lidar_rollbacks = 0
    motion_start_s: float | None = None
    first_lidar_t_s: float | None = None
    last_lidar_t_s: float | None = None
    first_package_t_s: float | None = None
    data_sufficiency_triggered = False
    eof_handoff = False
    insufficient_data_eof = False
    pkg_counts: list[int] = []
    pkg_ends: list[float] = []
    imu_pkg_times: list[float] = []

    if trace_path.is_file():
        with trace_path.open() as stream:
            for raw in stream:
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                head = parts[0]
                if head == "imu_event":
                    imu_events += 1
                    if len(parts) > 4 and parts[4] == "1":
                        imu_rollbacks += 1
                    if len(parts) > 3:
                        imu_pkg_times.append(float(parts[3]))
                elif head == "lidar_event":
                    lidar_events += 1
                    t_s = float(parts[4])
                    if first_lidar_t_s is None:
                        first_lidar_t_s = t_s
                    last_lidar_t_s = t_s
                    if len(parts) > 10 and parts[10] == "1":
                        lidar_rollbacks += 1
                elif head == "package":
                    packages += 1
                    t_beg = float(parts[3])
                    t_end = float(parts[4])
                    cnt = int(parts[5])
                    if first_package_t_s is None:
                        first_package_t_s = t_beg
                    pkg_ends.append(t_end)
                    pkg_counts.append(cnt)
                elif head == "odometry":
                    if len(parts) > 2 and parts[2] == "1":
                        odometry_updates += 1
                elif head == "frame_skipped":
                    if len(parts) > 1 and parts[1] == "map_not_ready":
                        skipped_map_not_ready += 1
                    elif len(parts) > 1 and parts[1] == "degenerate_features":
                        skipped_degenerate_features += 1
                elif head == "motion_start":
                    motion_start_s = float(parts[1])
                elif head == "calibration_push":
                    calibration_pushes += 1
                elif head == "data_sufficiency" and len(parts) > 1 and parts[1] == "1":
                    data_sufficiency_triggered = True
                elif head == "eof_handoff":
                    eof_handoff = True
                elif head == "insufficient_data":
                    insufficient_data_eof = True
                elif head == "forward_gap_reset":
                    forward_gap_resets += 1
                    imu_pkg_times.clear()
                    pkg_ends.clear()
                    pkg_counts.clear()
                    first_package_t_s = None
                    motion_start_s = None
                    calibration_pushes = 0
                    odometry_updates = 0
                    skipped_map_not_ready = 0
                    skipped_degenerate_features = 0

    # Reconstruct cross-package dt zeroed under package_reset AHRS mode
    ahrs_zeroed_intervals = 0
    ahrs_zeroed_duration_s = 0.0
    ahrs_dt_mode = (
        ((manifest.get("runtime_semantics") or {}).get("stabilization") or {}).get(
            "ahrs_dt_mode"
        )
        or "package_reset"
    )
    if pkg_ends and imu_pkg_times:
        imu_arr = np.asarray(imu_pkg_times, dtype=np.float64)
        start = 0
        for end_t, cnt in zip(pkg_ends, pkg_counts):
            end = int(np.searchsorted(imu_arr, end_t, side="right"))
            if end - start == cnt and start > 0 and cnt > 0:
                ahrs_zeroed_intervals += 1
                ahrs_zeroed_duration_s += float(imu_arr[start] - imu_arr[start - 1])
            start = end

    pre_motion_discarded_packages = max(0, odometry_updates - calibration_pushes)
    pre_motion_discarded_s = (
        max(0.0, float(motion_start_s - first_package_t_s))
        if motion_start_s is not None and first_package_t_s is not None
        else 0.0
    )
    early_stop_truncated_scans = (
        max(0, int(source_scans) - lidar_events)
        if source_scans is not None and data_sufficiency_triggered
        else 0
    )
    source_duration_s = None
    if dataset_manifest is not None and Path(dataset_manifest).is_file():
        lidar_npz = Path(dataset_manifest).parent / (
            (dataset_meta.get("arrays") or {}).get("lidar", {}).get("path", "lidar.npz")
        )
        if lidar_npz.is_file():
            with np.load(lidar_npz, allow_pickle=False) as ld:
                ts = ld["scan_timestamps_ns"]
                if len(ts) >= 2:
                    source_duration_s = float((int(ts[-1]) - int(ts[0])) * 1e-9)
    early_stop_truncated_s = 0.0
    if (
        data_sufficiency_triggered
        and source_duration_s is not None
        and first_lidar_t_s is not None
        and last_lidar_t_s is not None
    ):
        early_stop_truncated_s = max(
            0.0, source_duration_s - (last_lidar_t_s - first_lidar_t_s)
        )

    batch_imu_states = 0
    batch_lidar_states = 0
    if batch_trace_path.is_file():
        with batch_trace_path.open() as stream:
            for line in stream:
                if line.startswith("imu_states "):
                    batch_imu_states = int(line.split()[1])
                elif line.startswith("lidar_states "):
                    batch_lidar_states = int(line.split()[1])
                    break

    return {
        "source_scans": int(source_scans) if source_scans is not None else None,
        "source_imu_samples": int(source_imu) if source_imu is not None else None,
        "consumed_lidar_scans": int(lidar_events),
        "consumed_imu_events": int(imu_events),
        "cut_packages": int(packages),
        "odometry_updates": int(odometry_updates),
        "skipped_map_not_ready": int(skipped_map_not_ready),
        "skipped_degenerate_features": int(skipped_degenerate_features),
        "forward_gap_resets": int(forward_gap_resets),
        "lidar_rollbacks": int(lidar_rollbacks),
        "imu_rollbacks": int(imu_rollbacks),
        "motion_start_time_s": motion_start_s,
        "pre_motion_start_discarded_packages": int(pre_motion_discarded_packages),
        "pre_motion_start_discarded_s": round(pre_motion_discarded_s, 4),
        "calibration_pushed_states": int(calibration_pushes),
        "data_sufficiency_triggered_early": bool(data_sufficiency_triggered),
        "eof_handoff": bool(eof_handoff),
        "insufficient_data_eof": bool(insufficient_data_eof),
        "early_stop_truncated_scans": int(early_stop_truncated_scans),
        "early_stop_truncated_s": round(early_stop_truncated_s, 4),
        "batch_imu_states": int(batch_imu_states),
        "batch_lidar_states": int(batch_lidar_states),
        "ahrs_dt_mode": ahrs_dt_mode,
        "ahrs_zeroed_cross_package_intervals": (
            int(ahrs_zeroed_intervals) if ahrs_dt_mode == "package_reset" else 0
        ),
        "ahrs_zeroed_cross_package_duration_s": (
            round(ahrs_zeroed_duration_s, 4) if ahrs_dt_mode == "package_reset" else 0.0
        ),
    }
