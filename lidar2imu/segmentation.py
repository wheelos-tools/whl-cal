"""Automated continuous-segment discovery, anomaly splitting, and data accounting.

Supports both single-LiDAR and synchronized dual-LiDAR inputs across Apollo
`.record`, ROS1 `.bag`, and canonical datasets without modifying raw timestamps
or silently dropping samples.
"""

from __future__ import annotations

import gc
import math
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from lidar2imu.adapters import create_adapter
from lidar2imu.adapters.base import AdapterConfig
from lidar2imu.dataset_io import MANIFEST_NAME, file_sha256, load_dataset, write_dataset
from lidar2imu.evaluation.input_contract import write_input_contract
from lidar2imu.models import CanonicalDataset, ImuBatch, LidarBatch, StaticTransform
from lidar2imu.time_axis import replay_hard_offset_ns


@dataclass(frozen=True)
class SegmentScreeningConfig:
    max_lidar_gap_s: float = 0.25
    max_imu_gap_s: float = 0.05
    max_scan_overlap_s: float = 0.002
    min_segment_scans: int = 100
    min_segment_duration_s: float = 10.0
    min_eligible_duration_s: float = 50.0
    min_total_yaw_deg: float = 60.0
    min_max_abs_wz_rad_s: float = 0.12
    min_acc_xy_std_m_s2: float = 0.15
    min_imu_gravity_norm_m_s2: float = 7.5
    max_imu_gravity_norm_m_s2: float = 12.0
    max_sync_dt_ms: float = 50.0
    min_sync_pair_ratio: float = 0.85


def load_unvalidated_dataset(
    inputs: tuple[Path, ...],
    *,
    input_type: str,
    lidar_topic: str,
    imu_topic: str,
    scan_lines: int,
    core_record_ingress: Path | None = None,
) -> tuple[CanonicalDataset, Path | None]:
    """Load a raw CanonicalDataset for auditing without failing on a single bad scan."""
    if input_type == "canonical":
        if len(inputs) != 1:
            raise ValueError("canonical input accepts exactly one path per session")
        path = Path(inputs[0])
        manifest_path = path if path.is_file() else path / MANIFEST_NAME
        root = manifest_path.parent
        manifest = yaml.safe_load(manifest_path.read_text())
        arrays = manifest["arrays"]
        lidar_path = root / arrays["lidar"]["path"]
        imu_path = root / arrays["imu"]["path"]
        for name, array_path in (("lidar", lidar_path), ("imu", imu_path)):
            actual = file_sha256(array_path)
            expected = arrays[name]["sha256"]
            if actual != expected:
                raise ValueError(
                    f"{name} array hash mismatch: expected {expected}, got {actual}"
                )
        with np.load(lidar_path, allow_pickle=False) as values:
            lidar = LidarBatch(
                frame_id=manifest["frames"]["lidar"],
                scan_timestamps_ns=values["scan_timestamps_ns"],
                scan_offsets=values["scan_offsets"],
                xyz=values["xyz"],
                intensity=values["intensity"],
                ring=values["ring"],
                point_time_s=values["point_time_s"],
                measurement_timestamps_ns=(
                    values["measurement_timestamps_ns"]
                    if "measurement_timestamps_ns" in values
                    else None
                ),
                dispatch_timestamps_ns=(
                    values["dispatch_timestamps_ns"]
                    if "dispatch_timestamps_ns" in values
                    else None
                ),
            )
        with np.load(imu_path, allow_pickle=False) as values:
            imu = ImuBatch(
                frame_id=manifest["frames"]["imu"],
                timestamps_ns=values["timestamps_ns"],
                angular_velocity=values["angular_velocity"],
                linear_acceleration=values["linear_acceleration"],
                dispatch_timestamps_ns=(
                    values["dispatch_timestamps_ns"]
                    if "dispatch_timestamps_ns" in values
                    else None
                ),
            )
        dataset = CanonicalDataset(
            source_type=manifest["source"]["type"],
            source_files=tuple(manifest["source"]["files"]),
            lidar_topic=manifest["topics"]["lidar"],
            imu_topic=manifest["topics"]["imu"],
            lidar=lidar,
            imu=imu,
            transforms=tuple(
                StaticTransform(
                    parent_frame=item["parent_frame"],
                    child_frame=item["child_frame"],
                    matrix=np.asarray(item["matrix"], dtype=np.float64),
                    source_topic=item["source_topic"],
                )
                for item in manifest.get("transforms", [])
            ),
            metadata=manifest.get("metadata", {}),
            schema_version=int(manifest["schema_version"]),
        )
        return dataset, manifest_path

    adapter_config = AdapterConfig(
        inputs=inputs,
        lidar_topic=lidar_topic,
        imu_topic=imu_topic,
        scan_lines=scan_lines,
        core_record_ingress=core_record_ingress,
    )
    adapter = create_adapter(input_type, adapter_config)
    dataset = adapter.read(validate=False)
    return dataset, None


def _scan_end_ns(lidar: LidarBatch, index: int) -> int:
    start = int(lidar.scan_offsets[index])
    end = int(lidar.scan_offsets[index + 1])
    if end <= start:
        return int(lidar.scan_timestamps_ns[index])
    max_pt_s = float(np.max(lidar.point_time_s[start:end]))
    return int(lidar.scan_timestamps_ns[index]) + math.ceil(max(0.0, max_pt_s) * 1e9)


def _slice_dataset(
    dataset: CanonicalDataset,
    *,
    scan_start_idx: int,
    scan_end_idx: int,
    imu_start_idx: int,
    imu_end_idx: int,
    segment_meta: dict[str, Any],
) -> CanonicalDataset:
    lidar = dataset.lidar
    imu = dataset.imu
    pt_start = int(lidar.scan_offsets[scan_start_idx])
    pt_end = int(lidar.scan_offsets[scan_end_idx])
    metadata = dict(dataset.metadata)
    metadata["segment"] = segment_meta
    segment = CanonicalDataset(
        source_type=dataset.source_type,
        source_files=dataset.source_files,
        lidar_topic=dataset.lidar_topic,
        imu_topic=dataset.imu_topic,
        lidar=LidarBatch(
            frame_id=lidar.frame_id,
            scan_timestamps_ns=lidar.scan_timestamps_ns[scan_start_idx:scan_end_idx],
            scan_offsets=lidar.scan_offsets[scan_start_idx : scan_end_idx + 1]
            - pt_start,
            xyz=lidar.xyz[pt_start:pt_end],
            intensity=lidar.intensity[pt_start:pt_end],
            ring=lidar.ring[pt_start:pt_end],
            point_time_s=lidar.point_time_s[pt_start:pt_end],
            measurement_timestamps_ns=(
                None
                if lidar.measurement_timestamps_ns is None
                else lidar.measurement_timestamps_ns[scan_start_idx:scan_end_idx]
            ),
            dispatch_timestamps_ns=(
                None
                if lidar.dispatch_timestamps_ns is None
                else lidar.dispatch_timestamps_ns[scan_start_idx:scan_end_idx]
            ),
        ),
        imu=ImuBatch(
            frame_id=imu.frame_id,
            timestamps_ns=imu.timestamps_ns[imu_start_idx:imu_end_idx],
            angular_velocity=imu.angular_velocity[imu_start_idx:imu_end_idx],
            linear_acceleration=imu.linear_acceleration[imu_start_idx:imu_end_idx],
            dispatch_timestamps_ns=(
                None
                if imu.dispatch_timestamps_ns is None
                else imu.dispatch_timestamps_ns[imu_start_idx:imu_end_idx]
            ),
        ),
        transforms=dataset.transforms,
        metadata=metadata,
        schema_version=dataset.schema_version,
    )
    segment.validate()
    return segment


def screen_segment_motion(
    segment: CanonicalDataset,
    cfg: SegmentScreeningConfig,
) -> dict[str, Any]:
    """Compute Stage-1 raw signal quality & motion excitation for a clean segment."""
    lidar = segment.lidar
    imu = segment.imu
    scan_count = int(len(lidar.scan_timestamps_ns))
    point_count = int(len(lidar.xyz))
    imu_count = int(len(imu.timestamps_ns))
    duration_s = (
        float(
            (int(lidar.scan_timestamps_ns[-1]) - int(lidar.scan_timestamps_ns[0]))
            * 1e-9
        )
        if scan_count > 1
        else 0.0
    )
    lidar_gaps_s = (
        np.diff(lidar.scan_timestamps_ns).astype(np.float64) * 1e-9
        if scan_count > 1
        else np.zeros(1)
    )
    imu_gaps_s = (
        np.diff(imu.timestamps_ns).astype(np.float64) * 1e-9
        if imu_count > 1
        else np.zeros(1)
    )
    dt_imu = float(np.median(imu_gaps_s)) if imu_count > 1 else 0.01
    imu_hz_est = float(1.0 / max(1e-6, dt_imu))

    w = imu.angular_velocity
    a = imu.linear_acceleration
    a_norm = np.linalg.norm(a, axis=1)
    acc_norm_med = float(np.median(a_norm)) if imu_count else 0.0
    omega_norm = np.linalg.norm(w, axis=1)
    static_mask = (omega_norm < 0.025) & (np.abs(a_norm - acc_norm_med) < 0.12)
    static_duration_s = float(np.sum(static_mask) * dt_imu)
    moving_duration_s = max(0.0, duration_s - static_duration_s)

    wz = w[:, 2]
    total_abs_yaw_deg = float(math.degrees(np.sum(np.abs(wz)) * dt_imu))
    left_turn_deg = float(math.degrees(np.sum(wz[wz > 0.08]) * dt_imu))
    right_turn_deg = float(math.degrees(np.sum(-wz[wz < -0.08]) * dt_imu))
    min_side = min(left_turn_deg, right_turn_deg)
    max_side = max(left_turn_deg, right_turn_deg)
    sym_ratio = float(min_side / max(1e-6, max_side))
    max_abs_wz = float(np.max(np.abs(wz))) if imu_count else 0.0
    p95_omega = float(np.percentile(omega_norm, 95)) if imu_count else 0.0
    alpha = np.gradient(w, dt_imu, axis=0) if imu_count > 2 else np.zeros_like(w)
    rms_alpha = float(np.sqrt(np.mean(np.sum(alpha**2, axis=1)))) if imu_count else 0.0
    acc_xy_std = (
        float(np.linalg.norm(np.std(a[:, :2], axis=0))) if imu_count > 1 else 0.0
    )
    ax_dyn = a[:, 0] - float(np.median(a[:, 0]))
    ay_dyn = a[:, 1] - float(np.median(a[:, 1]))
    p95_planar_acc = float(
        max(np.percentile(np.abs(ax_dyn), 95), np.percentile(np.abs(ay_dyn), 95))
    )

    imu_disp_med_ms = 0.0
    imu_disp_span_ms = 0.0
    if (
        imu.dispatch_timestamps_ns is not None
        and len(imu.dispatch_timestamps_ns) == imu_count
        and np.any(imu.dispatch_timestamps_ns != 0)
    ):
        imu_lat_ms = (imu.dispatch_timestamps_ns - imu.timestamps_ns).astype(
            np.float64
        ) * 1e-6
        imu_disp_med_ms = float(np.median(imu_lat_ms))
        imu_disp_span_ms = float(
            np.percentile(imu_lat_ms, 90) - np.percentile(imu_lat_ms, 10)
        )
    lid_disp_med_ms = 0.0
    if (
        lidar.dispatch_timestamps_ns is not None
        and lidar.measurement_timestamps_ns is not None
        and len(lidar.dispatch_timestamps_ns) == scan_count
        and np.any(lidar.dispatch_timestamps_ns != 0)
    ):
        lid_lat_ms = (
            lidar.dispatch_timestamps_ns - lidar.measurement_timestamps_ns
        ).astype(np.float64) * 1e-6
        lid_disp_med_ms = float(np.median(lid_lat_ms))

    skip_reasons: list[str] = []
    if (
        acc_norm_med < cfg.min_imu_gravity_norm_m_s2
        or acc_norm_med > cfg.max_imu_gravity_norm_m_s2
    ):
        skip_reasons.append(f"abnormal_imu_gravity_norm({acc_norm_med:.3f})")
    if duration_s < cfg.min_eligible_duration_s:
        skip_reasons.append(
            f"duration_below_threshold({duration_s:.2f}s<{cfg.min_eligible_duration_s:.1f}s)"
        )
    if total_abs_yaw_deg < cfg.min_total_yaw_deg:
        skip_reasons.append(
            f"insufficient_yaw_excitation({total_abs_yaw_deg:.1f}deg<{cfg.min_total_yaw_deg:.1f}deg)"
        )
    if max_abs_wz < cfg.min_max_abs_wz_rad_s:
        skip_reasons.append(
            f"low_peak_yaw_rate({max_abs_wz:.3f}<{cfg.min_max_abs_wz_rad_s:.3f})"
        )
    if acc_xy_std < cfg.min_acc_xy_std_m_s2:
        skip_reasons.append(
            f"low_planar_acceleration({acc_xy_std:.3f}<{cfg.min_acc_xy_std_m_s2:.3f})"
        )

    return {
        "eligible": len(skip_reasons) == 0,
        "skip_reasons": skip_reasons,
        "scan_count": scan_count,
        "point_count": point_count,
        "imu_count": imu_count,
        "duration_s": round(duration_s, 4),
        "imu_hz_est": round(imu_hz_est, 2),
        "max_lidar_gap_s": round(float(np.max(lidar_gaps_s)), 6),
        "max_imu_gap_s": round(float(np.max(imu_gaps_s)), 6),
        "imu_acc_norm_median_m_s2": round(acc_norm_med, 4),
        "static_duration_s": round(static_duration_s, 3),
        "moving_duration_s": round(moving_duration_s, 3),
        "total_abs_yaw_deg": round(total_abs_yaw_deg, 2),
        "left_turn_yaw_deg": round(left_turn_deg, 2),
        "right_turn_yaw_deg": round(right_turn_deg, 2),
        "turn_symmetry_ratio": round(sym_ratio, 4),
        "max_abs_wz_rad_s": round(max_abs_wz, 4),
        "p95_omega_rad_s": round(p95_omega, 4),
        "rms_alpha_rad_s2": round(rms_alpha, 4),
        "acc_xy_std_m_s2": round(acc_xy_std, 4),
        "p95_planar_acc_m_s2": round(p95_planar_acc, 4),
        "imu_disp_minus_meas_med_ms": round(imu_disp_med_ms, 3),
        "imu_disp_minus_meas_span_ms": round(imu_disp_span_ms, 3),
        "lidar_disp_minus_meas_med_ms": round(lid_disp_med_ms, 3),
    }


def audit_and_segment_dataset(
    dataset: CanonicalDataset,
    *,
    source_label: str,
    config: SegmentScreeningConfig = SegmentScreeningConfig(),
    parent_manifest: Path | None = None,
) -> dict[str, Any]:
    """Audit raw scans/IMU and split cleanly into validated contiguous segments."""
    lidar = dataset.lidar.normalized()
    imu = dataset.imu.normalized()
    normalized_ds = CanonicalDataset(
        source_type=dataset.source_type,
        source_files=dataset.source_files,
        lidar_topic=dataset.lidar_topic,
        imu_topic=dataset.imu_topic,
        lidar=lidar,
        imu=imu,
        transforms=dataset.transforms,
        metadata=dataset.metadata,
        schema_version=dataset.schema_version,
    )
    hard_offset_ns = replay_hard_offset_ns(normalized_ds)
    imu_aligned_ns = imu.timestamps_ns.astype(np.int64) - int(hard_offset_ns)
    n_scans = int(len(lidar.scan_timestamps_ns))
    n_imu = int(len(imu_aligned_ns))
    n_points = int(len(lidar.xyz))

    max_lidar_gap_ns = int(round(config.max_lidar_gap_s * 1e9))
    max_imu_gap_ns = int(round(config.max_imu_gap_s * 1e9))
    max_scan_overlap_ns = int(round(max(0.0, config.max_scan_overlap_s) * 1e9))

    dropped_scans: list[dict[str, Any]] = []
    split_events: list[dict[str, Any]] = []
    bad_scan_indices: set[int] = set()
    gap_split_indices: set[int] = set()
    jitter_overlap_count = 0
    max_jitter_overlap_ms = 0.0

    scan_ends_ns = np.empty(n_scans, dtype=np.int64)
    prev_valid_end: int | None = None
    prev_valid_start: int | None = None

    for idx in range(n_scans):
        start = int(lidar.scan_offsets[idx])
        end = int(lidar.scan_offsets[idx + 1])
        t_start = int(lidar.scan_timestamps_ns[idx])
        reason: str | None = None
        detail: dict[str, Any] = {}

        if end <= start:
            reason = "empty_scan"
        else:
            xyz_s = lidar.xyz[start:end]
            int_s = lidar.intensity[start:end]
            pt_s = lidar.point_time_s[start:end]
            if (
                not np.isfinite(xyz_s).all()
                or not np.isfinite(int_s).all()
                or not np.isfinite(pt_s).all()
            ):
                reason = "nonfinite_values"
            elif np.any(pt_s < 0.0):
                reason = "negative_point_time"
            else:
                diffs = np.diff(pt_s)
                neg = np.flatnonzero(diffs < 0.0)
                if neg.size > 0:
                    reason = "nonmonotonic_point_time"
                    k = int(neg[0])
                    detail = {
                        "first_backward_point_index": k,
                        "backward_jump_ms": round(float(diffs[k] * 1e3), 4),
                        "backward_count": int(neg.size),
                    }

        t_end = _scan_end_ns(lidar, idx) if reason is None else t_start
        scan_ends_ns[idx] = t_end

        if reason is None and prev_valid_start is not None:
            if t_start <= prev_valid_start:
                reason = "nonmonotonic_scan_timestamp"
            elif prev_valid_end is not None and t_start <= prev_valid_end:
                overlap_ns = prev_valid_end - t_start
                if overlap_ns > max_scan_overlap_ns:
                    reason = "inter_scan_overlap"
                    detail = {"overlap_ms": round(float(overlap_ns * 1e-6), 4)}
                else:
                    jitter_overlap_count += 1
                    max_jitter_overlap_ms = max(
                        max_jitter_overlap_ms, float(overlap_ns * 1e-6)
                    )

        if reason is not None:
            bad_scan_indices.add(idx)
            dropped_scans.append(
                {
                    "source": source_label,
                    "scan_index": idx,
                    "timestamp_ns": t_start,
                    "reason": reason,
                    **detail,
                }
            )
            split_events.append(
                {
                    "source": source_label,
                    "boundary_scan_index": idx,
                    "reason": reason,
                    **detail,
                }
            )
            continue

        if (
            prev_valid_start is not None
            and (t_start - prev_valid_start) > max_lidar_gap_ns
        ):
            gap_split_indices.add(idx)
            split_events.append(
                {
                    "source": source_label,
                    "boundary_scan_index": idx,
                    "reason": "lidar_gap_exceeded",
                    "gap_s": round(float((t_start - prev_valid_start) * 1e-9), 4),
                }
            )
        prev_valid_start = t_start
        prev_valid_end = t_end

    # Identify IMU discontinuities (non-finite, non-monotonic, or gaps > max_imu_gap_ns)
    imu_good_mask = np.isfinite(imu.angular_velocity).all(axis=1) & np.isfinite(
        imu.linear_acceleration
    ).all(axis=1)
    imu_break_ranges: list[tuple[int, int, str]] = []
    if n_imu > 0:
        if not np.all(imu_good_mask):
            for bad_i in np.flatnonzero(~imu_good_mask):
                t_bad = int(imu_aligned_ns[bad_i])
                imu_break_ranges.append((t_bad, t_bad, "nonfinite_imu"))
        imu_diffs = np.diff(imu_aligned_ns)
        for gap_i in np.flatnonzero((imu_diffs <= 0) | (imu_diffs > max_imu_gap_ns)):
            t_a = int(imu_aligned_ns[gap_i])
            t_b = int(imu_aligned_ns[gap_i + 1])
            why = "imu_nonmonotonic" if imu_diffs[gap_i] <= 0 else "imu_gap_exceeded"
            imu_break_ranges.append((min(t_a, t_b), max(t_a, t_b), why))
            split_events.append(
                {
                    "source": source_label,
                    "imu_index": int(gap_i),
                    "reason": why,
                    "gap_s": round(float(imu_diffs[gap_i] * 1e-9), 4),
                }
            )

    # First partition scans around bad scans and LiDAR gaps
    cuts = sorted(bad_scan_indices | gap_split_indices)
    coarse_ranges: list[tuple[int, int]] = []
    cur = 0
    for c in cuts + [n_scans]:
        if c > cur:
            coarse_ranges.append((cur, c))
        cur = c + 1 if c in bad_scan_indices else c

    # Refine each coarse range by IMU breaks and IMU bracketing
    contiguous_ranges: list[tuple[int, int]] = []
    for s0, s1 in coarse_ranges:
        sub_start = s0
        for idx in range(s0, s1):
            t0 = int(lidar.scan_timestamps_ns[idx])
            t1 = int(scan_ends_ns[idx])
            hit_break = any(not (t1 < b0 or t0 > b1) for b0, b1, _ in imu_break_ranges)
            if hit_break:
                if idx > sub_start:
                    contiguous_ranges.append((sub_start, idx))
                dropped_scans.append(
                    {
                        "source": source_label,
                        "scan_index": idx,
                        "timestamp_ns": t0,
                        "reason": "imu_discontinuity_overlap",
                    }
                )
                sub_start = idx + 1
            elif idx > sub_start:
                prev_t0 = int(lidar.scan_timestamps_ns[idx - 1])
                cross_break = any(
                    prev_t0 <= b0 and t0 >= b1 for b0, b1, _ in imu_break_ranges
                )
                if cross_break:
                    contiguous_ranges.append((sub_start, idx))
                    sub_start = idx
        if s1 > sub_start:
            contiguous_ranges.append((sub_start, s1))

    segments_out: list[dict[str, Any]] = []
    static_anchors_out: list[dict[str, Any]] = []
    retained_scans_all = 0
    retained_points_all = 0
    retained_scans_eligible = 0

    for s_idx, (raw_s, raw_e) in enumerate(contiguous_ranges):
        s, e = raw_s, raw_e
        if n_imu < 2:
            for k in range(s, e):
                dropped_scans.append(
                    {
                        "source": source_label,
                        "scan_index": k,
                        "timestamp_ns": int(lidar.scan_timestamps_ns[k]),
                        "reason": "no_imu_support",
                    }
                )
            continue

        # Trim unbracketed head/tail scans where IMU support does not cover scan
        while s < e and int(lidar.scan_timestamps_ns[s]) < int(imu_aligned_ns[0]):
            dropped_scans.append(
                {
                    "source": source_label,
                    "scan_index": s,
                    "timestamp_ns": int(lidar.scan_timestamps_ns[s]),
                    "reason": "unbracketed_head_scan",
                }
            )
            s += 1
        while e > s and int(scan_ends_ns[e - 1]) > int(imu_aligned_ns[-1]):
            e -= 1
            dropped_scans.append(
                {
                    "source": source_label,
                    "scan_index": e,
                    "timestamp_ns": int(lidar.scan_timestamps_ns[e]),
                    "reason": "unbracketed_tail_scan",
                }
            )

        if e <= s:
            continue

        scan_count = e - s
        dur_s = float(
            (int(lidar.scan_timestamps_ns[e - 1]) - int(lidar.scan_timestamps_ns[s]))
            * 1e-9
        )
        t_req_start = int(lidar.scan_timestamps_ns[s])
        t_req_end = int(scan_ends_ns[e - 1])
        imu_first = max(
            0, int(np.searchsorted(imu_aligned_ns, t_req_start, side="right")) - 1
        )
        imu_stop = min(
            n_imu, int(np.searchsorted(imu_aligned_ns, t_req_end, side="left")) + 1
        )
        imu_bracket_ok = not (
            imu_stop - imu_first < 2
            or int(imu_aligned_ns[imu_first]) > t_req_start
            or int(imu_aligned_ns[imu_stop - 1]) < t_req_end
        )

        if (
            scan_count < config.min_segment_scans
            or dur_s < config.min_segment_duration_s
        ):
            if imu_bracket_ok and scan_count >= 25 and dur_s >= 3.0:
                w_seg = imu.angular_velocity[imu_first:imu_stop]
                if float(np.max(np.abs(w_seg[:, 2]))) < 0.05:
                    st_id = f"{source_label}_static_{len(static_anchors_out):02d}"
                    st_ds = _slice_dataset(
                        normalized_ds,
                        scan_start_idx=s,
                        scan_end_idx=e,
                        imu_start_idx=imu_first,
                        imu_end_idx=imu_stop,
                        segment_meta={
                            "segment_id": st_id,
                            "source_label": source_label,
                            "classification": "STATIC_ANCHOR",
                            "hard_time_offset_ns": int(hard_offset_ns),
                        },
                    )
                    static_anchors_out.append(
                        {
                            "segment_id": st_id,
                            "source_label": source_label,
                            "dataset": st_ds,
                            "start_ns": t_req_start,
                            "end_ns": t_req_end,
                        }
                    )
            for k in range(s, e):
                dropped_scans.append(
                    {
                        "source": source_label,
                        "scan_index": k,
                        "timestamp_ns": int(lidar.scan_timestamps_ns[k]),
                        "reason": "segment_too_short",
                    }
                )
            continue

        if not imu_bracket_ok:
            for k in range(s, e):
                dropped_scans.append(
                    {
                        "source": source_label,
                        "scan_index": k,
                        "timestamp_ns": int(lidar.scan_timestamps_ns[k]),
                        "reason": "insufficient_imu_bracket",
                    }
                )
            continue

        seg_id = f"{source_label}_seg_{len(segments_out):02d}"
        seg_meta = {
            "segment_id": seg_id,
            "source_label": source_label,
            "parent_manifest": (
                str(parent_manifest.resolve()) if parent_manifest else None
            ),
            "source_scan_index_start": int(s),
            "source_scan_index_end_exclusive": int(e),
            "source_imu_index_start": int(imu_first),
            "source_imu_index_end_exclusive": int(imu_stop),
            "hard_time_offset_ns": int(hard_offset_ns),
        }
        seg_ds = _slice_dataset(
            normalized_ds,
            scan_start_idx=s,
            scan_end_idx=e,
            imu_start_idx=imu_first,
            imu_end_idx=imu_stop,
            segment_meta=seg_meta,
        )
        screening = screen_segment_motion(seg_ds, config)
        retained_scans_all += scan_count
        retained_points_all += int(len(seg_ds.lidar.xyz))
        if screening["eligible"]:
            retained_scans_eligible += scan_count
        segments_out.append(
            {
                "segment_id": seg_id,
                "source_label": source_label,
                "dataset": seg_ds,
                "scan_range": [int(s), int(e)],
                "imu_range": [int(imu_first), int(imu_stop)],
                "start_ns": int(lidar.scan_timestamps_ns[s]),
                "end_ns": int(scan_ends_ns[e - 1]),
                "hard_time_offset_ns": int(hard_offset_ns),
                "screening": screening,
            }
        )

    reason_counts = Counter(item["reason"] for item in dropped_scans)
    return {
        "source_label": source_label,
        "source_files": list(dataset.source_files),
        "frames": {"lidar": lidar.frame_id, "imu": imu.frame_id},
        "hard_time_offset_ns": int(hard_offset_ns),
        "total_source_scans": n_scans,
        "total_source_points": n_points,
        "total_source_imu_samples": n_imu,
        "retained_in_segments_scans": retained_scans_all,
        "retained_in_segments_points": retained_points_all,
        "retained_in_eligible_scans": retained_scans_eligible,
        "dropped_scans_count": len(dropped_scans),
        "dropped_reason_counts": dict(sorted(reason_counts.items())),
        "coverage_ratio_all_segments": (
            round(retained_scans_all / max(1, n_scans), 6) if n_scans else 0.0
        ),
        "coverage_ratio_eligible_segments": (
            round(retained_scans_eligible / max(1, n_scans), 6) if n_scans else 0.0
        ),
        "split_events": split_events,
        "dropped_scans": dropped_scans,
        "scan_jitter_overlap_count": int(jitter_overlap_count),
        "max_scan_jitter_overlap_ms": round(float(max_jitter_overlap_ms), 4),
        "segments": segments_out,
        "static_anchors": static_anchors_out,
    }


def prepare_segmented_inputs(
    input_groups: list[tuple[Path, ...]],
    *,
    input_type: str,
    lidar_topic: str,
    imu_topic: str,
    scan_lines: int,
    output_dir: Path,
    core_record_ingress: Path | None = None,
    config: SegmentScreeningConfig = SegmentScreeningConfig(),
    source_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Audit, segment, screen, and persist continuous single-LiDAR datasets."""
    output_dir = Path(output_dir)
    segments_dir = output_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    capture_reports: list[dict[str, Any]] = []
    all_segments: list[dict[str, Any]] = []
    all_dropped: list[dict[str, Any]] = []
    reason_totals: Counter[str] = Counter()

    total_scans = 0
    total_points = 0
    total_imu = 0
    retained_scans_all = 0
    retained_points_all = 0
    retained_scans_eligible = 0

    for idx, inputs in enumerate(input_groups):
        base_label = (
            source_labels[idx]
            if source_labels and idx < len(source_labels)
            else f"cap_{idx:02d}_{Path(inputs[0]).stem}"
        )
        label = base_label
        used_labels = {r["source_label"] for r in capture_reports}
        suffix = 1
        while label in used_labels:
            label = f"{base_label}_{suffix:02d}"
            suffix += 1
        raw_ds, parent_manifest = load_unvalidated_dataset(
            inputs,
            input_type=input_type,
            lidar_topic=lidar_topic,
            imu_topic=imu_topic,
            scan_lines=scan_lines,
            core_record_ingress=core_record_ingress,
        )
        audit = audit_and_segment_dataset(
            raw_ds,
            source_label=label,
            config=config,
            parent_manifest=parent_manifest,
        )
        total_scans += audit["total_source_scans"]
        total_points += audit["total_source_points"]
        total_imu += audit["total_source_imu_samples"]
        retained_scans_all += audit["retained_in_segments_scans"]
        retained_points_all += audit["retained_in_segments_points"]
        retained_scans_eligible += audit["retained_in_eligible_scans"]
        reason_totals.update(audit["dropped_reason_counts"])
        all_dropped.extend(audit["dropped_scans"])

        cap_seg_summaries = []
        used_seg_ids = {s["segment_id"] for s in all_segments}
        for seg in audit["segments"]:
            seg_id = seg["segment_id"]
            if seg_id in used_seg_ids:
                s_sfx = 1
                while f"{seg_id}_{s_sfx:02d}" in used_seg_ids:
                    s_sfx += 1
                seg_id = f"{seg_id}_{s_sfx:02d}"
                seg["segment_id"] = seg_id
            used_seg_ids.add(seg_id)
            already_clean_canonical = (
                input_type == "canonical"
                and parent_manifest is not None
                and len(audit["segments"]) == 1
                and seg["scan_range"] == [0, audit["total_source_scans"]]
                and seg["imu_range"] == [0, audit["total_source_imu_samples"]]
            )
            if already_clean_canonical:
                assert parent_manifest is not None
                manifest_path = parent_manifest
                # Preserve original segment_id when reusing pre-prepared segment directory
                if (
                    parent_manifest.parent.name == "dataset"
                    and parent_manifest.parent.parent.name
                ):
                    candidate_id = parent_manifest.parent.parent.name
                    if candidate_id not in used_seg_ids or candidate_id == seg_id:
                        used_seg_ids.discard(seg_id)
                        seg_id = candidate_id
                        seg["segment_id"] = seg_id
                        used_seg_ids.add(seg_id)
                contract_path = parent_manifest.parent / "input_contract.yaml"
                if not contract_path.is_file():
                    contract_path = write_input_contract(
                        seg["dataset"], parent_manifest.parent
                    )
            else:
                seg_ds_dir = segments_dir / seg_id / "dataset"
                manifest_path = write_dataset(seg["dataset"], seg_ds_dir)
                contract_path = write_input_contract(seg["dataset"], seg_ds_dir)
            seg_entry = {
                "segment_id": seg_id,
                "source_label": label,
                "dataset_manifest": str(manifest_path.resolve()),
                "input_contract": str(contract_path.resolve()),
                "scan_range": seg["scan_range"],
                "imu_range": seg["imu_range"],
                "start_ns": seg["start_ns"],
                "end_ns": seg["end_ns"],
                "hard_time_offset_ns": seg["hard_time_offset_ns"],
                "screening": seg["screening"],
            }
            all_segments.append(seg_entry)
            cap_seg_summaries.append(
                {k: v for k, v in seg_entry.items() if k != "dataset"}
            )

        capture_reports.append(
            {
                **{k: v for k, v in audit.items() if k != "segments"},
                "segments": cap_seg_summaries,
            }
        )

    ledger = {
        "schema_version": 1,
        "config": asdict(config),
        "captures": capture_reports,
        "segments": all_segments,
        "data_accounting": {
            "capture_count": len(capture_reports),
            "segment_count": len(all_segments),
            "eligible_segment_count": sum(
                1 for s in all_segments if s["screening"]["eligible"]
            ),
            "rejected_segment_count": sum(
                1 for s in all_segments if not s["screening"]["eligible"]
            ),
            "total_source_scans": int(total_scans),
            "total_source_points": int(total_points),
            "total_source_imu_samples": int(total_imu),
            "retained_in_segments_scans": int(retained_scans_all),
            "retained_in_segments_points": int(retained_points_all),
            "retained_in_eligible_scans": int(retained_scans_eligible),
            "dropped_scans_count": len(all_dropped),
            "dropped_reason_counts": dict(sorted(reason_totals.items())),
            "coverage_ratio_all_segments": round(
                retained_scans_all / max(1, total_scans), 6
            ),
            "coverage_ratio_eligible_segments": round(
                retained_scans_eligible / max(1, total_scans), 6
            ),
            "dropped_scans": all_dropped,
        },
    }
    return ledger


def prepare_dual_segmented_inputs(
    *,
    inputs_a: list[tuple[Path, ...]],
    inputs_b: list[tuple[Path, ...]],
    input_type: str,
    lidar_topic_a: str,
    lidar_topic_b: str,
    imu_topic: str,
    scan_lines_a: int,
    scan_lines_b: int,
    output_dir: Path,
    core_record_ingress: Path | None = None,
    config: SegmentScreeningConfig = SegmentScreeningConfig(),
    source_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Audit, segment, and synchronize paired dual-LiDAR captures."""
    if len(inputs_a) != len(inputs_b):
        raise ValueError(
            "inputs_a and inputs_b must contain the same number of sessions"
        )
    output_dir = Path(output_dir)
    segments_dir = output_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    max_sync_ns = int(round(config.max_sync_dt_ms * 1e6))
    session_reports: list[dict[str, Any]] = []
    dual_segments: list[dict[str, Any]] = []
    dual_static_anchors: list[dict[str, Any]] = []
    all_dropped: list[dict[str, Any]] = []
    reason_totals: Counter[str] = Counter()

    total_scans_a = 0
    total_scans_b = 0
    retained_scans_a = 0
    retained_scans_b = 0
    static_dir = output_dir / "static_anchors"

    for idx, (in_a, in_b) in enumerate(zip(inputs_a, inputs_b)):
        label = (
            source_labels[idx]
            if source_labels and idx < len(source_labels)
            else f"dual_{idx:02d}"
        )
        with tempfile.TemporaryDirectory(prefix="dual-seg-spool-") as tmp_spool:
            spool_root = Path(tmp_spool)
            raw_a, man_a = load_unvalidated_dataset(
                in_a,
                input_type=input_type,
                lidar_topic=lidar_topic_a,
                imu_topic=imu_topic,
                scan_lines=scan_lines_a,
                core_record_ingress=core_record_ingress,
            )
            audit_a = audit_and_segment_dataset(
                raw_a, source_label=f"{label}_a", config=config, parent_manifest=man_a
            )
            del raw_a
            gc.collect()

            # Spool large sensor-A segments before loading B to avoid 2x RAM OOM
            spooled_a = audit_a["retained_in_segments_points"] > 20_000_000
            if spooled_a:
                for si, seg_a in enumerate(audit_a["segments"]):
                    ds_a_tmp: CanonicalDataset = seg_a["dataset"]
                    seg_a["_scan_t"] = ds_a_tmp.lidar.scan_timestamps_ns.copy()
                    seg_a["_tmp_manifest"] = write_dataset(
                        ds_a_tmp, spool_root / f"seg_a_{si}"
                    )
                    seg_a["dataset"] = None
                for si, st_a in enumerate(audit_a.get("static_anchors", [])):
                    st_ds_tmp: CanonicalDataset = st_a["dataset"]
                    st_a["_scan_t"] = st_ds_tmp.lidar.scan_timestamps_ns.copy()
                    st_a["_tmp_manifest"] = write_dataset(
                        st_ds_tmp, spool_root / f"st_a_{si}"
                    )
                    st_a["dataset"] = None
                gc.collect()

            raw_b, man_b = load_unvalidated_dataset(
                in_b,
                input_type=input_type,
                lidar_topic=lidar_topic_b,
                imu_topic=imu_topic,
                scan_lines=scan_lines_b,
                core_record_ingress=core_record_ingress,
            )
            audit_b = audit_and_segment_dataset(
                raw_b, source_label=f"{label}_b", config=config, parent_manifest=man_b
            )
            del raw_b
            gc.collect()

            total_scans_a += audit_a["total_source_scans"]
            total_scans_b += audit_b["total_source_scans"]
            all_dropped.extend(audit_a["dropped_scans"])
            all_dropped.extend(audit_b["dropped_scans"])
            reason_totals.update(audit_a["dropped_reason_counts"])
            reason_totals.update(audit_b["dropped_reason_counts"])

            def _sub_imu(
                ds: CanonicalDataset, t_lo: int, t_hi_scan_end: int
            ) -> tuple[int, int]:
                h_ns = replay_hard_offset_ns(ds)
                it = ds.imu.timestamps_ns.astype(np.int64) - int(h_ns)
                i0 = max(0, int(np.searchsorted(it, t_lo, side="right")) - 1)
                i1 = min(
                    len(it),
                    int(np.searchsorted(it, t_hi_scan_end, side="left")) + 1,
                )
                return i0, i1

            # Intersect clean continuous segments of A and B in aligned physical time
            pending_pairs: list[dict[str, Any]] = []
            sess_segments: list[dict[str, Any]] = []
            for seg_a in audit_a["segments"]:
                t_a = (
                    seg_a["_scan_t"]
                    if seg_a.get("dataset") is None
                    else seg_a["dataset"].lidar.scan_timestamps_ns
                )
                for seg_b in audit_b["segments"]:
                    ds_b: CanonicalDataset = seg_b["dataset"]
                    t_b = ds_b.lidar.scan_timestamps_ns
                    ov_start = max(int(t_a[0]), int(t_b[0]))
                    ov_end = min(int(t_a[-1]), int(t_b[-1]))
                    if (ov_end - ov_start) * 1e-9 < config.min_segment_duration_s:
                        continue

                    ma = (t_a >= ov_start) & (t_a <= ov_end)
                    mb = (t_b >= ov_start) & (t_b <= ov_end)
                    ia = np.flatnonzero(ma)
                    ib = np.flatnonzero(mb)
                    if (
                        len(ia) < config.min_segment_scans
                        or len(ib) < config.min_segment_scans
                    ):
                        continue

                    sa0, sa1 = int(ia[0]), int(ia[-1]) + 1
                    sb0, sb1 = int(ib[0]), int(ib[-1]) + 1
                    ta_sub = t_a[sa0:sa1]
                    tb_sub = t_b[sb0:sb1]
                    pos = np.searchsorted(tb_sub, ta_sub)
                    dts = []
                    for k_i, p in enumerate(pos):
                        cand = []
                        if p < len(tb_sub):
                            cand.append(abs(int(tb_sub[p]) - int(ta_sub[k_i])))
                        if p > 0:
                            cand.append(abs(int(tb_sub[p - 1]) - int(ta_sub[k_i])))
                        if cand:
                            dts.append(min(cand))
                    dts_arr = np.asarray(dts, dtype=np.int64)
                    sync_ratio = (
                        float(np.mean(dts_arr <= max_sync_ns)) if len(dts_arr) else 0.0
                    )
                    sync_dt_p95_ms = (
                        float(np.percentile(dts_arr, 95) * 1e-6)
                        if len(dts_arr)
                        else 999.0
                    )

                    seg_id = (
                        f"{label}_seg_{len(dual_segments) + len(pending_pairs):02d}"
                    )
                    b_end_ns = _scan_end_ns(ds_b.lidar, sb1 - 1)
                    ib0, ib1 = _sub_imu(ds_b, int(tb_sub[0]), b_end_ns)
                    sub_b = _slice_dataset(
                        ds_b,
                        scan_start_idx=sb0,
                        scan_end_idx=sb1,
                        imu_start_idx=ib0,
                        imu_end_idx=ib1,
                        segment_meta={
                            **ds_b.metadata.get("segment", {}),
                            "dual_segment_id": seg_id,
                        },
                    )
                    scr_b = screen_segment_motion(sub_b, config)
                    seg_root = segments_dir / seg_id
                    man_b_out = write_dataset(sub_b, seg_root / "sensor_b" / "dataset")
                    write_input_contract(sub_b, seg_root / "sensor_b" / "dataset")
                    retained_scans_b += int(len(sub_b.lidar.scan_timestamps_ns))
                    pending_pairs.append(
                        {
                            "seg_id": seg_id,
                            "seg_a": seg_a,
                            "sa0": sa0,
                            "sa1": sa1,
                            "man_b_out": man_b_out,
                            "scr_b": scr_b,
                            "sync_ratio": sync_ratio,
                            "sync_dt_p95_ms": sync_dt_p95_ms,
                        }
                    )

            # Pair short static-only anchor segments (3-10s) for static L2L & gravity
            pending_static: list[dict[str, Any]] = []
            for st_a in audit_a.get("static_anchors", []):
                t_a = (
                    st_a["_scan_t"]
                    if st_a.get("dataset") is None
                    else st_a["dataset"].lidar.scan_timestamps_ns
                )
                for st_b in audit_b.get("static_anchors", []):
                    ds_b_st: CanonicalDataset = st_b["dataset"]
                    t_b = ds_b_st.lidar.scan_timestamps_ns
                    ov_start = max(int(t_a[0]), int(t_b[0]))
                    ov_end = min(int(t_a[-1]), int(t_b[-1]))
                    if (ov_end - ov_start) * 1e-9 < 3.0:
                        continue
                    ia = np.flatnonzero((t_a >= ov_start) & (t_a <= ov_end))
                    ib = np.flatnonzero((t_b >= ov_start) & (t_b <= ov_end))
                    if len(ia) < 25 or len(ib) < 25:
                        continue
                    sa0, sa1 = int(ia[0]), int(ia[-1]) + 1
                    sb0, sb1 = int(ib[0]), int(ib[-1]) + 1
                    st_id = f"{label}_static_{len(dual_static_anchors) + len(pending_static):02d}"
                    ib0, ib1 = _sub_imu(
                        ds_b_st, int(t_b[sb0]), _scan_end_ns(ds_b_st.lidar, sb1 - 1)
                    )
                    sub_b_st = _slice_dataset(
                        ds_b_st,
                        scan_start_idx=sb0,
                        scan_end_idx=sb1,
                        imu_start_idx=ib0,
                        imu_end_idx=ib1,
                        segment_meta={"dual_static_id": st_id},
                    )
                    st_root = static_dir / st_id
                    man_b_st = write_dataset(sub_b_st, st_root / "sensor_b" / "dataset")
                    pending_static.append(
                        {
                            "st_id": st_id,
                            "st_a": st_a,
                            "sa0": sa0,
                            "sa1": sa1,
                            "man_b_st": man_b_st,
                        }
                    )

            # Release sensor B from RAM before slicing/writing sensor A
            if spooled_a:
                audit_b["segments"] = []
                audit_b["static_anchors"] = []
                gc.collect()

            loaded_tmp_cache: dict[Path, CanonicalDataset] = {}

            def _resolve_seg_ds(seg_entry: dict[str, Any]) -> CanonicalDataset:
                if seg_entry.get("dataset") is not None:
                    return seg_entry["dataset"]
                mp = Path(seg_entry["_tmp_manifest"])
                if mp not in loaded_tmp_cache:
                    loaded_tmp_cache[mp] = load_dataset(mp, verify_hashes=False)
                return loaded_tmp_cache[mp]

            for item in pending_pairs:
                ds_a = _resolve_seg_ds(item["seg_a"])
                sa0, sa1 = item["sa0"], item["sa1"]
                ta_sub = ds_a.lidar.scan_timestamps_ns[sa0:sa1]
                a_end_ns = _scan_end_ns(ds_a.lidar, sa1 - 1)
                ia0, ia1 = _sub_imu(ds_a, int(ta_sub[0]), a_end_ns)
                sub_a = _slice_dataset(
                    ds_a,
                    scan_start_idx=sa0,
                    scan_end_idx=sa1,
                    imu_start_idx=ia0,
                    imu_end_idx=ia1,
                    segment_meta={
                        **ds_a.metadata.get("segment", {}),
                        "dual_segment_id": item["seg_id"],
                    },
                )
                scr_a = screen_segment_motion(sub_a, config)
                scr_b = item["scr_b"]
                reasons = list(
                    dict.fromkeys(scr_a["skip_reasons"] + scr_b["skip_reasons"])
                )
                if item["sync_ratio"] < config.min_sync_pair_ratio:
                    reasons.append(
                        f"low_dual_sync_ratio({item['sync_ratio']:.3f}<{config.min_sync_pair_ratio:.2f})"
                    )
                eligible = len(reasons) == 0

                seg_root = segments_dir / item["seg_id"]
                man_a_out = write_dataset(sub_a, seg_root / "sensor_a" / "dataset")
                write_input_contract(sub_a, seg_root / "sensor_a" / "dataset")
                retained_scans_a += int(len(sub_a.lidar.scan_timestamps_ns))

                entry = {
                    "segment_id": item["seg_id"],
                    "source_label": label,
                    "dataset_a_manifest": str(man_a_out.resolve()),
                    "dataset_b_manifest": str(item["man_b_out"].resolve()),
                    "sync_pair_ratio": round(item["sync_ratio"], 4),
                    "sync_dt_p95_ms": round(item["sync_dt_p95_ms"], 3),
                    "screening": {
                        **scr_a,
                        "sensor_b_scan_count": scr_b["scan_count"],
                        "eligible": eligible,
                        "skip_reasons": reasons,
                    },
                }
                dual_segments.append(entry)
                sess_segments.append(entry)

            for item in pending_static:
                ds_a_st = _resolve_seg_ds(item["st_a"])
                sa0, sa1 = item["sa0"], item["sa1"]
                ia0, ia1 = _sub_imu(
                    ds_a_st,
                    int(ds_a_st.lidar.scan_timestamps_ns[sa0]),
                    _scan_end_ns(ds_a_st.lidar, sa1 - 1),
                )
                sub_a_st = _slice_dataset(
                    ds_a_st,
                    scan_start_idx=sa0,
                    scan_end_idx=sa1,
                    imu_start_idx=ia0,
                    imu_end_idx=ia1,
                    segment_meta={"dual_static_id": item["st_id"]},
                )
                st_root = static_dir / item["st_id"]
                man_a_st = write_dataset(sub_a_st, st_root / "sensor_a" / "dataset")
                dual_static_anchors.append(
                    {
                        "segment_id": item["st_id"],
                        "source_label": label,
                        "dataset_a_manifest": str(man_a_st.resolve()),
                        "dataset_b_manifest": str(item["man_b_st"].resolve()),
                    }
                )
            loaded_tmp_cache.clear()
            gc.collect()

        session_reports.append(
            {
                "source_label": label,
                "sensor_a": {
                    k: v
                    for k, v in audit_a.items()
                    if k not in {"segments", "static_anchors"}
                },
                "sensor_b": {
                    k: v
                    for k, v in audit_b.items()
                    if k not in {"segments", "static_anchors"}
                },
                "segments": sess_segments,
            }
        )

    return {
        "schema_version": 1,
        "config": asdict(config),
        "sessions": session_reports,
        "segments": dual_segments,
        "static_anchors": dual_static_anchors,
        "data_accounting": {
            "session_count": len(session_reports),
            "segment_count": len(dual_segments),
            "eligible_segment_count": sum(
                1 for s in dual_segments if s["screening"]["eligible"]
            ),
            "rejected_segment_count": sum(
                1 for s in dual_segments if not s["screening"]["eligible"]
            ),
            "total_source_scans_a": int(total_scans_a),
            "total_source_scans_b": int(total_scans_b),
            "retained_in_segments_scans_a": int(retained_scans_a),
            "retained_in_segments_scans_b": int(retained_scans_b),
            "dropped_scans_count": len(all_dropped),
            "dropped_reason_counts": dict(sorted(reason_totals.items())),
            "coverage_ratio_a": round(retained_scans_a / max(1, total_scans_a), 6),
            "coverage_ratio_b": round(retained_scans_b / max(1, total_scans_b), 6),
            "dropped_scans": all_dropped,
        },
    }


def prepare_multi_segmented_inputs(
    *,
    sensors: list[dict[str, Any]],
    input_type: str,
    imu_topic: str,
    output_dir: Path,
    core_record_ingress: Path | None = None,
    config: SegmentScreeningConfig = SegmentScreeningConfig(),
    source_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Audit, segment, and synchronize >=1 LiDAR streams against shared IMU."""
    if not sensors:
        raise ValueError("sensors must not be empty")
    n_sessions = len(sensors[0]["inputs"])
    if n_sessions == 0:
        raise ValueError("Each sensor must provide at least one session input")
    for s in sensors:
        if len(s["inputs"]) != n_sessions:
            raise ValueError(
                f"Sensor {s['label']} has {len(s['inputs'])} sessions vs {n_sessions}"
            )

    output_dir = Path(output_dir)
    segments_dir = output_dir / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)
    max_sync_ns = int(round(config.max_sync_dt_ms * 1e6))

    multi_segments: list[dict[str, Any]] = []
    all_dropped: list[dict[str, Any]] = []
    reason_totals: Counter[str] = Counter()
    total_scans_by_sensor = {str(s["label"]): 0 for s in sensors}
    retained_scans_by_sensor = {str(s["label"]): 0 for s in sensors}
    session_reports: list[dict[str, Any]] = []

    for sess_idx in range(n_sessions):
        sess_label = (
            source_labels[sess_idx]
            if source_labels and sess_idx < len(source_labels)
            else f"rig_{sess_idx:02d}"
        )
        with tempfile.TemporaryDirectory(prefix="multi-seg-spool-") as tmp_spool:
            spool_root = Path(tmp_spool)
            audits: dict[str, dict[str, Any]] = {}
            for s in sensors:
                lbl = str(s["label"])
                raw_ds, man_p = load_unvalidated_dataset(
                    s["inputs"][sess_idx],
                    input_type=input_type,
                    lidar_topic=str(s["lidar_topic"]),
                    imu_topic=imu_topic,
                    scan_lines=int(s["scan_lines"]),
                    core_record_ingress=core_record_ingress,
                )
                aud = audit_and_segment_dataset(
                    raw_ds,
                    source_label=f"{sess_label}_{lbl}",
                    config=config,
                    parent_manifest=man_p,
                )
                del raw_ds
                gc.collect()
                if aud["retained_in_segments_points"] > 20_000_000:
                    for si, seg_i in enumerate(aud["segments"]):
                        ds_tmp: CanonicalDataset = seg_i["dataset"]
                        seg_i["_scan_t"] = ds_tmp.lidar.scan_timestamps_ns.copy()
                        seg_i["_tmp_manifest"] = write_dataset(
                            ds_tmp, spool_root / f"{lbl}_{si}"
                        )
                        seg_i["dataset"] = None
                    gc.collect()
                audits[lbl] = aud
                total_scans_by_sensor[lbl] += aud["total_source_scans"]
                all_dropped.extend(aud["dropped_scans"])
                reason_totals.update(aud["dropped_reason_counts"])

            ref_lbl = str(sensors[0]["label"])
            other_lbls = [str(s["label"]) for s in sensors[1:]]
            from itertools import product

            combo_lists = [audits[str(s["label"])]["segments"] for s in sensors]
            sess_segs: list[dict[str, Any]] = []
            for combo in product(*combo_lists):
                t_starts = [
                    int(
                        (
                            seg["_scan_t"]
                            if seg.get("dataset") is None
                            else seg["dataset"].lidar.scan_timestamps_ns
                        )[0]
                    )
                    for seg in combo
                ]
                t_ends = [
                    int(
                        (
                            seg["_scan_t"]
                            if seg.get("dataset") is None
                            else seg["dataset"].lidar.scan_timestamps_ns
                        )[-1]
                    )
                    for seg in combo
                ]
                ov_start = max(t_starts)
                ov_end = min(t_ends)
                if (ov_end - ov_start) * 1e-9 < config.min_segment_duration_s:
                    continue

                slice_bounds: list[tuple[str, dict[str, Any], int, int]] = []
                sync_ratios: list[float] = []
                short_skip = False
                ref_t_sub = None
                for s_meta, seg in zip(sensors, combo):
                    lbl = str(s_meta["label"])
                    t_all = (
                        seg["_scan_t"]
                        if seg.get("dataset") is None
                        else seg["dataset"].lidar.scan_timestamps_ns
                    )
                    idx_m = np.flatnonzero((t_all >= ov_start) & (t_all <= ov_end))
                    if len(idx_m) < config.min_segment_scans:
                        short_skip = True
                        break
                    s0, s1 = int(idx_m[0]), int(idx_m[-1]) + 1
                    t_sub = t_all[s0:s1]
                    if lbl == ref_lbl:
                        ref_t_sub = t_sub
                    elif ref_t_sub is not None:
                        pos = np.searchsorted(t_sub, ref_t_sub)
                        dts = []
                        for ki, p_i in enumerate(pos):
                            cand = []
                            if p_i < len(t_sub):
                                cand.append(abs(int(t_sub[p_i]) - int(ref_t_sub[ki])))
                            if p_i > 0:
                                cand.append(
                                    abs(int(t_sub[p_i - 1]) - int(ref_t_sub[ki]))
                                )
                            if cand:
                                dts.append(min(cand))
                        dts_arr = np.asarray(dts, dtype=np.int64)
                        sync_ratios.append(
                            float(np.mean(dts_arr <= max_sync_ns))
                            if len(dts_arr)
                            else 0.0
                        )
                    slice_bounds.append((lbl, seg, s0, s1))

                if short_skip:
                    continue

                seg_id = f"{sess_label}_seg_{len(multi_segments):02d}"
                seg_root = segments_dir / seg_id
                manifests: dict[str, str] = {}
                scr_by_lbl: dict[str, dict[str, Any]] = {}
                for lbl, seg, s0, s1 in slice_bounds:
                    ds_full = (
                        seg["dataset"]
                        if seg.get("dataset") is not None
                        else load_dataset(
                            Path(seg["_tmp_manifest"]), verify_hashes=False
                        )
                    )
                    t_sub = ds_full.lidar.scan_timestamps_ns[s0:s1]
                    h_ns = replay_hard_offset_ns(ds_full)
                    it = ds_full.imu.timestamps_ns.astype(np.int64) - int(h_ns)
                    end_ns = _scan_end_ns(ds_full.lidar, s1 - 1)
                    i0 = max(
                        0, int(np.searchsorted(it, int(t_sub[0]), side="right")) - 1
                    )
                    i1 = min(len(it), int(np.searchsorted(it, end_ns, side="left")) + 1)
                    sub_ds = _slice_dataset(
                        ds_full,
                        scan_start_idx=s0,
                        scan_end_idx=s1,
                        imu_start_idx=i0,
                        imu_end_idx=i1,
                        segment_meta={
                            **ds_full.metadata.get("segment", {}),
                            "multi_segment_id": seg_id,
                        },
                    )
                    scr_by_lbl[lbl] = screen_segment_motion(sub_ds, config)
                    ds_dir = seg_root / lbl / "dataset"
                    man_out = write_dataset(sub_ds, ds_dir)
                    write_input_contract(sub_ds, ds_dir)
                    manifests[lbl] = str(man_out.resolve())
                    retained_scans_by_sensor[lbl] += int(
                        len(sub_ds.lidar.scan_timestamps_ns)
                    )
                    if seg.get("dataset") is None:
                        del ds_full
                    del sub_ds
                    gc.collect()

                reasons = list(
                    dict.fromkeys(
                        r for scr in scr_by_lbl.values() for r in scr["skip_reasons"]
                    )
                )
                min_sync = min(sync_ratios) if sync_ratios else 1.0
                if other_lbls and min_sync < config.min_sync_pair_ratio:
                    reasons.append(
                        f"low_multi_sync_ratio({min_sync:.3f}<{config.min_sync_pair_ratio:.2f})"
                    )
                eligible = len(reasons) == 0

                ref_scr = scr_by_lbl[ref_lbl]
                entry = {
                    "segment_id": seg_id,
                    "source_label": sess_label,
                    "sensor_manifests": manifests,
                    "sync_pair_ratio": round(min_sync, 4),
                    "screening": {
                        **ref_scr,
                        "per_sensor_scan_counts": {
                            lbl: scr_by_lbl[lbl]["scan_count"] for lbl in scr_by_lbl
                        },
                        "eligible": eligible,
                        "skip_reasons": reasons,
                    },
                }
                multi_segments.append(entry)
                sess_segs.append(entry)

            session_reports.append(
                {
                    "source_label": sess_label,
                    "sensors": {
                        lbl: {
                            k: v
                            for k, v in aud.items()
                            if k not in {"segments", "static_anchors"}
                        }
                        for lbl, aud in audits.items()
                    },
                    "segments": sess_segs,
                }
            )

    covs = {
        lbl: round(
            retained_scans_by_sensor[lbl] / max(1, total_scans_by_sensor[lbl]), 6
        )
        for lbl in total_scans_by_sensor
    }
    return {
        "schema_version": 1,
        "config": asdict(config),
        "sessions": session_reports,
        "segments": multi_segments,
        "data_accounting": {
            "session_count": len(session_reports),
            "segment_count": len(multi_segments),
            "eligible_segment_count": sum(
                1 for s in multi_segments if s["screening"]["eligible"]
            ),
            "rejected_segment_count": sum(
                1 for s in multi_segments if not s["screening"]["eligible"]
            ),
            "total_source_scans_by_sensor": total_scans_by_sensor,
            "retained_in_segments_scans_by_sensor": retained_scans_by_sensor,
            "coverage_ratio_by_sensor": covs,
            "coverage_ratio_all_segments": min(covs.values()) if covs else 0.0,
            "dropped_scans_count": len(all_dropped),
            "dropped_reason_counts": dict(sorted(reason_totals.items())),
            "dropped_scans": all_dropped,
        },
    }
