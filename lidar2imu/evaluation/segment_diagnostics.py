"""Multi-segment preflight screening, additive observability, and visualization.

Inspects segmented Apollo `.record` directories, `.zip` archives, or canonical
datasets without modifying frozen GRIL execution. Accumulates per-segment Fisher
information matrices at a common linearization point to report per-parameter-block
observability, incremental gain (e.g., 2-segment complementary motion), static
anchor suitability, actionable recollection guidance, and diagnostic visuals.
"""

from __future__ import annotations

import hashlib
import html
import math
import shutil
import struct
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from common.geometry import quaternion_xyzw_to_matrix
from lidar2imu.dataset_io import load_dataset
from lidar2imu.evaluation.quality_gates import _project_so3, _zero_phase_smooth
from lidar2lidar.record_adapter import Record
from lidar2lidar.record_utils import group_record_scenes, imu_payload

_POINTXYZIT_DTYPE = np.dtype(
    {
        "names": ["x", "y", "z", "intensity", "timestamp"],
        "formats": ["<f4", "<f4", "<f4", "<u4", "<u8"],
        "offsets": [0, 4, 8, 12, 16],
        "itemsize": 24,
    }
)
_FLAT_PC_TYPES = {
    "::apollo::drivers::flat::PointCloud",
    "apollo.drivers.flat.PointCloud",
}


@dataclass(frozen=True)
class SegmentScreeningConfig:
    lidar_topic: str | None = None
    secondary_lidar_topic: str | None = None
    imu_topic: str | None = None
    pose_topic: str = "/apollo/localization/pose"
    max_imu_gap_s: float = 0.050
    max_lidar_gap_s: float = 0.160
    min_static_anchor_s: float = 3.0
    max_static_speed_mps: float = 0.12
    max_static_omega_rad_s: float = 0.025
    min_turn_angle_deg: float = 25.0
    min_turn_symmetry_ratio: float = 0.35
    min_straight_p95_acc_m_s2: float = 0.45
    min_straight_jerk_energy: float = 0.40
    # Consistent whitening scales at 30 Hz equivalent spacing
    sigma_gyro_rad_s: float = 0.020
    sigma_acc_rot_m_s2: float = 0.35
    sigma_acc_lever_m_s2: float = 0.50
    sigma_ground_rad: float = 0.030
    autocorr_eff_samples: float = 10.0
    # Normalized per-block targets (1-sigma tolerances & min eigen thresholds)
    target_1sigma_rp_deg: float = 0.30
    target_1sigma_yaw_deg: float = 0.50
    target_1sigma_xy_m: float = 0.05
    target_1sigma_z_m: float = 0.05
    target_1sigma_tau_s: float = 0.002
    min_tau_lambda_rp: float = 100.0
    min_tau_lambda_yaw: float = 100.0
    min_tau_lambda_xy: float = 9.0
    min_tau_lambda_z_kinematic: float = 9.0
    min_tau_alpha_z_energy: float = 2.0
    min_total_side_turn_deg: float = 180.0
    # Safety reference for field collection recommendation
    safe_demo_speed_mps: float = 5.0
    safe_demo_omega_rad_s: float = 0.35
    # Optional prior / linearization seed R_LI (3x3) and gap window recovery
    initial_R_LI: np.ndarray | None = None
    recover_gap_windows: bool = False
    min_recovered_gap_window_s: float = 10.0


def parse_flatbuffer_pointcloud(
    buf: bytes, *, with_points: bool = False
) -> dict[str, Any]:
    """Decode Apollo FlatBuffer PointCloud without requiring the flatbuffers pip pkg."""
    if len(buf) < 8:
        raise ValueError("Truncated FlatBuffer PointCloud payload")
    root_off = struct.unpack_from("<I", buf, 0)[0]
    vt_rel = struct.unpack_from("<i", buf, root_off)[0]
    vt_off = root_off - vt_rel
    vsize = struct.unpack_from("<H", buf, vt_off)[0]
    nfields = max(0, (vsize - 4) // 2)
    offs = struct.unpack_from(f"<{nfields}H", buf, vt_off + 4)

    def _foff(vbyte: int) -> int:
        idx = (vbyte - 4) // 2
        if idx < 0 or idx >= len(offs):
            return 0
        return int(offs[idx])

    hdr_ts = 0.0
    ho = _foff(4)
    if ho:
        hp = root_off + ho
        hp += struct.unpack_from("<I", buf, hp)[0]
        hvt = hp - struct.unpack_from("<i", buf, hp)[0]
        hvsize = struct.unpack_from("<H", buf, hvt)[0]
        if hvsize > 4:
            ts_off = struct.unpack_from("<H", buf, hvt + 4)[0]
            if ts_off:
                hdr_ts = struct.unpack_from("<d", buf, hp + ts_off)[0]

    frame_id = ""
    fo = _foff(6)
    if fo:
        sp = root_off + fo
        sp += struct.unpack_from("<I", buf, sp)[0]
        slen = struct.unpack_from("<I", buf, sp)[0]
        frame_id = buf[sp + 4 : sp + 4 + slen].decode("utf-8", errors="replace")

    meas_t = 0.0
    mo = _foff(12)
    if mo:
        meas_t = struct.unpack_from("<d", buf, root_off + mo)[0]
    width = struct.unpack_from("<I", buf, root_off + _foff(14))[0] if _foff(14) else 0
    height = struct.unpack_from("<I", buf, root_off + _foff(16))[0] if _foff(16) else 0

    records = None
    n_pts = 0
    po = _foff(10)
    if po:
        vp = root_off + po
        vp += struct.unpack_from("<I", buf, vp)[0]
        n_pts = struct.unpack_from("<I", buf, vp)[0]
        if with_points and n_pts > 0:
            records = np.frombuffer(
                buf, dtype=_POINTXYZIT_DTYPE, count=n_pts, offset=vp + 4
            )
    return {
        "frame_id": frame_id,
        "header_timestamp_s": float(hdr_ts),
        "measurement_time_s": float(meas_t),
        "width": int(width),
        "height": int(height),
        "point_count": int(n_pts),
        "records": records,
    }


def _extract_msg_timestamp_s(msg: Any, fallback_ns: int) -> float:
    hdr = getattr(msg, "header", None)
    hdr_s = float(getattr(hdr, "timestamp_sec", 0.0) or 0.0)
    meas_s = float(getattr(msg, "measurement_time", 0.0) or 0.0)
    if meas_s > 0.0:
        return meas_s
    if hdr_s > 0.0:
        return hdr_s
    return fallback_ns * 1e-9


def _extract_lidar_sample_stats(
    xyz: np.ndarray,
    frame_id: str,
    pt_ts: np.ndarray | None = None,
) -> dict[str, Any]:
    span_ms = 0.0
    mono = 1.0
    if pt_ts is not None and len(pt_ts):
        nonzero = pt_ts[pt_ts > 0]
        if len(nonzero):
            span_ms = float(nonzero.max() - nonzero.min()) * 1e-6
        if len(pt_ts) > 1:
            mono = float(np.mean(np.diff(pt_ts) >= 0))
    return {
        "frame_id": frame_id,
        "point_count": int(len(xyz)),
        "finite_ratio": (
            float(np.mean(np.isfinite(xyz).all(axis=1))) if len(xyz) else 0.0
        ),
        "point_time_span_ms": span_ms,
        "point_time_monotonic_ratio": mono,
        **_probe_ring_count(xyz),
        **_fit_ground_and_vertical_stats(xyz),
    }


def _files_cache_key(record_files: list[str], extra_tag: str) -> str:
    h = hashlib.sha256()
    for rf in sorted(record_files):
        p = Path(rf)
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns};".encode("utf-8"))
    h.update(extra_tag.encode("utf-8"))
    return h.hexdigest()[:20]


def _render_html_table(headers: list[str], rows: list[list[Any]]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f"<table><tr>{th}</tr>{trs}</table>"


def _render_html_document(title: str, body_html: str) -> str:
    return (
        '<!doctype html>\n<html><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title>\n<style>\n"
        "body { font-family: sans-serif; margin: 24px; color: #222; }\n"
        "table { border-collapse: collapse; width: 100%; margin: 12px 0; "
        "font-size: 13px; }\n"
        "th, td { border: 1px solid #ccc; padding: 6px 8px; text-align: left; }\n"
        "th { background: #f2f4f7; }\n</style></head><body>\n"
        f"{body_html}\n</body></html>\n"
    )


def _probe_ring_count(xyz: np.ndarray) -> dict[str, Any]:
    """Distinguish 16 vs 32 scan lines by per-ring elevation dispersion."""
    if len(xyz) < 64:
        return {"inferred_scan_lines": None, "candidates": {}}
    r_xy = np.hypot(xyz[:, 0], xyz[:, 1])
    valid = np.isfinite(xyz).all(axis=1) & (r_xy > 1.2)
    if int(np.sum(valid)) < 64:
        return {"inferred_scan_lines": None, "candidates": {}}
    elev = np.degrees(np.arctan2(xyz[:, 2], np.maximum(r_xy, 1e-6)))
    idx_all = np.arange(len(xyz))
    candidates: dict[int, float] = {}
    for mod in (16, 32, 64):
        if len(xyz) < mod * 4:
            continue
        ring = idx_all[valid] % mod
        stds = [
            float(np.std(elev[valid][ring == r]))
            for r in range(mod)
            if int(np.sum(ring == r)) >= 4
        ]
        if stds:
            candidates[mod] = float(np.median(stds))
    best = None
    if candidates:
        min_std = min(candidates.values())
        # Prefer smallest ring count whose dispersion matches the minimum within 20%
        for mod in sorted(candidates):
            if candidates[mod] <= max(min_std * 1.25, 0.10):
                best = mod
                break
        if best is None:
            best = min(candidates, key=lambda m: candidates[m])
    return {
        "inferred_scan_lines": int(best) if best is not None else None,
        "ring_elev_median_std_deg": candidates,
    }


def _fit_ground_and_vertical_stats(xyz: np.ndarray) -> dict[str, Any]:
    """Fit ground plane and quantify vertical wall/pole occupancy in LiDAR frame."""
    if len(xyz) < 80:
        return {"ground_ok": False, "vertical_cells_0p5m": 0}
    fin = np.isfinite(xyz).all(axis=1)
    pts = xyz[fin]
    r_xy = np.hypot(pts[:, 0], pts[:, 1])
    pts = pts[(r_xy >= 2.0) & (r_xy <= 42.0)]
    if len(pts) < 80:
        return {"ground_ok": False, "vertical_cells_0p5m": 0}
    z_low = float(np.percentile(pts[:, 2], 15))
    r_xy = np.hypot(pts[:, 0], pts[:, 1])
    cand = pts[(r_xy >= 2.5) & (r_xy <= 20.0) & (pts[:, 2] <= z_low + 0.40)]
    if len(cand) < 20:
        cand = pts[pts[:, 2] <= z_low + 0.50]
    rng = np.random.default_rng(7)
    best_inliers = None
    for _ in range(50):
        if len(cand) < 6:
            break
        idx = rng.choice(len(cand), size=3, replace=False)
        n = np.cross(cand[idx[1]] - cand[idx[0]], cand[idx[2]] - cand[idx[0]])
        nn = float(np.linalg.norm(n))
        if nn < 1e-6:
            continue
        n /= nn
        if n[2] < 0.0:
            n = -n
        if n[2] < 0.88:
            continue
        inliers = np.abs((cand - cand[idx[0]]) @ n) < 0.08
        if best_inliers is None or int(inliers.sum()) > int(best_inliers.sum()):
            best_inliers = inliers
    if best_inliers is None or int(best_inliers.sum()) < 15:
        return {"ground_ok": False, "vertical_cells_0p5m": 0}
    gpts = cand[best_inliers]
    centroid = gpts.mean(axis=0)
    _, _, vt = np.linalg.svd(gpts - centroid, full_matrices=False)
    normal = vt[-1]
    if normal[2] < 0.0:
        normal = -normal
    vert = pts[(pts[:, 2] > centroid[2] + 0.40) & (pts[:, 2] < centroid[2] + 3.5)]
    v_cells = len(set(map(tuple, np.floor(vert[:, :2] / 0.5).astype(int))))
    return {
        "ground_ok": True,
        "normal_lidar": [float(v) for v in normal],
        "ground_inliers": int(best_inliers.sum()),
        "estimated_lidar_height_m": float(abs(float(normal @ centroid))),
        "vertical_cells_0p5m": int(v_cells),
    }


def _inventory_record_channels(
    record_files: list[str],
) -> tuple[dict[str, int], dict[str, str]]:
    counts: dict[str, int] = {}
    types: dict[str, str] = {}
    for rf in record_files:
        with Record(str(rf)) as record:
            impl = getattr(record, "_impl", None)
            raw_reader = getattr(impl, "_py_reader", None)
            channels = getattr(raw_reader, "channels", None)
            if isinstance(channels, dict) and channels:
                for channel, info in channels.items():
                    count = int(getattr(info, "message_number", 0))
                    if count > 0:
                        topic = str(channel)
                        counts[topic] = counts.get(topic, 0) + count
                        types[topic] = str(getattr(info, "message_type", ""))
                continue

            raw_reader = getattr(impl, "_reader", None)
            if raw_reader is not None and all(
                callable(getattr(raw_reader, name, None))
                for name in ("get_channellist", "get_messagenumber", "get_messagetype")
            ):
                for channel in raw_reader.get_channellist():
                    count = int(raw_reader.get_messagenumber(channel))
                    if count > 0:
                        topic = str(channel)
                        counts[topic] = counts.get(topic, 0) + count
                        types[topic] = str(raw_reader.get_messagetype(channel))
                continue

            for topic, _, type_name, _ in record.read_raw_messages():
                counts[topic] = counts.get(topic, 0) + 1
                if type_name:
                    types[topic] = type_name
    return counts, types


def _extract_segment_signals_from_records(
    scene: dict[str, Any],
    cfg: SegmentScreeningConfig,
) -> dict[str, Any]:
    record_files = [str(p) for p in scene["record_files"]]
    counts, types = _inventory_record_channels(record_files)

    pc_topics = sorted(
        t
        for t, c in counts.items()
        if c > 0 and t.endswith("/PointCloud2") and "fusion" not in t.lower()
    )
    if not pc_topics:
        pc_topics = sorted(
            t for t, c in counts.items() if c > 0 and t.endswith("/PointCloud2")
        )

    lidar_topic = cfg.lidar_topic or (pc_topics[0] if pc_topics else None)
    sec_topic = cfg.secondary_lidar_topic
    if sec_topic is None and len(pc_topics) >= 2:
        sec_topic = next((t for t in pc_topics if t != lidar_topic), None)

    imu_topic = cfg.imu_topic
    if imu_topic is None:
        if counts.get("/apollo/sensor/gnss/corrected_imu", 0) > 0:
            imu_topic = "/apollo/sensor/gnss/corrected_imu"
        elif counts.get("/apollo/sensor/gnss/imu", 0) > 0:
            imu_topic = "/apollo/sensor/gnss/imu"

    pose_topic = cfg.pose_topic if counts.get(cfg.pose_topic, 0) > 0 else None

    if lidar_topic is None or imu_topic is None:
        return {
            "segment_id": scene["scene_id"],
            "source_files": record_files,
            "corrupt": True,
            "corrupt_reason": "missing_lidar_or_imu_topic",
        }

    imu_rows: list[
        tuple[float, float, float, float, float, float, float, float, float]
    ] = []
    pose_rows: list[
        tuple[
            float,
            float,
            float,
            float,
            float,
            float,
            float,
            float,
            float,
            float,
            float,
        ]
    ] = []
    tf_edges: list[tuple[str, str]] = []
    lidar_times: dict[str, list[float]] = {lidar_topic: []}
    if sec_topic:
        lidar_times[sec_topic] = []
    lidar_samples: dict[str, dict[str, Any]] = {}
    lidar_sample_xyz: dict[str, np.ndarray | None] = {lidar_topic: None}
    if sec_topic:
        lidar_sample_xyz[sec_topic] = None

    is_flat_map = {
        t: (types.get(t, "") in _FLAT_PC_TYPES)
        for t in ([lidar_topic] + ([sec_topic] if sec_topic else []))
    }
    wanted_topics = {imu_topic, lidar_topic}
    if sec_topic:
        wanted_topics.add(sec_topic)
    if pose_topic:
        wanted_topics.add(pose_topic)
    if counts.get("/tf_static", 0) > 0:
        wanted_topics.add("/tf_static")

    for rf in record_files:
        with Record(rf) as rec:
            for topic, payload, type_name, rec_ns in rec.read_raw_messages(
                topics=wanted_topics
            ):
                if topic in (lidar_topic, sec_topic) and is_flat_map.get(topic, False):
                    need_pts = lidar_sample_xyz.get(topic) is None
                    info = parse_flatbuffer_pointcloud(payload, with_points=need_pts)
                    t_m = (
                        info["measurement_time_s"]
                        if info["measurement_time_s"] > 0.0
                        else info["header_timestamp_s"]
                    )
                    if t_m <= 0.0:
                        t_m = rec_ns * 1e-9
                    lidar_times[topic].append(t_m)
                    if need_pts and info["records"] is not None:
                        recs = info["records"]
                        xyz = np.column_stack([recs["x"], recs["y"], recs["z"]]).astype(
                            np.float64
                        )
                        pt_ts = recs["timestamp"].astype(np.int64)
                        lidar_sample_xyz[topic] = xyz
                        lidar_samples[topic] = _extract_lidar_sample_stats(
                            xyz, info["frame_id"], pt_ts
                        )
                    continue
                msg = rec.decode_message(topic, payload, type_name)

                if msg is None or isinstance(msg, bytes):
                    continue
                if topic in (lidar_topic, sec_topic):
                    lidar_times[topic].append(_extract_msg_timestamp_s(msg, rec_ns))
                    if lidar_sample_xyz.get(topic) is None and hasattr(msg, "point"):
                        pts = list(msg.point)
                        xyz = np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float64)
                        lidar_sample_xyz[topic] = xyz
                        lidar_samples[topic] = _extract_lidar_sample_stats(
                            xyz, str(getattr(msg, "frame_id", ""))
                        )
                    continue
                if topic == "/tf_static" and hasattr(msg, "transforms"):
                    for tr in msg.transforms:
                        tf_edges.append(
                            (str(tr.header.frame_id), str(tr.child_frame_id))
                        )
                    continue
                hdr_s = float(
                    getattr(getattr(msg, "header", None), "timestamp_sec", 0.0) or 0.0
                )
                meas_s = float(getattr(msg, "measurement_time", 0.0) or 0.0)
                if topic == imu_topic:
                    p = imu_payload(msg)
                    w, a = p.angular_velocity, p.linear_acceleration
                    imu_rows.append(
                        (
                            rec_ns * 1e-9,
                            hdr_s,
                            meas_s,
                            float(w.x),
                            float(w.y),
                            float(w.z),
                            float(a.x),
                            float(a.y),
                            float(a.z),
                        )
                    )
                elif pose_topic and topic == pose_topic:
                    pos = msg.pose.position
                    ori = msg.pose.orientation
                    vel = msg.pose.linear_velocity
                    pose_rows.append(
                        (
                            (
                                meas_s
                                if meas_s > 0.0
                                else (hdr_s if hdr_s > 0.0 else rec_ns * 1e-9)
                            ),
                            float(pos.x),
                            float(pos.y),
                            float(pos.z),
                            float(ori.qx),
                            float(ori.qy),
                            float(ori.qz),
                            float(ori.qw),
                            float(vel.x),
                            float(vel.y),
                            float(vel.z),
                        )
                    )

    def _summarize_lidar(t_key: str) -> dict[str, Any]:
        t_arr = np.asarray(lidar_times[t_key], dtype=np.float64)
        gaps = np.diff(t_arr) if len(t_arr) > 1 else np.zeros(1)
        return {
            "scan_count": int(len(t_arr)),
            "t_start_s": float(t_arr[0]) if len(t_arr) else 0.0,
            "t_end_s": float(t_arr[-1]) if len(t_arr) else 0.0,
            "max_gap_s": float(gaps.max()) if len(gaps) else 0.0,
            "backward_steps": (
                int(np.count_nonzero(gaps <= 0.0)) if len(t_arr) > 1 else 0
            ),
            "sample": lidar_samples.get(t_key, {}),
            "sample_xyz": lidar_sample_xyz.get(t_key),
        }

    lidar_info = _summarize_lidar(lidar_topic)
    sec_info = _summarize_lidar(sec_topic) if sec_topic else None

    if len(imu_rows) < 20:
        return {
            "segment_id": scene["scene_id"],
            "source_files": record_files,
            "corrupt": True,
            "corrupt_reason": "insufficient_imu_samples",
        }

    imu_arr = np.asarray(imu_rows, dtype=np.float64)
    has_meas = float(np.mean(imu_arr[:, 2] > 0.0)) > 0.9
    has_hdr = float(np.mean(imu_arr[:, 1] > 0.0)) > 0.9
    if has_meas:
        imu_t = imu_arr[:, 2]
        imu_clock = "measurement_time"
    elif has_hdr:
        imu_t = imu_arr[:, 1]
        imu_clock = "header_timestamp_sec"
    else:
        imu_t = imu_arr[:, 0]
        imu_clock = "record_timestamp_fallback"

    pose_arr = np.asarray(pose_rows, dtype=np.float64) if pose_rows else None
    return {
        "segment_id": scene["scene_id"],
        "source_files": record_files,
        "corrupt": False,
        "lidar_topic": lidar_topic,
        "secondary_lidar_topic": sec_topic,
        "imu_topic": imu_topic,
        "imu_clock_provenance": imu_clock,
        "tf_static_edge_count": int(len(tf_edges)),
        "imu_t": imu_t,
        "imu_w": imu_arr[:, 3:6],
        "imu_a": imu_arr[:, 6:9],
        "lidar_info": lidar_info,
        "secondary_lidar_info": sec_info,
        "pose_arr": pose_arr,
    }


def _canonical_segment_id(dataset_path: Path) -> str:
    path = Path(dataset_path)
    if path.is_file():
        if path.name == "dataset.yaml":
            return path.parent.name
        return path.stem
    return path.name


def _canonical_segment_ids(dataset_paths: list[Path]) -> list[str]:
    """Derive collision-free segment IDs for canonical dataset inputs."""
    resolved = [Path(p) for p in dataset_paths]
    bases = [_canonical_segment_id(p) for p in resolved]
    # Collect parent chains for disambiguation (excluding dataset.yaml filename).
    chains: list[list[str]] = []
    for p in resolved:
        base_dir = p.parent if p.is_file() and p.name == "dataset.yaml" else p
        parts = [part for part in base_dir.parts if part not in {"", "/", "\\"}]
        chains.append(parts)

    ids = list(bases)
    depth = 1
    while len(set(ids)) < len(ids):
        counts: dict[str, int] = {}
        for sid in ids:
            counts[sid] = counts.get(sid, 0) + 1
        progressed = False
        for idx, sid in enumerate(ids):
            if counts[sid] <= 1:
                continue
            parts = chains[idx]
            if depth < len(parts):
                ids[idx] = "_".join(parts[-(depth + 1) :])
                progressed = True
        if not progressed:
            # Identical paths: disambiguate only after raising in caller if needed.
            seen: dict[str, int] = {}
            for idx, sid in enumerate(ids):
                c = seen.get(sid, 0)
                seen[sid] = c + 1
                if c > 0:
                    ids[idx] = f"{sid}_{c}"
            break
        depth += 1
    return ids


def _extract_segment_signals_from_canonical(
    dataset_path: Path,
    *,
    segment_id: str | None = None,
) -> dict[str, Any]:
    ds = load_dataset(dataset_path)
    scan_t = ds.lidar.scan_timestamps_ns.astype(np.float64) * 1e-9
    gaps = np.diff(scan_t) if len(scan_t) > 1 else np.zeros(1)
    s0, e0 = int(ds.lidar.scan_offsets[0]), int(ds.lidar.scan_offsets[1])
    xyz0 = ds.lidar.xyz[s0:e0].astype(np.float64)
    seg_id = segment_id or _canonical_segment_id(dataset_path)
    backward = int(np.count_nonzero(gaps <= 0.0)) if len(scan_t) > 1 else 0
    return {
        "segment_id": seg_id,
        "source_files": list(ds.source_files),
        "corrupt": False,
        "lidar_topic": ds.lidar_topic,
        "secondary_lidar_topic": None,
        "imu_topic": ds.imu_topic,
        "imu_clock_provenance": "canonical_timestamps_ns",
        "tf_static_edge_count": int(len(ds.transforms)),
        "imu_t": ds.imu.timestamps_ns.astype(np.float64) * 1e-9,
        "imu_w": ds.imu.angular_velocity.astype(np.float64),
        "imu_a": ds.imu.linear_acceleration.astype(np.float64),
        "lidar_info": {
            "scan_count": int(len(scan_t)),
            "t_start_s": float(scan_t[0]),
            "t_end_s": float(scan_t[-1]),
            "max_gap_s": float(gaps.max()) if len(gaps) else 0.0,
            "backward_steps": backward,
            "sample": {
                **_extract_lidar_sample_stats(xyz0, ds.lidar.frame_id),
                "inferred_scan_lines": int(ds.metadata.get("scan_lines", 0)) or None,
            },
            "sample_xyz": xyz0,
        },
        "secondary_lidar_info": None,
        "pose_arr": None,
    }


def _compute_gravity_removed_accel(
    imu_t: np.ndarray,
    imu_w: np.ndarray,
    imu_a: np.ndarray,
    pose_arr: np.ndarray | None,
    static_gravity_imu: np.ndarray | None,
) -> tuple[np.ndarray, str]:
    """Return dynamic acceleration a_dyn = f_imu - b_a + R_iw * g_world in IMU frame."""
    a_sm = _zero_phase_smooth(imu_a, window=11)
    g_mag = (
        float(np.linalg.norm(static_gravity_imu))
        if static_gravity_imu is not None and np.linalg.norm(static_gravity_imu) > 7.0
        else float(np.median(np.linalg.norm(a_sm, axis=1)))
    )
    if g_mag < 7.0 or g_mag > 12.0:
        g_mag = 9.81

    if pose_arr is not None and len(pose_arr) >= 10:
        tp = pose_arr[:, 0]
        # Interpolate pose orientation R_wi and verify whether pose frame matches
        # IMU axes by comparing specific force against R_wi.T @ [0, 0, +g].
        g_up_w = np.array([0.0, 0.0, g_mag], dtype=np.float64)
        idx_p = np.clip(np.searchsorted(tp, imu_t), 0, len(tp) - 1)
        g_pred = np.empty_like(a_sm)
        for k, pi in enumerate(idx_p):
            R_wi = quaternion_xyzw_to_matrix(pose_arr[pi, 4:8])
            g_pred[k] = R_wi.T @ g_up_w
        cos_align = float(
            np.mean(np.sum(a_sm * g_pred, axis=1))
            / max(1e-6, np.mean(np.linalg.norm(a_sm, axis=1)) * g_mag)
        )
        if cos_align > 0.85:
            a_dyn = a_sm - g_pred
            if static_gravity_imu is None:
                a_dyn = a_dyn - np.median(a_dyn, axis=0, keepdims=True)
            return a_dyn, "pose_orientation_gravity_removed"

    if static_gravity_imu is not None:
        return a_sm - static_gravity_imu[None, :], "static_anchor_gravity_removed"
    a_dyn = a_sm - np.median(a_sm, axis=0, keepdims=True)
    return a_dyn, "segment_quasi_static_gravity_removed"


def _analyze_single_segment(
    raw: dict[str, Any],
    cfg: SegmentScreeningConfig,
    *,
    global_static_gravity_imu: np.ndarray | None,
    R_IL_0: np.ndarray,
) -> dict[str, Any]:
    seg_id = raw["segment_id"]
    if raw.get("corrupt"):
        return {
            "segment_id": seg_id,
            "classification": "REJECT_CORRUPT",
            "usable_for_calibration": False,
            "reasons": [raw.get("corrupt_reason", "corrupt_input")],
        }

    imu_t = raw["imu_t"]
    imu_w = raw["imu_w"]
    imu_a = raw["imu_a"]
    if not (
        np.isfinite(imu_t).all()
        and np.isfinite(imu_w).all()
        and np.isfinite(imu_a).all()
    ):
        return {
            "segment_id": seg_id,
            "classification": "REJECT_CORRUPT",
            "usable_for_calibration": False,
            "reasons": ["non_finite_imu_values"],
        }

    imu_gaps = np.diff(imu_t)
    if np.any(imu_gaps <= 0.0):
        return {
            "segment_id": seg_id,
            "classification": "REJECT_CORRUPT",
            "usable_for_calibration": False,
            "reasons": ["non_monotonic_imu_timestamps"],
        }

    max_imu_gap_s = float(imu_gaps.max()) if len(imu_gaps) else 0.0
    max_lidar_gap_s = float(raw["lidar_info"]["max_gap_s"])
    dt_imu = float(np.median(imu_gaps)) if len(imu_gaps) else 0.01
    duration_s = float(imu_t[-1] - imu_t[0]) if len(imu_t) > 1 else 0.0

    # Check recoverable sub-windows around gaps
    gap_splits: list[dict[str, Any]] = []
    if max_imu_gap_s > cfg.max_imu_gap_s:
        bad_idx = np.flatnonzero(imu_gaps > cfg.max_imu_gap_s)
        bounds = [0] + [int(i) + 1 for i in bad_idx] + [len(imu_t)]
        for s_i, e_i in zip(bounds[:-1], bounds[1:]):
            sub_dur = float(imu_t[e_i - 1] - imu_t[s_i]) if e_i - s_i > 1 else 0.0
            if sub_dur >= 5.0:
                gap_splits.append(
                    {
                        "start_ns": int(round(imu_t[s_i] * 1e9)),
                        "end_ns": int(round(imu_t[e_i - 1] * 1e9)),
                        "duration_s": round(sub_dur, 2),
                    }
                )

    pose_arr = raw.get("pose_arr")
    if pose_arr is not None and len(pose_arr) > 1:
        tp = pose_arr[:, 0]
        pos_xy = np.column_stack(
            [np.interp(imu_t, tp, pose_arr[:, 1]), np.interp(imu_t, tp, pose_arr[:, 2])]
        )
        vel_mag = np.interp(imu_t, tp, np.linalg.norm(pose_arr[:, 8:11], axis=1))
        path_length_m = float(np.sum(np.linalg.norm(np.diff(pos_xy, axis=0), axis=1)))
        max_speed_mps = float(np.max(vel_mag))
        p95_speed_mps = float(np.percentile(vel_mag, 95))
    else:
        pos_xy = np.zeros((len(imu_t), 2), dtype=np.float64)
        vel_mag = np.zeros(len(imu_t), dtype=np.float64)
        path_length_m = 0.0
        max_speed_mps = 0.0
        p95_speed_mps = 0.0

    w_sm = _zero_phase_smooth(imu_w, window=11)
    alpha = np.gradient(w_sm, dt_imu, axis=0)
    a_dyn, grav_mode = _compute_gravity_removed_accel(
        imu_t, imu_w, imu_a, pose_arr, global_static_gravity_imu
    )
    a_jerk = np.gradient(a_dyn, dt_imu, axis=0)

    stat_mask = (np.linalg.norm(w_sm, axis=1) <= cfg.max_static_omega_rad_s) & (
        (vel_mag <= cfg.max_static_speed_mps)
        if pose_arr is not None
        else (np.linalg.norm(a_dyn, axis=1) <= 0.15)
    )
    stationary_s = float(np.sum(stat_mask) * dt_imu)
    moving_s = max(0.0, duration_s - stationary_s)

    # Identify contiguous stationary >= 3.0s anchor sub-windows
    static_windows: list[dict[str, float]] = []
    if np.any(stat_mask):
        padded = np.concatenate([[False], stat_mask, [False]])
        edges = np.diff(padded.astype(int))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1) - 1
        for st, en in zip(starts, ends):
            dur_w = float(imu_t[en] - imu_t[st])
            if dur_w >= cfg.min_static_anchor_s:
                static_windows.append(
                    {
                        "rel_start_s": round(float(imu_t[st] - imu_t[0]), 2),
                        "rel_end_s": round(float(imu_t[en] - imu_t[0]), 2),
                        "duration_s": round(dur_w, 2),
                    }
                )

    # Motion excitation statistics
    wz = w_sm[:, 2]
    left_turn_deg = float(np.degrees(np.sum(np.maximum(0.0, wz - 0.03)) * dt_imu))
    right_turn_deg = float(np.degrees(np.sum(np.maximum(0.0, -wz - 0.03)) * dt_imu))
    min_side = min(left_turn_deg, right_turn_deg)
    max_side = max(left_turn_deg, right_turn_deg)
    turn_sym = float(min_side / max(max_side, 1e-6)) if max_side > 1e-3 else 0.0
    abs_yaw_deg = float(np.degrees(np.sum(np.abs(wz)) * dt_imu))
    max_abs_wz = float(np.max(np.abs(wz)))
    p95_omega = float(np.percentile(np.linalg.norm(w_sm, axis=1), 95))
    p99_rp_omega = float(np.percentile(np.linalg.norm(w_sm[:, :2], axis=1), 99))

    p95_ax_dyn = float(np.percentile(np.abs(a_dyn[:, 0]), 95))
    p95_ay_dyn = float(np.percentile(np.abs(a_dyn[:, 1]), 95))
    p95_planar_acc = max(p95_ax_dyn, p95_ay_dyn)
    imu_convention = (
        "RFU"
        if p95_ay_dyn >= p95_ax_dyn * 1.15
        else ("FLU" if p95_ax_dyn >= p95_ay_dyn * 1.15 else "ambiguous_or_low_accel")
    )

    alpha_z_energy = float(np.sum(alpha[:, 2] ** 2) * dt_imu)
    alpha_total_energy = float(np.sum(alpha**2) * dt_imu)
    linear_jerk_energy = float(np.sum(a_jerk[:, :2] ** 2) * dt_imu)

    # Build additive per-segment Fisher information matrices at common R_IL_0 (30 Hz)
    stride_30hz = max(1, int(round((1.0 / 30.0) / max(1e-4, dt_imu))))
    idx_30 = np.arange(0, len(imu_t), stride_30hz)
    n_30 = len(idx_30)
    H_gnd_raw = np.zeros((3, 3), dtype=np.float64)

    if n_30 > 0:
        w_L = w_sm[idx_30] @ R_IL_0.T
        al_L = alpha[idx_30] @ R_IL_0.T
        a_L = a_dyn[idx_30] @ R_IL_0.T
        eye3 = np.eye(3, dtype=np.float64)
        H_omega_raw = float(np.sum(w_L**2)) * eye3 - w_L.T @ w_L
        H_acc_raw = float(np.sum(a_L**2)) * eye3 - a_L.T @ a_L

        # A_k = [w_L]_x^2 + [al_L]_x = w_L w_L^T - ||w_L||^2 I + [al_L]_x
        W2 = w_L[:, :, None] * w_L[:, None, :] - (
            np.sum(w_L**2, axis=1)[:, None, None] * eye3[None, :, :]
        )
        Al_skew = np.zeros((n_30, 3, 3), dtype=np.float64)
        Al_skew[:, 0, 1] = -al_L[:, 2]
        Al_skew[:, 0, 2] = al_L[:, 1]
        Al_skew[:, 1, 0] = al_L[:, 2]
        Al_skew[:, 1, 2] = -al_L[:, 0]
        Al_skew[:, 2, 0] = -al_L[:, 1]
        Al_skew[:, 2, 1] = al_L[:, 0]
        A3_arr = W2 + Al_skew

        Ap_arr = A3_arr[:, :2, :2]
        Ap_marg = (Ap_arr - Ap_arr.mean(axis=0, keepdims=True)).reshape(-1, 2)
        H_planar_raw = Ap_marg.T @ Ap_marg
        sv_planar_raw = np.linalg.svd(Ap_marg, compute_uv=False)

        A3_marg = (A3_arr - A3_arr.mean(axis=0, keepdims=True)).reshape(-1, 3)
        H_3d_raw = A3_marg.T @ A3_marg
    else:
        H_omega_raw = np.zeros((3, 3), dtype=np.float64)
        H_acc_raw = np.zeros((3, 3), dtype=np.float64)
        H_planar_raw = np.zeros((2, 2), dtype=np.float64)
        sv_planar_raw = np.zeros(2, dtype=np.float64)
        H_3d_raw = np.zeros((3, 3), dtype=np.float64)

    # Ground constraint contribution from static anchors
    l_sample = raw["lidar_info"].get("sample", {})
    if l_sample.get("ground_ok") and static_windows:
        n_stat_samples = int(sum(w["duration_s"] for w in static_windows) * 10.0)
        n_gnd = np.asarray(l_sample["normal_lidar"], dtype=np.float64)
        H_gnd_raw = float(max(1, n_stat_samples)) * (
            float(np.dot(n_gnd, n_gnd)) * np.eye(3) - np.outer(n_gnd, n_gnd)
        )

    h_tau_alpha_raw = float(np.sum(alpha[idx_30, 2] ** 2))
    h_tau_acc_raw = float(np.sum(a_jerk[idx_30, :2] ** 2))

    # Classify segment
    reasons: list[str] = []
    if max_imu_gap_s > cfg.max_imu_gap_s or max_lidar_gap_s > cfg.max_lidar_gap_s:
        classification = "REJECT_GAP"
        usable = False
        if max_imu_gap_s > cfg.max_imu_gap_s:
            reasons.append(f"imu_gap={max_imu_gap_s:.3f}s>{cfg.max_imu_gap_s:.3f}s")
        if max_lidar_gap_s > cfg.max_lidar_gap_s:
            reasons.append(
                f"lidar_gap={max_lidar_gap_s:.3f}s>{cfg.max_lidar_gap_s:.3f}s"
            )
        qualified_status = "不合格（已剔除）"
        role_zh = "数据断流"
        split_hint = (
            f"；可切分恢复 {len(gap_splits)} 段连续窗口"
            f"（最长 {max(w['duration_s'] for w in gap_splits):.1f}s）"
            if gap_splits
            else ""
        )
        reason_zh = (
            f"存在传感器缺口（IMU {max_imu_gap_s:.3f}s / "
            f"LiDAR {max_lidar_gap_s:.3f}s）{split_hint}"
        )
    elif moving_s < 2.0 and path_length_m < 2.0:
        if stationary_s >= cfg.min_static_anchor_s and l_sample.get("ground_ok", True):
            classification = "STATIC_ANCHOR"
            usable = True
            reasons.append("static_anchor_for_bias_gravity_roll_pitch_and_dual_l2l_tz")
            qualified_status = "合格（静态锚点）"
            role_zh = "静态锚点"
            v_cells = l_sample.get("vertical_cells_0p5m", 0)
            reason_zh = (
                f"静止 {stationary_s:.1f}s ≥ {cfg.min_static_anchor_s:.0f}s，"
                f"含地面与 {v_cells} 个垂直结构单元，"
                "用于陀螺零偏、重力/Roll/Pitch 及双雷达 L2L 锚定"
            )
        else:
            classification = "STATIC_SHORT"
            usable = False
            reasons.append(
                f"static_duration={stationary_s:.2f}s<{cfg.min_static_anchor_s:.1f}s"
            )
            qualified_status = "不合格（已剔除）"
            role_zh = "过短静止"
            reason_zh = (
                f"静止仅 {stationary_s:.2f}s"
                f"（建议 ≥ {cfg.min_static_anchor_s:.0f}s）且无有效运动"
            )
    elif max_side >= cfg.min_turn_angle_deg:
        if (
            min_side >= cfg.min_turn_angle_deg
            and turn_sym >= cfg.min_turn_symmetry_ratio
        ):
            classification = "TURN_BIDIR"
            qualified_status = "合格（动态标定）"
            role_zh = "双向转弯"
            base_turn = (
                f"左/右转 {left_turn_deg:.1f}°/{right_turn_deg:.1f}°"
                f"（对称度 {turn_sym:.2f}）"
            )
            reason_zh = (
                f"{base_turn}，含 {len(static_windows)} 个内嵌静态锚点"
                if static_windows
                else f"{base_turn}，max|ωz|={max_abs_wz:.3f} rad/s"
            )
        else:
            classification = "TURN_ASYM"
            reasons.append(
                f"one_sided_turn(L={left_turn_deg:.1f}deg,R={right_turn_deg:.1f}deg)"
            )
            qualified_status = "部分可用（偏单向转弯）"
            role_zh = "单向偏转弯"
            reason_zh = (
                f"单侧转弯主导（左 {left_turn_deg:.1f}° / "
                f"右 {right_turn_deg:.1f}°），需与另一侧转弯互补"
            )
        usable = True
    elif (
        p95_planar_acc >= cfg.min_straight_p95_acc_m_s2
        or linear_jerk_energy >= cfg.min_straight_jerk_energy
    ):
        classification = "STRAIGHT_ACCEL"
        usable = True
        reasons.append("provides_yaw_from_dynamic_accel_and_longitudinal_time_anchor")
        qualified_status = "合格（直道补充）"
        role_zh = "直行加减速"
        reason_zh = (
            f"纵向动态加速度 p95={p95_planar_acc:.2f} m/s²，用于补足 Yaw 轴对齐与纵向时间对齐，"
            "不能单独确定水平杆臂"
        )
    else:
        classification = "WEAK_CRUISE"
        usable = False
        reasons.append("insufficient_turns_and_acceleration")
        qualified_status = "不合格（已剔除）"
        role_zh = "弱激励巡航"
        reason_zh = f"转向（{abs_yaw_deg:.1f}°）与动态加减速（p95={p95_planar_acc:.2f} m/s²）均不足"

    return {
        "segment_id": seg_id,
        "source_files": raw["source_files"],
        "classification": classification,
        "qualified_status": qualified_status,
        "role_zh": role_zh,
        "reason_zh": reason_zh,
        "usable_for_calibration": usable,
        "reasons": reasons,
        "gap_recoverable_windows": gap_splits,
        "t_start_s": float(imu_t[0]),
        "t_end_s": float(imu_t[-1]),
        "duration_s": round(duration_s, 3),
        "stationary_s": round(stationary_s, 3),
        "moving_s": round(moving_s, 3),
        "embedded_static_anchors": static_windows,
        "clock_and_contract": {
            "lidar_topic": raw["lidar_topic"],
            "secondary_lidar_topic": raw["secondary_lidar_topic"],
            "imu_topic": raw["imu_topic"],
            "imu_clock_provenance": raw["imu_clock_provenance"],
            "tf_static_edge_count": raw["tf_static_edge_count"],
            "max_imu_gap_s": round(max_imu_gap_s, 4),
            "max_lidar_gap_s": round(max_lidar_gap_s, 4),
            "lidar_scans": raw["lidar_info"]["scan_count"],
            "lidar_sample": l_sample,
            "gravity_removal_mode": grav_mode,
            "inferred_imu_convention": imu_convention,
        },
        "kinematics": {
            "path_length_m": round(path_length_m, 2),
            "max_speed_mps": round(max_speed_mps, 3),
            "p95_speed_mps": round(p95_speed_mps, 3),
            "left_turn_deg": round(left_turn_deg, 2),
            "right_turn_deg": round(right_turn_deg, 2),
            "turn_symmetry_ratio": round(turn_sym, 4),
            "abs_yaw_deg": round(abs_yaw_deg, 2),
            "max_abs_wz_rad_s": round(max_abs_wz, 4),
            "p95_omega_rad_s": round(p95_omega, 4),
            "p99_rp_omega_rad_s": round(p99_rp_omega, 4),
            "p95_ax_dyn_m_s2": round(p95_ax_dyn, 4),
            "p95_ay_dyn_m_s2": round(p95_ay_dyn, 4),
            "p95_planar_acc_m_s2": round(p95_planar_acc, 4),
            "alpha_z_energy_rad2_s3": round(alpha_z_energy, 4),
            "alpha_total_energy_rad2_s3": round(alpha_total_energy, 4),
            "linear_jerk_energy_m2_s5": round(linear_jerk_energy, 4),
            "planar_sv_min_s_inv2": round(float(sv_planar_raw[-1]), 4),
            "n_30hz_samples": int(n_30),
        },
        # Internal arrays retained for cumulative Hessian synthesis and plotting
        "_matrices": {
            "H_omega_raw": H_omega_raw,
            "H_acc_raw": H_acc_raw,
            "H_gnd_raw": H_gnd_raw,
            "H_planar_raw": H_planar_raw,
            "H_3d_raw": H_3d_raw,
            "h_tau_alpha_raw": h_tau_alpha_raw,
            "h_tau_acc_raw": h_tau_acc_raw,
            "alpha_z_energy": alpha_z_energy,
            "linear_jerk_energy": linear_jerk_energy,
        },
        "_series": {
            "t_rel": imu_t - imu_t[0],
            "pos_xy": pos_xy - pos_xy[0:1],
            "wz": wz,
            "a_dyn_xy": a_dyn[:, :2],
            "vel_mag": vel_mag,
        },
    }


def _evaluate_subset_observability(
    segments: list[dict[str, Any]],
    cfg: SegmentScreeningConfig,
) -> dict[str, Any]:
    """Compute parameter-block observability by summing Fisher matrices first."""
    H_omega_raw = np.zeros((3, 3), dtype=np.float64)
    H_acc_raw = np.zeros((3, 3), dtype=np.float64)
    H_gnd_raw = np.zeros((3, 3), dtype=np.float64)
    H_planar_raw = np.zeros((2, 2), dtype=np.float64)
    H_3d_raw = np.zeros((3, 3), dtype=np.float64)

    h_tau_alpha_raw = 0.0
    h_tau_acc_raw = 0.0
    alpha_z_energy = 0.0
    linear_jerk_energy = 0.0
    total_left_deg = 0.0
    total_right_deg = 0.0
    static_anchor_count = 0
    static_anchor_dual_overlap = False

    for seg in segments:
        mats = seg["_matrices"]
        H_omega_raw += mats["H_omega_raw"]
        H_acc_raw += mats["H_acc_raw"]
        H_gnd_raw += mats["H_gnd_raw"]
        H_planar_raw += mats["H_planar_raw"]
        H_3d_raw += mats["H_3d_raw"]

        h_tau_alpha_raw += mats["h_tau_alpha_raw"]
        h_tau_acc_raw += mats["h_tau_acc_raw"]
        alpha_z_energy += mats["alpha_z_energy"]
        linear_jerk_energy += mats["linear_jerk_energy"]
        total_left_deg += seg["kinematics"]["left_turn_deg"]
        total_right_deg += seg["kinematics"]["right_turn_deg"]
        if seg["classification"] == "STATIC_ANCHOR" or seg["embedded_static_anchors"]:
            static_anchor_count += 1
            if seg["clock_and_contract"]["secondary_lidar_topic"]:
                v_cells = seg["clock_and_contract"]["lidar_sample"].get(
                    "vertical_cells_0p5m", 0
                )
                if v_cells >= 8:
                    static_anchor_dual_overlap = True

    n_eff = max(1.0, cfg.autocorr_eff_samples)
    H_omega_w = H_omega_raw / ((cfg.sigma_gyro_rad_s**2) * n_eff)
    H_acc_w = H_acc_raw / ((cfg.sigma_acc_rot_m_s2**2) * n_eff)
    H_gnd_w = H_gnd_raw / ((cfg.sigma_ground_rad**2) * n_eff)
    H_rot_w = H_omega_w + H_acc_w + H_gnd_w
    H_planar_w = H_planar_raw / ((cfg.sigma_acc_lever_m_s2**2) * n_eff)
    H_3d_w = H_3d_raw / ((cfg.sigma_acc_lever_m_s2**2) * n_eff)
    h_tau_alpha_w = h_tau_alpha_raw / ((cfg.sigma_gyro_rad_s**2) * n_eff)
    h_tau_acc_w = h_tau_acc_raw / ((cfg.sigma_acc_lever_m_s2**2) * n_eff)

    eigs_omega_raw = np.linalg.eigvalsh(H_omega_raw)
    eigs_rot_raw = np.linalg.eigvalsh(H_omega_raw + 0.25 * H_acc_raw + H_gnd_raw)
    eigs_planar_raw = np.linalg.eigvalsh(H_planar_raw)
    sv_planar_raw = [float(math.sqrt(max(0.0, v))) for v in eigs_planar_raw[::-1]]

    # GRIL raw data_sufficiency_assess score on accumulated H_omega_raw
    sc_gril = eigs_omega_raw / 350.0
    gril_raw_score = [
        float(sc_gril[1] * sc_gril[2]),
        float(sc_gril[0] * sc_gril[2]),
        float(sc_gril[0] * sc_gril[1]),
    ]

    # Normalized parameter-block checks: tau_lambda_b = 1 / tau_i^2 so
    # lambda_tilde = lambda_min(H_tot) / tau_lambda >= 1.0 <=> sigma_i <= tau_i.
    lam_reg = 1e-4
    tau_lam_rp = 1.0 / (math.radians(cfg.target_1sigma_rp_deg) ** 2)
    tau_lam_yaw = 1.0 / (math.radians(cfg.target_1sigma_yaw_deg) ** 2)
    tau_lam_xy = 1.0 / (cfg.target_1sigma_xy_m**2)
    tau_lam_z = 1.0 / (cfg.target_1sigma_z_m**2)

    H_rp_tot = H_rot_w[:2, :2]
    cov_rp = np.linalg.inv(H_rp_tot + lam_reg * np.eye(2))
    sigma_rp_deg = [
        float(math.degrees(math.sqrt(max(0.0, cov_rp[i, i])))) for i in range(2)
    ]
    rp_min_eig = float(np.linalg.eigvalsh(H_rp_tot)[0])
    rp_norm_eig = rp_min_eig / tau_lam_rp

    h_yaw_gyro = float(H_omega_w[2, 2])
    h_yaw_acc = float(H_acc_w[2, 2])
    h_yaw_tot = h_yaw_gyro + h_yaw_acc
    sigma_yaw_deg = float(math.degrees(1.0 / math.sqrt(max(lam_reg, h_yaw_tot))))
    yaw_norm_eig = h_yaw_tot / tau_lam_yaw

    cov_xy = np.linalg.inv(H_planar_w + lam_reg * np.eye(2))
    sigma_xy_m = [float(math.sqrt(max(0.0, cov_xy[i, i]))) for i in range(2)]
    xy_min_eig = float(np.linalg.eigvalsh(H_planar_w)[0])
    xy_norm_eig = xy_min_eig / tau_lam_xy

    # Z lever-arm kinematic info (row/col 2 of H_3d_w)
    h_z_kinematic = float(H_3d_w[2, 2])
    sigma_z_kinematic_m = float(1.0 / math.sqrt(max(lam_reg, h_z_kinematic)))
    z_norm_eig = h_z_kinematic / tau_lam_z

    h_tau_tot = h_tau_alpha_w + h_tau_acc_w
    sigma_tau_s = float(1.0 / math.sqrt(max(lam_reg, h_tau_tot)))

    # Unified 6D + tau logdet information at common linearization point
    H_7 = np.zeros((7, 7), dtype=np.float64)
    H_7[0:3, 0:3] = H_rot_w
    H_7[3:6, 3:6] = H_3d_w
    H_7[6, 6] = h_tau_tot
    _, logdet_tot = np.linalg.slogdet(H_7 + 1e-3 * np.eye(7))

    rp_ok = rp_norm_eig >= 1.0 and max(sigma_rp_deg) <= cfg.target_1sigma_rp_deg
    yaw_ok = yaw_norm_eig >= 1.0 and sigma_yaw_deg <= cfg.target_1sigma_yaw_deg
    xy_ok = xy_norm_eig >= 1.0 and max(sigma_xy_m) <= cfg.target_1sigma_xy_m
    z_kinematic_ok = z_norm_eig >= 1.0 and sigma_z_kinematic_m <= cfg.target_1sigma_z_m
    tau_ok = (
        alpha_z_energy >= cfg.min_tau_alpha_z_energy or linear_jerk_energy >= 2.0
    ) and sigma_tau_s <= cfg.target_1sigma_tau_s

    turn_sym = min(total_left_deg, total_right_deg) / max(
        total_left_deg, total_right_deg, 1e-6
    )

    return {
        "segment_count": len(segments),
        "total_left_turn_deg": round(total_left_deg, 2),
        "total_right_turn_deg": round(total_right_deg, 2),
        "turn_symmetry_ratio": round(turn_sym, 4),
        "static_anchor_count": int(static_anchor_count),
        "static_anchor_dual_overlap": bool(static_anchor_dual_overlap),
        "separated_rotation_hessians": {
            "H_omega_raw_eigenvalues_rad2_s2": [float(v) for v in eigs_omega_raw],
            "H_omega_yaw_zz_raw": float(H_omega_raw[2, 2]),
            "H_acc_yaw_zz_raw": float(H_acc_raw[2, 2]),
            "H_rot_combined_raw_eigenvalues": [float(v) for v in eigs_rot_raw],
            "gril_raw_rot_pct_score_rad4_s4": gril_raw_score,
            "gril_z_accumulate_threshold": 0.99,
        },
        "planar_2x2_lever_arm": {
            "H_planar_raw_eigenvalues_s_inv4": [float(v) for v in eigs_planar_raw],
            "sv_planar_raw_s_inv2": sv_planar_raw,
        },
        "joint_logdet_information": float(logdet_tot),
        "parameter_blocks": {
            "roll_pitch": {
                "status": "DATA_OBSERVED" if rp_ok else "UNOBSERVABLE",
                "normalized_min_eig": round(rp_norm_eig, 3),
                "sigma_1_deg": [round(v, 4) for v in sigma_rp_deg],
                "target_1sigma_deg": cfg.target_1sigma_rp_deg,
                "sources": ["H_omega_xy", "static_ground_normal"],
            },
            "yaw": {
                "status": "DATA_OBSERVED" if yaw_ok else "UNOBSERVABLE",
                "normalized_min_eig": round(yaw_norm_eig, 3),
                "gyro_zz_whitened": round(h_yaw_gyro, 2),
                "acc_dyn_zz_whitened": round(h_yaw_acc, 2),
                "sigma_1_deg": round(sigma_yaw_deg, 4),
                "target_1sigma_deg": cfg.target_1sigma_yaw_deg,
                "sources": ["dynamic_linear_accel_alignment", "gyro_3d"],
            },
            "translation_xy": {
                "status": (
                    "DATA_OBSERVED"
                    if xy_ok
                    else ("WEAK_EXCITED" if xy_norm_eig >= 0.35 else "UNOBSERVABLE")
                ),
                "normalized_min_eig": round(xy_norm_eig, 3),
                "sigma_1_m": [round(v, 4) for v in sigma_xy_m],
                "target_1sigma_m": cfg.target_1sigma_xy_m,
                "sources": ["planar_2x2_centripetal_and_alpha_z"],
            },
            "translation_z": {
                "status": ("DATA_OBSERVED" if z_kinematic_ok else "PRIOR_DOMINATED"),
                "normalized_min_eig": round(z_norm_eig, 3),
                "kinematic_sigma_1_m": round(sigma_z_kinematic_m, 4),
                "dual_l2l_relative_z_anchored": bool(static_anchor_dual_overlap),
                "sources": (
                    ["3d_pitch_roll_kinematics"]
                    if z_kinematic_ok
                    else ["physical_height_prior", "static_l2l_relative_z"]
                ),
            },
            "time_offset": {
                "status": (
                    "DATA_OBSERVED"
                    if tau_ok
                    else ("WEAK_EXCITED" if h_tau_tot >= 200.0 else "UNOBSERVABLE")
                ),
                "alpha_z_energy_rad2_s3": round(alpha_z_energy, 3),
                "target_alpha_z_energy": cfg.min_tau_alpha_z_energy,
                "linear_jerk_energy_m2_s5": round(linear_jerk_energy, 3),
                "sigma_1_ms": round(sigma_tau_s * 1e3, 3),
                "target_1sigma_ms": round(cfg.target_1sigma_tau_s * 1e3, 3),
                "sources": ["angular_accel_alpha_z", "longitudinal_linear_jerk"],
            },
        },
    }


def _build_recollection_advice(
    segments: list[dict[str, Any]],
    tot_obs: dict[str, Any],
    cfg: SegmentScreeningConfig,
) -> dict[str, Any]:
    blocks = tot_obs["parameter_blocks"]
    missing_blocks = [
        name
        for name, b in blocks.items()
        if b["status"] in {"UNOBSERVABLE", "WEAK_EXCITED"}
    ]
    alpha_z_now = float(blocks["time_offset"]["alpha_z_energy_rad2_s3"])
    left_now = float(tot_obs["total_left_turn_deg"])
    right_now = float(tot_obs["total_right_turn_deg"])
    xy_norm = float(blocks["translation_xy"]["normalized_min_eig"])
    xy_sig_max = float(max(blocks["translation_xy"]["sigma_1_m"]))
    has_static = tot_obs["static_anchor_count"] > 0

    actions: list[dict[str, Any]] = []
    if (
        "translation_xy" in missing_blocks
        or alpha_z_now < cfg.min_tau_alpha_z_energy
        or min(left_now, right_now) < cfg.min_total_side_turn_deg
    ):
        need_l = max(0.0, cfg.min_total_side_turn_deg - left_now)
        need_r = max(0.0, cfg.min_total_side_turn_deg - right_now)
        turn_msg = (
            f"当前左/右转累计角度已达 {left_now:.0f}°/{right_now:.0f}°"
            "（满足≥180°），但转弯角速度偏温和且转弯与加减速尚未耦合"
            if (need_l == 0.0 and need_r == 0.0)
            else (
                f"当前左/右转累计 {left_now:.0f}°/{right_now:.0f}°，"
                f"需补足约 左+{need_l:.0f}° / 右+{need_r:.0f}° "
                "以达到双向各≥180°（可拆分为多个90°/180°弯道）"
            )
        )
        v_demo = cfg.safe_demo_speed_mps
        w_demo = cfg.safe_demo_omega_rad_s
        r_demo = v_demo / max(1e-3, w_demo)
        a_lat_demo = w_demo * v_demo
        # 40s slalom with |alpha_z| ~ 0.35 rad/s^2 adds ~3.1 rad^2/s^3
        est_new_alpha = alpha_z_now + 0.35**2 * 25.0
        est_new_xy_sig = xy_sig_max / math.sqrt(max(1.2, 1.0 + 2.0 / max(xy_norm, 0.2)))
        actions.append(
            {
                "priority": "high",
                "missing_parameter_blocks": ["translation_xy", "time_offset"],
                "maneuver_type": "低速蛇形绕障 (Slalom) + 入弯刹车 / 出弯加速",
                "details": (
                    f"无需绕8字，可在安全封闭场地交替左右转向（{turn_msg}），"
                    "并配合入弯点刹减速与出弯加速（覆盖4象限非零斜角区域），"
                    "以产生符号变化的 ω_z 与高 α_z。"
                ),
                "expected_metric_improvement": (
                    f"预计将 α_z 能量从 {alpha_z_now:.2f} 提升至 ~{est_new_alpha:.2f} "
                    f"rad²/s³ (门限≥{cfg.min_tau_alpha_z_energy:.1f})，"
                    f"水平杆臂 1σ 不确定度从 {xy_sig_max:.3f} m "
                    f"降至 ~{est_new_xy_sig:.3f} m。"
                ),
                "safety_constraints": (
                    f"参考安全包络：v={v_demo:.1f} m/s、|ω_z|={w_demo:.2f} rad/s 时"
                    f"转弯半径 R≈{r_demo:.1f} m、横向加速度 a_lat=|ω_z|·v≈"
                    f"{a_lat_demo:.2f} m/s²；须在低速下先行验证再逐步提速，"
                    "并在封闭场地、专人监护、严格限速下执行，严防重卡侧翻"
                    "（具体 a_lat 上限以车辆安全团队为准）。"
                ),
            }
        )

    if not has_static or not tot_obs["static_anchor_dual_overlap"]:
        actions.append(
            {
                "priority": "medium",
                "missing_parameter_blocks": [
                    "roll_pitch",
                    "translation_z(L2L_relative)",
                ],
                "maneuver_type": "3–5 s 结构化静止锚定 (STATIC_ANCHOR)",
                "details": (
                    "在采集起止点各保持 3–5 s 静止，车周尽量有清晰地面与正交墙面/立柱，"
                    "确保双角雷达均有共视静态平面结构。"
                ),
                "expected_metric_improvement": (
                    "锁定静止陀螺零偏与重力方向（Roll/Pitch 基准），"
                    "并为双雷达 L2L 相对位姿与 Δt_z 提供厘米级锚定。"
                ),
                "safety_constraints": "驻车制动拉紧，静止期间人员远离车体。",
            }
        )

    actions.append(
        {
            "priority": "medium",
            "missing_parameter_blocks": ["independent_holdout", "translation_z(prior)"],
            "maneuver_type": "独立 Holdout 验证段 + 物理尺寸/CAD 测量",
            "details": (
                "额外录制 1 段 30–45 s 弯直混合数据作为不参与标定的 Holdout 段；"
                "同时记录 CAD 或全站仪测量的 t_z（以及可用于绝对验收的杆臂测量值）。"
            ),
            "expected_metric_improvement": "支持去畸变点云厚度、Holdout 加速度残差与外部参照绝对校验。",
            "safety_constraints": "同场地限速与监护规程。",
        }
    )

    overall_verdict = (
        "sufficient"
        if (
            not missing_blocks
            and min(left_now, right_now) >= cfg.min_total_side_turn_deg
        )
        else (
            "needs_targeted_recollection"
            if segments
            else "fundamentally_underconstrained"
        )
    )
    return {
        "verdict": overall_verdict,
        "missing_parameter_blocks": missing_blocks,
        "actions": actions,
    }


def _render_segment_diagnostic_plots(
    segments: list[dict[str, Any]],
    progression: list[dict[str, Any]],
    tot_obs: dict[str, Any],
    output_dir: Path,
) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    cls_colors = {
        "TURN_BIDIR": "#1b9e77",
        "TURN_ASYM": "#66a61e",
        "STRAIGHT_ACCEL": "#386cb0",
        "STATIC_ANCHOR": "#7570b3",
        "STATIC_SHORT": "#a6cee3",
        "WEAK_CRUISE": "#e6ab02",
        "REJECT_GAP": "#d95f02",
        "REJECT_CORRUPT": "#e41a1c",
    }

    # Fig 1: Multi-segment BEV trajectories + timeline of wz and gravity-removed a_dyn
    fig1, (ax_bev, ax_wz, ax_ay) = plt.subplots(3, 1, figsize=(13, 12), dpi=150)
    t_offset_plot = 0.0
    for seg in segments:
        if "_series" not in seg:
            continue
        col = cls_colors.get(seg["classification"], "#555555")
        ser = seg["_series"]
        conv = seg.get("clock_and_contract", {}).get("inferred_imu_convention", "RFU")
        fwd_ax = 0 if conv == "FLU" else 1
        lbl = f"{seg['segment_id']} [{seg['classification']}]"
        if np.ptp(ser["pos_xy"][:, 0]) > 0.2 or np.ptp(ser["pos_xy"][:, 1]) > 0.2:
            ax_bev.plot(
                ser["pos_xy"][:, 0], ser["pos_xy"][:, 1], color=col, lw=1.8, label=lbl
            )
            ax_bev.plot(ser["pos_xy"][0, 0], ser["pos_xy"][0, 1], "o", color=col, ms=5)
        t_x = ser["t_rel"] + t_offset_plot
        ax_wz.plot(t_x, ser["wz"], color=col, lw=1.2)
        ax_ay.plot(t_x, ser["a_dyn_xy"][:, fwd_ax], color=col, lw=1.1, label=lbl)
        t_offset_plot = float(t_x[-1]) + 4.0

    ax_bev.set_aspect("equal", adjustable="datalim")
    ax_bev.set_title("Per-Segment Relative BEV Trajectories (origin-aligned)")
    ax_bev.set_xlabel("Relative X (m)")
    ax_bev.set_ylabel("Relative Y (m)")
    ax_bev.grid(True, alpha=0.3)
    if ax_bev.get_legend_handles_labels()[0]:
        ax_bev.legend(fontsize=7.5, ncol=2, loc="best")

    ax_wz.axhline(0.0, color="k", lw=0.7)
    ax_wz.set_ylabel("Yaw Rate ω_z (rad/s)")
    ax_wz.set_title("Segmented Timeline: Yaw Rate & Gravity-Removed Dynamic Accel")
    ax_wz.grid(True, alpha=0.3)

    ax_ay.axhline(0.0, color="k", lw=0.7)
    ax_ay.set_xlabel("Packed Segment Timeline (s, 4s spacing between segments)")
    ax_ay.set_ylabel("a_dyn,y (m/s², gravity removed)")
    ax_ay.grid(True, alpha=0.3)
    fig1.tight_layout()
    p1 = diag_dir / "fig1_segments_bev_timeline.png"
    fig1.savefig(p1)
    plt.close(fig1)
    written.append(str(p1.resolve()))

    # Fig 2: Parameter-block normalized observability & incremental progression
    fig2, (ax_bar, ax_inc) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
    block_names = [
        "roll_pitch",
        "yaw",
        "translation_xy",
        "translation_z",
        "time_offset",
    ]
    block_labels = ["Roll/Pitch", "Yaw", "Lever X/Y", "Lever Z", "Time τ"]
    blocks = tot_obs["parameter_blocks"]
    tau_target = max(1e-6, blocks["time_offset"]["target_alpha_z_energy"])
    norm_vals = [
        blocks["roll_pitch"]["normalized_min_eig"],
        blocks["yaw"]["normalized_min_eig"],
        blocks["translation_xy"]["normalized_min_eig"],
        blocks["translation_z"]["normalized_min_eig"],
        blocks["time_offset"]["alpha_z_energy_rad2_s3"] / tau_target,
    ]
    bar_cols = [
        (
            "#1b9e77"
            if blocks[n]["status"] == "DATA_OBSERVED"
            else ("#7570b3" if blocks[n]["status"] == "PRIOR_DOMINATED" else "#d95f02")
        )
        for n in block_names
    ]
    xp = np.arange(len(block_names))
    plot_vals = [max(v, 1e-3) for v in norm_vals]
    ax_bar.bar(xp, plot_vals, color=bar_cols, width=0.55)
    ax_bar.set_yscale("log")
    ax_bar.set_ylim(0.005, max(10.0, max(plot_vals) * 4.0))
    ax_bar.axhline(1.0, color="k", ls="--", lw=1.2, label="Target Threshold (1.0)")
    for i, (nv, pv, bn) in enumerate(zip(norm_vals, plot_vals, block_names)):
        ax_bar.text(
            i,
            pv * 1.15,
            f"{nv:.2f}\n({blocks[bn]['status']})",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    ax_bar.set_xticks(xp)
    ax_bar.set_xticklabels(block_labels)
    ax_bar.set_ylabel("Normalized Observability Ratio (λ_min / τ_λ)")
    ax_bar.set_title("Per-Block Data Observability (Hessians Summed First)")
    ax_bar.grid(True, axis="y", alpha=0.3)
    ax_bar.legend(loc="upper right", fontsize=8)

    if progression:
        step_labels = [p["step_label"] for p in progression]
        logdets = [p["joint_logdet_information"] for p in progression]
        xy_eigs = [p["xy_normalized_min_eig"] for p in progression]
        sx = np.arange(len(step_labels))
        ax_inc.plot(
            sx,
            xy_eigs,
            "o-",
            color="#1b9e77",
            lw=2.0,
            label="Lever XY norm eig (λ_min/τ)",
        )
        ax_inc.axhline(1.0, color="#1b9e77", ls=":", lw=1.0)
        ax_inc2 = ax_inc.twinx()
        ax_inc2.plot(
            sx,
            logdets,
            "s--",
            color="#386cb0",
            lw=1.8,
            label="Unified logdet(H_tot+λI)",
        )
        ax_inc.set_xticks(sx)
        ax_inc.set_xticklabels(step_labels, rotation=25, ha="right", fontsize=8)
        ax_inc.set_ylabel("Normalized XY Lever Observability", color="#1b9e77")
        ax_inc2.set_ylabel("Unified Information logdet", color="#386cb0")
        ax_inc.set_title("Incremental Information Gain (Common Linearization Point)")
        ax_inc.grid(True, alpha=0.3)
    else:
        ax_inc.text(0.5, 0.5, "No usable dynamic segments", ha="center")
        ax_inc.axis("off")

    fig2.tight_layout()
    p2 = diag_dir / "fig2_parameter_observability_incremental.png"
    fig2.savefig(p2)
    plt.close(fig2)
    written.append(str(p2.resolve()))

    # Fig 3: 4-quadrant excitation & H_omega vs H_rot comparison
    fig3, (ax_quad, ax_sep) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
    for seg in segments:
        if not seg["usable_for_calibration"] or "_series" not in seg:
            continue
        ser = seg["_series"]
        conv = seg.get("clock_and_contract", {}).get("inferred_imu_convention", "RFU")
        fwd_ax = 0 if conv == "FLU" else 1
        col = cls_colors.get(seg["classification"], "#555555")
        ax_quad.scatter(
            ser["wz"][::5],
            ser["a_dyn_xy"][::5, fwd_ax],
            s=6,
            alpha=0.45,
            color=col,
            label=seg["segment_id"],
        )
    ax_quad.axvline(0.0, color="k", lw=0.8)
    ax_quad.axhline(0.0, color="k", lw=0.8)
    ax_quad.set_xlabel("Yaw Rate ω_z (rad/s)")
    ax_quad.set_ylabel("Gravity-Removed Longitudinal Accel a_dyn,y (m/s²)")
    ax_quad.set_title("4-Quadrant Excitation Coverage (Left/Right × Accel/Brake)")
    ax_quad.grid(True, alpha=0.3)
    ax_quad.legend(fontsize=7.5, markerscale=2, loc="best")

    sep = tot_obs["separated_rotation_hessians"]
    vals_sep = [
        sep["H_omega_yaw_zz_raw"],
        sep["H_acc_yaw_zz_raw"],
        min(sep["H_omega_raw_eigenvalues_rad2_s2"]),
        min(sep["H_rot_combined_raw_eigenvalues"]),
    ]
    lbls_sep = ["H_ω Yaw (zz)", "H_acc Yaw (zz)", "min eig(H_ω)", "min eig(H_rot)"]
    vals_sep_plot = [max(v, 1e-2) for v in vals_sep]
    ax_sep.bar(
        np.arange(4),
        vals_sep_plot,
        color=["#d95f02", "#386cb0", "#e6ab02", "#1b9e77"],
    )
    ax_sep.set_yscale("log")
    ax_sep.set_ylim(0.05, max(10.0, max(vals_sep_plot) * 3.0))
    for i, (val, pv) in enumerate(zip(vals_sep, vals_sep_plot)):
        ax_sep.text(i, pv * 1.15, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    ax_sep.set_xticks(np.arange(4))
    ax_sep.set_xticklabels(lbls_sep, fontsize=8.5)
    ax_sep.set_ylabel("Raw Fisher Information Magnitude")
    ax_sep.set_title("Separated Gyro-Only (H_ω) vs Dynamic Accel/Ground (H_rot)")
    ax_sep.grid(True, axis="y", alpha=0.3)

    fig3.tight_layout()
    p3 = diag_dir / "fig3_excitation_coverage_and_gain.png"
    fig3.savefig(p3)
    plt.close(fig3)
    written.append(str(p3.resolve()))
    return written


def _write_segment_html_report(report: dict[str, Any], output_dir: Path) -> Path:
    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    html_path = diag_dir / "segment_review.html"

    seg_rows = []
    for seg in report["segments"]:
        k = seg.get("kinematics", {})
        seg_rows.append(
            [
                html.escape(seg["segment_id"]),
                f"<b>{html.escape(seg['classification'])}</b>",
                "YES" if seg["usable_for_calibration"] else "NO",
                f"{seg.get('duration_s', 0)} ({seg.get('stationary_s', 0)})",
                f"{k.get('left_turn_deg', 0)} / {k.get('right_turn_deg', 0)}",
                str(k.get("p95_planar_acc_m_s2", 0)),
                str(k.get("alpha_z_energy_rad2_s3", 0)),
                str(k.get("planar_sv_min_s_inv2", 0)),
                html.escape("; ".join(seg.get("reasons", []))),
            ]
        )

    block_rows = []
    for name, b in report["combined_observability"]["parameter_blocks"].items():
        val = b.get("normalized_min_eig", b.get("alpha_z_energy_rad2_s3", ""))
        block_rows.append(
            [
                html.escape(name),
                f"<b>{html.escape(b['status'])}</b>",
                html.escape(str(val)),
                html.escape(", ".join(b.get("sources", []))),
            ]
        )

    advice_items = [
        (
            f"<li><b>[{html.escape(act['priority'].upper())}] "
            f"{html.escape(act['maneuver_type'])}</b>"
            f"<br/>Missing: {html.escape(', '.join(act['missing_parameter_blocks']))}"
            f"<br/>Action: {html.escape(act['details'])}"
            f"<br/>Expected gain: {html.escape(act['expected_metric_improvement'])}"
            f"<br/>Safety: {html.escape(act['safety_constraints'])}</li>"
        )
        for act in report["recommendations"]["actions"]
    ]
    imgs = "".join(
        f'<div><img src="{Path(p).name}" '
        'style="max-width:100%;margin-top:12px;"/></div>'
        for p in report.get("plots", [])
    )
    seg_table = _render_html_table(
        [
            "Segment",
            "Class",
            "Usable",
            "Dur (Stat) s",
            "L/R Turn deg",
            "p95 a_dyn",
            "alpha_z E",
            "Planar SV",
            "Notes",
        ],
        seg_rows,
    )
    block_table = _render_html_table(
        ["Block", "Status", "Norm Min Eig / Metric", "Sources"], block_rows
    )
    body = (
        "<h1>LiDAR2IMU Segmented Screening &amp; Recollection Diagnostics</h1>\n"
        f"<p>Overall Verdict: "
        f"<b>{html.escape(report['recommendations']['verdict'])}</b></p>\n"
        f"<h2>1. Segment Inventory</h2>\n{seg_table}\n"
        "<h2>2. Combined Parameter-Block Observability "
        "(Summed Fisher Info)</h2>\n"
        f"{block_table}\n"
        "<h2>3. Field Recollection &amp; Safety Recommendations</h2>\n"
        f"<ul>{''.join(advice_items)}</ul>\n"
        f"<h2>4. Diagnostic Plots</h2>\n{imgs}"
    )
    html_path.write_text(
        _render_html_document("LiDAR2IMU Multi-Segment Diagnostics", body)
    )
    return html_path


def _extract_segment_signals_cached(
    scene: dict[str, Any],
    cfg: SegmentScreeningConfig,
    cache_dir: Path | None,
) -> dict[str, Any]:
    if cache_dir is None:
        return _extract_segment_signals_from_records(scene, cfg)
    cache_dir.mkdir(parents=True, exist_ok=True)
    extra = (
        f"{cfg.lidar_topic}|{cfg.secondary_lidar_topic}|"
        f"{cfg.imu_topic}|{cfg.pose_topic}"
    )
    key = _files_cache_key([str(p) for p in scene["record_files"]], extra)
    meta_path = cache_dir / f"screen_{key}.yaml"
    arr_path = cache_dir / f"screen_{key}.npz"
    if meta_path.is_file() and arr_path.is_file():
        meta = yaml.safe_load(meta_path.read_text()) or {}
        if meta.get("corrupt"):
            meta["source_files"] = [str(p) for p in scene["record_files"]]
            meta["segment_id"] = scene["scene_id"]
            return meta
        with np.load(arr_path, allow_pickle=False) as z:
            has_pose = "pose_arr" in z and len(z["pose_arr"]) > 0
            pose_arr = np.asarray(z["pose_arr"], dtype=np.float64) if has_pose else None
            return {
                **meta,
                "segment_id": scene["scene_id"],
                "source_files": [str(p) for p in scene["record_files"]],
                "imu_t": np.asarray(z["imu_t"], dtype=np.float64),
                "imu_w": np.asarray(z["imu_w"], dtype=np.float64),
                "imu_a": np.asarray(z["imu_a"], dtype=np.float64),
                "pose_arr": pose_arr,
            }

    raw = _extract_segment_signals_from_records(scene, cfg)
    if raw.get("corrupt"):
        meta_path.write_text(yaml.safe_dump(raw, sort_keys=False))
        np.savez(arr_path, imu_t=np.zeros(0))
        return raw

    meta_save = {
        k: v for k, v in raw.items() if k not in {"imu_t", "imu_w", "imu_a", "pose_arr"}
    }
    for lk in ("lidar_info", "secondary_lidar_info"):
        if isinstance(meta_save.get(lk), dict) and "sample_xyz" in meta_save[lk]:
            meta_save[lk] = {
                kk: vv for kk, vv in meta_save[lk].items() if kk != "sample_xyz"
            }
    pose_save = (
        raw["pose_arr"] if raw.get("pose_arr") is not None else np.zeros((0, 11))
    )
    np.savez(
        arr_path,
        imu_t=raw["imu_t"],
        imu_w=raw["imu_w"],
        imu_a=raw["imu_a"],
        pose_arr=pose_save,
    )
    meta_path.write_text(yaml.safe_dump(meta_save, sort_keys=False))
    return raw


def _discover_inputs(
    inputs: list[Path],
    tmp_dir: Path,
) -> tuple[str, list[Any]]:
    """Expand directories, shard families, zip archives, or canonical manifests."""
    discovered_records: list[dict[str, Any]] = []
    canonical_dirs: list[Path] = []

    def _extract_zip(zip_path: Path, idx: int) -> Path:
        sub_extract = tmp_dir / f"{idx:02d}_{zip_path.stem}"
        sub_extract.mkdir(parents=True, exist_ok=True)
        unzip_bin = shutil.which("unzip")
        if unzip_bin:
            subprocess.run(
                [unzip_bin, "-q", "-o", str(zip_path), "-d", str(sub_extract)],
                check=True,
            )
        else:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(sub_extract)
        return sub_extract

    def _scan_record_dir(root_dir: Path) -> None:
        roots = sorted(
            {
                f.parent
                for f in root_dir.rglob("*")
                if f.is_file() and (".record." in f.name or f.suffix == ".record")
            }
        )
        for sr in roots:
            discovered_records.extend(group_record_scenes(str(sr)))

    for idx, item in enumerate(inputs):
        p = Path(item)
        if p.is_file() and p.suffix.lower() == ".zip":
            _scan_record_dir(_extract_zip(p, idx))
        elif p.is_file() and p.name == "dataset.yaml":
            canonical_dirs.append(p)
        elif p.is_dir() and (p / "dataset.yaml").is_file():
            canonical_dirs.append(p)
        elif p.is_dir():
            _scan_record_dir(p)
            unpacked_names = {
                Path(rf).name for sc in discovered_records for rf in sc["record_files"]
            }
            for zf_path in sorted(p.rglob("*.zip")):
                with zipfile.ZipFile(zf_path, "r") as zf:
                    rec_members = [
                        Path(m).name
                        for m in zf.namelist()
                        if ".record." in m or m.endswith(".record")
                    ]
                if rec_members and all(m in unpacked_names for m in rec_members):
                    continue
                _scan_record_dir(_extract_zip(zf_path, idx))
        else:
            discovered_records.extend(group_record_scenes(str(p)))

    if canonical_dirs and discovered_records:
        raise ValueError(
            "Cannot mix canonical datasets and record files in one screen call"
        )
    if canonical_dirs:
        return "canonical", canonical_dirs

    # Deduplicate by sorted record paths and ensure unique scene_ids
    seen_files: set[tuple[str, ...]] = set()
    used_ids: set[str] = set()
    unique_scenes: list[dict[str, Any]] = []
    for sc in discovered_records:
        key = tuple(sorted(sc["record_files"]))
        if key in seen_files or not key:
            continue
        seen_files.add(key)
        sid = str(sc["scene_id"])
        if sid in used_ids:
            parent_tag = Path(sc["record_files"][0]).parent.name
            sid = f"{parent_tag}_{sid}"
        while sid in used_ids:
            sid = f"{sid}_dup"
        used_ids.add(sid)
        unique_scenes.append(
            {"scene_id": sid, "record_files": list(sc["record_files"])}
        )
    return "record", unique_scenes


def _write_segment_summary_md(report: dict[str, Any], output_dir: Path) -> Path:
    n_dyn = report["usable_dynamic_segment_count"]
    n_stat = len(report["static_anchor_segments"])
    lines = [
        "# LiDAR2IMU 分段数据体检与补采建议",
        "",
        f"- 总分段数：`{report['segment_count']}`（合格可用："
        f"`{report['usable_segment_count']}`，其中动态段：`{n_dyn}`，"
        f"静态锚点：`{n_stat}`）",
        f"- 综合数据充分性结论：**`{report['recommendations']['verdict']}`**",
        "",
        "## 1. 各分段合格性说明",
        "",
        "| 分段 ID | 是否合格 | 数据角色 | 时长(静止) | 左/右转 (°) | "
        "动态加减速 p95 (m/s²) | α_z 能量 | 说明 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for seg in report["segments"]:
        k = seg.get("kinematics", {})
        role = seg.get("role_zh", seg["classification"])
        lines.append(
            f"| `{seg['segment_id']}` | **{seg.get('qualified_status', '')}** "
            f"| {role} | {seg.get('duration_s', 0):.1f}s "
            f"({seg.get('stationary_s', 0):.1f}s) | "
            f"{k.get('left_turn_deg', 0):.1f} / {k.get('right_turn_deg', 0):.1f} "
            f"| {k.get('p95_planar_acc_m_s2', 0):.3f} | "
            f"{k.get('alpha_z_energy_rad2_s3', 0):.3f} | "
            f"{seg.get('reason_zh', '')} |"
        )
    lines.extend(["", "## 2. 分参数块可观测性（先累加 Hessian 再求判据）", ""])
    lines.append(
        "| 参数块 | 状态 | 归一化最小特征值 $\\tilde{\\lambda}_{\\min}$ | 来源 |"
    )
    lines.append("| :--- | :--- | :--- | :--- |")
    for name, b in report["combined_observability"]["parameter_blocks"].items():
        val = b.get("normalized_min_eig", b.get("alpha_z_energy_rad2_s3", ""))
        srcs = ", ".join(b.get("sources", []))
        lines.append(f"| `{name}` | **{b['status']}** | {val} | {srcs} |")
    lines.extend(["", "## 3. 后续需要补采的数据类型与安全说明", ""])
    for i, act in enumerate(report["recommendations"]["actions"], 1):
        lines.append(
            f"### 建议 {i} [{act['priority'].upper()}]：{act['maneuver_type']}"
        )
        lines.append(f"- **补足参数块**：{', '.join(act['missing_parameter_blocks'])}")
        lines.append(f"- **具体采集方式**：{act['details']}")
        lines.append(f"- **预期指标改善**：{act['expected_metric_improvement']}")
        lines.append(f"- **安全约束**：{act['safety_constraints']}")
        lines.append("")
    md_path = output_dir / "segment_summary.md"
    md_path.write_text("\n".join(lines))
    return md_path


def screen_segments(
    inputs: list[Path],
    output_dir: Path,
    cfg: SegmentScreeningConfig = SegmentScreeningConfig(),
    *,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Screen multiple segments, accumulate Hessians, plot diagnostics, emit advice."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    R_LI_0 = (
        _project_so3(cfg.initial_R_LI)
        if cfg.initial_R_LI is not None
        else np.eye(3, dtype=np.float64)
    )
    R_IL_0 = R_LI_0.T

    with tempfile.TemporaryDirectory(prefix="l2i-screen-") as tmp_root:
        kind, items = _discover_inputs(inputs, Path(tmp_root))
        if not items:
            raise FileNotFoundError("No segments found in inputs")
        if kind == "canonical":
            canon_ids = _canonical_segment_ids(items)
            raw_segments = [
                _extract_segment_signals_from_canonical(item, segment_id=cid)
                for item, cid in zip(items, canon_ids)
            ]
        else:
            raw_segments = [
                _extract_segment_signals_cached(item, cfg, cache_dir) for item in items
            ]

        # Estimate global stationary gravity only from truly quiet intervals
        stat_gravs: list[np.ndarray] = []
        for raw in raw_segments:
            if raw.get("corrupt"):
                continue
            w = raw["imu_w"]
            a = raw["imu_a"]
            a_med = np.median(a, axis=0)
            stat_m = (np.linalg.norm(w, axis=1) <= cfg.max_static_omega_rad_s) & (
                np.linalg.norm(a - a_med, axis=1) <= 0.25
            )
            if int(np.sum(stat_m)) >= 50:
                stat_gravs.append(np.median(a[stat_m], axis=0))
        global_grav = np.median(np.vstack(stat_gravs), axis=0) if stat_gravs else None

        analyzed = [
            _analyze_single_segment(
                raw, cfg, global_static_gravity_imu=global_grav, R_IL_0=R_IL_0
            )
            for raw in raw_segments
        ]
        if cfg.recover_gap_windows:
            recovered: list[dict[str, Any]] = []
            for raw, seg in zip(raw_segments, analyzed):
                if seg.get("classification") != "REJECT_GAP":
                    continue
                for wi, gw in enumerate(seg.get("gap_recoverable_windows", [])):
                    if float(gw["duration_s"]) < cfg.min_recovered_gap_window_s:
                        continue
                    t0_s = float(gw["start_ns"]) * 1e-9
                    t1_s = float(gw["end_ns"]) * 1e-9
                    imask = (raw["imu_t"] >= t0_s) & (raw["imu_t"] <= t1_s)
                    if int(np.sum(imask)) < 100:
                        continue
                    sub_raw = dict(raw)
                    sub_raw["segment_id"] = f"{raw['segment_id']}_win{wi}"
                    sub_raw["imu_t"] = raw["imu_t"][imask]
                    sub_raw["imu_w"] = raw["imu_w"][imask]
                    sub_raw["imu_a"] = raw["imu_a"][imask]
                    if raw.get("pose_arr") is not None:
                        pm = (raw["pose_arr"][:, 0] >= t0_s - 0.1) & (
                            raw["pose_arr"][:, 0] <= t1_s + 0.1
                        )
                        sub_raw["pose_arr"] = (
                            raw["pose_arr"][pm] if int(np.sum(pm)) >= 5 else None
                        )
                    sub_seg = _analyze_single_segment(
                        sub_raw,
                        cfg,
                        global_static_gravity_imu=global_grav,
                        R_IL_0=R_IL_0,
                    )
                    if sub_seg.get("usable_for_calibration"):
                        sub_seg["parent_segment_id"] = raw["segment_id"]
                        sub_seg["time_window_s"] = [t0_s, t1_s]
                        sub_seg["reason_zh"] = (
                            f"从断流段 {raw['segment_id']} 切分恢复的连续窗口 "
                            f"({gw['duration_s']:.1f}s)；" + sub_seg["reason_zh"]
                        )
                        recovered.append(sub_seg)
            analyzed.extend(recovered)

    # Sort chronologically by start time
    analyzed.sort(key=lambda s: float(s.get("t_start_s", 0.0)))
    usable = [s for s in analyzed if s["usable_for_calibration"]]
    usable_dynamic = [
        s
        for s in usable
        if s["classification"] in {"TURN_BIDIR", "TURN_ASYM", "STRAIGHT_ACCEL"}
    ]

    # Greedy / complementary incremental progression at the SAME linearization point
    progression: list[dict[str, Any]] = []
    if usable:
        remaining = list(usable)
        chosen: list[dict[str, Any]] = []
        prev_logdet = None
        while remaining:
            best_seg = None
            best_score = -float("inf")
            best_obs = None
            for cand in remaining:
                obs_cand = _evaluate_subset_observability(chosen + [cand], cfg)
                score = obs_cand["joint_logdet_information"]
                if score > best_score:
                    best_score = score
                    best_seg = cand
                    best_obs = obs_cand
            assert best_seg is not None and best_obs is not None
            chosen.append(best_seg)
            remaining.remove(best_seg)
            delta_I = (
                float(best_score - prev_logdet)
                if prev_logdet is not None
                else float(best_score)
            )
            prev_logdet = best_score
            sid_short = best_seg["segment_id"][-8:]
            cls_short = best_seg["classification"][:6]
            progression.append(
                {
                    "step": len(chosen),
                    "added_segment": best_seg["segment_id"],
                    "added_class": best_seg["classification"],
                    "step_label": f"+{sid_short}\n({cls_short})",
                    "joint_logdet_information": round(best_score, 4),
                    "marginal_delta_I": round(delta_I, 4),
                    "xy_normalized_min_eig": best_obs["parameter_blocks"][
                        "translation_xy"
                    ]["normalized_min_eig"],
                    "yaw_normalized_min_eig": best_obs["parameter_blocks"]["yaw"][
                        "normalized_min_eig"
                    ],
                }
            )

    tot_obs = _evaluate_subset_observability(usable, cfg)
    recommendations = _build_recollection_advice(analyzed, tot_obs, cfg)
    plots = _render_segment_diagnostic_plots(analyzed, progression, tot_obs, output_dir)

    # Strip internal numpy buffers before YAML serialization
    serializable_segments = [
        {k: v for k, v in seg.items() if not k.startswith("_")} for seg in analyzed
    ]
    report = {
        "schema_version": 1,
        "module": "lidar2imu_segment_diagnostics",
        "segment_count": len(analyzed),
        "usable_segment_count": len(usable),
        "usable_dynamic_segment_count": len(usable_dynamic),
        "selected_segments": [s["segment_id"] for s in usable],
        "static_anchor_segments": [
            s["segment_id"] for s in usable if s["classification"] == "STATIC_ANCHOR"
        ],
        "rejected_segments": [
            {
                "segment_id": s["segment_id"],
                "classification": s["classification"],
                "reasons": s["reasons"],
                "gap_recoverable_windows": s.get("gap_recoverable_windows", []),
            }
            for s in analyzed
            if not s["usable_for_calibration"]
        ],
        "segments": serializable_segments,
        "incremental_progression": progression,
        "combined_observability": tot_obs,
        "recommendations": recommendations,
        "plots": plots,
    }
    (output_dir / "segment_report.yaml").write_text(
        yaml.safe_dump(report, sort_keys=False)
    )
    (output_dir / "recommendations.yaml").write_text(
        yaml.safe_dump(recommendations, sort_keys=False)
    )
    summary_md = _write_segment_summary_md(report, output_dir)
    html_path = _write_segment_html_report(report, output_dir)
    report["summary_markdown"] = str(summary_md.resolve())
    report["html_report"] = str(html_path.resolve())
    return report
