"""Standalone `imu2baselink` calibration, verification, and flat TF compiler.

Calibrates and validates the semantic `base_link` (RFU: +X right, +Y forward,
+Z up; vehicle geometric center projected to ground Z=0) relative to `imu_link`
using already-calibrated `L2L` and `L2I` edges, a static ground plane, measured
`h_imu_ground`, and straight-segment motion / GNSS heading cross-checks.

Outputs (strictly flat acyclic `base_link` TF tree):
- `extrinsics/base_link_imu_extrinsics.yaml`
- `extrinsics/base_link_<lidar>_extrinsics.yaml`
- `extrinsics/base_link_<camera>_extrinsics.yaml` (optional chained L2C)
- `imu2base_report.yaml`, `imu2base_summary.md`, `diagnostics/imu2base_review.png`
"""

from __future__ import annotations

import hashlib
import html
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

from lidar2imu.evaluation.dual_sensor_diagnostics import _fit_ground_plane_ransac
from lidar2imu.evaluation.segment_diagnostics import (
    _FLAT_PC_TYPES,
    _discover_inputs,
    _render_html_document,
    _render_html_table,
    parse_flatbuffer_pointcloud,
)
from lidar2lidar.extrinsic_io import (
    extrinsics_filename,
    load_extrinsics_file,
    save_extrinsics_yaml,
)
from lidar2lidar.record_adapter import Record
from lidar2lidar.record_utils import imu_payload


@dataclass(frozen=True)
class Imu2BaseConfig:
    imu_height_m: float
    imu_frame: str = "imu"
    base_frame: str = "base_link"
    yaw_source: str = "auto"  # auto | motion | rectangle | imu
    ground_normal_imu: tuple[float, float, float] | None = None
    ground_offset_d: float | None = None
    gravity_normal_imu: tuple[float, float, float] | None = None
    leveling_source: str = "ground"  # ground | gravity | auto
    l2l_rigid_chain: bool = False
    refine_gravity_tilt: bool = False
    gravity_tilt_pairs: tuple[tuple[Any, Any], ...] | None = None
    static_pcd_path: Path | None = None
    sensor_pcds: dict[str, Path] | None = None
    l2l_dir: Path | None = None
    l2c_yamls: tuple[Path, ...] = ()
    cache_dir_a: Path | None = None
    cache_dir_b: Path | None = None
    heading_cache_dir: Path | None = None
    lidar_a_frame: str = "left_front"
    lidar_b_frame: str = "right_back"
    heading_topic: str = "/apollo/sensor/gnss/heading"
    gnss_odom_topic: str = "/apollo/sensor/gnss/odometry"
    pose_topic: str = "/apollo/localization/pose"
    imu_topic: str = "/apollo/sensor/gnss/corrected_imu"
    base_xy_override_m: tuple[float, float] | None = None


def _wrap_deg(angle_deg: np.ndarray | float) -> np.ndarray | float:
    return (angle_deg + 180.0) % 360.0 - 180.0


def _load_binary_pcd_xyz(pcd_path: Path) -> np.ndarray:
    xyz, _ = _load_binary_pcd_xyz_rgb(pcd_path)
    return xyz


def _load_binary_pcd_xyz_rgb(pcd_path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    raw = pcd_path.read_bytes()
    marker = b"DATA binary\n"
    idx = raw.find(marker)
    if idx < 0:
        raise ValueError(f"Only binary PCD files are supported: {pcd_path}")
    header = raw[:idx].decode("ascii", errors="ignore").splitlines()
    n_pts = 0
    fields: list[str] = []
    sizes: list[int] = []
    for line in header:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "POINTS":
            n_pts = int(parts[1])
        elif parts[0] == "FIELDS":
            fields = parts[1:]
        elif parts[0] == "SIZE":
            sizes = [int(v) for v in parts[1:]]
    if n_pts <= 0:
        return np.zeros((0, 3), dtype=np.float64), None
    body = raw[idx + len(marker) :]
    if sizes and any(sz != 4 for sz in sizes):
        raise ValueError(f"Only 4-byte binary PCD fields are supported: {pcd_path}")
    stride = len(fields) if fields else (len(body) // (n_pts * 4))
    if stride < 3 or len(body) < n_pts * stride * 4:
        raise ValueError(f"Malformed binary PCD payload size: {pcd_path}")
    body_trim = body[: n_pts * stride * 4]
    xyz = (
        np.frombuffer(body_trim, dtype=np.float32)
        .reshape(n_pts, stride)[:, :3]
        .astype(np.float64)
    )
    rgb = None
    if "rgb" in fields:
        rgb_col = fields.index("rgb")
        if rgb_col < stride:
            rgb = (
                np.frombuffer(body_trim, dtype=np.uint32)
                .reshape(n_pts, stride)[:, rgb_col]
                .copy()
            )
    return xyz, rgb


def _write_binary_pcd_xyz_rgb(
    xyz: np.ndarray, rgb: np.ndarray | None, out_path: Path
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_pts = len(xyz)
    if rgb is None:
        rgb = np.full(n_pts, 0x00C8C8C8, dtype=np.uint32)
    buf = np.empty(
        n_pts, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")]
    )
    buf["x"] = xyz[:, 0].astype(np.float32)
    buf["y"] = xyz[:, 1].astype(np.float32)
    buf["z"] = xyz[:, 2].astype(np.float32)
    buf["rgb"] = rgb.astype(np.uint32)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\n"
        f"WIDTH {n_pts}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n_pts}\nDATA binary\n"
    )
    out_path.write_bytes(header.encode("ascii") + buf.tobytes())
    return out_path


def _parse_protodesc_fields(raw: bytes) -> list[tuple[int, bytes]]:
    out: list[tuple[int, bytes]] = []
    i, n = 0, len(raw)
    while i < n:
        tag = 0
        shift = 0
        while True:
            b = raw[i]
            i += 1
            tag |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        field_num, wire_type = tag >> 3, tag & 7
        if wire_type != 2:
            break
        ln = 0
        shift = 0
        while True:
            b = raw[i]
            i += 1
            ln |= (b & 0x7F) << shift
            if not (b & 0x80):
                break
            shift += 7
        out.append((field_num, raw[i : i + ln]))
        i += ln
    return out


def _build_embedded_message_class(proto_desc_bytes: bytes, full_type: str):
    """Build a protobuf message class from Apollo record embedded protodesc."""
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    pool = descriptor_pool.DescriptorPool()
    added: set[str] = set()

    def _add(pd_bytes: bytes) -> None:
        fields = _parse_protodesc_fields(pd_bytes)
        for fn, chunk in fields:
            if fn == 2:
                _add(chunk)
        for fn, chunk in fields:
            if fn == 1:
                fdp = descriptor_pb2.FileDescriptorProto()
                fdp.ParseFromString(chunk)
                if fdp.name not in added:
                    added.add(fdp.name)
                    pool.Add(fdp)

    _add(proto_desc_bytes)
    desc = pool.FindMessageTypeByName(full_type)
    try:
        return message_factory.GetMessageClass(desc)
    except AttributeError:
        return message_factory.MessageFactory(pool).GetPrototype(desc)


def fit_ground_plane_from_pcd(pcd_path: Path) -> tuple[np.ndarray, float]:
    xyz = _load_binary_pcd_xyz(pcd_path)
    if len(xyz) < 60:
        raise ValueError(f"Insufficient points in static PCD: {pcd_path}")
    z_hint = float(np.percentile(xyz[:, 2], 12))
    n_g, d_g, _ = _fit_ground_plane_ransac(xyz, z_hint=z_hint)
    if n_g[2] < 0.0:
        n_g, d_g = -n_g, -d_g
    return n_g / max(1e-9, float(np.linalg.norm(n_g))), float(d_g)


def _rectangle_long_axis_in_imu(
    corners_in_imu: dict[str, np.ndarray],
) -> tuple[np.ndarray | None, dict[str, Any]]:
    if {"left_front", "left_back", "right_front", "right_back"}.issubset(
        corners_in_imu
    ):
        v_l = corners_in_imu["left_front"][:3, 3] - corners_in_imu["left_back"][:3, 3]
        v_r = corners_in_imu["right_front"][:3, 3] - corners_in_imu["right_back"][:3, 3]
        y_raw = 0.5 * (
            v_l / max(1e-9, float(np.linalg.norm(v_l)))
            + v_r / max(1e-9, float(np.linalg.norm(v_r)))
        )
        y_raw /= max(1e-9, float(np.linalg.norm(y_raw)))
        yaw_deg = math.degrees(math.atan2(-float(y_raw[0]), float(y_raw[1])))
        return y_raw, {
            "has_four_corners": True,
            "rect_yaw_in_imu_deg": round(yaw_deg, 3),
            "left_length_m": round(float(np.linalg.norm(v_l)), 4),
            "right_length_m": round(float(np.linalg.norm(v_r)), 4),
        }
    return None, {"has_four_corners": False}


def compute_dual_lidar_straight_motion_yaw(
    cache_dir_a: Path,
    cache_dir_b: Path,
    T_I_A: np.ndarray,
    T_I_B: np.ndarray,
    *,
    T_A_B: np.ndarray | None = None,
    y_rect_in_imu: np.ndarray | None = None,
    max_abs_wz_rad_s: float = 0.010,
    min_speed_mps: float = 1.2,
) -> dict[str, Any]:
    """Estimate straight-line travel yaw using dual-LiDAR center velocity.

    Averages `0.5 * (v_A + v_B_in_A)` to cancel opposite `±(L/2) * omega_z`
    lateral velocities on long four-wheel counter-steering vehicles.
    """

    def _load(cdir: Path) -> list[dict[str, np.ndarray]]:
        out: list[dict[str, np.ndarray]] = []
        for p in sorted(cdir.glob("seg_*.npz")):
            with np.load(p, allow_pickle=False) as z:
                req = {"lid_t", "lid_R", "lid_p", "imu_t", "imu_w"}
                if req.issubset(z.files) and len(z["lid_t"]) >= 30:
                    out.append({k: np.asarray(z[k], dtype=np.float64) for k in req})
        out.sort(key=lambda d: float(d["lid_t"][0]))
        return out

    ca, cb = _load(cache_dir_a), _load(cache_dir_b)
    matched: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = []
    used_b: set[int] = set()
    for da in ca:
        ta0 = float(da["lid_t"][0])
        best_j, best_dt = -1, 0.5
        for j, db in enumerate(cb):
            if j in used_b:
                continue
            dt0 = abs(ta0 - float(db["lid_t"][0]))
            if dt0 <= best_dt:
                best_dt, best_j = dt0, j
        if best_j >= 0:
            used_b.add(best_j)
            matched.append((da, cb[best_j]))
    if not matched:
        return {"available": False, "reason": "no_matched_cached_segments"}

    R_AB = T_A_B[:3, :3] if T_A_B is not None else (T_I_A[:3, :3].T @ T_I_B[:3, :3])
    R_IA = T_I_A[:3, :3]
    rect_ang_a = None
    if y_rect_in_imu is not None:
        y_rect_a = R_IA.T @ y_rect_in_imu
        rect_ang_a = math.degrees(math.atan2(float(y_rect_a[1]), float(y_rect_a[0])))

    motion_in_imu_vals: list[float] = []
    motion_vs_rect_vals: list[float] = []
    per_seg: list[dict[str, Any]] = []

    for da, db in matched:
        dta = np.maximum(np.diff(da["lid_t"]), 1e-3)
        dpa = np.einsum("nji,nj->ni", da["lid_R"][:-1], np.diff(da["lid_p"], axis=0))
        va = dpa / dta[:, None]
        t_mid_a = 0.5 * (da["lid_t"][:-1] + da["lid_t"][1:])

        dtb = np.maximum(np.diff(db["lid_t"]), 1e-3)
        dpb = np.einsum("nji,nj->ni", db["lid_R"][:-1], np.diff(db["lid_p"], axis=0))
        vb_in_a = (dpb / dtb[:, None]) @ R_AB.T
        t_mid_b = 0.5 * (db["lid_t"][:-1] + db["lid_t"][1:])

        idx_b = np.searchsorted(t_mid_b, t_mid_a).clip(0, len(t_mid_b) - 1)
        idx_l = np.clip(idx_b - 1, 0, len(t_mid_b) - 1)
        pick = np.where(
            np.abs(t_mid_b[idx_l] - t_mid_a) <= np.abs(t_mid_b[idx_b] - t_mid_a),
            idx_l,
            idx_b,
        )
        t_ok = np.abs(t_mid_b[pick] - t_mid_a) <= 0.08
        if int(np.sum(t_ok)) < 15:
            continue
        t_sync = t_mid_a[t_ok]
        vb_sync = np.column_stack(
            [np.interp(t_sync, t_mid_b, vb_in_a[:, ax]) for ax in range(3)]
        )
        vc_a = 0.5 * (va[t_ok] + vb_sync)
        vc_i = vc_a @ R_IA.T
        spd = np.hypot(vc_i[:, 0], vc_i[:, 1])
        wz = np.interp(t_sync, da["imu_t"], da["imu_w"][:, 2])
        mask = (np.abs(wz) < max_abs_wz_rad_s) & (spd > min_speed_mps)
        if int(np.sum(mask)) < 15:
            continue

        key = int(round(float(da["lid_t"][0])))
        ang_i = np.degrees(np.arctan2(-vc_i[mask, 0], vc_i[mask, 1]))
        fwd_m = np.abs(ang_i) < 25.0
        rev_m = np.abs(ang_i) > 155.0
        seg_row: dict[str, Any] = {"t0_s": key}
        if int(np.sum(fwd_m)) >= 15:
            vf = ang_i[fwd_m]
            motion_in_imu_vals.extend(vf.tolist())
            seg_row["fwd_motion_in_imu_deg"] = round(float(np.median(vf)), 3)
            seg_row["fwd_n"] = int(np.sum(fwd_m))
        if int(np.sum(rev_m)) >= 15:
            vr = _wrap_deg(ang_i[rev_m] - 180.0)
            motion_in_imu_vals.extend(vr.tolist())
            seg_row["rev_motion_in_imu_deg"] = round(float(np.median(vr)), 3)
            seg_row["rev_n"] = int(np.sum(rev_m))
        if rect_ang_a is not None:
            ang_a = np.degrees(np.arctan2(vc_a[mask, 1], vc_a[mask, 0]))
            diff_r = _wrap_deg(ang_a - rect_ang_a)
            mf_r = np.abs(diff_r) < 25.0
            mr_r = np.abs(diff_r) > 155.0
            if int(np.sum(mf_r)) >= 15:
                motion_vs_rect_vals.extend(diff_r[mf_r].tolist())
            if int(np.sum(mr_r)) >= 15:
                motion_vs_rect_vals.extend(_wrap_deg(diff_r[mr_r] - 180.0).tolist())
            if mf_r.any() or mr_r.any():
                vals = np.concatenate([diff_r[mf_r], _wrap_deg(diff_r[mr_r] - 180.0)])
                seg_row["motion_minus_rect_deg"] = round(float(np.median(vals)), 3)
        per_seg.append(seg_row)

    if not motion_in_imu_vals:
        return {"available": False, "reason": "no_straight_frames"}

    m_arr = np.asarray(motion_in_imu_vals, dtype=np.float64)
    out: dict[str, Any] = {
        "available": True,
        "sample_count": int(len(m_arr)),
        "motion_yaw_in_imu_deg": round(float(np.median(m_arr)), 3),
        "motion_yaw_iqr_deg": round(
            float(np.percentile(m_arr, 75) - np.percentile(m_arr, 25)), 3
        ),
        "per_segment": per_seg,
    }
    if motion_vs_rect_vals:
        r_arr = np.asarray(motion_vs_rect_vals, dtype=np.float64)
        out["motion_minus_rect_imu_free_deg"] = round(float(np.median(r_arr)), 3)
        out["motion_minus_rect_iqr_deg"] = round(
            float(np.percentile(r_arr, 75) - np.percentile(r_arr, 25)), 3
        )
    return out


def _heading_cache_path(
    cache_dir: Path, inputs: list[Path], cfg: Imu2BaseConfig
) -> Path:
    parts = [str(Path(p).resolve()) for p in inputs]
    parts.extend(
        [cfg.heading_topic, cfg.gnss_odom_topic, cfg.pose_topic, cfg.imu_topic]
    )
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:20]
    return cache_dir / f"imu2base_heading_{digest}.yaml"


def evaluate_gnss_heading_and_motion(
    inputs: list[Path],
    cfg: Imu2BaseConfig,
    *,
    max_abs_wz_rad_s: float = 0.010,
    min_speed_mps: float = 1.3,
    max_heading_std_deg: float = 0.3,
) -> dict[str, Any]:
    """Audit `/apollo/sensor/gnss/heading` vs odometry, pose, and straight COG."""
    cache_path: Path | None = None
    if cfg.heading_cache_dir is not None:
        cfg.heading_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = _heading_cache_path(cfg.heading_cache_dir, inputs, cfg)
        if cache_path.is_file():
            cached = yaml.safe_load(cache_path.read_text())
            if isinstance(cached, dict) and cached.get("available") is not None:
                return cached

    with tempfile.TemporaryDirectory(prefix="whl_imu2base_") as tmp:
        kind, scenes = _discover_inputs(inputs, Path(tmp))
        if kind != "record" or not scenes:
            return {"available": False, "reason": "no_record_inputs"}

        fwd_hc: list[float] = []
        rev_hc: list[float] = []
        hdg_gps_y: list[float] = []
        pose_gps_y: list[float] = []
        static_acc: list[np.ndarray] = []

        for scene in scenes:
            ht, hv, hs, hpt = [], [], [], []
            gt, gv, gq = [], [], []
            pt, ph = [], []
            it, iw, ia = [], [], []
            cls_cache: dict[str, Any] = {}
            wanted = [
                cfg.heading_topic,
                cfg.gnss_odom_topic,
                cfg.pose_topic,
                cfg.imu_topic,
            ]
            for rf in scene["record_files"]:
                with Record(str(rf)) as rec:
                    for tp in (cfg.heading_topic, cfg.gnss_odom_topic):
                        if tp not in cls_cache:
                            pd = rec.get_protodesc(tp)
                            mt = rec.get_messagetype(tp)
                            if pd and mt:
                                cls_cache[tp] = _build_embedded_message_class(pd, mt)
                    raw_reader = getattr(getattr(rec, "_impl", None), "_reader", None)
                    wanted_set = set(wanted)
                    if raw_reader is not None and hasattr(raw_reader, "read_messages"):
                        it_msg = (
                            (str(rm.topic), rm.message, int(rm.timestamp))
                            for rm in raw_reader.read_messages(0, 18446744073709551615)
                            if str(rm.topic) in wanted_set
                        )
                    else:
                        it_msg = rec.read_messages(topics=wanted)
                    for tp, payload, t_ns in it_msg:
                        ts_rec = t_ns * 1e-9
                        if tp in cls_cache and isinstance(
                            payload, (bytes, bytearray, memoryview)
                        ):
                            msg = cls_cache[tp]()
                            msg.ParseFromString(bytes(payload))
                            hdr_s = (
                                float(msg.header.timestamp_sec)
                                if msg.HasField("header")
                                and msg.header.timestamp_sec > 0
                                else ts_rec
                            )
                            if tp == cfg.heading_topic:
                                ht.append(hdr_s)
                                hv.append(float(msg.heading))
                                hs.append(float(msg.heading_std_dev))
                                hpt.append(int(msg.position_type))
                            else:
                                loc = msg.localization
                                gt.append(hdr_s)
                                gv.append(
                                    [loc.linear_velocity.x, loc.linear_velocity.y]
                                )
                                gq.append(
                                    [
                                        loc.orientation.qx,
                                        loc.orientation.qy,
                                        loc.orientation.qz,
                                        loc.orientation.qw,
                                    ]
                                )
                        else:
                            msg = (
                                rec.decode_message(tp, payload)
                                if isinstance(payload, bytes)
                                else payload
                            )
                            if msg is None or isinstance(msg, bytes):
                                continue
                            hdr_s = float(
                                getattr(
                                    getattr(msg, "header", None), "timestamp_sec", 0.0
                                )
                                or ts_rec
                            )
                            if tp == cfg.pose_topic:
                                pt.append(hdr_s)
                                ph.append(float(msg.pose.heading))
                            elif tp == cfg.imu_topic:
                                p = imu_payload(msg)
                                it.append(hdr_s)
                                iw.append(float(p.angular_velocity.z))
                                ia.append(
                                    [
                                        p.linear_acceleration.x,
                                        p.linear_acceleration.y,
                                        p.linear_acceleration.z,
                                    ]
                                )

            if it and ia:
                iw_a = np.asarray(iw, dtype=np.float64)
                ia_a = np.asarray(ia, dtype=np.float64)
                qm = np.abs(iw_a) < 0.005
                if len(gt) > 10 and int(np.sum(qm)) > 30:
                    ig_s = np.argsort(gt)
                    gv_s = np.asarray(gv)[ig_s]
                    spd_i = np.interp(
                        np.asarray(it),
                        np.asarray(gt)[ig_s],
                        np.hypot(gv_s[:, 0], gv_s[:, 1]),
                    )
                    qm &= spd_i < 0.08
                if int(np.sum(qm)) >= 30:
                    static_acc.append(ia_a[qm])

            if len(ht) < 20 or len(gt) < 20 or len(it) < 20:
                continue
            ht_a, hv_a, hs_a, hpt_a = map(np.asarray, (ht, hv, hs, hpt))
            gt_a, gv_a, gq_a = map(np.asarray, (gt, gv, gq))
            it_a, iw_a = map(np.asarray, (it, iw))
            ih, ig, ii = np.argsort(ht_a), np.argsort(gt_a), np.argsort(it_a)
            ht_a, hv_a, hs_a, hpt_a = ht_a[ih], hv_a[ih], hs_a[ih], hpt_a[ih]
            gt_a, gv_a, gq_a = gt_a[ig], gv_a[ig], gq_a[ig]
            it_a, iw_a = it_a[ii], iw_a[ii]

            h_enu = 90.0 - np.interp(
                gt_a, ht_a, np.degrees(np.unwrap(np.radians(hv_a)))
            )
            h_sd = np.interp(gt_a, ht_a, hs_a)
            h_pos = hpt_a[np.searchsorted(ht_a, gt_a).clip(0, len(hpt_a) - 1)]
            Rm_g = Rot.from_quat(gq_a).as_matrix()
            gps_y = np.degrees(np.arctan2(Rm_g[:, 1, 1], Rm_g[:, 0, 1]))
            wz = np.interp(gt_a, it_a, iw_a)
            spd = np.hypot(gv_a[:, 0], gv_a[:, 1])
            mask = (
                (np.abs(wz) < max_abs_wz_rad_s)
                & (spd > min_speed_mps)
                & (h_sd < max_heading_std_deg)
                & (h_pos == 56)
            )
            if int(np.sum(mask)) < 20:
                continue
            hdg_gps_y.extend(_wrap_deg(h_enu[mask] - gps_y[mask]).tolist())
            if len(pt) >= 20:
                pt_a, ph_a = np.asarray(pt), np.asarray(ph)
                ip = np.argsort(pt_a)
                ph_i = np.degrees(np.interp(gt_a[mask], pt_a[ip], np.unwrap(ph_a[ip])))
                pose_gps_y.extend(_wrap_deg(ph_i - gps_y[mask]).tolist())
            cog = np.degrees(np.arctan2(gv_a[mask, 1], gv_a[mask, 0]))
            d_hc = _wrap_deg(h_enu[mask] - cog)
            mf = np.abs(d_hc) < 15.0
            mr = np.abs(d_hc) > 165.0
            if np.any(mf):
                fwd_hc.extend(d_hc[mf].tolist())
            if np.any(mr):
                rev_hc.extend(_wrap_deg(d_hc[mr] - 180.0).tolist())

    res: dict[str, Any] = {"available": bool(fwd_hc or rev_hc)}
    if hdg_gps_y:
        a = np.asarray(hdg_gps_y)
        res["heading_minus_gps_odom_deg"] = round(float(np.median(a)), 4)
    if pose_gps_y:
        a = np.asarray(pose_gps_y)
        res["pose_heading_minus_gps_odom_deg"] = round(float(np.median(a)), 4)
    if fwd_hc:
        a = np.asarray(fwd_hc)
        res["fwd_heading_minus_cog_deg"] = round(float(np.median(a)), 3)
        res["fwd_heading_minus_cog_iqr_deg"] = round(
            float(np.percentile(a, 75) - np.percentile(a, 25)), 3
        )
        res["fwd_samples"] = int(len(a))
    if rev_hc:
        a = np.asarray(rev_hc)
        res["rev_heading_minus_cog_deg"] = round(float(np.median(a)), 3)
        res["rev_heading_minus_cog_iqr_deg"] = round(
            float(np.percentile(a, 75) - np.percentile(a, 25)), 3
        )
        res["rev_samples"] = int(len(a))
    if static_acc:
        a0 = np.median(np.vstack(static_acc), axis=0)
        f_hat = a0 / max(1e-9, float(np.linalg.norm(a0)))
        res["static_gravity_in_imu"] = [round(float(v), 5) for v in f_hat]

    if cache_path is not None:
        cache_path.write_text(yaml.safe_dump(res, sort_keys=False))
    return res


def _evaluate_imu2base_gates(
    *,
    ground_vs_grav_deg: float | None,
    z_spread_cm: float,
    motion_info: dict[str, Any],
    heading_audit: dict[str, Any],
    rig_width_diff_cm: float | None = None,
    l2i_vs_l2l_xy_cm: float | None = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    def _gate_val(
        val: float | None, pass_thr: float, review_thr: float, note: str
    ) -> dict[str, Any]:
        if val is None:
            return {"status": "SKIPPED", "value": None, "note": note}
        av = abs(float(val))
        status = (
            "PASS" if av <= pass_thr else ("REVIEW" if av <= review_thr else "WARN")
        )
        return {
            "status": status,
            "value": round(float(val), 4),
            "pass_thr": pass_thr,
            "review_thr": review_thr,
            "note": note,
        }

    hdg_worst: float | None = None
    if heading_audit.get("available"):
        cands = [
            abs(float(heading_audit[k]))
            for k in ("fwd_heading_minus_cog_deg", "rev_heading_minus_cog_deg")
            if k in heading_audit
        ]
        if cands:
            hdg_worst = max(cands)

    rect_motion = motion_info.get("motion_minus_rect_imu_free_deg")
    gates = {
        "ground_vs_gravity_deg": _gate_val(
            ground_vs_grav_deg,
            0.5,
            1.0,
            "Static ground normal vs gravity consistency",
        ),
        "lidar_z_coplanarity_cm": _gate_val(
            z_spread_cm,
            3.0,
            5.0,
            "Corner LiDAR height spread in base_link",
        ),
        "gnss_heading_vs_cog_deg": _gate_val(
            hdg_worst,
            0.3,
            0.6,
            "Max |heading - COG| across FWD/REV RTK-fixed straight windows",
        ),
        "rect_vs_motion_deg": _gate_val(
            rect_motion,
            0.3,
            1.0,
            "IMU-free straight motion vs 4-corner rectangle (bracket skew / crab)",
        ),
        "rig_width_diff_cm": _gate_val(
            rig_width_diff_cm,
            2.0,
            4.0,
            "4-corner rear-minus-front width difference in base_link XY",
        ),
        "l2i_vs_l2l_xy_cm": _gate_val(
            l2i_vs_l2l_xy_cm,
            3.0,
            5.0,
            "Cross-system XY residual between T_I_B and T_I_A @ T_A_B (L2L)",
        ),
    }
    statuses = [g["status"] for g in gates.values() if g["status"] != "SKIPPED"]
    if "WARN" in statuses:
        verdict = "needs_attention"
    elif "REVIEW" in statuses or not statuses:
        verdict = "review_required"
    else:
        verdict = "accepted"
    return gates, verdict


def _render_base_link_static_cloud_bev(
    *,
    static_pcd_path: Path,
    T_B_I: np.ndarray,
    shift_vec: np.ndarray,
    base_lidars: dict[str, np.ndarray],
    yaw_source: str,
    output_dir: Path,
) -> tuple[str | None, str | None, dict[str, float]]:
    """Transform static dual PCD to `base_link`, save PCD, and plot BEV + Z=0."""
    xyz_raw, rgb = _load_binary_pcd_xyz_rgb(static_pcd_path)
    if len(xyz_raw) < 60:
        return None, None, {}
    xyz_b = (xyz_raw + shift_vec) @ T_B_I[:3, :3].T + T_B_I[:3, 3]
    pcd_out = output_dir / "diagnostics" / "pointclouds" / "static_base_link.pcd"
    _write_binary_pcd_xyz_rgb(xyz_b, rgb, pcd_out)

    g_mask = (np.abs(xyz_b[:, 2]) < 0.25) & (np.hypot(xyz_b[:, 0], xyz_b[:, 1]) <= 22.0)
    g_z_cm = (
        xyz_b[g_mask, 2] * 100.0 if int(np.sum(g_mask)) >= 50 else xyz_b[:, 2] * 100.0
    )
    z_med_cm = float(np.median(g_z_cm))
    z_std_cm = float(np.std(g_z_cm))
    stats = {
        "ground_z_median_cm": round(z_med_cm, 2),
        "ground_z_std_cm": round(z_std_cm, 2),
    }

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None, str(pcd_out.resolve()), stats

    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax_bev, ax_z) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=150)

    if rgb is not None:
        r = ((rgb >> 16) & 0xFF) / 255.0
        g = ((rgb >> 8) & 0xFF) / 255.0
        b = (rgb & 0xFF) / 255.0
        cols = np.column_stack([r, g, b])
    else:
        cols = "#1b9e77"

    keep = (np.abs(xyz_b[:, 0]) <= 22.0) & (np.abs(xyz_b[:, 1]) <= 22.0)
    pts_p = xyz_b[keep][::3]
    col_p = cols[keep][::3] if isinstance(cols, np.ndarray) else cols
    ax_bev.scatter(pts_p[:, 0], pts_p[:, 1], s=1.4, c=col_p, alpha=0.55)

    if len(base_lidars) >= 3:
        cpts = np.array(
            [[float(T[0, 3]), float(T[1, 3])] for T in base_lidars.values()]
        )
        ctr = cpts.mean(axis=0)
        ord_i = np.argsort(np.arctan2(cpts[:, 1] - ctr[1], cpts[:, 0] - ctr[0]))
        poly = np.vstack([cpts[ord_i], cpts[ord_i[0]]])
        ax_bev.plot(
            poly[:, 0], poly[:, 1], "--", color="black", lw=1.6, label="Ego Rig"
        )
    ax_bev.scatter(
        [0.0], [0.0], c="black", marker="+", s=140, lw=2.0, label="base_link"
    )
    ax_bev.scatter(
        [float(T_B_I[0, 3])],
        [float(T_B_I[1, 3])],
        c="#d95f02",
        marker="*",
        s=150,
        zorder=6,
        label="IMU",
    )
    ax_bev.set_xlim(-22, 22)
    ax_bev.set_ylim(-22, 22)
    ax_bev.set_aspect("equal")
    ax_bev.set_title(f"Static Cloud in base_link (RFU, yaw={yaw_source})")
    ax_bev.set_xlabel("base_link +X Right (m)")
    ax_bev.set_ylabel("base_link +Y Forward (m)")
    ax_bev.legend(fontsize=8, loc="upper right")
    ax_bev.grid(True, alpha=0.3)

    ax_z.hist(g_z_cm, bins=40, density=True, color="#386cb0", alpha=0.72)
    ax_z.axvline(0.0, color="#d95f02", ls="--", lw=1.5, label="Z = 0 target")
    ax_z.axvline(z_med_cm, color="#1b9e77", lw=1.3, label=f"median={z_med_cm:+.2f} cm")
    ax_z.set_title(
        "base_link Ground Plane Z Check\n"
        f"(median={z_med_cm:+.2f} cm, σ={z_std_cm:.2f} cm)"
    )
    ax_z.set_xlabel("Point Z in base_link (cm)")
    ax_z.set_ylabel("Density")
    ax_z.legend(fontsize=8)
    ax_z.grid(True, alpha=0.3)

    fig.tight_layout()
    out_img = diag_dir / "imu2base_cloud_bev.png"
    fig.savefig(out_img)
    plt.close(fig)
    return str(out_img.resolve()), str(pcd_out.resolve()), stats


def _render_straight_odom_compare(
    *,
    record_inputs: list[Path],
    corners_I: dict[str, np.ndarray],
    T_B_I_motion: np.ndarray,
    T_B_I_rect: np.ndarray,
    lidar_a_frame: str,
    cfg: Imu2BaseConfig,
    output_dir: Path,
) -> tuple[str | None, dict[str, Any]]:
    """Compare `motion` vs `rectangle` yaw on a straight run in `odom` frame."""
    lidar_topic = f"/apollo/sensor/vanjeelidar/{lidar_a_frame}/PointCloud2"
    with tempfile.TemporaryDirectory(prefix="whl_odom_cmp_") as tmp:
        kind, scenes = _discover_inputs(record_inputs, Path(tmp))
        if kind != "record" or not scenes:
            return None, {"available": False}
        # Prefer known pure-straight segment (154157) or longest short-duration scene
        chosen = None
        for sc in scenes:
            if "154157" in sc["scene_id"]:
                chosen = sc
                break
        if chosen is None:
            for sc in scenes:
                if "153957" in sc["scene_id"] or "154127" in sc["scene_id"]:
                    chosen = sc
                    break
        if chosen is None:
            chosen = scenes[0]

        gt, gp, gq, gv = [], [], [], []
        scans: list[tuple[float, np.ndarray]] = []
        cls_odom = None
        for rf in chosen["record_files"]:
            with Record(str(rf)) as rec:
                if cls_odom is None:
                    pd = rec.get_protodesc(cfg.gnss_odom_topic)
                    mt = rec.get_messagetype(cfg.gnss_odom_topic)
                    if pd and mt:
                        cls_odom = _build_embedded_message_class(pd, mt)
                if cls_odom is None:
                    return None, {"available": False, "reason": "no_gnss_odom_desc"}
                raw_reader = getattr(getattr(rec, "_impl", None), "_reader", None)
                if raw_reader is not None and hasattr(raw_reader, "read_messages"):
                    it = (
                        (
                            str(rm.topic),
                            bytes(rm.message),
                            rec.get_messagetype(str(rm.topic)),
                            int(rm.timestamp),
                        )
                        for rm in raw_reader.read_messages(0, 18446744073709551615)
                        if str(rm.topic) in {cfg.gnss_odom_topic, lidar_topic}
                    )
                else:
                    it = rec.read_raw_messages(
                        topics=[cfg.gnss_odom_topic, lidar_topic]
                    )
                for tp, payload, mtype, t_ns in it:
                    if tp == cfg.gnss_odom_topic:
                        m = cls_odom()
                        m.ParseFromString(payload)
                        hdr_s = (
                            float(m.header.timestamp_sec)
                            if m.HasField("header") and m.header.timestamp_sec > 0
                            else t_ns * 1e-9
                        )
                        loc = m.localization
                        gt.append(hdr_s)
                        gp.append([loc.position.x, loc.position.y, loc.position.z])
                        gq.append(
                            [
                                loc.orientation.qx,
                                loc.orientation.qy,
                                loc.orientation.qz,
                                loc.orientation.qw,
                            ]
                        )
                        gv.append([loc.linear_velocity.x, loc.linear_velocity.y])
                    elif tp == lidar_topic:
                        if mtype in _FLAT_PC_TYPES and isinstance(payload, bytes):
                            info = parse_flatbuffer_pointcloud(
                                payload, with_points=True
                            )
                            recs = info["records"]
                            if recs is not None and len(recs) > 200:
                                step = max(1, len(recs) // 2500)
                                xyz = np.column_stack(
                                    [
                                        recs["x"][::step],
                                        recs["y"][::step],
                                        recs["z"][::step],
                                    ]
                                ).astype(np.float64)
                                ts = float(
                                    info["measurement_time_s"]
                                    or info["header_timestamp_s"]
                                    or t_ns * 1e-9
                                )
                                scans.append((ts, xyz))

    if len(gt) < 50 or len(scans) < 10 or lidar_a_frame not in corners_I:
        return None, {"available": False, "reason": "insufficient_straight_scans"}

    gt_a, gp_a, gq_a, gv_a = map(np.asarray, (gt, gp, gq, gv))
    ord_g = np.argsort(gt_a)
    gt_a, gp_a, gq_a, gv_a = gt_a[ord_g], gp_a[ord_g], gq_a[ord_g], gv_a[ord_g]
    gp0 = gp_a[0].copy()
    gp_a = gp_a - gp0
    from scipy.spatial.transform import Slerp

    spd = np.hypot(gv_a[:, 0], gv_a[:, 1])
    slerp_fn = Slerp(gt_a, Rot.from_quat(gq_a))

    # Keep moving straight scans separated cleanly in space/time
    selected: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    p_last = None
    t_min_g, t_max_g = float(gt_a[0]), float(gt_a[-1])
    for ts, xyz in scans:
        if ts < t_min_g or ts > t_max_g:
            continue
        if float(np.interp(ts, gt_a, spd)) < 1.2:
            continue
        p_now = np.array([np.interp(ts, gt_a, gp_a[:, ax]) for ax in range(3)])
        if p_last is not None and float(np.linalg.norm(p_now - p_last)) < 1.5:
            continue
        R_ob = slerp_fn([ts]).as_matrix()[0]
        selected.append((p_now, R_ob, xyz))
        p_last = p_now
        if len(selected) >= 18:
            break

    if len(selected) < 5:
        return None, {"available": False, "reason": "too_few_moving_scans"}

    T_I_L = corners_I[lidar_a_frame]

    def _project_and_measure(
        T_B_I: np.ndarray,
    ) -> tuple[np.ndarray, float | None, tuple]:
        T_B_L = T_B_I @ T_I_L
        chunks = []
        for p_ob, R_ob, xyz in selected:
            pb = xyz @ T_B_L[:3, :3].T + T_B_L[:3, 3]
            # Keep vertical structure points above ground
            pb = pb[
                (pb[:, 2] > 0.35)
                & (pb[:, 2] < 3.0)
                & (np.hypot(pb[:, 0], pb[:, 1]) < 22.0)
            ]
            if len(pb):
                chunks.append(pb @ R_ob.T + p_ob)
        if not chunks:
            return np.zeros((0, 3), dtype=np.float64), None, (0.0, 0.0)
        cloud = np.vstack(chunks)
        # Estimate dominant linear facade normal in XY via PCA on densest local patch
        xy = cloud[:, :2]
        gx = np.floor(xy[:, 0] / 4.0).astype(np.int32)
        gy = np.floor(xy[:, 1] / 4.0).astype(np.int32)
        cell_keys = gx.astype(np.int64) * 100003 + gy.astype(np.int64)
        uniq, cnts = np.unique(cell_keys, return_counts=True)
        best_sigma = None
        crop_ctr = (float(np.median(xy[:, 0])), float(np.median(xy[:, 1])))
        for k in uniq[np.argsort(cnts)[::-1][:10]]:
            pts_c = xy[cell_keys == k]
            if len(pts_c) < 80:
                continue
            c = pts_c.mean(axis=0)
            _, sv, vt = np.linalg.svd(pts_c - c, full_matrices=False)
            # Skip L-corners / blobs so sigma reflects a single flat wall
            if len(sv) < 2 or sv[0] < 1e-6 or (sv[1] / sv[0]) > 0.15:
                continue
            proj_n = (pts_c - c) @ vt[1]
            sig = float(np.std(proj_n)) * 100.0
            span_u = float(
                np.percentile((pts_c - c) @ vt[0], 95)
                - np.percentile((pts_c - c) @ vt[0], 5)
            )
            if span_u >= 1.5 and (best_sigma is None or sig < best_sigma):
                best_sigma = sig
                crop_ctr = (float(c[0]), float(c[1]))
        return (
            cloud,
            (round(best_sigma, 2) if best_sigma is not None else None),
            crop_ctr,
        )

    cl_m, sig_m, ctr_m = _project_and_measure(T_B_I_motion)
    cl_r, sig_r, _ = _project_and_measure(T_B_I_rect)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None, {"available": False}

    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=150)
    cx, cy = ctr_m
    for ax, (tag, cl, sig) in zip(
        axes,
        [
            ("yaw_source = motion (aligned to heading)", cl_m, sig_m),
            ("yaw_source = rectangle (4-corner long axis)", cl_r, sig_r),
        ],
    ):
        m = (np.abs(cl[:, 0] - cx) <= 6.0) & (np.abs(cl[:, 1] - cy) <= 6.0)
        pts = cl[m] if int(np.sum(m)) >= 50 else cl
        ax.scatter(pts[::2, 0], pts[::2, 1], s=2.2, c="#1f77b4", alpha=0.45)
        ax.set_aspect("equal", adjustable="datalim")
        s_txt = f"wall σ = {sig:.2f} cm" if sig is not None else "n/a"
        ax.set_title(f"{tag}\n({s_txt})")
        ax.set_xlabel("Local odom X (m)")
        ax.set_ylabel("Local odom Y (m)")
        ax.grid(True, alpha=0.3)

    dist_m = float(np.linalg.norm(selected[-1][0] - selected[0][0]))
    fig.suptitle(
        f"Straight-Run odom Multi-Scan Overlay ({chosen['scene_id']}, "
        f"{len(selected)} scans, Δs={dist_m:.1f} m)"
    )
    fig.tight_layout()
    out_p = diag_dir / "imu2base_straight_odom_compare.png"
    fig.savefig(out_p)
    plt.close(fig)
    return str(out_p.resolve()), {
        "available": True,
        "segment_id": chosen["scene_id"],
        "scan_count": len(selected),
        "travel_distance_m": round(dist_m, 2),
        "motion_wall_sigma_cm": sig_m,
        "rectangle_wall_sigma_cm": sig_r,
    }


def _write_imu2base_html(report: dict[str, Any], output_dir: Path) -> Path:
    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    html_path = diag_dir / "imu2base_review.html"
    gates_rows = [
        [
            html.escape(k),
            f"<b>{html.escape(v['status'])}</b>",
            str(v["value"]),
            f"≤ {v['pass_thr']} / ≤ {v['review_thr']}" if "pass_thr" in v else "-",
            html.escape(v["note"]),
        ]
        for k, v in report["gates"].items()
    ]
    g_tbl = _render_html_table(["检查项", "状态", "实测值", "门限", "说明"], gates_rows)
    import os

    imgs = "".join(
        f'<div><img src="{html.escape(os.path.relpath(p, diag_dir))}" '
        'style="max-width:100%;margin-top:12px;"/></div>'
        for p in report.get("diagnostics", {}).values()
        if isinstance(p, str) and p.endswith(".png") and Path(p).is_file()
    )
    pcd = report.get("diagnostics", {}).get("static_base_link_pcd")
    pcd_html = (
        f"<details><summary><b>按需查看 3D 点云（.pcd）</b></summary>"
        f'<p><code>cloudcompare "{html.escape(pcd)}"</code></p></details>'
        if pcd
        else ""
    )
    verdict_u = str(report["verdict"]).upper()
    bcol = (
        "#1b9e77"
        if report["verdict"] == "accepted"
        else ("#d95f02" if report["verdict"] == "needs_attention" else "#c28e00")
    )
    badge = (
        f'<span style="background:{bcol};color:#fff;padding:2px 8px;'
        f'border-radius:4px;font-size:13px;">{html.escape(verdict_u)}</span>'
    )
    checks = report.get("checks", {})
    ha = checks.get("gnss_heading_audit", {})
    cmp_i = checks.get("straight_odom_compare", {})
    advice: list[str] = []
    rm_g = report["gates"].get("rect_vs_motion_deg", {})
    if rm_g.get("status") in {"REVIEW", "WARN"}:
        advice.append(
            f"<b>纯 L2L+Odom 直行方向与矩形纵轴差 {rm_g.get('value')}°</b>"
            "（完全不依赖 IMU/GNSS）：并非 L2I 估角误差；"
            "<b>建议</b>实车核查四雷达支架是否存在约 0.9° 整体偏斜或转向零位蟹行。"
        )
    hg_g = report["gates"].get("gnss_heading_vs_cog_deg", {})
    if hg_g.get("status") == "PASS":
        advice.append(
            f"<b>gnss/heading 对齐良好</b>：FWD={ha.get('fwd_heading_minus_cog_deg')}° / "
            f"REV={ha.get('rev_heading_minus_cog_deg')}°（RTK 固定解）。"
        )
    elif hg_g.get("status") in {"REVIEW", "WARN"}:
        advice.append(
            f"<b>gnss/heading - COG 偏大（{hg_g.get('value')}°）</b>："
            "<b>建议</b>复核双天线安装偏角与直行零转向状态。"
        )
    gg_g = report["gates"].get("ground_vs_gravity_deg", {})
    if gg_g.get("status") == "PASS":
        advice.append(
            f"<b>地面与重力自洽</b>：夹角 {gg_g.get('value')}°，" "Roll/Pitch 可信。"
        )
    elif gg_g.get("status") in {"REVIEW", "WARN"}:
        advice.append(
            f"<b>地面法向与静止重力夹角偏大（{gg_g.get('value')}°）</b>："
            "当前点云地面可能存在坡度或 L2I 倾角偏置，<b>建议</b>使用 "
            "<code>--leveling-source gravity</code> + 多帧真静止 IMU 重力核验。"
        )
    wd_g = report["gates"].get("rig_width_diff_cm", {})
    if wd_g.get("status") in {"REVIEW", "WARN"}:
        advice.append(
            f"<b>四角前后宽度差偏大（{wd_g.get('value')} cm）</b>："
            "通常由混用 <code>T_I_B</code> 与 <code>T_I_A @ T_L2L</code> 导致；"
            "<b>建议</b>启用 <code>--l2l-rigid-chain</code> 并核查跨系统残差。"
        )
    res_g = report["gates"].get("l2i_vs_l2l_xy_cm", {})
    res_d = checks.get("l2i_vs_l2l_residual") or {}
    if res_g.get("status") in {"REVIEW", "WARN"}:
        advice.append(
            f"<b>L2I 与 L2L 跨系统残差 {res_g.get('value')} cm XY</b>"
            f"（dz={res_d.get('dz_cm')} cm，rot={res_d.get('rot_deg')}°）："
            "<b>建议</b>核查 L2I 时间锚点与低重叠 L2L 边质量。"
        )
    if cmp_i.get("available"):
        advice.append(
            f"<b>直行 odom 多帧墙厚对比</b>（{cmp_i.get('segment_id')}）："
            f"motion σ={cmp_i.get('motion_wall_sigma_cm')} cm vs "
            f"rectangle σ={cmp_i.get('rectangle_wall_sigma_cm')} cm；"
            "纯直行对常值 0.9° 偏角不敏感，建议用 90°–180° 转弯叠图最终拍板 yaw_source。"
        )
    advice_html = "".join(f"<li>{x}</li>" for x in advice)
    body = (
        f"<h1>imu2baselink 独立标定诊断与建议 {badge}</h1>\n"
        f"<p>yaw_source: <b>{html.escape(report['yaw_source'])}</b> | "
        f"base_link&rarr;imu: <code>{report['base_to_imu']['translation_m']}</code> m, "
        f"<code>{report['base_to_imu']['rpy_xyz_deg']}</code>°</p>\n"
        f"<h2>1. 原因定位与建议</h2>\n<ul>{advice_html}</ul>\n"
        f"<h2>2. 关键诊断图（先看图片，无需先开点云）</h2>\n{imgs}\n"
        f"<h2>3. 验收门限</h2>\n{g_tbl}\n{pcd_html}"
    )
    html_path.write_text(_render_html_document("imu2baselink Review", body))
    return html_path


def _build_t_b_i(
    n_g: np.ndarray,
    y_raw: np.ndarray,
    corners_I: dict[str, np.ndarray],
    imu_height_m: float,
    base_xy_override_m: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray, str]:
    y_b = y_raw - float(y_raw @ n_g) * n_g
    y_b /= max(1e-9, float(np.linalg.norm(y_b)))
    x_b = np.cross(y_b, n_g)
    x_b /= max(1e-9, float(np.linalg.norm(x_b)))
    R_I_B = np.column_stack([x_b, y_b, n_g])
    if base_xy_override_m is not None:
        ox, oy = float(base_xy_override_m[0]), float(base_xy_override_m[1])
        p_xy_I = R_I_B @ np.array([-ox, -oy, 0.0], dtype=np.float64)
        p_B_in_I = p_xy_I - (float(n_g @ p_xy_I) + float(imu_height_m)) * n_g
        xy_prov = "explicit_override_xy_m"
    else:
        ctr_I = np.mean([T[:3, 3] for T in corners_I.values()], axis=0)
        p_B_in_I = ctr_I - (float(n_g @ ctr_I) + float(imu_height_m)) * n_g
        xy_prov = "rig_center_in_imu"
    T_I_B = np.eye(4, dtype=np.float64)
    T_I_B[:3, :3] = R_I_B
    T_I_B[:3, 3] = p_B_in_I
    return np.linalg.inv(T_I_B), T_I_B, xy_prov


def compute_gravity_tilt_correction(
    pairs: list[tuple[Any, Any]] | tuple[tuple[Any, Any], ...],
    *,
    max_correction_deg: float = 5.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate minimal yaw-preserving 2-DoF SO(3) tilt aligning ground to gravity."""
    if not pairs:
        raise ValueError("gravity_tilt_pairs must be non-empty.")
    dxs: list[float] = []
    dys: list[float] = []
    norm_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for n_raw, u_raw in pairs:
        nv = np.asarray(n_raw, dtype=np.float64).reshape(3)
        uv = np.asarray(u_raw, dtype=np.float64).reshape(3)
        nn = float(np.linalg.norm(nv))
        un = float(np.linalg.norm(uv))
        if nn <= 1e-6 or un <= 1e-6:
            raise ValueError("Zero-norm vector in gravity_tilt_pairs.")
        nv = nv / nn
        uv = uv / un
        if nv[2] < 0.0:
            nv = -nv
        if uv[2] < 0.0:
            uv = -uv
        norm_pairs.append((nv, uv))
        dxs.append(
            math.asin(float(np.clip(uv[0], -1.0, 1.0)))
            - math.asin(float(np.clip(nv[0], -1.0, 1.0)))
        )
        dys.append(
            math.asin(float(np.clip(uv[1], -1.0, 1.0)))
            - math.asin(float(np.clip(nv[1], -1.0, 1.0)))
        )
    theta_y = float(np.median(dxs))
    theta_x = -float(np.median(dys))
    rx_deg = math.degrees(theta_x)
    ry_deg = math.degrees(theta_y)
    norm_deg = math.hypot(rx_deg, ry_deg)
    if norm_deg > float(max_correction_deg):
        raise ValueError(
            f"Gravity tilt correction {norm_deg:.2f}° exceeds safety cap "
            f"{max_correction_deg:.2f}°; check frame/sign conventions."
        )
    R_corr = Rot.from_rotvec(
        np.array([theta_x, theta_y, 0.0], dtype=np.float64)
    ).as_matrix()
    before_angs = [
        math.degrees(math.acos(float(np.clip(nv @ uv, -1.0, 1.0))))
        for nv, uv in norm_pairs
    ]
    after_angs = [
        math.degrees(math.acos(float(np.clip((R_corr @ nv) @ uv, -1.0, 1.0))))
        for nv, uv in norm_pairs
    ]
    return R_corr, {
        "applied": True,
        "pair_count": len(norm_pairs),
        "rx_deg": round(rx_deg, 4),
        "ry_deg": round(ry_deg, 4),
        "norm_deg": round(norm_deg, 4),
        "before_median_deg": round(float(np.median(before_angs)), 4),
        "after_median_deg": round(float(np.median(after_angs)), 4),
    }


def _render_imu2base_figure(**kwargs: Any) -> str | None:
    """Thin wrapper delegating to the shared 2x3 rig review board."""
    from lidar2imu.evaluation.rig_review import render_rig_review_board

    return render_rig_review_board(**kwargs)


def calibrate_imu2base(
    imu_lidar_a_yaml: Path,
    output_dir: Path,
    cfg: Imu2BaseConfig,
    *,
    imu_lidar_b_yaml: Path | None = None,
    record_inputs: list[Path] | None = None,
) -> dict[str, Any]:
    """Calibrate `imu2baselink`, validate heading/motion, and compile flat TF."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ext_dir = output_dir / "extrinsics"
    ext_dir.mkdir(parents=True, exist_ok=True)

    T_I_A_raw, pf_a, cf_a, _, payload_a = load_extrinsics_file(str(imu_lidar_a_yaml))
    frame_a = str(cf_a or cfg.lidar_a_frame)
    frame_b = cfg.lidar_b_frame
    imu_frame = str(pf_a or cfg.imu_frame)
    already_anchored = bool(
        isinstance(payload_a, dict)
        and (payload_a.get("metadata") or {}).get("imu_height_anchored")
    )

    if cfg.leveling_source not in {"ground", "gravity", "auto"}:
        raise ValueError(
            f"Unsupported leveling_source={cfg.leveling_source!r}; "
            "expected 'ground', 'gravity', or 'auto'."
        )

    corners_raw: dict[str, np.ndarray] = {frame_a: T_I_A_raw.copy()}
    T_I_B_raw: np.ndarray | None = None
    T_A_B_l2l: np.ndarray | None = None
    T_A_B_ref: np.ndarray | None = None
    if imu_lidar_b_yaml is not None and imu_lidar_b_yaml.is_file():
        T_I_B_raw, _, cf_b, _, _ = load_extrinsics_file(str(imu_lidar_b_yaml))
        frame_b = str(cf_b or cfg.lidar_b_frame)
        corners_raw[frame_b] = T_I_B_raw.copy()
        T_A_B_ref = np.linalg.inv(T_I_A_raw) @ T_I_B_raw
    if cfg.l2l_dir is not None and cfg.l2l_dir.is_dir():
        for yp in sorted(cfg.l2l_dir.glob("*_extrinsics.yaml")):
            T_rel, pf, cf, _, _ = load_extrinsics_file(str(yp))
            pf = str(pf or "")
            cf = str(cf or "")
            if pf == frame_a and cf and cf not in corners_raw:
                corners_raw[cf] = T_I_A_raw @ T_rel
            elif cf == frame_a and pf and pf not in corners_raw:
                corners_raw[pf] = T_I_A_raw @ np.linalg.inv(T_rel)
            if pf == frame_a and cf == frame_b:
                T_A_B_l2l = T_rel
                T_A_B_ref = T_rel
            elif cf == frame_a and pf == frame_b:
                T_A_B_l2l = np.linalg.inv(T_rel)
                T_A_B_ref = T_A_B_l2l

    l2l_rigid_chain_applied = bool(cfg.l2l_rigid_chain and T_A_B_l2l is not None)
    if cfg.l2l_rigid_chain and T_I_B_raw is not None and T_A_B_l2l is None:
        raise ValueError(
            "l2l_rigid_chain=True requires a direct "
            f"{frame_a} <-> {frame_b} transform in --l2l-dir."
        )
    if l2l_rigid_chain_applied:
        corners_raw[frame_b] = T_I_A_raw @ T_A_B_l2l

    if cfg.ground_normal_imu is not None and cfg.ground_offset_d is not None:
        n_ground = np.asarray(cfg.ground_normal_imu, dtype=np.float64)
        n_ground /= max(1e-9, float(np.linalg.norm(n_ground)))
        d_g_old = float(cfg.ground_offset_d)
    elif cfg.static_pcd_path is not None and cfg.static_pcd_path.is_file():
        n_ground, d_g_old = fit_ground_plane_from_pcd(cfg.static_pcd_path)
    else:
        raise ValueError(
            "Provide either --static-pcd or both --ground-normal and --ground-offset-d"
        )

    heading_audit: dict[str, Any] = {"available": False}
    if record_inputs:
        heading_audit = evaluate_gnss_heading_and_motion(record_inputs, cfg)

    grav_unit: np.ndarray | None = None
    if cfg.gravity_normal_imu is not None:
        g_raw = np.asarray(cfg.gravity_normal_imu, dtype=np.float64)
        g_norm = float(np.linalg.norm(g_raw))
        if g_norm > 1e-6:
            grav_unit = g_raw / g_norm
            if grav_unit[2] < 0.0:
                grav_unit = -grav_unit
    elif "static_gravity_in_imu" in heading_audit:
        g_raw = np.asarray(heading_audit["static_gravity_in_imu"], dtype=np.float64)
        g_norm = float(np.linalg.norm(g_raw))
        if g_norm > 1e-6:
            grav_unit = g_raw / g_norm
            if grav_unit[2] < 0.0:
                grav_unit = -grav_unit

    if cfg.leveling_source == "gravity":
        if grav_unit is None:
            raise ValueError(
                "leveling_source='gravity' requested, but no stationary IMU gravity "
                "vector is available (provide --gravity-normal or --input with "
                "stationary IMU data)."
            )
        n_g = grav_unit
        roll_pitch_prov = "stationary_imu_gravity"
    elif cfg.leveling_source == "auto" and grav_unit is not None:
        n_g = grav_unit
        roll_pitch_prov = "stationary_imu_gravity"
    else:
        n_g = n_ground
        roll_pitch_prov = "static_ground_normal"

    dz_shift = 0.0 if already_anchored else (d_g_old - float(cfg.imu_height_m))
    pre_corr_ground_vs_grav_deg: float | None = (
        round(
            math.degrees(math.acos(np.clip(float(n_ground @ grav_unit), -1.0, 1.0))),
            3,
        )
        if grav_unit is not None
        else None
    )
    grav_tilt_info: dict[str, Any] = {"applied": False}
    R_corr_applied: np.ndarray | None = None
    if cfg.refine_gravity_tilt:
        if not cfg.gravity_tilt_pairs or len(cfg.gravity_tilt_pairs) < 2:
            raise ValueError(
                "refine_gravity_tilt=True requires >= 2 stationary "
                "(ground_normal, gravity_normal) pairs via gravity_tilt_pairs / "
                "--gravity-tilt-pairs-yaml to avoid absorbing single-site road slope."
            )
        R_corr_applied, grav_tilt_info = compute_gravity_tilt_correction(
            list(cfg.gravity_tilt_pairs)
        )
        T_corr = np.eye(4, dtype=np.float64)
        T_corr[:3, :3] = R_corr_applied
        T_I_A_raw = T_corr @ T_I_A_raw
        if T_I_B_raw is not None:
            T_I_B_raw = T_corr @ T_I_B_raw
        n_ground = R_corr_applied @ n_ground
        n_ground /= max(1e-9, float(np.linalg.norm(n_ground)))
        corners_raw = {k: (T_corr @ T_c) for k, T_c in corners_raw.items()}
        if cfg.leveling_source == "ground":
            n_g = n_ground

    shift_vec = dz_shift * n_g
    corners_I: dict[str, np.ndarray] = {}
    for cname, T_raw in corners_raw.items():
        T_upd = T_raw.copy()
        T_upd[:3, 3] = T_raw[:3, 3] + shift_vec
        corners_I[cname] = T_upd

    y_rect_imu, rect_info = _rectangle_long_axis_in_imu(corners_I)
    motion_info: dict[str, Any] = {"available": False}
    if (
        cfg.cache_dir_a is not None
        and cfg.cache_dir_b is not None
        and frame_b in corners_I
    ):
        motion_info = compute_dual_lidar_straight_motion_yaw(
            cfg.cache_dir_a,
            cfg.cache_dir_b,
            corners_I[frame_a],
            corners_I[frame_b],
            T_A_B=T_A_B_ref,
            y_rect_in_imu=y_rect_imu,
        )

    chosen_yaw_source = cfg.yaw_source
    if chosen_yaw_source == "auto":
        if motion_info.get("available"):
            chosen_yaw_source = "motion"
        elif y_rect_imu is not None:
            chosen_yaw_source = "rectangle"
        else:
            chosen_yaw_source = "imu"

    if chosen_yaw_source == "motion":
        if not motion_info.get("available"):
            raise ValueError(
                "yaw_source='motion' requested, but dual-LiDAR straight motion "
                "data is unavailable (provide --cache-dir-a and --cache-dir-b)."
            )
        yaw_rad = math.radians(float(motion_info["motion_yaw_in_imu_deg"]))
        y_raw = np.array([-math.sin(yaw_rad), math.cos(yaw_rad), 0.0], dtype=np.float64)
    elif chosen_yaw_source == "rectangle":
        if y_rect_imu is None:
            raise ValueError(
                "yaw_source='rectangle' requested, but 4-corner LiDAR geometry "
                "is unavailable (provide --l2l-dir)."
            )
        y_raw = y_rect_imu
    else:
        y_raw = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    y_b = y_raw - float(y_raw @ n_g) * n_g
    y_b /= max(1e-9, float(np.linalg.norm(y_b)))
    x_b = np.cross(y_b, n_g)
    x_b /= max(1e-9, float(np.linalg.norm(x_b)))
    R_I_B = np.column_stack([x_b, y_b, n_g])

    if cfg.base_xy_override_m is not None:
        ox, oy = float(cfg.base_xy_override_m[0]), float(cfg.base_xy_override_m[1])
        # Offset expressed in base_link -> p_I_B is inverse of p_B_I
        p_xy_I = R_I_B @ np.array([-ox, -oy, 0.0], dtype=np.float64)
        p_B_in_I = p_xy_I - (float(n_g @ p_xy_I) + float(cfg.imu_height_m)) * n_g
        xy_provenance = "explicit_override_xy_m"
    else:
        ctr_I = np.mean([T[:3, 3] for T in corners_I.values()], axis=0)
        p_B_in_I = ctr_I - (float(n_g @ ctr_I) + float(cfg.imu_height_m)) * n_g
        xy_provenance = "rig_center_in_imu"

    T_I_B = np.eye(4, dtype=np.float64)
    T_I_B[:3, :3] = R_I_B
    T_I_B[:3, 3] = p_B_in_I
    T_B_I = np.linalg.inv(T_I_B)

    exported: dict[str, str] = {}
    p_bi = ext_dir / extrinsics_filename(cfg.base_frame, imu_frame)
    save_extrinsics_yaml(
        str(p_bi),
        parent_frame=cfg.base_frame,
        child_frame=imu_frame,
        matrix=T_B_I,
        metadata={
            "method": "imu2base_calibration",
            "imu_height_m": float(cfg.imu_height_m),
            "yaw_source": chosen_yaw_source,
            "leveling_source": roll_pitch_prov,
            "l2l_rigid_chain": l2l_rigid_chain_applied,
            "xy_provenance": xy_provenance,
        },
    )
    exported[f"{cfg.base_frame}_{imu_frame}"] = str(p_bi.resolve())

    if R_corr_applied is not None:
        p_ia_out = ext_dir / extrinsics_filename(imu_frame, frame_a)
        save_extrinsics_yaml(
            str(p_ia_out),
            parent_frame=imu_frame,
            child_frame=frame_a,
            matrix=corners_I[frame_a],
            metadata={
                "method": "gravity_tilt_refined_l2i",
                "imu_height_anchored": True,
                "imu_height_m": float(cfg.imu_height_m),
                "gravity_tilt_rx_deg": grav_tilt_info["rx_deg"],
                "gravity_tilt_ry_deg": grav_tilt_info["ry_deg"],
            },
        )
        exported[f"{imu_frame}_{frame_a}"] = str(p_ia_out.resolve())
        if frame_b in corners_I and T_I_B_raw is not None:
            p_ib_out = ext_dir / extrinsics_filename(imu_frame, frame_b)
            save_extrinsics_yaml(
                str(p_ib_out),
                parent_frame=imu_frame,
                child_frame=frame_b,
                matrix=corners_I[frame_b],
                metadata={
                    "method": (
                        "gravity_tilt_refined_l2l_rigid_chain"
                        if l2l_rigid_chain_applied
                        else "gravity_tilt_refined_l2i"
                    ),
                    "imu_height_anchored": True,
                    "imu_height_m": float(cfg.imu_height_m),
                    "gravity_tilt_rx_deg": grav_tilt_info["rx_deg"],
                    "gravity_tilt_ry_deg": grav_tilt_info["ry_deg"],
                },
            )
            exported[f"{imu_frame}_{frame_b}"] = str(p_ib_out.resolve())

    base_lidars: dict[str, np.ndarray] = {}
    for cname, T_I_L in corners_I.items():
        T_B_L = T_B_I @ T_I_L
        base_lidars[cname] = T_B_L
        p_bl = ext_dir / extrinsics_filename(cfg.base_frame, cname)
        save_extrinsics_yaml(
            str(p_bl),
            parent_frame=cfg.base_frame,
            child_frame=cname,
            matrix=T_B_L,
            metadata={"method": f"chained_via_{imu_frame}"},
        )
        exported[f"{cfg.base_frame}_{cname}"] = str(p_bl.resolve())

    for l2c_yaml in cfg.l2c_yamls:
        T_L_C, pf, cf, _, _ = load_extrinsics_file(str(l2c_yaml))
        pf = str(pf or "")
        cf = str(cf or "")
        if pf not in base_lidars or not cf:
            raise ValueError(
                f"L2C YAML parent frame {pf!r} not found in {sorted(base_lidars)}"
            )
        T_B_C = base_lidars[pf] @ T_L_C
        p_bc = ext_dir / extrinsics_filename(cfg.base_frame, cf)
        save_extrinsics_yaml(
            str(p_bc),
            parent_frame=cfg.base_frame,
            child_frame=cf,
            matrix=T_B_C,
            metadata={"method": f"chained_via_{pf}"},
        )
        exported[f"{cfg.base_frame}_{cf}"] = str(p_bc.resolve())

    ground_vs_grav_deg: float | None = None
    if grav_unit is not None:
        ground_vs_grav_deg = round(
            math.degrees(math.acos(np.clip(float(n_ground @ grav_unit), -1.0, 1.0))),
            3,
        )

    l2i_vs_l2l_residual: dict[str, float] | None = None
    if T_I_B_raw is not None and T_A_B_l2l is not None:
        T_B_l2i = T_I_B_raw.copy()
        T_B_l2i[:3, 3] = T_B_l2i[:3, 3] + shift_vec
        T_B_l2l = T_I_A_raw @ T_A_B_l2l
        T_B_l2l[:3, 3] = T_B_l2l[:3, 3] + shift_vec
        p_b_l2i = (T_B_I @ T_B_l2i)[:3, 3]
        p_b_l2l = (T_B_I @ T_B_l2l)[:3, 3]
        d_cm = (p_b_l2i - p_b_l2l) * 100.0
        d_rot = float(
            np.degrees(
                np.linalg.norm(
                    Rot.from_matrix(T_B_l2l[:3, :3].T @ T_B_l2i[:3, :3]).as_rotvec()
                )
            )
        )
        l2i_vs_l2l_residual = {
            "dx_cm": round(float(d_cm[0]), 2),
            "dy_cm": round(float(d_cm[1]), 2),
            "dz_cm": round(float(d_cm[2]), 2),
            "xy_cm": round(float(np.linalg.norm(d_cm[:2])), 2),
            "norm_cm": round(float(np.linalg.norm(d_cm)), 2),
            "rot_deg": round(d_rot, 3),
        }

    rig_width_diff_cm: float | None = None
    if {"left_front", "right_front", "left_back", "right_back"} <= set(base_lidars):
        wf = float(
            np.linalg.norm(
                base_lidars["right_front"][:2, 3] - base_lidars["left_front"][:2, 3]
            )
        )
        wb = float(
            np.linalg.norm(
                base_lidars["right_back"][:2, 3] - base_lidars["left_back"][:2, 3]
            )
        )
        rig_width_diff_cm = round((wb - wf) * 100.0, 2)

    z_vals = [float(T[2, 3]) for T in base_lidars.values()]
    z_spread_cm = round((max(z_vals) - min(z_vals)) * 100.0, 2) if z_vals else 0.0
    gates, verdict = _evaluate_imu2base_gates(
        ground_vs_grav_deg=ground_vs_grav_deg,
        z_spread_cm=z_spread_cm,
        motion_info=motion_info,
        heading_audit=heading_audit,
        rig_width_diff_cm=rig_width_diff_cm,
        l2i_vs_l2l_xy_cm=(
            l2i_vs_l2l_residual["xy_cm"] if l2i_vs_l2l_residual is not None else None
        ),
    )
    cloud_base_xyz: np.ndarray | None = None
    cloud_raw_imu_xyz: np.ndarray | None = None
    cloud_rgb: np.ndarray | None = None
    sensor_clouds_base: dict[str, np.ndarray] = {}
    if cfg.sensor_pcds:
        for sname, spath in sorted(cfg.sensor_pcds.items()):
            sp = Path(spath)
            if sp.is_file() and sname in base_lidars:
                pts_s, _ = _load_binary_pcd_xyz_rgb(sp)
                if len(pts_s) > 0:
                    T_bl = base_lidars[sname]
                    sensor_clouds_base[sname] = pts_s @ T_bl[:3, :3].T + T_bl[:3, 3]
    if cfg.static_pcd_path is not None and cfg.static_pcd_path.is_file():
        pts_i, rgb_i = _load_binary_pcd_xyz_rgb(cfg.static_pcd_path)
        if len(pts_i) > 0:
            cloud_raw_imu_xyz = pts_i
            pts_i_eff = (
                pts_i @ R_corr_applied.T if R_corr_applied is not None else pts_i
            )
            pts_i_shifted = pts_i_eff + shift_vec
            cloud_base_xyz = pts_i_shifted @ T_B_I[:3, :3].T + T_B_I[:3, 3]
            cloud_rgb = rgb_i

    from lidar2imu.evaluation.paradigm import (
        _materialize_review_figure,
        collect_run_provenance,
        render_before_after_bev_and_cdf,
    )
    from lidar2imu.evaluation.rig_review import render_rig_review_board

    fig_path = render_rig_review_board(
        T_B_I=T_B_I,
        base_lidars=base_lidars,
        rect_info=rect_info,
        motion_info=motion_info,
        heading_audit=heading_audit,
        yaw_source=chosen_yaw_source,
        output_dir=output_dir,
        static_cloud_base_xyz=cloud_base_xyz,
        static_cloud_rgb=cloud_rgb,
        sensor_clouds_base=sensor_clouds_base or None,
        z_spread_cm=z_spread_cm,
        ground_depth_shift_m=dz_shift,
    )
    diag_map: dict[str, str] = {}
    if fig_path:
        diag_map["review_plot"] = fig_path
    if cloud_raw_imu_xyz is not None and cloud_base_xyz is not None:
        ba_diag = output_dir / "diagnostics" / "imu2base_before_after_cdf.png"
        ba_path = render_before_after_bev_and_cdf(
            before_xyz=cloud_raw_imu_xyz,
            after_xyz=cloud_base_xyz,
            out_path=ba_diag,
            before_label="Before (raw IMU frame)",
            after_label="After (leveled base_link)",
            title="base_link → imu: Before vs After Ground Alignment & Residual CDF",
            ground_mask=np.abs(cloud_base_xyz[:, 2]) <= 0.25,
        )
        if ba_path:
            _materialize_review_figure(
                ba_diag, output_dir / "review_figures" / "imu2base_before_after_cdf.png"
            )
            diag_map["before_after_cdf_plot"] = ba_path

    cloud_z_stats: dict[str, float] = {}
    if cfg.static_pcd_path is not None and cfg.static_pcd_path.is_file():
        T_B_I_cloud = T_B_I.copy()
        shift_cloud = shift_vec
        if R_corr_applied is not None:
            T_corr_c = np.eye(4, dtype=np.float64)
            T_corr_c[:3, :3] = R_corr_applied
            T_B_I_cloud = T_B_I @ T_corr_c
            shift_cloud = R_corr_applied.T @ shift_vec
        bev_img, base_pcd, cloud_z_stats = _render_base_link_static_cloud_bev(
            static_pcd_path=cfg.static_pcd_path,
            T_B_I=T_B_I_cloud,
            shift_vec=shift_cloud,
            base_lidars=base_lidars,
            yaw_source=chosen_yaw_source,
            output_dir=output_dir,
        )
        if bev_img:
            diag_map["static_cloud_bev_plot"] = bev_img
        if base_pcd:
            diag_map["static_base_link_pcd"] = base_pcd

    odom_cmp_info: dict[str, Any] = {"available": False}
    if record_inputs and motion_info.get("available") and y_rect_imu is not None:
        m_rad = math.radians(float(motion_info["motion_yaw_in_imu_deg"]))
        y_mot = np.array([-math.sin(m_rad), math.cos(m_rad), 0.0], dtype=np.float64)
        T_B_I_m, _, _ = _build_t_b_i(
            n_g, y_mot, corners_I, cfg.imu_height_m, cfg.base_xy_override_m
        )
        T_B_I_r, _, _ = _build_t_b_i(
            n_g, y_rect_imu, corners_I, cfg.imu_height_m, cfg.base_xy_override_m
        )
        odom_img, odom_cmp_info = _render_straight_odom_compare(
            record_inputs=record_inputs,
            corners_I=corners_I,
            T_B_I_motion=T_B_I_m,
            T_B_I_rect=T_B_I_r,
            lidar_a_frame=frame_a,
            cfg=cfg,
            output_dir=output_dir,
        )
        if odom_img:
            diag_map["straight_odom_compare_plot"] = odom_img

    rpy_bi = Rot.from_matrix(T_B_I[:3, :3]).as_euler("xyz", degrees=True)
    rpy_ib = Rot.from_matrix(T_I_B[:3, :3]).as_euler("xyz", degrees=True)
    report = {
        "schema_version": 1,
        "module": "lidar2imu_imu2base_calib",
        "verdict": verdict,
        "provenance": collect_run_provenance(
            config_summary={
                "imu_height_m": float(cfg.imu_height_m),
                "yaw_source": chosen_yaw_source,
                "leveling_source": cfg.leveling_source,
                "l2l_rigid_chain": l2l_rigid_chain_applied,
                "refine_gravity_tilt": bool(cfg.refine_gravity_tilt),
                "base_frame": cfg.base_frame,
                "imu_frame": imu_frame,
            }
        ),
        "base_frame": cfg.base_frame,
        "imu_frame": imu_frame,
        "imu_height_m": float(cfg.imu_height_m),
        "ground_depth_shift_m": round(float(dz_shift), 4),
        "yaw_source": chosen_yaw_source,
        "dof_provenance": {
            "roll_pitch": roll_pitch_prov,
            "xy_origin": xy_provenance,
            "z_origin": "measured_imu_height_m",
            "yaw": chosen_yaw_source,
        },
        "base_to_imu": {
            "translation_m": [round(float(v), 4) for v in T_B_I[:3, 3]],
            "rpy_xyz_deg": [round(float(v), 3) for v in rpy_bi],
        },
        "imu_to_base": {
            "translation_m": [round(float(v), 4) for v in T_I_B[:3, 3]],
            "rpy_xyz_deg": [round(float(v), 3) for v in rpy_ib],
        },
        "base_to_lidars": {
            name: {
                "translation_m": [round(float(v), 4) for v in T[:3, 3]],
                "rpy_xyz_deg": [
                    round(float(v), 3)
                    for v in Rot.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True)
                ],
            }
            for name, T in base_lidars.items()
        },
        "gates": gates,
        "checks": {
            "ground_normal_in_imu": [round(float(v), 5) for v in n_ground],
            "leveling_normal_in_imu": [round(float(v), 5) for v in n_g],
            "ground_vs_gravity_deg": ground_vs_grav_deg,
            "pre_correction_ground_vs_gravity_deg": pre_corr_ground_vs_grav_deg,
            "gravity_tilt_correction": grav_tilt_info,
            "lidar_z_spread_cm": z_spread_cm,
            "rig_width_diff_cm": rig_width_diff_cm,
            "l2i_vs_l2l_residual": l2i_vs_l2l_residual,
            "static_cloud_ground_z": cloud_z_stats,
            "rectangle": rect_info,
            "dual_lidar_straight_motion": motion_info,
            "straight_odom_compare": odom_cmp_info,
            "gnss_heading_audit": heading_audit,
        },
        "diagnostics": diag_map,
        "extrinsics": exported,
    }
    html_p = _write_imu2base_html(report, output_dir)
    report["diagnostics"]["review_html"] = str(html_p.resolve())
    rep_path = output_dir / "imu2base_report.yaml"
    rep_path.write_text(yaml.safe_dump(report, sort_keys=False))
    dbg_dir = output_dir / "debug"
    dbg_dir.mkdir(parents=True, exist_ok=True)
    (dbg_dir / "debug_index.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "tier": "debug_and_deep_metrics",
                "provenance": report["provenance"],
                "artifacts": {"imu2base_report": str(rep_path.resolve())},
            },
            sort_keys=False,
        )
    )

    md = [
        "# `imu2baselink` 独立标定与验收报告 (RFU)",
        "",
        f"- **综合结论**：**`{verdict}`** | **Yaw 基准来源**：`{chosen_yaw_source}`",
        f"- **IMU 离地高 `h_imu_ground`**：`{cfg.imu_height_m:.3f} m`"
        f"（沿地面法向平移 `{dz_shift:+.4f} m`）",
        f"- **`{cfg.base_frame} -> {imu_frame}`**："
        f"`xyz={report['base_to_imu']['translation_m']}` m, "
        f"`rpy={report['base_to_imu']['rpy_xyz_deg']}`°",
        f"- **`{imu_frame} -> {cfg.base_frame}`**："
        f"`xyz={report['imu_to_base']['translation_m']}` m, "
        f"`rpy={report['imu_to_base']['rpy_xyz_deg']}`°",
        "",
        "## 1. 验收门限（PASS / REVIEW / WARN）",
        "",
        "| 检查项 | 状态 | 实测值 | PASS / REVIEW 门限 | 说明 |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for gname, g in gates.items():
        thr = f"≤ {g['pass_thr']} / ≤ {g['review_thr']}" if "pass_thr" in g else "-"
        md.append(
            f"| `{gname}` | **{g['status']}** | `{g['value']}` | {thr} | {g['note']} |"
        )

    md.extend(
        [
            "",
            "## 2. 链式反推 `base_link -> lidar_*`（无环扁平 TF）",
            "",
            "| 雷达 | `xyz (m)` | `rpy xyz (°)` |",
            "| :--- | :--- | :--- |",
        ]
    )
    for name, info in report["base_to_lidars"].items():
        md.append(f"| `{name}` | `{info['translation_m']}` | `{info['rpy_xyz_deg']}` |")

    md.extend(["", "## 3. Heading 与直行方向明细", ""])
    if rect_info.get("has_four_corners"):
        md.append(
            f"- **四雷达矩形纵轴偏角（IMU 系）**：`{rect_info['rect_yaw_in_imu_deg']:+.3f}°`"
        )
    if motion_info.get("available"):
        md.append(
            f"- **双雷达中心平均直行偏角（IMU 系）**："
            f"`{motion_info['motion_yaw_in_imu_deg']:+.3f}°` "
            f"(IQR `{motion_info['motion_yaw_iqr_deg']:.3f}°`, "
            f"n={motion_info['sample_count']})"
        )
        if "motion_minus_rect_imu_free_deg" in motion_info:
            md.append(
                f"- **纯 L2L+Odom 直行方向 - 矩形纵轴（零 IMU）**："
                f"**`{motion_info['motion_minus_rect_imu_free_deg']:+.3f}°`** "
                f"(IQR `{motion_info['motion_minus_rect_iqr_deg']:.3f}°`)"
            )
    if heading_audit.get("available"):
        md.append(
            f"- **`gnss/heading - gps_odom.quat(+Y)`**："
            f"`{heading_audit.get('heading_minus_gps_odom_deg')}°`"
        )
        md.append(
            f"- **`gnss/heading - COG` (RTK fixed p56)**："
            f"FWD=`{heading_audit.get('fwd_heading_minus_cog_deg')}°` "
            f"(n={heading_audit.get('fwd_samples', 0)}), "
            f"REV=`{heading_audit.get('rev_heading_minus_cog_deg')}°` "
            f"(n={heading_audit.get('rev_samples', 0)})"
        )
    if fig_path:
        md.extend(["", f"![imu2base review](diagnostics/{Path(fig_path).name})"])
    if diag_map.get("static_cloud_bev_plot"):
        bev_name = Path(diag_map["static_cloud_bev_plot"]).name
        md.extend(["", f"![static base_link cloud](diagnostics/{bev_name})"])
    if diag_map.get("straight_odom_compare_plot"):
        cmp_name = Path(diag_map["straight_odom_compare_plot"]).name
        md.extend(
            [
                "",
                f"- **直行 `odom` 多帧壁厚对比（`{odom_cmp_info['segment_id']}`）**："
                f"`motion` σ=`{odom_cmp_info['motion_wall_sigma_cm']} cm` vs "
                f"`rectangle` σ=`{odom_cmp_info['rectangle_wall_sigma_cm']} cm`",
                "",
                f"![straight odom compare](diagnostics/{cmp_name})",
            ]
        )
    (output_dir / "imu2base_summary.md").write_text("\n".join(md) + "\n")
    return report
