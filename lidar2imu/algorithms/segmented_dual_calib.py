"""Segmented dual-LiDAR-to-IMU joint calibration for center-IMU vehicles.

Implements the staged scientific paradigm for vehicles with a centered IMU and
four-wheel counter-steering:
1. Segment screening + recovery of continuous sub-windows around sensor gaps.
2. Per-sensor segmented initialization (static anchors + turns + straight accel).
3. Optional IMU point-level scan deskewing + IMU-seeded ICP odometry refinement.
4. Joint 2xL2I + static L2L factor-graph optimization with Schur-complement
   common-mode vs differential uncertainty decomposition.
5. Independent validation (dual static walls, unseen S-turn pure-IMU strapdown
   dual submap, straight-vs-turn Yaw ablation, Joint LOSO, 4-corner export,
   colored .pcd artifacts, and HTML/PNG visual diagnostics).
"""

from __future__ import annotations

import html
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from lidar2imu.algorithms.segmented_calib import (
    SegmentedCalibrationConfig,
    _build_preintegration_windows,
    _deskew_scans_and_refine_odom,
    _estimate_coarse_tau_across_segments,
    _evaluate_holdout_segment,
    _integrate_imu_dv_with_jac,
    _load_or_build_segment_bundle,
    _read_segment_scans_and_imu,
    _solve_initial_rotation,
    _solve_multi_segment_joint,
    _tangent_basis_s2,
)
from lidar2imu.dataset_io import load_dataset
from lidar2imu.evaluation.dual_sensor_diagnostics import (
    COLOR_SENSOR_A,
    COLOR_SENSOR_B,
    _extract_orthogonal_wall_slices,
    _filter_range,
    _fit_ground_plane_ransac,
    _integrate_short_imu_trajectory,
    write_colored_dual_pcd,
)
from lidar2imu.evaluation.quality_gates import (
    _interp_vec3,
    _project_so3,
    _rotation_error_deg,
    _zero_phase_smooth,
)
from lidar2imu.evaluation.segment_diagnostics import (
    SegmentScreeningConfig,
    _canonical_segment_ids,
    _discover_inputs,
    _render_html_document,
    _render_html_table,
    screen_segments,
)
from lidar2lidar.extrinsic_io import (
    extrinsics_filename,
    load_extrinsics_file,
    save_extrinsics_yaml,
)
from lidar2lidar.lie import se3_log6


@dataclass(frozen=True)
class SegmentedDualCalibrationConfig:
    lidar_a_topic: str = "/apollo/sensor/vanjeelidar/left_front/PointCloud2"
    lidar_b_topic: str = "/apollo/sensor/vanjeelidar/right_back/PointCloud2"
    imu_topic: str | None = None
    pose_topic: str = "/apollo/localization/pose"
    l2l_extrinsic_yaml: Path | None = None
    l2l_dir: Path | None = None
    l2l_rot_sigma_deg: float = 0.25
    l2l_trans_sigma_m: float = 0.025
    holdout_segment: str | None = None
    t_z_prior_a_m: float | None = None
    t_z_prior_b_m: float | None = None
    t_z_prior_sigma_m: float = 0.04
    imu_height_m: float | None = None
    odom_voxel_m: float = 0.35
    odom_max_points_per_scan: int = 12000
    preint_window_s: float = 1.5
    preint_stride_s: float = 0.5
    recover_gap_windows: bool = True
    deskew_refine: bool = False
    run_loso: bool = True
    cache_dir_a: Path | None = None
    cache_dir_b: Path | None = None


def _partition_canonical_dual_inputs(
    items: list[Any],
    cfg: SegmentedDualCalibrationConfig,
) -> tuple[list[Path], list[Path], dict[str, Path], dict[str, Path]]:
    screen_inputs_a: list[Path] = []
    screen_inputs_b: list[Path] = []

    for item in items:
        p_c = Path(item)
        manifest_path = p_c if p_c.is_file() else p_c / "dataset.yaml"
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        lidar_topic = str(((manifest.get("topics") or {}).get("lidar")) or "")
        matched = False
        if lidar_topic == cfg.lidar_a_topic:
            screen_inputs_a.append(p_c)
            matched = True
        if lidar_topic == cfg.lidar_b_topic:
            screen_inputs_b.append(p_c)
            matched = True
        if not matched:
            raise ValueError(
                f"Canonical dataset {manifest_path} has lidar_topic={lidar_topic!r} "
                f"matching neither lidar_a_topic={cfg.lidar_a_topic!r} "
                f"nor lidar_b_topic={cfg.lidar_b_topic!r}"
            )

    def _index_unique(paths: list[Path], sensor_label: str) -> dict[str, Path]:
        seen_paths: set[Path] = set()
        for p_c in paths:
            rp = p_c.resolve()
            if rp in seen_paths:
                raise ValueError(
                    f"Duplicate canonical dataset path for {sensor_label}: {p_c}"
                )
            seen_paths.add(rp)
        ids = _canonical_segment_ids(paths)
        mapping: dict[str, Path] = {}
        for sid, p_c in zip(ids, paths):
            mapping[sid] = p_c
        return mapping

    canon_by_id_a = _index_unique(screen_inputs_a, cfg.lidar_a_topic)
    canon_by_id_b = _index_unique(screen_inputs_b, cfg.lidar_b_topic)
    return screen_inputs_a, screen_inputs_b, canon_by_id_a, canon_by_id_b


def _collect_sensor_segments(
    screen_report: dict[str, Any],
    *,
    by_id: dict[str, Any],
    by_files: dict[tuple[str, ...], Any],
    canon_by_id: dict[str, Path],
    kind: str,
    lidar_topic: str,
    imu_topic_override: str | None,
    cfg_single: SegmentedCalibrationConfig,
    cache_dir: Path | None,
) -> dict[str, Any]:
    dyn_states: list[dict[str, Any]] = []
    static_anchors: list[dict[str, Any]] = []
    static_records: list[dict[str, Any]] = []
    bg_samples: list[np.ndarray] = []
    lidar_frame = "lidar"
    imu_frame = "imu"

    for sm in screen_report["segments"]:
        if not sm.get("usable_for_calibration"):
            continue
        sid = sm["segment_id"]
        i_topic = imu_topic_override or sm["clock_and_contract"]["imu_topic"]
        if kind == "record":
            lookup_id = sm.get("parent_segment_id", sid)
            matched = by_id.get(lookup_id) or by_files.get(
                tuple(sorted(sm["source_files"]))
            )
            if matched is None:
                continue
            rec_files_arg = matched["record_files"]
            canon_arg = None
        else:
            lookup_ids = [sid, sm.get("parent_segment_id")]
            canon_arg = next(
                (
                    canon_by_id[key]
                    for key in lookup_ids
                    if isinstance(key, str) and key in canon_by_id
                ),
                None,
            )
            if canon_arg is None:
                continue
            rec_files_arg = []

        tw = sm.get("time_window_s")
        tw_arg = (float(tw[0]), float(tw[1])) if tw else None
        bundle = _load_or_build_segment_bundle(
            sid=sid,
            classification=sm["classification"],
            embedded_static=sm.get("embedded_static_anchors", []),
            record_files=rec_files_arg,
            canonical_path=canon_arg,
            lidar_topic=lidar_topic,
            imu_topic=i_topic,
            cfg=cfg_single,
            cache_dir=cache_dir,
            time_window_s=tw_arg,
        )
        lidar_frame = bundle["lidar_frame"]
        imu_frame = bundle["imu_frame"]
        if bundle["bg_sample"] is not None:
            bg_samples.append(bundle["bg_sample"])
        if bundle["static_anchor"] is not None:
            static_anchors.append(bundle["static_anchor"])
        if sm["classification"] == "STATIC_ANCHOR":
            static_records.append(
                {
                    "segment_id": sid,
                    "record_files": rec_files_arg,
                    "canonical_path": canon_arg,
                    "lidar_topic": lidar_topic,
                    "imu_topic": i_topic,
                }
            )
        if bundle["dyn_state"] is not None:
            dyn_state = bundle["dyn_state"]
            dyn_state["_source"] = {
                "record_files": rec_files_arg,
                "canonical_path": canon_arg,
                "lidar_topic": lidar_topic,
                "imu_topic": i_topic,
                "time_window_s": tw_arg,
            }
            dyn_states.append(dyn_state)

    return {
        "lidar_frame": lidar_frame,
        "imu_frame": imu_frame,
        "dyn_states": dyn_states,
        "static_anchors": static_anchors,
        "static_records": static_records,
        "bg_0": (
            np.median(np.vstack(bg_samples), axis=0)
            if bg_samples
            else np.zeros(3, dtype=np.float64)
        ),
    }


def _select_holdout_id(
    dyn_states: list[dict[str, Any]], requested: str | None
) -> str | None:
    if requested:
        if any(s["segment_id"] == requested for s in dyn_states):
            return requested
        raise ValueError(f"Requested holdout segment not found: {requested}")
    if len(dyn_states) < 3:
        return None
    bidir = [s["segment_id"] for s in dyn_states if s["classification"] == "TURN_BIDIR"]
    if len(bidir) >= 2:
        return bidir[-1]
    turns = [
        s["segment_id"]
        for s in dyn_states
        if s["classification"] in {"TURN_BIDIR", "TURN_ASYM"}
    ]
    if len(turns) >= 2:
        return turns[-1]
    return dyn_states[-1]["segment_id"]


def _read_static_anchor_scan_pair(
    rec_a: dict[str, Any],
    rec_b: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    from lidar2imu.algorithms.segmented_calib import _read_canonical_scans_and_imu

    def _mid_scan(rec_info: dict[str, Any]) -> np.ndarray:
        if rec_info["canonical_path"] is not None:
            raw = _read_canonical_scans_and_imu(rec_info["canonical_path"])
        else:
            raw = _read_segment_scans_and_imu(
                rec_info["record_files"],
                rec_info["lidar_topic"],
                rec_info["imu_topic"],
            )
        scans = raw["scans_xyz"]
        return scans[len(scans) // 2] if scans else np.zeros((0, 3))

    return _mid_scan(rec_a), _mid_scan(rec_b)


def _load_or_estimate_static_l2l(
    *,
    frame_a: str,
    frame_b: str,
    T_I_A_solo: np.ndarray,
    T_I_B_solo: np.ndarray,
    static_recs_a: list[dict[str, Any]],
    static_recs_b: list[dict[str, Any]],
    cfg: SegmentedDualCalibrationConfig,
) -> tuple[np.ndarray, str, dict[str, np.ndarray]]:
    """Load loop-closed L2L transform T_{A<-B} or estimate via GICP on static."""
    sibling_l2l: dict[str, np.ndarray] = {}
    search_dir = cfg.l2l_dir or (
        cfg.l2l_extrinsic_yaml.parent if cfg.l2l_extrinsic_yaml else None
    )
    if search_dir is not None and search_dir.is_dir():
        for yp in sorted(search_dir.glob("*_extrinsics.yaml")):
            mat, pf, cf, _, _ = load_extrinsics_file(str(yp))
            if pf == frame_a and cf != frame_a:
                sibling_l2l[cf] = mat
            elif cf == frame_a and pf != frame_a:
                sibling_l2l[pf] = np.linalg.inv(mat)

    if cfg.l2l_extrinsic_yaml is not None:
        mat, pf, cf, _, _ = load_extrinsics_file(str(cfg.l2l_extrinsic_yaml))
        if pf == frame_b and cf == frame_a:
            mat = np.linalg.inv(mat)
        return mat, "external_l2l_yaml", sibling_l2l

    if frame_b in sibling_l2l:
        return sibling_l2l[frame_b], "l2l_dir_matched_yaml", sibling_l2l

    import open3d as o3d

    T_seed = np.linalg.inv(T_I_A_solo) @ T_I_B_solo
    if not static_recs_a or not static_recs_b:
        return T_seed, "solo_seed_no_static_anchor", sibling_l2l

    pa, pb = _read_static_anchor_scan_pair(static_recs_a[0], static_recs_b[0])
    if len(pa) < 60 or len(pb) < 60:
        return T_seed, "solo_seed_insufficient_static_pts", sibling_l2l

    pcd_a = o3d.geometry.PointCloud()
    pcd_a.points = o3d.utility.Vector3dVector(pa)
    pcd_a = pcd_a.voxel_down_sample(0.15)
    pcd_a.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.6, max_nn=30))

    pcd_b = o3d.geometry.PointCloud()
    pcd_b.points = o3d.utility.Vector3dVector(pb)
    pcd_b = pcd_b.voxel_down_sample(0.15)
    pcd_b.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.6, max_nn=30))

    T_curr = T_seed.copy()
    for max_corr in (1.1, 0.45, 0.22):
        reg = o3d.pipelines.registration.registration_generalized_icp(
            pcd_b,
            pcd_a,
            max_corr,
            T_curr,
            o3d.pipelines.registration.TransformationEstimationForGeneralizedICP(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
        )
        T_curr = np.asarray(reg.transformation, dtype=np.float64, copy=True)
    T_curr[:3, :3] = _project_so3(T_curr[:3, :3])
    return T_curr, "static_anchor_gicp", sibling_l2l


def _solve_joint_dual_segments(
    dyn_a: list[dict[str, Any]],
    dyn_b: list[dict[str, Any]],
    static_a: list[dict[str, Any]],
    static_b: list[dict[str, Any]],
    *,
    T_I_A_init: np.ndarray,
    T_I_B_init: np.ndarray,
    tau_a_init: float,
    tau_b_init: float,
    bg_a: np.ndarray,
    bg_b: np.ndarray,
    T_A_B_ref: np.ndarray,
    cfg: SegmentedDualCalibrationConfig,
) -> dict[str, Any]:
    """Jointly optimize (T_I_A, T_I_B, tau_A, tau_B) coupled by L2L SE(3) edge."""
    if not dyn_a or not dyn_b:
        raise ValueError("Need usable dynamic segments for both sensors")

    K_a, K_b = len(dyn_a), len(dyn_b)
    g_mag = 9.81
    for st_list in (static_a, static_b):
        if st_list and np.linalg.norm(st_list[0]["gravity_imu"]) > 7.0:
            g_mag = float(np.linalg.norm(st_list[0]["gravity_imu"]))
            break

    def _prep_sensor(dyn_list: list[dict[str, Any]], R_init: np.ndarray):
        wins_all, w_sms, a_sms, w_grads, g0s, Bgs = [], [], [], [], [], []
        for seg in dyn_list:
            wins_all.append(
                _build_preintegration_windows(
                    seg,
                    window_s=cfg.preint_window_s,
                    stride_s=cfg.preint_stride_s,
                )
            )
            w_sm = _zero_phase_smooth(seg["imu_w"], window=7)
            a_sm = _zero_phase_smooth(seg["imu_a"], window=7)
            dt_i = (
                float(np.median(np.diff(seg["imu_t"])))
                if len(seg["imu_t"]) > 1
                else 0.01
            )
            w_sms.append(w_sm)
            a_sms.append(a_sm)
            w_grads.append(np.gradient(w_sm, max(1e-4, dt_i), axis=0))
            gw0 = seg["lid_R"][0] @ (R_init.T @ (-np.median(seg["imu_a"], axis=0)))
            gw0 = gw0 / max(1e-6, float(np.linalg.norm(gw0))) * g_mag
            g0s.append(gw0)
            Bgs.append(_tangent_basis_s2(gw0))
        return wins_all, w_sms, a_sms, w_grads, g0s, Bgs

    prep_a = _prep_sensor(dyn_a, T_I_A_init[:3, :3])
    prep_b = _prep_sensor(dyn_b, T_I_B_init[:3, :3])

    def _ug_pairs(st_list: list[dict[str, Any]]) -> list[tuple[np.ndarray, np.ndarray]]:
        out = []
        for st in st_list:
            if (
                len(st["ground_normals"]) > 0
                and np.linalg.norm(st["gravity_imu"]) > 7.0
            ):
                nl = np.mean(st["ground_normals"], axis=0)
                nl /= max(1e-9, float(np.linalg.norm(nl)))
                out.append((nl, st["gravity_imu"] / np.linalg.norm(st["gravity_imu"])))
        return out

    ug_a = _ug_pairs(static_a)
    ug_b = _ug_pairs(static_b)

    w_l2l_rot = 1.0 / max(1e-4, math.radians(cfg.l2l_rot_sigma_deg))
    w_l2l_trans = 1.0 / max(1e-3, cfg.l2l_trans_sigma_m)
    T_A_B_inv = np.linalg.inv(T_A_B_ref)

    # Global vector: [rot_A(3), T_A(3), rot_B(3), T_B(3), tau_A(1), tau_B(1)]
    x_curr = np.zeros(14 + 8 * (K_a + K_b), dtype=np.float64)
    x_curr[3:6] = T_I_A_init[:3, 3]
    x_curr[9:12] = T_I_B_init[:3, 3]
    x_curr[12] = tau_a_init
    x_curr[13] = tau_b_init

    lb = np.full_like(x_curr, -np.inf)
    ub = np.full_like(x_curr, np.inf)
    lb[0:3], ub[0:3] = -0.8, 0.8
    lb[3:6], ub[3:6] = -12.0, 12.0
    lb[6:9], ub[6:9] = -0.8, 0.8
    lb[9:12], ub[9:12] = -12.0, 12.0
    lb[12:14], ub[12:14] = -0.25, 0.25
    for k in range(K_a + K_b):
        off = 14 + 8 * k
        lb[off : off + 2], ub[off : off + 2] = -0.35, 0.35
        lb[off + 2 : off + 5], ub[off + 2 : off + 5] = -0.60, 0.60
        lb[off + 5 : off + 8], ub[off + 5 : off + 8] = -0.05, 0.05

    R_A_base = _project_so3(T_I_A_init[:3, :3])
    R_B_base = _project_so3(T_I_B_init[:3, :3])

    def _build_precomp(
        dyn_list: list[dict[str, Any]],
        prep: tuple[Any, ...],
        tau_ref: float,
        bg_0: np.ndarray,
        seg_offset: int,
        x_vec: np.ndarray,
    ) -> list[dict[str, Any]]:
        wins_all, w_sms, a_sms, w_grads, g0s, Bgs = prep
        pcs = []
        for k, seg in enumerate(dyn_list):
            off = 14 + 8 * (seg_offset + k)
            ba_ref = x_vec[off + 2 : off + 5]
            bg_ref = bg_0 + x_vec[off + 5 : off + 8]
            t_eval = seg["lid_t"][3:-3]
            w_imu_ref = _interp_vec3(
                seg["imu_t"],
                w_sms[k],
                t_eval + tau_ref,
                require_within_bounds=False,
            )
            dw_dt = _interp_vec3(
                seg["imu_t"],
                w_grads[k],
                t_eval + tau_ref,
                require_within_bounds=False,
            )
            wins = wins_all[k]
            if wins:
                dv0 = np.zeros((len(wins), 3), dtype=np.float64)
                Jba = np.zeros((len(wins), 3, 3), dtype=np.float64)
                Jbg = np.zeros((len(wins), 3, 3), dtype=np.float64)
                jtau = np.zeros((len(wins), 3), dtype=np.float64)
                for wi, win in enumerate(wins):
                    dRc, dvc, jba, jbg, _ = _integrate_imu_dv_with_jac(
                        seg["imu_t"],
                        seg["imu_w"],
                        seg["imu_a"],
                        win["t0"],
                        win["t1"],
                        tau_ref,
                        bg_ref,
                        ba_ref,
                    )
                    f0_s = (
                        _interp_vec3(
                            seg["imu_t"],
                            a_sms[k],
                            np.array([win["t0"] + tau_ref]),
                            require_within_bounds=False,
                        )[0]
                        - ba_ref
                    )
                    f1_s = (
                        _interp_vec3(
                            seg["imu_t"],
                            a_sms[k],
                            np.array([win["t1"] + tau_ref]),
                            require_within_bounds=False,
                        )[0]
                        - ba_ref
                    )
                    w0_s = (
                        _interp_vec3(
                            seg["imu_t"],
                            w_sms[k],
                            np.array([win["t0"] + tau_ref]),
                            require_within_bounds=False,
                        )[0]
                        - bg_ref
                    )
                    dv0[wi], Jba[wi], Jbg[wi] = dvc, jba, jbg
                    jtau[wi] = dRc @ f1_s - f0_s - np.cross(w0_s, dvc)
                R_WL0 = np.asarray([w["R_WL0"] for w in wins], dtype=np.float64)
                R_WL1 = np.asarray([w["R_WL1"] for w in wins], dtype=np.float64)
                v_WL0 = np.asarray([w["v_WL0"] for w in wins], dtype=np.float64)
                v_WL1 = np.asarray([w["v_WL1"] for w in wins], dtype=np.float64)
                w_L0 = np.asarray([w["w_L0"] for w in wins], dtype=np.float64)
                w_L1 = np.asarray([w["w_L1"] for w in wins], dtype=np.float64)
                dt_w = np.asarray([w["dt"] for w in wins], dtype=np.float64)[:, None]
            else:
                dv0 = np.zeros((0, 3))
                Jba = Jbg = np.zeros((0, 3, 3))
                jtau = np.zeros((0, 3))
                R_WL0 = R_WL1 = np.zeros((0, 3, 3))
                v_WL0 = v_WL1 = w_L0 = w_L1 = np.zeros((0, 3))
                dt_w = np.zeros((0, 1))
            pcs.append(
                {
                    "lid_w": seg["lid_w"][3:-3],
                    "w_imu_ref": w_imu_ref,
                    "dw_dt": dw_dt,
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
                    "gw0": g0s[k],
                    "Bg": Bgs[k],
                }
            )
        return pcs

    sol = None
    for outer in range(6):
        tau_a_ref = float(x_curr[12])
        tau_b_ref = float(x_curr[13])
        pc_a = _build_precomp(dyn_a, prep_a, tau_a_ref, bg_a, 0, x_curr)
        pc_b = _build_precomp(dyn_b, prep_b, tau_b_ref, bg_b, K_a, x_curr)

        def _residuals(x: np.ndarray) -> np.ndarray:
            R_A = _project_so3(Rot.from_rotvec(x[0:3]).as_matrix() @ R_A_base)
            t_A = x[3:6]
            R_B = _project_so3(Rot.from_rotvec(x[6:9]).as_matrix() @ R_B_base)
            t_B = x[9:12]
            t_IL_A = -(R_A.T @ t_A)
            t_IL_B = -(R_B.T @ t_B)
            dtau_a = float(x[12]) - tau_a_ref
            dtau_b = float(x[13]) - tau_b_ref
            chunks: list[np.ndarray] = []

            for nl, ug in ug_a:
                chunks.append((R_A @ nl - ug) / 0.02)
            for nl, ug in ug_b:
                chunks.append((R_B @ nl - ug) / 0.02)

            for pcs, R_u, t_il_u, dtau_u, bg_u, seg_off in (
                (pc_a, R_A, t_IL_A, dtau_a, bg_a, 0),
                (pc_b, R_B, t_IL_B, dtau_b, bg_b, K_a),
            ):
                for k, pc in enumerate(pcs):
                    off = 14 + 8 * (seg_off + k)
                    gw = (
                        Rot.from_rotvec(pc["Bg"] @ x[off : off + 2]).as_matrix()
                        @ pc["gw0"]
                    )
                    ba_k = x[off + 2 : off + 5]
                    bg_k = bg_u + x[off + 5 : off + 8]
                    w_imu = pc["w_imu_ref"] + dtau_u * pc["dw_dt"]
                    chunks.append(
                        ((pc["lid_w"] @ R_u.T) - (w_imu - bg_k)).ravel() / 0.025
                    )
                    if len(pc["dv0"]):
                        dv_imu = (
                            pc["dv0"]
                            + np.einsum("wij,j->wi", pc["Jba"], ba_k - pc["ba_ref"])
                            + np.einsum("wij,j->wi", pc["Jbg"], bg_k - pc["bg_ref"])
                            + dtau_u * pc["jtau"]
                        )
                        v1 = pc["v_WL1"] + np.einsum(
                            "wij,wj->wi", pc["R_WL1"], np.cross(pc["w_L1"], t_il_u)
                        )
                        v0 = pc["v_WL0"] + np.einsum(
                            "wij,wj->wi", pc["R_WL0"], np.cross(pc["w_L0"], t_il_u)
                        )
                        dv_loc = np.einsum(
                            "wji,wj->wi",
                            pc["R_WL0"],
                            v1 - v0 - pc["dt_w"] * gw[None, :],
                        )
                        chunks.append((dv_imu - (dv_loc @ R_u.T)).ravel() / 0.15)
                    chunks.append(x[off : off + 2] / 0.25)
                    chunks.append(ba_k / 0.25)
                    chunks.append(x[off + 5 : off + 8] / 0.015)

            # L2L SE(3) edge factor in right-source tangent: Log(inv(T_ref) @ T_pred)
            T_I_A = np.eye(4, dtype=np.float64)
            T_I_A[:3, :3], T_I_A[:3, 3] = R_A, t_A
            T_I_B = np.eye(4, dtype=np.float64)
            T_I_B[:3, :3], T_I_B[:3, 3] = R_B, t_B
            xi_l2l = se3_log6(T_A_B_inv @ np.linalg.inv(T_I_A) @ T_I_B)
            chunks.append(xi_l2l[0:3] * w_l2l_rot)
            chunks.append(xi_l2l[3:6] * w_l2l_trans)

            # Physical t_z prior(s)
            sig_z = max(1e-3, cfg.t_z_prior_sigma_m)
            if cfg.t_z_prior_a_m is not None:
                chunks.append(np.array([(t_A[2] - cfg.t_z_prior_a_m) / sig_z]))
            if cfg.t_z_prior_b_m is not None:
                chunks.append(np.array([(t_B[2] - cfg.t_z_prior_b_m) / sig_z]))
            if cfg.t_z_prior_a_m is None and cfg.t_z_prior_b_m is None:
                chunks.append(np.array([0.5 * (t_A[2] + t_B[2]) / sig_z]))

            # Tight soft synchronization prior between co-clocked LiDARs
            chunks.append(np.array([(float(x[12]) - float(x[13])) / 0.005]))
            return np.concatenate(chunks)

        prev_t_a, prev_t_b = x_curr[3:6].copy(), x_curr[9:12].copy()
        sol = least_squares(
            _residuals,
            x_curr,
            bounds=(lb, ub),
            loss="huber",
            f_scale=2.0,
            max_nfev=80,
        )
        R_A_base = _project_so3(Rot.from_rotvec(sol.x[0:3]).as_matrix() @ R_A_base)
        R_B_base = _project_so3(Rot.from_rotvec(sol.x[6:9]).as_matrix() @ R_B_base)
        dtau_step = max(
            abs(float(sol.x[12]) - tau_a_ref), abs(float(sol.x[13]) - tau_b_ref)
        )
        dt_step = max(
            float(np.linalg.norm(sol.x[3:6] - prev_t_a)),
            float(np.linalg.norm(sol.x[9:12] - prev_t_b)),
        )
        drot_step = max(
            float(np.linalg.norm(sol.x[0:3])), float(np.linalg.norm(sol.x[6:9]))
        )
        x_curr = sol.x.copy()
        x_curr[0:3] = 0.0
        x_curr[6:9] = 0.0
        if outer >= 1 and dtau_step < 3e-4 and dt_step < 1e-3 and drot_step < 1e-3:
            break

    assert sol is not None
    T_I_A = np.eye(4, dtype=np.float64)
    T_I_A[:3, :3], T_I_A[:3, 3] = R_A_base, x_curr[3:6]
    T_I_B = np.eye(4, dtype=np.float64)
    T_I_B[:3, :3], T_I_B[:3, 3] = R_B_base, x_curr[9:12]
    tau_a, tau_b = float(x_curr[12]), float(x_curr[13])

    # Schur-complement marginalization for 14D joint globals & cm/diff split
    J = sol.jac
    H = J.T @ J
    H_gg = H[:14, :14]
    H_gn = H[:14, 14:]
    H_nn = H[14:, 14:]
    if H_nn.size > 0:
        H_marg = (
            H_gg - H_gn @ np.linalg.pinv(H_nn + 1e-6 * np.eye(H_nn.shape[0])) @ H_gn.T
        )
    else:
        H_marg = H_gg
    cov_14 = np.linalg.pinv(0.5 * (H_marg + H_marg.T) + 1e-6 * np.eye(14))

    # Project [rot_A(0:3), t_A(3:6), rot_B(6:9), t_B(9:12), tau_A(12), tau_B(13)]
    P_cm = np.zeros((7, 14), dtype=np.float64)
    P_diff = np.zeros((7, 14), dtype=np.float64)
    P_cm[0:3, 0:3] = P_cm[0:3, 6:9] = 0.5 * np.eye(3)
    P_cm[3:6, 3:6] = P_cm[3:6, 9:12] = 0.5 * np.eye(3)
    P_cm[6, 12] = P_cm[6, 13] = 0.5
    P_diff[0:3, 0:3], P_diff[0:3, 6:9] = np.eye(3), -np.eye(3)
    P_diff[3:6, 3:6], P_diff[3:6, 9:12] = np.eye(3), -np.eye(3)
    P_diff[6, 12], P_diff[6, 13] = 1.0, -1.0

    cov_cm = P_cm @ cov_14 @ P_cm.T
    cov_diff = P_diff @ cov_14 @ P_diff.T

    def _std_dict(cov_mat: np.ndarray) -> dict[str, Any]:
        return {
            "rotation_deg": [
                round(math.degrees(math.sqrt(max(0.0, float(cov_mat[i, i])))), 4)
                for i in range(3)
            ],
            "translation_m": [
                round(math.sqrt(max(0.0, float(cov_mat[i, i]))), 4) for i in range(3, 6)
            ],
            "time_offset_ms": round(math.sqrt(max(0.0, float(cov_mat[6, 6]))) * 1e3, 3),
        }

    return {
        "T_I_A": T_I_A,
        "T_I_B": T_I_B,
        "tau_a_s": tau_a,
        "tau_b_s": tau_b,
        "sol_a": {
            "T_I_L": T_I_A,
            "R_LI": T_I_A[:3, :3],
            "T_LI": T_I_A[:3, 3],
            "t_IL": -(T_I_A[:3, :3].T @ T_I_A[:3, 3]),
            "tau_s": tau_a,
            "rpy_xyz_deg": [
                float(v)
                for v in Rot.from_matrix(T_I_A[:3, :3]).as_euler("xyz", degrees=True)
            ],
        },
        "sol_b": {
            "T_I_L": T_I_B,
            "R_LI": T_I_B[:3, :3],
            "T_LI": T_I_B[:3, 3],
            "t_IL": -(T_I_B[:3, :3].T @ T_I_B[:3, 3]),
            "tau_s": tau_b,
            "rpy_xyz_deg": [
                float(v)
                for v in Rot.from_matrix(T_I_B[:3, :3]).as_euler("xyz", degrees=True)
            ],
        },
        "common_mode_std": _std_dict(cov_cm),
        "differential_std": _std_dict(cov_diff),
        "solver": {
            "success": bool(sol.success),
            "cost": float(sol.cost),
            "nfev": int(sol.nfev),
            "outer_iters": outer + 1,
        },
    }


def _evaluate_dual_static_and_turn_overlays(
    *,
    static_recs_a: list[dict[str, Any]],
    static_recs_b: list[dict[str, Any]],
    holdout_a: dict[str, Any] | None,
    holdout_b: dict[str, Any] | None,
    bg_a: np.ndarray,
    bg_b: np.ndarray,
    T_I_A_solo: np.ndarray,
    T_I_B_solo: np.ndarray,
    T_I_A_joint: np.ndarray,
    T_I_B_joint: np.ndarray,
    tau_a_solo: float,
    tau_b_solo: float,
    tau_a_joint: float,
    tau_b_joint: float,
    output_dir: Path,
) -> dict[str, Any]:
    """Compute static dual PCD/wall gaps + unseen turn pure-IMU dual submaps."""
    pcd_dir = output_dir / "pointclouds"
    pcd_dir.mkdir(parents=True, exist_ok=True)

    static_rows: list[dict[str, Any]] = []
    best_static_plot: dict[str, Any] | None = None
    best_score = -1

    for ra, rb in zip(static_recs_a, static_recs_b):
        raw_a, raw_b = _read_static_anchor_scan_pair(ra, rb)
        if len(raw_a) < 60 or len(raw_b) < 60:
            continue
        pa_s, _ = _filter_range(raw_a @ T_I_A_solo[:3, :3].T + T_I_A_solo[:3, 3])
        pb_s, _ = _filter_range(raw_b @ T_I_B_solo[:3, :3].T + T_I_B_solo[:3, 3])
        pa_j, _ = _filter_range(raw_a @ T_I_A_joint[:3, :3].T + T_I_A_joint[:3, 3])
        pb_j, _ = _filter_range(raw_b @ T_I_B_joint[:3, :3].T + T_I_B_joint[:3, 3])

        def _gnd_and_walls(pa: np.ndarray, pb: np.ndarray):
            zh = float(np.percentile(np.concatenate([pa[:, 2], pb[:, 2]]), 12))
            na, da, ga = _fit_ground_plane_ransac(pa, z_hint=zh)
            nb, db, gb = _fit_ground_plane_ransac(pb, z_hint=zh)
            g_ang = float(math.degrees(math.acos(np.clip(float(na @ nb), -1.0, 1.0))))
            ref = 0.5 * (ga.mean(axis=0) + gb.mean(axis=0))
            za = (-da - na[0] * ref[0] - na[1] * ref[1]) / max(1e-6, float(na[2]))
            zb = (-db - nb[0] * ref[0] - nb[1] * ref[1]) / max(1e-6, float(nb[2]))
            n_mid = 0.5 * (na + nb)
            n_mid = n_mid / max(1e-9, float(np.linalg.norm(n_mid)))
            z_res_a = (ga - ref) @ n_mid
            z_res_b = (gb - ref) @ n_mid
            walls = _extract_orthogonal_wall_slices(pa, pb, z_ground=zh)
            return g_ang, abs(float((za - zb) * 100.0)), walls, z_res_a, z_res_b

        ang_s, zgap_s, walls_s, _, _ = _gnd_and_walls(pa_s, pb_s)
        ang_j, zgap_j, walls_j, gaz_j, gbz_j = _gnd_and_walls(pa_j, pb_j)
        max_w_s = max((w["abs_normal_gap_cm"] for w in walls_s), default=0.0)
        max_w_j = max((w["abs_normal_gap_cm"] for w in walls_j), default=0.0)
        static_rows.append(
            {
                "segment_id": ra["segment_id"],
                "solo_ground_angle_deg": round(ang_s, 3),
                "solo_ground_z_gap_cm": round(zgap_s, 2),
                "solo_max_wall_gap_cm": round(max_w_s, 2),
                "joint_ground_angle_deg": round(ang_j, 3),
                "joint_ground_z_gap_cm": round(zgap_j, 2),
                "joint_max_wall_gap_cm": round(max_w_j, 2),
                "joint_wall_gaps_cm": [
                    round(w["abs_normal_gap_cm"], 2) for w in walls_j
                ],
            }
        )
        score = len(walls_j) * 1000 + min(len(pa_j), len(pb_j))
        if score > best_score:
            best_score = score
            best_static_plot = {
                "segment_id": ra["segment_id"],
                "pa_s": pa_s,
                "pb_s": pb_s,
                "walls_s": walls_s,
                "pa_j": pa_j,
                "pb_j": pb_j,
                "walls_j": walls_j,
                "gaz_j": gaz_j,
                "gbz_j": gbz_j,
                "ground_angle_j": ang_j,
                "ground_z_gap_j": zgap_j,
            }

    pcd_paths: dict[str, str] = {}
    if best_static_plot is not None:
        pcd_paths["static_solo"] = str(
            write_colored_dual_pcd(
                best_static_plot["pa_s"],
                best_static_plot["pb_s"],
                pcd_dir / "static_dual_solo_imu.pcd",
            ).resolve()
        )
        pcd_paths["static_joint"] = str(
            write_colored_dual_pcd(
                best_static_plot["pa_j"],
                best_static_plot["pb_j"],
                pcd_dir / "static_dual_joint_imu.pcd",
            ).resolve()
        )

    # Pure-IMU strapdown dual-LiDAR submap on unseen Holdout turning window
    turn_dual_metrics: dict[str, Any] | None = None
    turn_plot_data: dict[str, Any] | None = None
    if (
        holdout_a is not None
        and holdout_b is not None
        and holdout_a.get("scans_xyz")
        and holdout_b.get("scans_xyz")
    ):
        scans_a = holdout_a["scans_xyz"]
        scans_b = holdout_b["scans_xyz"]
        lt_a, lt_b = holdout_a["lid_t"], holdout_b["lid_t"]
        span = min(len(lt_a) - 2, 24)
        best_i0, best_ang = 0, -1.0
        for i in range(0, max(1, len(lt_a) - span)):
            dR = holdout_a["lid_R"][i].T @ holdout_a["lid_R"][i + span]
            ang = float(np.degrees(Rot.from_matrix(_project_so3(dR)).magnitude()))
            if ang > best_ang:
                best_ang, best_i0 = ang, i
        i1 = min(len(lt_a) - 1, best_i0 + span)
        t0, t1 = float(lt_a[best_i0]), float(lt_a[i1])

        def _strapdown_dual(
            T_A: np.ndarray, T_B: np.ndarray, tau_a_u: float, tau_b_u: float
        ) -> tuple[np.ndarray, np.ndarray, float | None, list[dict[str, Any]]]:
            R_A, p_A = T_A[:3, :3], T_A[:3, 3]
            R_B, p_B = T_B[:3, :3], T_B[:3, 3]
            t_il_a = -(R_A.T @ p_A)
            t_s_a = t0 + tau_a_u
            t_e_a = t1 + tau_a_u
            v_i0 = R_A @ (
                holdout_a["lid_R"][best_i0].T @ holdout_a["lid_v"][best_i0]
                + np.cross(holdout_a["lid_w"][best_i0], t_il_a)
            )
            dR01 = holdout_a["lid_R"][best_i0].T @ holdout_a["lid_R"][i1]
            v_i1 = (R_A @ dR01 @ R_A.T) @ (
                R_A
                @ (
                    holdout_a["lid_R"][i1].T @ holdout_a["lid_v"][i1]
                    + np.cross(holdout_a["lid_w"][i1], t_il_a)
                )
            )
            R_I0_W = R_A @ holdout_a["lid_R"][best_i0].T
            p_I_w = holdout_a["lid_p"][best_i0 : i1 + 1] + np.einsum(
                "nij,j->ni", holdout_a["lid_R"][best_i0 : i1 + 1], t_il_a
            )
            p_imu_obs = (p_I_w - p_I_w[0]) @ R_I0_W.T
            t_imu_obs = lt_a[best_i0 : i1 + 1] + tau_a_u
            traj = _integrate_short_imu_trajectory(
                holdout_a["imu_t"],
                holdout_a["imu_w"],
                holdout_a["imu_a"],
                t_start=t_s_a,
                t_end=t_e_a,
                gyro_bias=bg_a,
                acc_bias=np.zeros(3, dtype=np.float64),
                v_imu_start=v_i0,
                v_imu_end=v_i1,
                p_imu_obs=p_imu_obs,
                t_imu_obs=t_imu_obs,
            )
            ts = traj["t"]
            pos = traj["pos"]
            rv = traj["rotvec"]

            pts_a_w, pts_b_w = [], []
            for si in range(best_i0, i1 + 1):
                t_sa = float(lt_a[si]) + tau_a_u
                R_sa = Rot.from_rotvec(
                    np.array([np.interp(t_sa, ts, rv[:, ax]) for ax in range(3)])
                ).as_matrix()
                p_sa = np.array([np.interp(t_sa, ts, pos[:, ax]) for ax in range(3)])
                pa_s = scans_a[si]
                if len(pa_s) > 3500:
                    pa_s = pa_s[:: max(1, len(pa_s) // 3500)]
                pts_a_w.append((pa_s @ R_A.T + p_A) @ R_sa.T + p_sa)

                ib = int(np.argmin(np.abs((lt_b + tau_b_u) - t_sa)))
                if abs(float(lt_b[ib] + tau_b_u) - t_sa) <= 0.08:
                    t_sb = float(lt_b[ib]) + tau_b_u
                    R_sb = Rot.from_rotvec(
                        np.array([np.interp(t_sb, ts, rv[:, ax]) for ax in range(3)])
                    ).as_matrix()
                    p_sb = np.array(
                        [np.interp(t_sb, ts, pos[:, ax]) for ax in range(3)]
                    )
                    pb_s = scans_b[ib]
                    if len(pb_s) > 3500:
                        pb_s = pb_s[:: max(1, len(pb_s) // 3500)]
                    pts_b_w.append((pb_s @ R_B.T + p_B) @ R_sb.T + p_sb)

            ca = np.vstack(pts_a_w)
            cb = np.vstack(pts_b_w) if pts_b_w else np.zeros((0, 3))
            zh = float(np.percentile(ca[:, 2], 10))
            walls = (
                _extract_orthogonal_wall_slices(ca, cb, z_ground=zh)
                if len(cb) > 60
                else []
            )
            comb_std = (
                float(np.median([w["combined_plane_std_cm"] for w in walls]))
                if walls
                else None
            )
            return ca, cb, comb_std, walls

        T_A_zero = np.eye(4)
        T_A_zero[:3, :3] = T_I_A_joint[:3, :3]
        T_B_zero = np.eye(4)
        T_B_zero[:3, :3] = T_I_B_joint[:3, :3]
        ca_z, cb_z, std_z, walls_z = _strapdown_dual(T_A_zero, T_B_zero, 0.0, 0.0)
        ca_s, cb_s, std_s, walls_s = _strapdown_dual(
            T_I_A_solo, T_I_B_solo, tau_a_solo, tau_b_solo
        )
        ca_j, cb_j, std_j, walls_j = _strapdown_dual(
            T_I_A_joint, T_I_B_joint, tau_a_joint, tau_b_joint
        )
        pcd_paths["turn_dual_solo"] = str(
            write_colored_dual_pcd(
                ca_s, cb_s, pcd_dir / "turn_dual_solo_imu.pcd"
            ).resolve()
        )
        pcd_paths["turn_dual_joint"] = str(
            write_colored_dual_pcd(
                ca_j, cb_j, pcd_dir / "turn_dual_pure_imu_deskew.pcd"
            ).resolve()
        )
        turn_dual_metrics = {
            "holdout_segment_id": holdout_a["segment_id"],
            "turn_angle_deg": round(best_ang, 2),
            "zero_lever_combined_wall_std_cm": (
                round(std_z, 2) if std_z is not None else None
            ),
            "solo_combined_wall_std_cm": (
                round(std_s, 2) if std_s is not None else None
            ),
            "joint_combined_wall_std_cm": (
                round(std_j, 2) if std_j is not None else None
            ),
            "joint_wall_gaps_cm": [round(w["abs_normal_gap_cm"], 2) for w in walls_j],
        }
        turn_plot_data = {
            "ca_z": ca_z,
            "cb_z": cb_z,
            "walls_z": walls_z,
            "ca_s": ca_s,
            "cb_s": cb_s,
            "walls_s": walls_s,
            "ca_j": ca_j,
            "cb_j": cb_j,
            "walls_j": walls_j,
        }

    return {
        "static_overlays": static_rows,
        "best_static_plot": best_static_plot,
        "turn_dual_metrics": turn_dual_metrics,
        "turn_plot_data": turn_plot_data,
        "pointclouds": pcd_paths,
    }


def _analyze_chassis_rectangle(corners: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compute IMU-vs-chassis yaw skew and collinearity in chassis frame."""
    if {"left_front", "left_back", "right_front", "right_back"}.issubset(corners):
        p_lf = corners["left_front"][:3, 3]
        p_lb = corners["left_back"][:3, 3]
        p_rf = corners["right_front"][:3, 3]
        p_rb = corners["right_back"][:3, 3]
        v_l = p_lf - p_lb
        v_r = p_rf - p_rb
        az_l = math.degrees(math.atan2(-float(v_l[0]), float(v_l[1])))
        az_r = math.degrees(math.atan2(-float(v_r[0]), float(v_r[1])))
        yaw_deg = 0.5 * (az_l + az_r)
        R_c_i = Rot.from_euler("z", -math.radians(yaw_deg)).as_matrix()
        c_lf, c_lb = R_c_i @ p_lf, R_c_i @ p_lb
        c_rf, c_rb = R_c_i @ p_rf, R_c_i @ p_rb
        return {
            "has_four_corners": True,
            "chassis_yaw_in_imu_deg": round(yaw_deg, 3),
            "left_length_m": round(float(np.linalg.norm(v_l)), 4),
            "right_length_m": round(float(np.linalg.norm(v_r)), 4),
            "front_width_m": round(float(np.linalg.norm(p_rf - p_lf)), 4),
            "back_width_m": round(float(np.linalg.norm(p_rb - p_lb)), 4),
            "left_collinear_x_diff_mm": round(abs(float(c_lf[0] - c_lb[0])) * 1e3, 2),
            "right_collinear_x_diff_mm": round(abs(float(c_rf[0] - c_rb[0])) * 1e3, 2),
            "chassis_aligned_xy_m": {
                "left_front": [round(float(c_lf[0]), 4), round(float(c_lf[1]), 4)],
                "left_back": [round(float(c_lb[0]), 4), round(float(c_lb[1]), 4)],
                "right_front": [round(float(c_rf[0]), 4), round(float(c_rf[1]), 4)],
                "right_back": [round(float(c_rb[0]), 4), round(float(c_rb[1]), 4)],
            },
        }
    return {"has_four_corners": False}


def _render_dual_diagnostic_figures(
    *,
    overlays: dict[str, Any],
    joint_sol: dict[str, Any],
    solo_a: dict[str, Any],
    solo_b: dict[str, Any],
    T_A_B_ref: np.ndarray,
    sibling_l2l: dict[str, np.ndarray],
    chassis_geom: dict[str, Any],
    ablation_rows: dict[str, Any],
    loso_rows: list[dict[str, Any]],
    holdout_a_m: dict[str, Any] | None,
    holdout_b_m: dict[str, Any] | None,
    frame_a: str,
    frame_b: str,
    output_dir: Path,
) -> dict[str, str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return {}

    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    # Fig 1: Static dual overlay (2x3: BEV, Ground Z hist, Wall 1, Wall 2)
    bs = overlays.get("best_static_plot")
    if bs is not None:
        fig1, axes = plt.subplots(2, 3, figsize=(16.0, 9.2), dpi=150)
        for col_i, (tag, pa, pb) in enumerate(
            [
                ("Solo L2I", bs["pa_s"], bs["pb_s"]),
                ("Joint 2xL2I + L2L", bs["pa_j"], bs["pb_j"]),
            ]
        ):
            ax_bev = axes[0, col_i]
            ax_bev.scatter(
                pa[::4, 0],
                pa[::4, 1],
                s=1.5,
                c=[COLOR_SENSOR_A],
                alpha=0.5,
                label=frame_a,
            )
            ax_bev.scatter(
                pb[::4, 0],
                pb[::4, 1],
                s=1.5,
                c=[COLOR_SENSOR_B],
                alpha=0.5,
                label=frame_b,
            )
            ax_bev.set_xlim(-22, 22)
            ax_bev.set_ylim(-22, 22)
            ax_bev.set_aspect("equal")
            ax_bev.set_title(f"{tag} Static Dual BEV ({bs['segment_id']})")
            ax_bev.set_xlabel("IMU X (m)")
            ax_bev.set_ylabel("IMU Y (m)")
            ax_bev.legend(markerscale=4, fontsize=8)
            ax_bev.grid(True, alpha=0.3)

        ax_gnd = axes[0, 2]
        gaz = bs["gaz_j"]
        gbz = bs["gbz_j"]
        ax_gnd.hist(
            gaz * 100.0,
            bins=32,
            density=True,
            alpha=0.55,
            color=COLOR_SENSOR_A,
            label=frame_a,
        )
        ax_gnd.hist(
            gbz * 100.0,
            bins=32,
            density=True,
            alpha=0.55,
            color=COLOR_SENSOR_B,
            label=frame_b,
        )
        ax_gnd.set_title(
            f"Joint Ground-Plane Height Residual\n"
            f"(tilt={bs['ground_angle_j']:.2f}°, "
            f"Δz={bs['ground_z_gap_j']:.2f} cm)"
        )
        ax_gnd.set_xlabel("Plane-Normal Ground Offset (cm)")
        ax_gnd.set_ylabel("Density")
        ax_gnd.legend(fontsize=8)
        ax_gnd.grid(True, alpha=0.3)

        def _plot_wall(ax_w, wall_dict: dict[str, Any] | None, title: str) -> None:
            if wall_dict is None:
                ax_w.text(0.5, 0.5, "No shared wall slice", ha="center")
                ax_w.axis("off")
                return
            ax_w.scatter(
                wall_dict["u_a_m"],
                wall_dict["n_a_cm"],
                s=8,
                c=[COLOR_SENSOR_A],
                alpha=0.7,
                label=f"{frame_a}",
            )
            ax_w.scatter(
                wall_dict["u_b_m"],
                wall_dict["n_b_cm"],
                s=8,
                c=[COLOR_SENSOR_B],
                alpha=0.7,
                label=f"{frame_b}",
            )
            az = wall_dict["normal_azimuth_deg"]
            gap_v = wall_dict["abs_normal_gap_cm"]
            ax_w.set_title(f"{title}\n(az={az:.0f}°, gap={gap_v:.2f} cm)")
            ax_w.set_xlabel("Along-Wall u (m)")
            ax_w.set_ylabel("Normal Offset (cm)")
            ax_w.legend(fontsize=8)
            ax_w.grid(True, alpha=0.3)

        ws_s = bs["walls_s"]
        ws_j = bs["walls_j"]
        _plot_wall(axes[1, 0], ws_s[0] if ws_s else None, "Solo Wall Slice 1")
        _plot_wall(axes[1, 1], ws_j[0] if ws_j else None, "Joint Wall Slice 1")
        _plot_wall(
            axes[1, 2],
            ws_j[1] if len(ws_j) > 1 else None,
            "Joint Orthogonal Wall 2",
        )
        fig1.tight_layout()
        p1 = diag_dir / "fig1_dual_static_overlay.png"
        fig1.savefig(p1)
        plt.close(fig1)
        written["fig1_static"] = str(p1.resolve())

    # Fig 2: Unseen S-turn Holdout Pure-IMU 100Hz strapdown submap comparison
    tpd = overlays.get("turn_plot_data")
    tdm = overlays.get("turn_dual_metrics")
    if tpd is not None and tdm is not None:
        fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5.0), dpi=150)
        ref_walls = tpd["walls_j"] or tpd["walls_s"] or tpd["walls_z"]
        cx, cy = ref_walls[0]["center_xy_m"] if ref_walls else [0.0, 0.0]
        panels = [
            (
                "Zero Lever / Lag",
                tpd["ca_z"],
                tpd["cb_z"],
                tdm["zero_lever_combined_wall_std_cm"],
            ),
            ("Solo L2I", tpd["ca_s"], tpd["cb_s"], tdm["solo_combined_wall_std_cm"]),
            (
                "Joint 2xL2I + L2L",
                tpd["ca_j"],
                tpd["cb_j"],
                tdm["joint_combined_wall_std_cm"],
            ),
        ]
        for ax, (title, ca, cb, std_val) in zip(axes2, panels):
            ma = (
                (np.abs(ca[:, 0] - cx) <= 6.0)
                & (np.abs(ca[:, 1] - cy) <= 6.0)
                & (ca[:, 2] > -0.6)
            )
            mb = (
                (np.abs(cb[:, 0] - cx) <= 6.0)
                & (np.abs(cb[:, 1] - cy) <= 6.0)
                & (cb[:, 2] > -0.6)
            )
            va = ca[ma] if int(np.sum(ma)) >= 20 else ca[ca[:, 2] > -0.6]
            vb = cb[mb] if int(np.sum(mb)) >= 20 else cb[cb[:, 2] > -0.6]
            ax.scatter(
                va[::2, 0],
                va[::2, 1],
                s=3.5,
                c=[COLOR_SENSOR_A],
                alpha=0.55,
                label=frame_a,
            )
            ax.scatter(
                vb[::2, 0],
                vb[::2, 1],
                s=3.5,
                c=[COLOR_SENSOR_B],
                alpha=0.55,
                label=frame_b,
            )
            ax.set_aspect("equal", adjustable="datalim")
            std_str = (
                f"σ={std_val:.2f} cm"
                if std_val is not None
                else "unmatched / no shared wall"
            )
            ax.set_title(f"{title}\n({std_str})")
            ax.set_xlabel("Local I0 X (m)")
            ax.set_ylabel("Local I0 Y (m)")
            ax.legend(fontsize=7.5, markerscale=2)
            ax.grid(True, alpha=0.3)
        fig2.suptitle(
            "Unseen Holdout Pure-IMU 100Hz Turn Submap "
            f"({tdm['holdout_segment_id']}, Δψ={tdm['turn_angle_deg']}°)"
        )
        fig2.tight_layout()
        p2 = diag_dir / "fig2_dual_turn_pure_imu_submap.png"
        fig2.savefig(p2)
        plt.close(fig2)
        written["fig2_turn_submap"] = str(p2.resolve())

    # Fig 3: 4-corner truck geometry around Center IMU + CM vs Diff uncertainty
    fig3, (ax_geom, ax_unc) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
    T_A_j = joint_sol["T_I_A"]
    T_B_j = joint_sol["T_I_B"]
    corners: dict[str, np.ndarray] = {frame_a: T_A_j, frame_b: T_B_j}
    for cname, T_rel in sibling_l2l.items():
        if cname not in corners:
            corners[cname] = T_A_j @ T_rel

    xs = [float(T[0, 3]) for T in corners.values()]
    ys = [float(T[1, 3]) for T in corners.values()]
    if len(corners) >= 3:
        pts_2d = np.array([[float(T[0, 3]), float(T[1, 3])] for T in corners.values()])
        ctr = pts_2d.mean(axis=0)
        ang_ord = np.argsort(np.arctan2(pts_2d[:, 1] - ctr[1], pts_2d[:, 0] - ctr[0]))
        poly = np.vstack([pts_2d[ang_ord], pts_2d[ang_ord[0]]])
        ax_geom.plot(poly[:, 0], poly[:, 1], "--", color="#888888", lw=1.2)
    ax_geom.scatter(
        [0.0],
        [0.0],
        c="black",
        marker="*",
        s=180,
        zorder=5,
        label="Center IMU (0,0)",
    )
    # Also tighten fig3 corner labels so left/right labels never overlap
    for cname, T_c in corners.items():
        px, py = float(T_c[0, 3]), float(T_c[1, 3])
        hx, hy = float(T_c[0, 0]), float(T_c[1, 0])
        col = (
            "#d95f02"
            if cname == frame_a
            else ("#1b9e77" if cname == frame_b else "#386cb0")
        )
        ax_geom.scatter([px], [py], c=col, s=90, zorder=4)
        ax_geom.arrow(
            px,
            py,
            0.9 * hx,
            0.9 * hy,
            head_width=0.18,
            color=col,
            length_includes_head=True,
        )
        is_left = px < float(np.mean(xs))
        ax_geom.text(
            px + (-0.25 if is_left else 0.25),
            py + (0.25 if py >= 0 else -0.35),
            f"{cname}\n({px:+.2f},{py:+.2f})",
            fontsize=7.5,
            ha="right" if is_left else "left",
            va="bottom" if py >= 0 else "top",
        )
    ax_geom.scatter(
        [float(solo_a["T_LI"][0]), float(solo_b["T_LI"][0])],
        [float(solo_a["T_LI"][1]), float(solo_b["T_LI"][1])],
        c="gray",
        marker="x",
        s=70,
        label="Solo L2I",
    )
    ax_geom.set_xlim(min(xs + [-1.5]) - 2.6, max(xs + [3.0]) + 2.8)
    ax_geom.set_ylim(min(ys + [-7.5]) - 3.6, max(ys + [7.5]) + 2.2)
    ax_geom.set_aspect("equal")
    title_geom = "Center-IMU Vehicle Geometry (RFU Top-Down)"
    if chassis_geom.get("has_four_corners"):
        cyaw = chassis_geom["chassis_yaw_in_imu_deg"]
        lcol = chassis_geom["left_collinear_x_diff_mm"]
        rcol = chassis_geom["right_collinear_x_diff_mm"]
        title_geom += (
            f"\nChassis-vs-IMU Yaw={cyaw:+.2f}° | "
            f"Collinear={lcol:.1f}/{rcol:.1f} mm"
        )
    ax_geom.set_title(title_geom, fontsize=10)
    ax_geom.set_xlabel("IMU +X Right (m)")
    ax_geom.set_ylabel("IMU +Y Forward (m)")
    ax_geom.legend(fontsize=8, loc="lower center", ncol=2)
    ax_geom.grid(True, alpha=0.3)

    cm = joint_sol["common_mode_std"]
    df = joint_sol["differential_std"]
    labels = [
        "Roll (°)",
        "Pitch (°)",
        "Yaw (°)",
        "X (cm)",
        "Y (cm)",
        "Z (cm)",
        "τ (ms)",
    ]
    cm_vals = (
        cm["rotation_deg"]
        + [v * 100.0 for v in cm["translation_m"]]
        + [cm["time_offset_ms"]]
    )
    df_vals = (
        df["rotation_deg"]
        + [v * 100.0 for v in df["translation_m"]]
        + [df["time_offset_ms"]]
    )
    xp = np.arange(len(labels))
    ax_unc.bar(
        xp - 0.18,
        cm_vals,
        width=0.36,
        color="#386cb0",
        label="Common-Mode 1σ (Rig vs IMU)",
    )
    ax_unc.bar(
        xp + 0.18,
        df_vals,
        width=0.36,
        color="#1b9e77",
        label="Differential 1σ (L2L Locked)",
    )
    for i, (vc, vd) in enumerate(zip(cm_vals, df_vals)):
        ax_unc.text(
            i - 0.18, vc + 0.15, f"{vc:.2f}", ha="center", va="bottom", fontsize=7.5
        )
        ax_unc.text(
            i + 0.18, vd + 0.15, f"{vd:.2f}", ha="center", va="bottom", fontsize=7.5
        )
    ax_unc.set_xticks(xp)
    ax_unc.set_xticklabels(labels)
    ax_unc.set_ylabel("Posterior 1σ Uncertainty (deg / cm / ms)")
    ax_unc.set_title("Common-Mode vs Differential Uncertainty Decomposition")
    ax_unc.legend(fontsize=8)
    ax_unc.grid(True, axis="y", alpha=0.3)
    fig3.tight_layout()
    p3 = diag_dir / "fig3_four_corner_geometry_and_observability.png"
    fig3.savefig(p3)
    plt.close(fig3)
    written["fig3_geometry_uncertainty"] = str(p3.resolve())

    # Fig 4: Straight-vs-Turn Yaw ablation, Joint LOSO, and Holdout Dv summary
    fig4, (ax_ab, ax_loso) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=150)
    cats = [f"{frame_a} Yaw Δ", f"{frame_b} Yaw Δ"]
    yaw_diffs = [
        abs(
            ablation_rows[frame_a]["turns_only_yaw_deg"]
            - ablation_rows[frame_a]["straight_only_yaw_deg"]
        ),
        abs(
            ablation_rows[frame_b]["turns_only_yaw_deg"]
            - ablation_rows[frame_b]["straight_only_yaw_deg"]
        ),
    ]
    ax_ab.bar(np.arange(2), yaw_diffs, width=0.45, color=["#d95f02", "#1b9e77"])
    ax_ab.axhline(1.0, color="k", ls="--", lw=1.0, label="1.0° Consistency Target")
    for i, val in enumerate(yaw_diffs):
        ax_ab.text(i, val + 0.04, f"{val:.2f}°", ha="center", va="bottom", fontsize=9)
    ax_ab.set_xticks(np.arange(2))
    ax_ab.set_xticklabels(cats)
    ax_ab.set_ylabel("|Yaw_turns - Yaw_straight| (deg)")
    ax_ab.set_title("Straight-Accel vs S-Turn Yaw Ablation Consistency")
    ax_ab.legend(fontsize=8)
    ax_ab.grid(True, axis="y", alpha=0.3)

    if loso_rows:
        ids = [r["omitted_segment_id"][-8:] for r in loso_rows]
        txy = [r["delta_cm_xy_m"] * 100.0 for r in loso_rows]
        drot = [r["delta_cm_rot_deg"] for r in loso_rows]
        xp_l = np.arange(len(ids))
        ax_loso.bar(
            xp_l - 0.17, txy, width=0.34, color="#386cb0", label="Δt_cm,xy (cm)"
        )
        ax_l2 = ax_loso.twinx()
        ax_l2.bar(xp_l + 0.17, drot, width=0.34, color="#d95f02", label="ΔRot_cm (deg)")
        ax_loso.set_xticks(xp_l)
        ax_loso.set_xticklabels(ids, rotation=22, ha="right", fontsize=8)
        ax_loso.set_ylabel("Common-Mode XY Shift (cm)", color="#386cb0")
        ax_l2.set_ylabel("Common-Mode Rot Shift (deg)", color="#d95f02")
        ax_loso.set_title("Joint 2xL2I+L2L Leave-One-Segment-Out Stability")
        ax_loso.grid(True, axis="y", alpha=0.3)
    else:
        ax_loso.text(0.5, 0.5, "LOSO skipped", ha="center")
        ax_loso.axis("off")

    fig4.tight_layout()
    p4 = diag_dir / "fig4_dual_kinematics_loso_ablation.png"
    fig4.savefig(p4)
    plt.close(fig4)
    written["fig4_ablation_loso"] = str(p4.resolve())
    return written


def _write_dual_review_artifacts(
    report: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    res = report["result"]
    cm = res["common_mode_std"]
    df = res["differential_std"]
    l2l_c = report["validation"]["l2l_cycle_consistency"]
    ab = report["validation"]["straight_vs_turn_yaw_ablation"]
    ho_a = report["validation"].get("holdout_a")
    ho_b = report["validation"].get("holdout_b")
    ho_dual = report["validation"].get("holdout_dual_pure_imu_turn")
    loso = report["validation"].get("joint_loso", [])

    cm_xy_cm = [round(v * 100, 2) for v in cm["translation_m"][:2]]
    df_xy_cm = [round(v * 100, 2) for v in df["translation_m"][:2]]
    cm_z_cm = round(cm["translation_m"][2] * 100, 2)
    df_z_cm = round(df["translation_m"][2] * 100, 2)

    md = [
        "# LiDAR2IMU 中心 IMU 双角雷达联合标定报告 (`2×L2I + L2L`)",
        "",
        f"- **综合结论**：`{report['verdict']}`"
        f"（相对闭环 `L2L` 来源：`{l2l_c['l2l_source']}`）",
        f"- **数据范围**：A={len(report['train_segments_a'])} 动态段, "
        f"B={len(report['train_segments_b'])} 动态段"
        + (
            f"，断流回收 `{report['recovered_gap_segments']}`"
            if report["recovered_gap_segments"]
            else ""
        )
        + f"，帧内去畸变迭代：`{report['deskew_refined']}`",
        "",
        "## 1. 联合标定外参结果",
        "",
        f"- **`{report['frames']['lidar_a']} -> {report['frames']['imu']}`**: "
        f"`RPY={[round(v, 3) for v in res['sensor_a']['rotation_xyz_deg']]}`°, "
        f"`T={[round(v, 4) for v in res['sensor_a']['translation_LI_m']]}` m, "
        f"`τ={res['sensor_a']['time_offset_s']*1e3:.2f} ms`",
        f"- **`{report['frames']['lidar_b']} -> {report['frames']['imu']}`**: "
        f"`RPY={[round(v, 3) for v in res['sensor_b']['rotation_xyz_deg']]}`°, "
        f"`T={[round(v, 4) for v in res['sensor_b']['translation_LI_m']]}` m, "
        f"`τ={res['sensor_b']['time_offset_s']*1e3:.2f} ms`",
        "",
        "## 2. 共模 vs 差模不确定度拆解 (1σ)",
        "",
        "| 模式 | Roll/Pitch (°) | Yaw (°) | X / Y (cm) | Z (cm) | τ (ms) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| **共模 (整车相对中心IMU)** | {cm['rotation_deg'][:2]} | "
        f"**{cm['rotation_deg'][2]}** | **{cm_xy_cm}** | {cm_z_cm} | "
        f"{cm['time_offset_ms']} |",
        f"| **差模 (双雷达相对刚体)** | {df['rotation_deg'][:2]} | "
        f"{df['rotation_deg'][2]} | {df_xy_cm} | {df_z_cm} | "
        f"{df['time_offset_ms']} |",
        "",
        "## 3. 多维独立验证结果",
        "",
        f"- **L2L 闭环一致性**: Solo 差 `{l2l_c['solo_rot_error_deg']}° / "
        f"{l2l_c['solo_trans_xy_error_m']} m` → Joint 差 "
        f"**`{l2l_c['joint_rot_error_deg']}° / "
        f"{l2l_c['joint_trans_xy_error_m']} m`**",
    ]
    for st in report["validation"].get("static_overlays", []):
        md.append(
            f"- **静态锚点 `{st['segment_id']}`**: 最大正交墙隙 "
            f"Solo `{st['solo_max_wall_gap_cm']} cm` → Joint "
            f"**`{st['joint_max_wall_gap_cm']} cm`** "
            f"(地面夹角 `{st['joint_ground_angle_deg']}°`, "
            f"Z差 `{st['joint_ground_z_gap_cm']} cm`)"
        )

    def _fmt_cm(val: Any, fallback: str = "n/a") -> str:
        return f"{float(val):.2f} cm" if isinstance(val, (int, float)) else fallback

    if ho_a and ho_b:
        wa0 = _fmt_cm(ho_a.get("deskew_wall_thickness_zero_lever_cm"))
        wa1 = _fmt_cm(ho_a.get("deskew_wall_thickness_calibrated_cm"))
        wb0 = _fmt_cm(ho_b.get("deskew_wall_thickness_zero_lever_cm"))
        wb1 = _fmt_cm(ho_b.get("deskew_wall_thickness_calibrated_cm"))
        md.append(
            f"- **Holdout `{ho_a['holdout_segment_id']}`**: "
            f"A 墙厚 `{wa0}→{wa1}` "
            f"(中位 Δv 改善 `{ho_a['vel_preint_median_improvement_pct']}%`)；"
            f"B 墙厚 `{wb0}→{wb1}` "
            f"(中位 Δv 改善 `{ho_b['vel_preint_median_improvement_pct']}%`)"
        )
    if ho_dual:
        z_str = _fmt_cm(ho_dual.get("zero_lever_combined_wall_std_cm"), "未重叠")
        s_str = _fmt_cm(ho_dual.get("solo_combined_wall_std_cm"))
        j_str = _fmt_cm(ho_dual.get("joint_combined_wall_std_cm"))
        md.append(
            f"- **未见 S 弯双雷达纯 IMU 去畸变墙厚**: "
            f"零杆臂 `{z_str}` → Solo `{s_str}` → Joint **`{j_str}`**"
        )
    for k, v in ab.items():
        md.append(
            f"- **直弯分离 Yaw 消融 (`{k}`)**: 转弯 `{v['turns_only_yaw_deg']}°` "
            f"vs 直行 `{v['straight_only_yaw_deg']}°`"
        )
    cg = report["validation"].get("chassis_geometry", {})
    if cg.get("has_four_corners"):
        md.append(
            f"- **四雷达车体矩形与 IMU 安装偏角**: "
            f"`{cg['left_length_m']}×{cg['front_width_m']} m` 矩形, "
            f"`Δψ_IMU-chassis={cg['chassis_yaw_in_imu_deg']:+.3f}°`, "
            f"对齐车体系共线偏差 L/R=`{cg['left_collinear_x_diff_mm']}/"
            f"{cg['right_collinear_x_diff_mm']} mm`"
        )
    if loso:
        md.extend(["", "## 4. Joint LOSO 留一稳定性", ""])
        md.append("| 剔除分段 | ΔRot_cm (°) | ΔXY_cm (cm) | Δτ_cm (ms) |")
        md.append("| :--- | :--- | :--- | :--- |")
        for r in loso:
            md.append(
                f"| `{r['omitted_segment_id']}` | {r['delta_cm_rot_deg']} | "
                f"{round(r['delta_cm_xy_m']*100, 2)} | {r['delta_cm_tau_ms']} |"
            )

    md_path = output_dir / "dual_calibration_summary.md"
    md_path.write_text("\n".join(md))

    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    html_path = diag_dir / "dual_calibration_review.html"
    unc_tbl = _render_html_table(
        [
            "模式",
            "Roll (°)",
            "Pitch (°)",
            "Yaw (°)",
            "X (cm)",
            "Y (cm)",
            "Z (cm)",
            "τ (ms)",
        ],
        [
            [
                "<b>共模 (整车 vs 中心IMU)</b>",
                *[str(v) for v in cm["rotation_deg"]],
                *[str(round(v * 100, 2)) for v in cm["translation_m"]],
                str(cm["time_offset_ms"]),
            ],
            [
                "<b>差模 (双雷达间刚体)</b>",
                *[str(v) for v in df["rotation_deg"]],
                *[str(round(v * 100, 2)) for v in df["translation_m"]],
                str(df["time_offset_ms"]),
            ],
        ],
    )
    loso_tbl = _render_html_table(
        ["剔除分段", "ΔRot_cm (°)", "ΔXY_cm (cm)", "Δτ_cm (ms)"],
        [
            [
                html.escape(r["omitted_segment_id"]),
                str(r["delta_cm_rot_deg"]),
                str(round(r["delta_cm_xy_m"] * 100, 2)),
                str(r["delta_cm_tau_ms"]),
            ]
            for r in loso
        ],
    )
    imgs = "".join(
        f'<div><img src="{Path(p).name}" '
        'style="max-width:100%;margin-top:12px;"/></div>'
        for p in report["validation"].get("plots", {}).values()
        if p and Path(p).is_file()
    )
    cg_html = ""
    if cg.get("has_four_corners"):
        cg_html = (
            f"<p>四雷达矩形: <b>{cg['left_length_m']}×{cg['front_width_m']} m</b> | "
            f"Δψ<sub>IMU-chassis</sub>=<b>{cg['chassis_yaw_in_imu_deg']:+.3f}°</b> | "
            f"对齐共线残差 L/R=<b>{cg['left_collinear_x_diff_mm']}/"
            f"{cg['right_collinear_x_diff_mm']} mm</b></p>\n"
        )
    pcd_rows = [
        [html.escape(k), f"<code>{html.escape(str(p))}</code>"]
        for k, p in report.get("pointclouds", {}).items()
        if p
    ]
    pcd_html = ""
    if pcd_rows:
        pcd_tbl = _render_html_table(["点云类型", "路径"], pcd_rows)
        sample_pcds = " ".join(
            f'"{p}"' for p in report.get("pointclouds", {}).values() if p
        )
        pcd_html = (
            "<details><summary><b>按需查看 3D 融合点云（.pcd）</b></summary>"
            f"{pcd_tbl}<p><code>cloudcompare {html.escape(sample_pcds)}</code></p>"
            "</details>"
        )
    yaw_1s = float((cm.get("rotation_deg") or [0.0, 0.0, 0.0])[2])
    xy_1s = max(
        [float(v) * 100.0 for v in (cm.get("translation_m") or [0.0, 0.0, 0.0])[:2]],
        default=0.0,
    )
    badge_col = (
        "#1b9e77" if report["verdict"] == "usable_joint_candidate" else "#c28e00"
    )
    badge = (
        f'<span style="background:{badge_col};color:#fff;padding:2px 8px;'
        f'border-radius:4px;font-size:13px;">{html.escape(report["verdict"])}</span>'
    )
    l2i_advice: list[str] = []
    if report["verdict"] != "usable_joint_candidate":
        reasons = []
        if yaw_1s > 0.30:
            reasons.append(f"共模 Yaw 1σ={yaw_1s:.2f}° (>0.30°)")
        if xy_1s > 5.0:
            reasons.append(f"水平杆臂 XY 1σ={xy_1s:.1f} cm (>5 cm)")
        if report.get("imu_height_anchor") is None:
            reasons.append("未传入实测高度 --imu-height-m")
        reason_txt = "、".join(reasons) or "待补充独立动态激励"
        l2i_advice.append(
            f"<b>当前状态原因</b>：{reason_txt}。"
            "<b>建议</b>：补采低速蛇形绕障 + 入弯刹车/出弯加速，将共模 Yaw 1σ 压至 &lt;0.2°。"
        )
    if ho_dual:
        l2i_advice.append(
            "<b>未见转弯纯 IMU 去畸变效果</b>："
            f"Solo {ho_dual.get('solo_combined_wall_std_cm')} cm &rarr; "
            f"Joint <b>{ho_dual.get('joint_combined_wall_std_cm')} cm</b>。"
        )
    l2i_advice.append(
        "<b>L2L 刚体闭环一致性</b>："
        f"Solo {l2l_c['solo_rot_error_deg']}°/{l2l_c['solo_trans_xy_error_m']}m &rarr; "
        f"Joint <b>{l2l_c['joint_rot_error_deg']}°/"
        f"{l2l_c['joint_trans_xy_error_m']}m</b>。"
    )
    advice_html = "".join(f"<li>{item}</li>" for item in l2i_advice)
    body = (
        f"<h1>LiDAR2IMU 联合标定诊断与建议 {badge}</h1>\n"
        f"{cg_html}"
        f"<h2>1. 原因定位与建议</h2>\n<ul>{advice_html}</ul>\n"
        f"<h2>2. 关键诊断图（先看图片，无需先开点云）</h2>\n{imgs}\n"
        f"<h2>3. 共模 vs 差模后验 1σ 不确定度</h2>\n{unc_tbl}\n"
        f"<h2>4. Joint LOSO 留一稳定性</h2>\n{loso_tbl}\n"
        f"<h2>5. 3D 融合点云（按需打开，中间缓存已隔离）</h2>\n{pcd_html}"
    )
    html_path.write_text(
        _render_html_document("LiDAR2IMU Dual-Segment Joint Calibration Review", body)
    )
    return md_path, html_path


def calibrate_dual_segments(
    inputs: list[Path],
    output_dir: Path,
    cfg: SegmentedDualCalibrationConfig = SegmentedDualCalibrationConfig(),
) -> dict[str, Any]:
    """Run dual-LiDAR segmented calibration, deskew refinement, and visuals."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_a = (
        Path(cfg.cache_dir_a)
        if cfg.cache_dir_a is not None
        else (output_dir / "cache_a")
    )
    cache_b = (
        Path(cfg.cache_dir_b)
        if cfg.cache_dir_b is not None
        else (output_dir / "cache_b")
    )

    with tempfile.TemporaryDirectory(prefix="l2i-dual-seg-") as tmp_root:
        kind, items = _discover_inputs(inputs, Path(tmp_root))
        canon_by_id_a: dict[str, Path] = {}
        canon_by_id_b: dict[str, Path] = {}
        if kind == "record":
            screen_inputs = list(
                dict.fromkeys(Path(sc["record_files"][0]).parent for sc in items)
            )
            screen_inputs_a = screen_inputs
            screen_inputs_b = screen_inputs
        else:
            (
                screen_inputs_a,
                screen_inputs_b,
                canon_by_id_a,
                canon_by_id_b,
            ) = _partition_canonical_dual_inputs(items, cfg)
        by_id: dict[str, Any] = {}
        by_files: dict[tuple[str, ...], Any] = {}
        if kind == "record":
            for sc in items:
                by_id[sc["scene_id"]] = sc
                by_files[tuple(sorted(sc["record_files"]))] = sc

        screen_a = screen_segments(
            screen_inputs_a,
            output_dir / "screening_a",
            SegmentScreeningConfig(
                lidar_topic=cfg.lidar_a_topic,
                secondary_lidar_topic=cfg.lidar_b_topic,
                imu_topic=cfg.imu_topic,
                pose_topic=cfg.pose_topic,
                recover_gap_windows=cfg.recover_gap_windows,
            ),
            cache_dir=cache_a,
        )
        screen_b = screen_segments(
            screen_inputs_b,
            output_dir / "screening_b",
            SegmentScreeningConfig(
                lidar_topic=cfg.lidar_b_topic,
                secondary_lidar_topic=cfg.lidar_a_topic,
                imu_topic=cfg.imu_topic,
                pose_topic=cfg.pose_topic,
                recover_gap_windows=cfg.recover_gap_windows,
            ),
            cache_dir=cache_b,
        )

        single_cfg = SegmentedCalibrationConfig(
            imu_topic=cfg.imu_topic,
            pose_topic=cfg.pose_topic,
            odom_voxel_m=cfg.odom_voxel_m,
            odom_max_points_per_scan=cfg.odom_max_points_per_scan,
            preint_window_s=cfg.preint_window_s,
            preint_stride_s=cfg.preint_stride_s,
        )
        bundle_a = _collect_sensor_segments(
            screen_a,
            by_id=by_id,
            by_files=by_files,
            canon_by_id=canon_by_id_a,
            kind=kind,
            lidar_topic=cfg.lidar_a_topic,
            imu_topic_override=cfg.imu_topic,
            cfg_single=single_cfg,
            cache_dir=cache_a,
        )
        bundle_b = _collect_sensor_segments(
            screen_b,
            by_id=by_id,
            by_files=by_files,
            canon_by_id=canon_by_id_b,
            kind=kind,
            lidar_topic=cfg.lidar_b_topic,
            imu_topic_override=cfg.imu_topic,
            cfg_single=single_cfg,
            cache_dir=cache_b,
        )

    frame_a, frame_b = bundle_a["lidar_frame"], bundle_b["lidar_frame"]
    imu_frame = bundle_a["imu_frame"]
    bg_a, bg_b = bundle_a["bg_0"], bundle_b["bg_0"]
    ho_id = _select_holdout_id(bundle_a["dyn_states"], cfg.holdout_segment)

    def _split_ho(states: list[dict[str, Any]]):
        train = [s for s in states if s["segment_id"] != ho_id]
        ho = next((s for s in states if s["segment_id"] == ho_id), None)
        return train, ho

    dyn_a, ho_a = _split_ho(bundle_a["dyn_states"])
    dyn_b, ho_b = _split_ho(bundle_b["dyn_states"])
    for seg in dyn_a + dyn_b:
        seg["scans_xyz"] = None
        seg["scans_pt_dt"] = None

    # Stage 2: Independent Solo Solves
    def _run_solo(
        dyn: list[dict[str, Any]],
        sts: list[dict[str, Any]],
        bg: np.ndarray,
        tz_prior: float | None,
    ) -> dict[str, Any]:
        tau_0 = _estimate_coarse_tau_across_segments(dyn, 0.25)
        R_0 = _solve_initial_rotation(dyn, sts, tau_0, bg, np.eye(3))
        c_s = SegmentedCalibrationConfig(
            t_z_prior_m=tz_prior,
            t_z_prior_sigma_m=cfg.t_z_prior_sigma_m,
            preint_window_s=cfg.preint_window_s,
            preint_stride_s=cfg.preint_stride_s,
        )
        return _solve_multi_segment_joint(
            dyn,
            sts,
            R_LI_init=R_0,
            t_IL_init=np.zeros(3),
            tau_init=tau_0,
            bg_0=bg,
            cfg=c_s,
        )

    solo_a = _run_solo(dyn_a, bundle_a["static_anchors"], bg_a, cfg.t_z_prior_a_m)
    solo_b = _run_solo(dyn_b, bundle_b["static_anchors"], bg_b, cfg.t_z_prior_b_m)

    # Stage 3: Iterative IMU scan deskewing + IMU-seeded ICP on turning segments
    if cfg.deskew_refine:

        def _maybe_deskew(
            seg: dict[str, Any],
            sol_u: dict[str, Any],
            bg_u: np.ndarray,
            c_dir: Path,
            *,
            keep_scans: bool,
        ) -> dict[str, Any]:
            if float(np.max(np.abs(seg["imu_w"][:, 2]))) < 0.05:
                return seg
            return _deskew_scans_and_refine_odom(
                seg,
                **seg["_source"],
                R_LI=sol_u["R_LI"],
                tau_s=sol_u["tau_s"],
                bg_0=bg_u,
                voxel_m=cfg.odom_voxel_m,
                max_points_per_scan=cfg.odom_max_points_per_scan,
                cache_dir=c_dir,
                keep_scans=keep_scans,
            )

        dyn_a = [
            _maybe_deskew(seg, solo_a, bg_a, cache_a, keep_scans=False) for seg in dyn_a
        ]
        dyn_b = [
            _maybe_deskew(seg, solo_b, bg_b, cache_b, keep_scans=False) for seg in dyn_b
        ]
        if ho_a is not None:
            ho_a = _maybe_deskew(ho_a, solo_a, bg_a, cache_a, keep_scans=True)
        if ho_b is not None:
            ho_b = _maybe_deskew(ho_b, solo_b, bg_b, cache_b, keep_scans=True)
        solo_a = _run_solo(dyn_a, bundle_a["static_anchors"], bg_a, cfg.t_z_prior_a_m)
        solo_b = _run_solo(dyn_b, bundle_b["static_anchors"], bg_b, cfg.t_z_prior_b_m)

    # Free point clouds on training segments once odometry is computed
    for seg in dyn_a + dyn_b:
        seg["scans_xyz"] = None
        seg["scans_pt_dt"] = None

    # Stage 4: Static L2L edge + Joint 2xL2I + L2L Optimization
    T_A_B_ref, l2l_source, sibling_l2l = _load_or_estimate_static_l2l(
        frame_a=frame_a,
        frame_b=frame_b,
        T_I_A_solo=solo_a["T_I_L"],
        T_I_B_solo=solo_b["T_I_L"],
        static_recs_a=bundle_a["static_records"],
        static_recs_b=bundle_b["static_records"],
        cfg=cfg,
    )
    joint_sol = _solve_joint_dual_segments(
        dyn_a,
        dyn_b,
        bundle_a["static_anchors"],
        bundle_b["static_anchors"],
        T_I_A_init=solo_a["T_I_L"],
        T_I_B_init=solo_b["T_I_L"],
        tau_a_init=solo_a["tau_s"],
        tau_b_init=solo_b["tau_s"],
        bg_a=bg_a,
        bg_b=bg_b,
        T_A_B_ref=T_A_B_ref,
        cfg=cfg,
    )

    # Stage 5: Independent Multi-Dimensional Validation
    # Optional vertical shift along static ground normal BEFORE writing overlays/PCDs
    imu_height_anchor: dict[str, Any] | None = None
    if (
        cfg.imu_height_m is not None
        and bundle_a["static_records"]
        and bundle_b["static_records"]
    ):
        ra0, rb0 = bundle_a["static_records"][0], bundle_b["static_records"][0]
        raw_a0, raw_b0 = _read_static_anchor_scan_pair(ra0, rb0)
        if len(raw_a0) >= 60 and len(raw_b0) >= 60:
            pa0, _ = _filter_range(
                raw_a0 @ joint_sol["T_I_A"][:3, :3].T + joint_sol["T_I_A"][:3, 3]
            )
            pb0, _ = _filter_range(
                raw_b0 @ joint_sol["T_I_B"][:3, :3].T + joint_sol["T_I_B"][:3, 3]
            )
            pts_g = np.vstack([pa0, pb0])
            zh_g = float(np.percentile(pts_g[:, 2], 12))
            n_g, d_g_old, _ = _fit_ground_plane_ransac(pts_g, z_hint=zh_g)
            if n_g[2] < 0.0:
                n_g, d_g_old = -n_g, -d_g_old
            n_g = n_g / max(1e-9, float(np.linalg.norm(n_g)))
            dz_shift = float(d_g_old) - float(cfg.imu_height_m)
            shift_vec = dz_shift * n_g
            T_I_A_exp = joint_sol["T_I_A"].copy()
            T_I_B_exp = joint_sol["T_I_B"].copy()
            T_I_A_exp[:3, 3] += shift_vec
            T_I_B_exp[:3, 3] += shift_vec
            joint_sol["T_I_A"] = T_I_A_exp
            joint_sol["T_I_B"] = T_I_B_exp
            joint_sol["sol_a"]["T_I_L"] = T_I_A_exp.copy()
            joint_sol["sol_b"]["T_I_L"] = T_I_B_exp.copy()
            joint_sol["sol_a"]["T_LI"] = T_I_A_exp[:3, 3].copy()
            joint_sol["sol_b"]["T_LI"] = T_I_B_exp[:3, 3].copy()
            joint_sol["sol_a"]["t_IL"] = -(T_I_A_exp[:3, :3].T @ T_I_A_exp[:3, 3])
            joint_sol["sol_b"]["t_IL"] = -(T_I_B_exp[:3, :3].T @ T_I_B_exp[:3, 3])
            imu_height_anchor = {
                "imu_height_m": float(cfg.imu_height_m),
                "old_ground_depth_m": round(float(d_g_old), 4),
                "shift_along_ground_normal_m": round(float(dz_shift), 4),
                "ground_normal_in_imu": [round(float(v), 5) for v in n_g],
                "source_segment_id": ra0["segment_id"],
            }

    T_AB_solo = np.linalg.inv(solo_a["T_I_L"]) @ solo_b["T_I_L"]
    T_AB_joint = np.linalg.inv(joint_sol["T_I_A"]) @ joint_sol["T_I_B"]
    l2l_cycle = {
        "l2l_source": l2l_source,
        "solo_rot_error_deg": round(
            _rotation_error_deg(T_AB_solo[:3, :3], T_A_B_ref[:3, :3]), 4
        ),
        "solo_trans_xy_error_m": round(
            float(np.linalg.norm(T_AB_solo[:2, 3] - T_A_B_ref[:2, 3])), 4
        ),
        "joint_rot_error_deg": round(
            _rotation_error_deg(T_AB_joint[:3, :3], T_A_B_ref[:3, :3]), 4
        ),
        "joint_trans_xy_error_m": round(
            float(np.linalg.norm(T_AB_joint[:2, 3] - T_A_B_ref[:2, 3])), 4
        ),
    }

    overlays = _evaluate_dual_static_and_turn_overlays(
        static_recs_a=bundle_a["static_records"],
        static_recs_b=bundle_b["static_records"],
        holdout_a=ho_a,
        holdout_b=ho_b,
        bg_a=bg_a,
        bg_b=bg_b,
        T_I_A_solo=solo_a["T_I_L"],
        T_I_B_solo=solo_b["T_I_L"],
        T_I_A_joint=joint_sol["T_I_A"],
        T_I_B_joint=joint_sol["T_I_B"],
        tau_a_solo=solo_a["tau_s"],
        tau_b_solo=solo_b["tau_s"],
        tau_a_joint=joint_sol["tau_a_s"],
        tau_b_joint=joint_sol["tau_b_s"],
        output_dir=output_dir,
    )

    ho_a_clean = (
        {
            k: v
            for k, v in _evaluate_holdout_segment(
                joint_sol["sol_a"], ho_a, bg_a
            ).items()
            if k != "_plot_data"
        }
        if ho_a is not None
        else None
    )
    ho_b_clean = (
        {
            k: v
            for k, v in _evaluate_holdout_segment(
                joint_sol["sol_b"], ho_b, bg_b
            ).items()
            if k != "_plot_data"
        }
        if ho_b is not None
        else None
    )

    # Straight-vs-Turn Yaw Ablation per sensor
    ablation: dict[str, Any] = {}
    for fname, dyn_u, st_u, bg_u, jsol_u in (
        (frame_a, dyn_a, bundle_a["static_anchors"], bg_a, joint_sol["sol_a"]),
        (frame_b, dyn_b, bundle_b["static_anchors"], bg_b, joint_sol["sol_b"]),
    ):
        turns = [d for d in dyn_u if "TURN" in d["classification"]]
        straights = [d for d in dyn_u if d["classification"] == "STRAIGHT_ACCEL"]
        if turns and straights:
            s_t = _solve_multi_segment_joint(
                turns,
                st_u,
                R_LI_init=jsol_u["R_LI"],
                t_IL_init=jsol_u["t_IL"],
                tau_init=jsol_u["tau_s"],
                bg_0=bg_u,
                cfg=single_cfg,
            )
            s_s = _solve_multi_segment_joint(
                straights,
                st_u,
                R_LI_init=jsol_u["R_LI"],
                t_IL_init=s_t["t_IL"],
                tau_init=jsol_u["tau_s"],
                bg_0=bg_u,
                cfg=SegmentedCalibrationConfig(reg_lambda=50.0),
            )
            ablation[fname] = {
                "turns_only_yaw_deg": round(s_t["rpy_xyz_deg"][2], 3),
                "straight_only_yaw_deg": round(s_s["rpy_xyz_deg"][2], 3),
            }
        else:
            ablation[fname] = {
                "turns_only_yaw_deg": round(jsol_u["rpy_xyz_deg"][2], 3),
                "straight_only_yaw_deg": round(jsol_u["rpy_xyz_deg"][2], 3),
            }

    # Joint LOSO
    loso_rows: list[dict[str, Any]] = []
    if cfg.run_loso and len(dyn_a) >= 2 and len(dyn_b) >= 2:
        common_ids = [
            s["segment_id"]
            for s in dyn_a
            if any(sb["segment_id"] == s["segment_id"] for sb in dyn_b)
        ]
        for oid in common_ids:
            sub_a = [s for s in dyn_a if s["segment_id"] != oid]
            sub_b = [s for s in dyn_b if s["segment_id"] != oid]
            if not sub_a or not sub_b:
                continue
            sol_i = _solve_joint_dual_segments(
                sub_a,
                sub_b,
                bundle_a["static_anchors"],
                bundle_b["static_anchors"],
                T_I_A_init=joint_sol["T_I_A"],
                T_I_B_init=joint_sol["T_I_B"],
                tau_a_init=joint_sol["tau_a_s"],
                tau_b_init=joint_sol["tau_b_s"],
                bg_a=bg_a,
                bg_b=bg_b,
                T_A_B_ref=T_A_B_ref,
                cfg=cfg,
            )
            d_rot = 0.5 * (
                _rotation_error_deg(joint_sol["T_I_A"][:3, :3], sol_i["T_I_A"][:3, :3])
                + _rotation_error_deg(
                    joint_sol["T_I_B"][:3, :3], sol_i["T_I_B"][:3, :3]
                )
            )
            d_xy = 0.5 * (
                float(np.linalg.norm(joint_sol["T_I_A"][:2, 3] - sol_i["T_I_A"][:2, 3]))
                + float(
                    np.linalg.norm(joint_sol["T_I_B"][:2, 3] - sol_i["T_I_B"][:2, 3])
                )
            )
            d_tau = 0.5 * (
                abs(joint_sol["tau_a_s"] - sol_i["tau_a_s"])
                + abs(joint_sol["tau_b_s"] - sol_i["tau_b_s"])
            )
            loso_rows.append(
                {
                    "omitted_segment_id": oid,
                    "delta_cm_rot_deg": round(d_rot, 4),
                    "delta_cm_xy_m": round(d_xy, 4),
                    "delta_cm_tau_ms": round(d_tau * 1e3, 3),
                }
            )

    # Export extrinsics for A, B, A<->B, and any sibling corners from L2L dir
    ext_dir = output_dir / "extrinsics"
    ext_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, str] = {}
    p_a = ext_dir / extrinsics_filename(imu_frame, frame_a)
    p_b = ext_dir / extrinsics_filename(imu_frame, frame_b)
    p_ab = ext_dir / extrinsics_filename(frame_a, frame_b)
    height_meta = (
        {"imu_height_anchored": True, "imu_height_m": float(cfg.imu_height_m)}
        if imu_height_anchor is not None
        else {}
    )
    save_extrinsics_yaml(
        str(p_a),
        parent_frame=imu_frame,
        child_frame=frame_a,
        matrix=joint_sol["T_I_A"],
        metadata={
            "method": "segmented_dual_2xL2I_L2L",
            "time_offset_s": joint_sol["tau_a_s"],
            **height_meta,
        },
    )
    save_extrinsics_yaml(
        str(p_b),
        parent_frame=imu_frame,
        child_frame=frame_b,
        matrix=joint_sol["T_I_B"],
        metadata={
            "method": "segmented_dual_2xL2I_L2L",
            "time_offset_s": joint_sol["tau_b_s"],
            **height_meta,
        },
    )
    save_extrinsics_yaml(
        str(p_ab),
        parent_frame=frame_a,
        child_frame=frame_b,
        matrix=T_AB_joint,
        metadata={"method": "segmented_dual_2xL2I_L2L"},
    )
    exported[f"imu_{frame_a}"] = str(p_a.resolve())
    exported[f"imu_{frame_b}"] = str(p_b.resolve())
    exported[f"{frame_a}_{frame_b}"] = str(p_ab.resolve())
    for cname, T_rel in sibling_l2l.items():
        if cname in {frame_a, frame_b}:
            continue
        p_c = ext_dir / extrinsics_filename(imu_frame, cname)
        save_extrinsics_yaml(
            str(p_c),
            parent_frame=imu_frame,
            child_frame=cname,
            matrix=joint_sol["T_I_A"] @ T_rel,
            metadata={"method": f"propagated_via_{frame_a}_l2l"},
        )
        exported[f"imu_{cname}"] = str(p_c.resolve())

    corners_all: dict[str, np.ndarray] = {
        frame_a: joint_sol["T_I_A"],
        frame_b: joint_sol["T_I_B"],
    }
    for cname, T_rel in sibling_l2l.items():
        if cname not in corners_all:
            corners_all[cname] = joint_sol["T_I_A"] @ T_rel
    chassis_geom = _analyze_chassis_rectangle(corners_all)

    plots = _render_dual_diagnostic_figures(
        overlays=overlays,
        joint_sol=joint_sol,
        solo_a=solo_a,
        solo_b=solo_b,
        T_A_B_ref=T_A_B_ref,
        sibling_l2l=sibling_l2l,
        chassis_geom=chassis_geom,
        ablation_rows=ablation,
        loso_rows=loso_rows,
        holdout_a_m=ho_a_clean,
        holdout_b_m=ho_b_clean,
        frame_a=frame_a,
        frame_b=frame_b,
        output_dir=output_dir,
    )

    cm_std = joint_sol["common_mode_std"]
    has_tz_prior = (
        cfg.t_z_prior_a_m is not None
        or cfg.t_z_prior_b_m is not None
        or imu_height_anchor is not None
    )
    verdict = (
        "usable_joint_candidate"
        if (
            max(cm_std["rotation_deg"][:2]) <= 0.30
            and cm_std["rotation_deg"][2] <= 0.50
            and max(cm_std["translation_m"][:2]) <= 0.12
            and l2l_cycle["joint_trans_xy_error_m"] <= 0.05
            and has_tz_prior
        )
        else "review_only_joint_candidate"
    )
    rec_gaps = [
        s["segment_id"] for s in screen_a["segments"] if s.get("parent_segment_id")
    ]
    report = {
        "schema_version": 1,
        "module": "lidar2imu_segmented_dual_calib",
        "verdict": verdict,
        "frames": {"imu": imu_frame, "lidar_a": frame_a, "lidar_b": frame_b},
        "train_segments_a": [s["segment_id"] for s in dyn_a],
        "train_segments_b": [s["segment_id"] for s in dyn_b],
        "holdout_segment": ho_id,
        "recovered_gap_segments": rec_gaps,
        "deskew_refined": bool(cfg.deskew_refine),
        "imu_height_anchor": imu_height_anchor,
        "extrinsics": exported,
        "pointclouds": overlays["pointclouds"],
        "result": {
            "sensor_a": {
                "rotation_xyz_deg": joint_sol["sol_a"]["rpy_xyz_deg"],
                "translation_LI_m": [float(v) for v in joint_sol["sol_a"]["T_LI"]],
                "time_offset_s": joint_sol["tau_a_s"],
            },
            "sensor_b": {
                "rotation_xyz_deg": joint_sol["sol_b"]["rpy_xyz_deg"],
                "translation_LI_m": [float(v) for v in joint_sol["sol_b"]["T_LI"]],
                "time_offset_s": joint_sol["tau_b_s"],
            },
            "common_mode_std": joint_sol["common_mode_std"],
            "differential_std": joint_sol["differential_std"],
            "solver": joint_sol["solver"],
        },
        "validation": {
            "l2l_cycle_consistency": l2l_cycle,
            "chassis_geometry": chassis_geom,
            "static_overlays": overlays["static_overlays"],
            "holdout_a": ho_a_clean,
            "holdout_b": ho_b_clean,
            "holdout_dual_pure_imu_turn": overlays["turn_dual_metrics"],
            "straight_vs_turn_yaw_ablation": ablation,
            "joint_loso": loso_rows,
            "plots": plots,
        },
    }
    md_path, html_path = _write_dual_review_artifacts(report, output_dir)
    report["summary_markdown"] = str(md_path.resolve())
    report["html_report"] = str(html_path.resolve())
    (output_dir / "dual_segmented_calibration_report.yaml").write_text(
        yaml.safe_dump(report, sort_keys=False)
    )
    return report
