"""Visual-first, joint-paradigm diagnostics for single-LiDAR LiDAR-IMU calibration.

Reuses the proven visual diagnostic primitives from `dual_sensor_diagnostics.py`
(100 Hz pure-IMU turn submap wall sharpness + colored PCD export, multi-heading
ground-normal vs IMU-gravity alignment, three-curve dynamics check, and scorecard)
so single-LiDAR and dual-LiDAR calibration share one intuitive review surface.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from lidar2imu.evaluation.dual_sensor_diagnostics import (
    COLOR_SENSOR_A,
    COLOR_SENSOR_B,
    FastCanonicalScanAccess,
    _accumulate_imu_submap,
    _filter_range,
    _fit_ground_plane_ransac,
    _integrate_short_imu_trajectory,
    _single_sensor_wall_voxels,
    write_colored_dual_pcd,
)
from lidar2imu.evaluation.quality_gates import (
    _interp_vec3,
    _project_so3,
    _zero_phase_smooth,
    parse_batch_trace_arrays,
)


def _write_single_pcd(points: np.ndarray, color: np.ndarray, output_path: Path) -> Path:
    return write_colored_dual_pcd(
        points,
        np.zeros((0, 3), dtype=np.float64),
        output_path,
        color_a=color,
        color_b=color,
    )


def evaluate_single_turn_imu_submap(
    *,
    dataset_manifest: Path,
    batch_trace_path: Path,
    result: dict[str, Any],
    output_dir: Path,
    turn_duration_s: float = 2.6,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build 100 Hz pure-IMU strapdown submap over the strongest turn window."""
    access = FastCanonicalScanAccess(dataset_manifest)
    batch = parse_batch_trace_arrays(batch_trace_path)

    R_LI = _project_so3(np.asarray(result["rotation_LI_matrix"], dtype=np.float64))
    T_LI = np.asarray(result["translation_LI_m"], dtype=np.float64)
    T_IL = -(R_LI.T @ T_LI)
    tau = float(result["time_offset_s"])
    bg = np.asarray(result["gyro_bias_rad_s"], dtype=np.float64)
    ba = np.asarray(result["acc_bias_m_s2"], dtype=np.float64)

    lid_t = batch["lid_t"]
    dt_med = float(np.median(np.diff(lid_t))) if len(lid_t) > 1 else 1.0 / 30.0
    win_steps = max(4, min(len(lid_t) - 1, int(round(turn_duration_s / dt_med))))

    best_score = -1.0
    i0 = 0
    stride = max(1, win_steps // 6)
    for idx in range(0, max(1, len(lid_t) - win_steps), stride):
        dR = batch["lid_R"][idx].T @ batch["lid_R"][idx + win_steps]
        ang = float(np.degrees(Rot.from_matrix(_project_so3(dR)).magnitude()))
        spd = float(
            np.mean(np.linalg.norm(batch["lid_v"][idx : idx + win_steps], axis=1))
        )
        score = ang * (1.0 if spd >= 1.2 else 0.4)
        if score > best_score:
            best_score = score
            i0 = idx

    i1 = min(len(lid_t) - 1, i0 + win_steps)
    t_start = float(lid_t[i0] + tau)
    t_end = float(lid_t[i1] + tau)
    imu_mask_chk = (access.imu_t_s >= t_start - 0.15) & (access.imu_t_s <= t_end + 0.15)
    if int(np.sum(imu_mask_chk)) < 6:
        return {
            "available": False,
            "reason": (
                f"insufficient_imu_support_for_time_offset(tau={tau:.3f}s, "
                f"win=[{t_start:.2f},{t_end:.2f}], "
                f"imu=[{access.imu_t_s[0]:.2f},{access.imu_t_s[-1]:.2f}])"
            ),
        }, None

    dR_01_L = _project_so3(batch["lid_R"][i0].T @ batch["lid_R"][i1])
    R_I0_I1 = R_LI @ dR_01_L @ R_LI.T
    # Derive smooth endpoint velocities from smoothed LiDAR positions to avoid
    # 0.4 m/s cut-frame EKF velocity jitter corrupting short strapdown endpoints.
    if len(lid_t) >= 9:
        p_sm = _zero_phase_smooth(batch["lid_p"], window=7)
        v_traj_w = np.gradient(p_sm, lid_t, axis=0)
    else:
        v_traj_w = batch["lid_v"]
    v_L0_local = batch["lid_R"][i0].T @ v_traj_w[i0]
    v_L1_local = batch["lid_R"][i1].T @ v_traj_w[i1]
    v_I0 = R_LI @ (v_L0_local + np.cross(batch["lid_w"][i0], T_IL))
    v_I1_in_I1 = R_LI @ (v_L1_local + np.cross(batch["lid_w"][i1], T_IL))
    v_I1_in_I0 = R_I0_I1 @ v_I1_in_I1
    p_seg = batch["lid_p"][i0 : i1 + 1]
    v_seg = batch["lid_v"][i0 : i1 + 1]
    t_seg = lid_t[i0 : i1 + 1]
    p_disp = float(np.linalg.norm(p_seg[-1] - p_seg[0]))
    p_from_v = np.zeros_like(p_seg)
    if len(t_seg) > 1:
        p_from_v[1:] = np.cumsum(
            0.5 * (v_seg[:-1] + v_seg[1:]) * np.diff(t_seg)[:, None], axis=0
        )
    pv_consistent = (
        p_disp > 0.3
        and float(np.max(np.linalg.norm((p_seg - p_seg[0]) - p_from_v, axis=1))) < 0.35
    )
    p_imu_obs = None
    t_imu_obs = None
    if pv_consistent:
        R_I0_W = R_LI @ batch["lid_R"][i0].T
        p_I_w = p_seg + np.einsum("nij,j->ni", batch["lid_R"][i0 : i1 + 1], T_IL)
        p_imu_obs = (p_I_w - p_I_w[0]) @ R_I0_W.T
        t_imu_obs = t_seg + tau

    traj = _integrate_short_imu_trajectory(
        access.imu_t_s,
        access.imu_w,
        access.imu_a,
        t_start=t_start,
        t_end=t_end,
        gyro_bias=bg,
        acc_bias=ba,
        v_imu_start=v_I0,
        v_imu_end=v_I1_in_I0,
        p_imu_obs=p_imu_obs,
        t_imu_obs=t_imu_obs,
    )
    rot_deg = float(np.degrees(np.linalg.norm(traj["rotvec"][-1] - traj["rotvec"][0])))

    cal_pts = _accumulate_imu_submap(
        access,
        traj,
        t_start=t_start,
        t_end=t_end,
        R_LI=R_LI,
        T_LI=T_LI,
        tau_s=tau,
        min_lidar_xy_m=4.0,
    )
    zero_pts = _accumulate_imu_submap(
        access,
        traj,
        t_start=t_start,
        t_end=t_end,
        R_LI=R_LI,
        T_LI=np.zeros(3),
        tau_s=0.0,
        min_lidar_xy_m=4.0,
    )
    dR_bias = Rot.from_euler("xyz", [2.5, -2.5, 0.0], degrees=True).as_matrix()
    bias_pts = _accumulate_imu_submap(
        access,
        traj,
        t_start=t_start,
        t_end=t_end,
        R_LI=dR_bias @ R_LI,
        T_LI=dR_bias @ T_LI + np.array([0.45, 0.45, 0.0]),
        tau_s=tau + 0.045,
        min_lidar_xy_m=4.0,
    )

    z_ground = float(np.percentile(cal_pts[:, 2], 10)) if len(cal_pts) else -0.4

    def _strict_wall_patches(pts: np.ndarray) -> list[dict[str, Any]]:
        vert = pts[(pts[:, 2] > z_ground + 0.60) & (pts[:, 2] < z_ground + 5.0)]
        if len(vert) < 30:
            return []
        vox_keys = np.floor(vert / 1.0).astype(np.int64)
        order = np.lexsort((vox_keys[:, 2], vox_keys[:, 1], vox_keys[:, 0]))
        sk, sp = vox_keys[order], vert[order]
        diffs = np.any(np.diff(sk, axis=0) != 0, axis=1)
        starts = np.concatenate([[0], np.where(diffs)[0] + 1, [len(sp)]])
        out: list[dict[str, Any]] = []
        for s_idx, e_idx in zip(starts[:-1], starts[1:]):
            cnt = int(e_idx - s_idx)
            if cnt < 25:
                continue
            patch = sp[s_idx:e_idx]
            z_span = float(patch[:, 2].max() - patch[:, 2].min())
            if z_span < 0.65:
                continue
            mean = patch.mean(axis=0)
            if float(np.hypot(mean[0], mean[1])) < 5.5:
                continue
            cov = (patch - mean).T @ (patch - mean) / float(cnt)
            eigvals, eigvecs = np.linalg.eigh(cov)
            if eigvals[2] < 1e-4:
                continue
            planarity = float((eigvals[1] - eigvals[0]) / eigvals[2])
            normal = eigvecs[:, 0]
            if planarity < 0.72 or abs(float(normal[2])) > 0.15:
                continue
            out.append(
                {
                    "count": cnt,
                    "mean": mean,
                    "normal": normal,
                    "planarity": planarity,
                    "z_span": z_span,
                    "thickness_cm": float(
                        2.0 * math.sqrt(max(0.0, float(eigvals[0]))) * 100.0
                    ),
                }
            )
        return out

    def _wall_stats(pts: np.ndarray) -> tuple[dict[str, Any], dict[str, Any] | None]:
        strict = _strict_wall_patches(pts)
        if strict:
            thicks = [p["thickness_cm"] for p in strict]
            best_p = max(strict, key=lambda p: p["planarity"] * math.sqrt(p["count"]))
            return {
                "planar_voxel_count": int(len(strict)),
                "strict_architectural_wall": True,
                "median_wall_thickness_cm": float(np.median(thicks)),
                "p90_wall_thickness_cm": float(np.percentile(thicks, 90)),
            }, best_p
        vert = pts[(pts[:, 2] > z_ground + 0.55) & (pts[:, 2] < z_ground + 4.0)]
        patches = _single_sensor_wall_voxels(vert, voxel_m=0.65)
        if not patches:
            return {
                "planar_voxel_count": 0,
                "strict_architectural_wall": False,
                "median_wall_thickness_cm": 0.0,
                "p90_wall_thickness_cm": 0.0,
            }, None
        thicks = [p["thickness_cm"] for p in patches]
        wall_candidates = [
            p
            for p in patches
            if float(np.hypot(p["mean"][0], p["mean"][1])) >= 7.0
            and float(p["mean"][2]) >= z_ground + 0.8
        ] or patches
        best_p = max(wall_candidates, key=lambda p: p["count"])
        return {
            "planar_voxel_count": int(len(patches)),
            "strict_architectural_wall": False,
            "median_wall_thickness_cm": float(np.median(thicks)),
            "p90_wall_thickness_cm": float(np.percentile(thicks, 90)),
        }, best_p

    stat_cal, best_patch = _wall_stats(cal_pts)
    stat_zero, _ = _wall_stats(zero_pts)
    stat_bias, _ = _wall_stats(bias_pts)

    pcd_dir = Path(output_dir) / "diagnostics" / "pointclouds"
    pcd_cal = _write_single_pcd(
        cal_pts, COLOR_SENSOR_B, pcd_dir / "turn_submap_calibrated_imu.pcd"
    )
    pcd_zero = _write_single_pcd(
        zero_pts, COLOR_SENSOR_A, pcd_dir / "turn_submap_zero_lever_imu.pcd"
    )
    pcd_overlay = write_colored_dual_pcd(
        zero_pts,
        cal_pts,
        pcd_dir / "turn_submap_zero_red_vs_cal_blue.pcd",
    )

    base_thick = max(0.1, stat_cal["median_wall_thickness_cm"])
    metrics = {
        "available": True,
        "window_rel_start_s": float(t_start - access.scan_t_s[0]),
        "window_rel_end_s": float(t_end - access.scan_t_s[0]),
        "duration_s": float(t_end - t_start),
        "integrated_imu_rotation_deg": rot_deg,
        "calibrated": stat_cal,
        "zero_lever_zero_lag": stat_zero,
        "common_mode_bias_ablation": stat_bias,
        "bias_blur_ratio": (
            float(stat_bias["median_wall_thickness_cm"] / base_thick)
            if stat_bias["planar_voxel_count"] > 0
            else 1.0
        ),
        "calibrated_pcd": str(pcd_cal.resolve()),
        "zero_lever_pcd": str(pcd_zero.resolve()),
        "overlay_pcd": str(pcd_overlay.resolve()),
    }
    plot_data = {
        "cal_pts": cal_pts,
        "zero_pts": zero_pts,
        "bias_pts": bias_pts,
        "traj": traj,
        "z_ground": z_ground,
        "best_patch": best_patch,
    }
    return metrics, plot_data


def evaluate_single_gravity_and_dynamics(
    *,
    segment_entries: list[dict[str, Any]],
    result: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate multi-heading ground-vs-gravity alignment and 3-curve dynamics."""
    R_LI = _project_so3(np.asarray(result["rotation_LI_matrix"], dtype=np.float64))
    T_LI = np.asarray(result["translation_LI_m"], dtype=np.float64)
    T_IL = -(R_LI.T @ T_LI)
    tau_default = float(result["time_offset_s"])
    bg = np.asarray(result["gyro_bias_rad_s"], dtype=np.float64)
    ba = np.asarray(result["acc_bias_m_s2"], dtype=np.float64)

    grav_samples: list[dict[str, Any]] = []
    dyn_best: dict[str, Any] | None = None
    gyro_sq_errs: list[np.ndarray] = []
    wz_corrs: list[float] = []

    for entry in segment_entries:
        ds_path = Path(entry["dataset_manifest"])
        bt_path = Path(entry["batch_trace_path"])
        if not ds_path.is_file() or not bt_path.is_file():
            continue
        tau = float(
            entry["time_offset_s"]
            if entry.get("time_offset_s") is not None
            else tau_default
        )
        access = FastCanonicalScanAccess(ds_path)
        batch = parse_batch_trace_arrays(bt_path)
        lid_t = batch["lid_t"]
        if len(lid_t) < 40:
            continue

        # Multi-heading ground vs gravity check
        dt_med = float(np.median(np.diff(lid_t)))
        v_sm = _zero_phase_smooth(batch["lid_v"], window=9)
        a_w = np.gradient(v_sm, dt_med, axis=0)
        omega_norm = np.linalg.norm(batch["lid_w"], axis=1)
        acc_norm = np.linalg.norm(a_w, axis=1)
        yaws = np.array(
            [
                math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0])))
                for R in batch["lid_R"]
            ]
        )
        for bin_deg in range(-180, 180, 30):
            in_bin = np.flatnonzero(
                (yaws >= bin_deg)
                & (yaws < bin_deg + 30)
                & (omega_norm < 0.05)
                & (acc_norm < 0.30)
            )
            if len(in_bin) == 0:
                continue
            best_i = int(in_bin[np.argmin(omega_norm[in_bin] + 0.5 * acc_norm[in_bin])])
            t_win = float(lid_t[best_i])
            ia = int(np.argmin(np.abs((access.scan_t_s + tau) - t_win)))
            imu_mask = np.abs(access.imu_t_s - t_win) <= 0.45
            if int(imu_mask.sum()) < 5:
                continue
            a_local = batch["lid_R"][best_i].T @ a_w[best_i]
            f_mean = access.imu_a[imu_mask].mean(axis=0) - ba
            g_up = f_mean - (R_LI @ a_local)
            g_norm = float(np.linalg.norm(g_up))
            if g_norm < 7.0 or g_norm > 12.0:
                continue
            u_g = g_up / g_norm
            if u_g[2] < 0.0:
                u_g = -u_g
            raw_scan, _ = access.read_scan(ia)
            pts_i, _ = _filter_range(raw_scan @ R_LI.T + T_LI)
            if len(pts_i) < 40:
                continue
            z_hint = float(np.percentile(pts_i[:, 2], 12))
            n_i, _, _ = _fit_ground_plane_ransac(pts_i, z_hint=z_hint)
            ang_deg = float(
                math.degrees(math.acos(np.clip(float(n_i @ u_g), -1.0, 1.0)))
            )
            diff_xy = np.degrees(n_i[:2] - u_g[:2])
            grav_samples.append(
                {
                    "segment_id": entry["segment_id"],
                    "heading_yaw_deg": float(yaws[best_i]),
                    "normal_to_gravity_deg": ang_deg,
                    "tilt_xy_diff_deg": [float(diff_xy[0]), float(diff_xy[1])],
                }
            )

        # Dynamics check per segment
        t_grid = lid_t[15:-15]
        if len(t_grid) < 30:
            continue
        if float(t_grid[0] + tau) < float(batch["imu_t"][0]) or float(
            t_grid[-1] + tau
        ) > float(batch["imu_t"][-1]):
            # Clamp dynamic check timestamps to valid IMU support when tau is large
            valid_t = (t_grid + tau >= batch["imu_t"][0] + 0.05) & (
                t_grid + tau <= batch["imu_t"][-1] - 0.05
            )
            if int(np.sum(valid_t)) < 30:
                continue
            t_grid_dyn = t_grid[valid_t]
            sl = np.flatnonzero(valid_t) + 15
        else:
            t_grid_dyn = t_grid
            sl = np.arange(15, len(lid_t) - 15)
        w_imu = _zero_phase_smooth(
            _interp_vec3(batch["imu_t"], batch["imu_w"] - bg, t_grid_dyn + tau),
            window=7,
        )
        w_l = _zero_phase_smooth(batch["lid_w"][sl], window=7)
        w_l_in_i = w_l @ R_LI.T
        gyro_sq_errs.append(np.sum((w_l_in_i - w_imu) ** 2, axis=1))
        if np.std(w_imu[:, 2]) > 1e-4:
            wz_corrs.append(float(np.corrcoef(w_imu[:, 2], w_l_in_i[:, 2])[0, 1]))

        # Compute body linear acc at IMU vs LiDAR with lever-arm compensation
        a_l = np.einsum("nji,nj->ni", batch["lid_R"][sl], a_w[sl])
        a_l_sm = _zero_phase_smooth(a_l, window=9)
        alpha_i = np.gradient(w_imu, dt_med, axis=0)
        w_la = w_imu @ R_LI
        al_la = alpha_i @ R_LI
        lever_l = _zero_phase_smooth(
            np.cross(al_la, T_IL) + np.cross(w_la, np.cross(w_la, T_IL)),
            window=9,
        )
        a_i_meas = _zero_phase_smooth(
            _interp_vec3(batch["imu_t"], batch["imu_a"] - ba, t_grid_dyn + tau),
            window=9,
        )
        # Demean planar components (remove static pitch gravity offset) for clean dynamic plot
        a_l_uncomp_i = a_l_sm @ R_LI.T
        a_l_comp_i = (a_l_sm + lever_l) @ R_LI.T
        peak_score = float(np.max(np.abs(w_imu[:, 2])))
        if dyn_best is None or peak_score > dyn_best["peak_score"]:
            peak_idx = int(np.argmax(np.abs(alpha_i[:, 2]) + 0.5 * np.abs(w_imu[:, 2])))
            t_c = float(t_grid_dyn[peak_idx])
            m = (t_grid_dyn >= t_c - 6.0) & (t_grid_dyn <= t_c + 6.0)
            if int(m.sum()) < 10:
                m = np.ones(len(t_grid_dyn), dtype=bool)
            dyn_best = {
                "peak_score": peak_score,
                "segment_id": entry["segment_id"],
                "t_rel": t_grid_dyn[m] - t_grid_dyn[0],
                "w_imu": w_imu[m],
                "w_l_in_i": w_l_in_i[m],
                "a_i_dyn": a_i_meas[m, :2] - np.median(a_i_meas[:, :2], axis=0),
                "a_uncomp_dyn": a_l_uncomp_i[m, :2]
                - np.median(a_l_uncomp_i[:, :2], axis=0),
                "a_comp_dyn": a_l_comp_i[m, :2] - np.median(a_l_comp_i[:, :2], axis=0),
                "turn_dataset_manifest": ds_path,
                "turn_batch_trace": bt_path,
                "turn_time_offset_s": tau,
            }

    opp_biases: list[np.ndarray] = []
    for i in range(len(grav_samples)):
        for j in range(i + 1, len(grav_samples)):
            dyaw = abs(
                (
                    grav_samples[i]["heading_yaw_deg"]
                    - grav_samples[j]["heading_yaw_deg"]
                    + 180.0
                )
                % 360.0
                - 180.0
            )
            if dyaw >= 150.0:
                opp_biases.append(
                    0.5
                    * (
                        np.asarray(grav_samples[i]["tilt_xy_diff_deg"])
                        + np.asarray(grav_samples[j]["tilt_xy_diff_deg"])
                    )
                )
    if opp_biases:
        tilt_bias_vec = np.median(np.vstack(opp_biases), axis=0)
    elif grav_samples:
        tilt_bias_vec = np.median(
            np.asarray([s["tilt_xy_diff_deg"] for s in grav_samples]), axis=0
        )
    else:
        tilt_bias_vec = np.zeros(2)

    gyro_rmse = (
        float(np.sqrt(np.mean(np.concatenate(gyro_sq_errs)))) if gyro_sq_errs else 0.0
    )
    grav_summary = {
        "evaluated_windows": len(grav_samples),
        "opposite_heading_pairs": len(opp_biases),
        "median_ground_to_gravity_deg": (
            float(np.median([s["normal_to_gravity_deg"] for s in grav_samples]))
            if grav_samples
            else 0.0
        ),
        "slope_cancelled_tilt_bias_deg": float(np.linalg.norm(tilt_bias_vec)),
    }
    dyn_summary = {
        "gyro_to_imu_rmse_rad_s": gyro_rmse,
        "wz_pearson_median": float(np.median(wz_corrs)) if wz_corrs else 0.0,
        "focus_segment_id": dyn_best["segment_id"] if dyn_best else None,
    }
    return (
        {"gravity": grav_summary, "dynamics": dyn_summary},
        {"grav_samples": grav_samples, "dyn_best": dyn_best},
    )


def render_single_visual_paradigm(
    *,
    output_dir: Path,
    segment_rows: list[dict[str, Any]],
    segment_entries: list[dict[str, Any]],
    joint_result: dict[str, Any],
    coarse_metrics: dict[str, Any],
    holdout_evaluations: list[dict[str, Any]],
    gates: list[dict[str, Any]],
    verdict: str,
) -> dict[str, Any]:
    """Generate the visual-first 3-figure joint-style suite + turn IMU submap PCDs."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return {"figures": [], "submap": {}, "gravity": {}, "dynamics": {}}

    diag_dir = Path(output_dir) / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    gd_metrics, gd_plot = evaluate_single_gravity_and_dynamics(
        segment_entries=segment_entries,
        result=joint_result,
    )
    dyn_best = gd_plot.get("dyn_best")
    submap_metrics: dict[str, Any] = {}
    submap_plot: dict[str, Any] | None = None
    if dyn_best is not None:
        submap_res = dict(joint_result)
        if dyn_best.get("turn_time_offset_s") is not None:
            submap_res["time_offset_s"] = float(dyn_best["turn_time_offset_s"])
        submap_metrics, submap_plot = evaluate_single_turn_imu_submap(
            dataset_manifest=dyn_best["turn_dataset_manifest"],
            batch_trace_path=dyn_best["turn_batch_trace"],
            result=submap_res,
            output_dir=output_dir,
        )

    written_figs: list[str] = []
    col_cal = "#1f9ee0"
    col_zero = "#eb4236"

    # Fig 1: Segment Coverage, Drops & Cross-Segment Extrinsic Consistency
    if segment_rows:
        fig1, axes1 = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=150)
        labels = [str(r["segment_id"]) for r in segment_rows]
        x = np.arange(len(labels))

        ax = axes1[0, 0]
        durs = [float(r.get("duration_s") or 0.0) for r in segment_rows]
        colors = [
            (
                "#2ca02c"
                if r.get("included_in_joint")
                else ("#1f77b4" if r.get("role") == "holdout" else "#d62728")
            )
            for r in segment_rows
        ]
        ax.bar(x, durs, color=colors, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
        ax.set_ylabel("Duration (s)")
        ax.set_title(
            f"Segment Ledger (Green=Train Included, Blue=Holdout, Red=Skipped)\n"
            f"Retained Scans = {coarse_metrics.get('coverage_ratio_all_segments', 0.0)*100:.2f}%, "
            f"Dropped = {coarse_metrics.get('dropped_scans_count', 0)}",
            fontsize=10.2,
            fontweight="bold",
        )
        ax.grid(True, axis="y", alpha=0.3)

        ax_lr = axes1[0, 1]
        ld = [float(r.get("left_turn_yaw_deg") or 0.0) for r in segment_rows]
        rd = [float(r.get("right_turn_yaw_deg") or 0.0) for r in segment_rows]
        ax_lr.bar(x - 0.18, ld, width=0.35, label="Left turn (deg)")
        ax_lr.bar(x + 0.18, rd, width=0.35, label="Right turn (deg)")
        ax_lr.axhline(60.0, color="gray", ls="--", lw=0.9)
        ax_lr.set_xticks(x)
        ax_lr.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
        ax_lr.set_ylabel("Yaw Excitation (deg)")
        ax_lr.set_title(
            "Per-Segment Bidirectional Turn Coverage", fontsize=10.2, fontweight="bold"
        )
        ax_lr.grid(True, axis="y", alpha=0.3)
        ax_lr.legend(fontsize=8.5)

        solved = [
            r for r in segment_rows if r.get("single_translation_LI_m") is not None
        ]
        ax_t = axes1[1, 0]
        ax_r = axes1[1, 1]
        if solved:
            s_lbl = [str(r["segment_id"]) for r in solved]
            sx = np.arange(len(s_lbl))
            tr = np.asarray([r["single_translation_LI_m"] for r in solved], dtype=float)
            rt = np.asarray([r["single_rotation_xyz_deg"] for r in solved], dtype=float)
            jt = joint_result["translation_LI_m"]
            jr = joint_result["rotation_xyz_deg"]
            for ax_i, nm in enumerate(("tx", "ty", "tz")):
                ax_t.plot(sx, tr[:, ax_i], "o-", label=f"{nm} (m)")
                ax_t.axhline(float(jt[ax_i]), ls="--", alpha=0.45)
            ax_t.set_xticks(sx)
            ax_t.set_xticklabels(s_lbl, rotation=22, ha="right", fontsize=8)
            ax_t.set_ylabel("T_LI (m)")
            ax_t.set_title(
                f"Cross-Segment T_LI vs Joint (Δt_xy={coarse_metrics.get('cross_segment_translation_xy_spread_m', 0):.2f} m)",
                fontsize=10.2,
                fontweight="bold",
            )
            ax_t.grid(True, alpha=0.3)
            ax_t.legend(fontsize=8.5)

            for ax_i, nm in enumerate(("rx", "ry", "rz")):
                ax_r.plot(sx, rt[:, ax_i], "o-", label=f"{nm} (deg)")
                ax_r.axhline(float(jr[ax_i]), ls="--", alpha=0.45)
            ax_r.set_xticks(sx)
            ax_r.set_xticklabels(s_lbl, rotation=22, ha="right", fontsize=8)
            ax_r.set_ylabel("Rotation XYZ (deg)")
            ax_r.set_title(
                f"Cross-Segment Rotation vs Joint (ΔR={coarse_metrics.get('cross_segment_rotation_spread_deg', 0):.2f}°)",
                fontsize=10.2,
                fontweight="bold",
            )
            ax_r.grid(True, alpha=0.3)
            ax_r.legend(fontsize=8.5)
        else:
            ax_t.axis("off")
            ax_r.axis("off")

        fig1.tight_layout()
        p1 = diag_dir / "fig1_segments_and_consistency.png"
        fig1.savefig(p1)
        plt.close(fig1)
        written_figs.append(str(p1.resolve()))

    # Fig 2: Pure-IMU Turn Submap Wall Sharpness (Joint-Style Intuitive Point Cloud Check)
    if submap_plot is not None:
        fig2, axes2 = plt.subplots(2, 2, figsize=(15, 11.5), dpi=160)
        cal_pts = submap_plot["cal_pts"]
        zero_pts = submap_plot["zero_pts"]
        bias_pts = submap_plot["bias_pts"]
        zg = submap_plot["z_ground"]
        bp = submap_plot.get("best_patch")

        ax = axes2[0, 0]
        vc = cal_pts[cal_pts[:, 2] > zg + 0.35]
        vz = zero_pts[zero_pts[:, 2] > zg + 0.35]
        ax.scatter(
            vz[::3, 0],
            vz[::3, 1],
            s=0.35,
            c=col_zero,
            alpha=0.4,
            label="Zero lever/lag (red)",
        )
        ax.scatter(
            vc[::3, 0],
            vc[::3, 1],
            s=0.35,
            c=col_cal,
            alpha=0.55,
            label="Calibrated (blue)",
        )
        ax.plot(
            submap_plot["traj"]["pos"][:, 0],
            submap_plot["traj"]["pos"][:, 1],
            "k-",
            lw=2.0,
            label="100Hz IMU Strapdown",
        )
        if bp is not None:
            ax.plot(float(bp["mean"][0]), float(bp["mean"][1]), "yo", ms=8, mec="k")
        ax.set_xlim(-35, 35)
        ax.set_ylim(-35, 35)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        ax.set_title(
            f"Turn Pure-IMU Submap ([{submap_metrics['window_rel_start_s']:.1f}, {submap_metrics['window_rel_end_s']:.1f}]s, "
            f"Δψ={submap_metrics['integrated_imu_rotation_deg']:.1f}°)",
            fontsize=10.2,
            fontweight="bold",
        )
        ax.legend(markerscale=8, loc="upper right")

        zcx, zcy = (
            (float(bp["mean"][0]), float(bp["mean"][1]))
            if bp is not None
            else (0.0, 10.0)
        )
        hw = 5.5
        for sub_ax, pts, col, title in (
            (
                axes2[0, 1],
                cal_pts,
                col_cal,
                f"Zoomed Wall — Calibrated Extrinsics\nWall σ_med = {submap_metrics['calibrated']['median_wall_thickness_cm']:.2f} cm | "
                f"P90 = {submap_metrics['calibrated']['p90_wall_thickness_cm']:.2f} cm",
            ),
            (
                axes2[1, 0],
                bias_pts,
                col_zero,
                f"Zoomed Wall — Injected Bias (+2.5°/+45cm/+45ms)\nWall σ_med = {submap_metrics['common_mode_bias_ablation']['median_wall_thickness_cm']:.2f} cm "
                f"({submap_metrics['bias_blur_ratio']:.2f}x blur)",
            ),
        ):
            m = (
                (pts[:, 2] > zg + 0.75)
                & (np.abs(pts[:, 0] - zcx) <= hw)
                & (np.abs(pts[:, 1] - zcy) <= hw)
            )
            if int(np.sum(m)) < 30:
                m = (
                    (pts[:, 2] > zg + 0.4)
                    & (np.abs(pts[:, 0] - zcx) <= hw)
                    & (np.abs(pts[:, 1] - zcy) <= hw)
                )
            sub_ax.scatter(pts[m, 0], pts[m, 1], s=2.2, c=col, alpha=0.65)
            sub_ax.set_aspect("equal")
            sub_ax.grid(True, alpha=0.3)
            sub_ax.set_title(title, fontsize=10.0, fontweight="bold")

        axb = axes2[1, 1]
        meds = [
            submap_metrics["calibrated"]["median_wall_thickness_cm"],
            submap_metrics["zero_lever_zero_lag"]["median_wall_thickness_cm"],
            submap_metrics["common_mode_bias_ablation"]["median_wall_thickness_cm"],
        ]
        p90s = [
            submap_metrics["calibrated"]["p90_wall_thickness_cm"],
            submap_metrics["zero_lever_zero_lag"]["p90_wall_thickness_cm"],
            submap_metrics["common_mode_bias_ablation"]["p90_wall_thickness_cm"],
        ]
        xp = np.arange(3)
        axb.bar(
            xp - 0.17, meds, width=0.32, color="#2b8cbe", label="Median Wall σ (cm)"
        )
        axb.bar(xp + 0.17, p90s, width=0.32, color="#e34a33", label="P90 Wall σ (cm)")
        for idx_b, (mv, pv) in enumerate(zip(meds, p90s)):
            axb.text(idx_b - 0.17, mv + 0.2, f"{mv:.1f}", ha="center", fontsize=8.5)
            axb.text(idx_b + 0.17, pv + 0.2, f"{pv:.1f}", ha="center", fontsize=8.5)
        axb.set_xticks(xp)
        axb.set_xticklabels(["Calibrated", "Zero Lever/Lag", "Bias Perturbed"])
        axb.set_ylabel("Wall Point-to-Plane Thickness (cm)")
        axb.set_title(
            "Pure-IMU Submap Wall Sharpness Check", fontsize=10.2, fontweight="bold"
        )
        axb.grid(True, axis="y", alpha=0.3)
        axb.legend(fontsize=8.5)

        fig2.tight_layout()
        p2 = diag_dir / "fig2_turn_imu_submap_sharpness.png"
        fig2.savefig(p2)
        plt.close(fig2)
        written_figs.append(str(p2.resolve()))

    # Fig 3: Dynamics, Multi-Heading Gravity Alignment, Holdout & Concise Scorecard
    fig3, axes3 = plt.subplots(2, 2, figsize=(15.5, 11.0), dpi=160)
    if dyn_best is not None:
        tr = dyn_best["t_rel"]
        ax = axes3[0, 0]
        ax.plot(tr, dyn_best["w_imu"][:, 2], "k-", lw=2.0, label="IMU ω_z")
        ax.plot(
            tr,
            dyn_best["w_l_in_i"][:, 2],
            color=col_cal,
            ls="--",
            lw=1.6,
            label="LiDAR -> IMU ω_z",
        )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("ω_z (rad/s)")
        ax.set_title(
            f"Gyro Alignment ({dyn_best['segment_id']}) | All-Seg RMSE = {gd_metrics['dynamics']['gyro_to_imu_rmse_rad_s']:.4f} rad/s",
            fontsize=10.2,
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

        axa = axes3[0, 1]
        err_uncomp = np.linalg.norm(
            dyn_best["a_uncomp_dyn"] - dyn_best["a_i_dyn"], axis=1
        )
        err_comp = np.linalg.norm(dyn_best["a_comp_dyn"] - dyn_best["a_i_dyn"], axis=1)
        axa.plot(
            tr,
            err_uncomp,
            color=col_zero,
            ls="--",
            lw=1.4,
            label=f"Without T_LI (RMS={np.sqrt(np.mean(err_uncomp**2)):.3f})",
        )
        axa.plot(
            tr,
            err_comp,
            color="#1b7837",
            lw=1.8,
            label=f"With T_LI (RMS={np.sqrt(np.mean(err_comp**2)):.3f})",
        )
        axa.set_xlabel("Time (s)")
        axa.set_ylabel("Planar Acc Residual (m/s²)")
        axa.set_title(
            "Dynamic Acceleration Consistency (Lever-Arm Effect)",
            fontsize=10.2,
            fontweight="bold",
        )
        axa.grid(True, alpha=0.3)
        axa.legend(fontsize=8.5)
    else:
        axes3[0, 0].axis("off")
        axes3[0, 1].axis("off")

    axv = axes3[1, 0]
    gs = gd_plot.get("grav_samples") or []
    gm = gd_metrics["gravity"]
    if gs:
        axv.scatter(
            [s["heading_yaw_deg"] for s in gs],
            [s["normal_to_gravity_deg"] for s in gs],
            c=col_cal,
            s=40,
            label="LiDAR Ground Normal vs IMU g",
        )
    axv.set_xlabel("Vehicle Heading Yaw (deg)")
    axv.set_ylabel("Ground-to-Gravity Angle (deg)")
    axv.set_title(
        f"Multi-Heading Ground vs IMU Gravity ({gm['evaluated_windows']} windows)\n"
        f"Median = {gm['median_ground_to_gravity_deg']:.2f}° | Slope-Cancelled Bias = {gm['slope_cancelled_tilt_bias_deg']:.2f}°",
        fontsize=10.0,
        fontweight="bold",
    )
    axv.grid(True, alpha=0.3)
    if gs:
        axv.legend(fontsize=8.5)

    axt = axes3[1, 1]
    axt.axis("off")
    rows = [
        [g["name"], str(g["evidence"])[:68], str(g["status"]).upper()] for g in gates
    ]
    rows.append(
        [
            "FINAL VERDICT",
            (
                f"R={np.round(joint_result['rotation_xyz_deg'], 2).tolist()}°, "
                f"t={np.round(joint_result['translation_LI_m'], 3).tolist()}m, "
                f"τ={joint_result['time_offset_s']*1000:.1f}ms"
            ),
            verdict.upper(),
        ]
    )
    tbl = axt.table(
        cellText=rows,
        colLabels=["Diagnostic Pillar", "Key Measured Evidence", "Status"],
        colWidths=[0.24, 0.58, 0.18],
        loc="center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.2)
    tbl.scale(1.0, 1.85)
    for (r_i, _), cell in tbl.get_celld().items():
        if r_i == 0:
            cell.set_facecolor("#223344")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif r_i == len(rows):
            cell.set_facecolor("#e5f5e0")
            cell.get_text().set_weight("bold")
    axt.set_title(
        "Single-LiDAR Joint-Paradigm Diagnostic Scorecard",
        fontsize=10.2,
        fontweight="bold",
    )

    fig3.tight_layout()
    p3 = diag_dir / "fig3_dynamics_gravity_and_scorecard.png"
    fig3.savefig(p3)
    plt.close(fig3)
    written_figs.append(str(p3.resolve()))

    return {
        "figures": written_figs,
        "submap": submap_metrics,
        "gravity": gd_metrics["gravity"],
        "dynamics": gd_metrics["dynamics"],
    }
