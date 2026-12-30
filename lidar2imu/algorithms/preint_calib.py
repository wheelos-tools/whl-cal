"""Windowed SE(3) IMU preintegration solver for single- and multi-segment L2I.

Implements P2/P3 of `.agents/notes/lidar2imu/segment_calibration_plan.md`:
- Eliminates GRIL's noisy 2nd-order velocity differentiation (`dv_L/dt`) and
  vulnerable Patchwork++ ground constraints in favor of direct 3-point SE(3)
  position double-integration residuals coupled with 3D gyroscope alignment.
- Shares spatial extrinsics `(R_LI, t_LI)` across segments while retaining
  per-segment nuisance states `(tau_s, b_g,s, b_a,s, g_W,s)` and exact
  Schur-complement observability over the 6-DoF extrinsic Hessian.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation as Rot

from lidar2imu.evaluation.quality_gates import (
    _interp_vec3,
    _project_so3,
    _zero_phase_smooth,
    parse_batch_trace_arrays,
)
from lidar2lidar.lie import se3_log6


@dataclass(frozen=True)
class PreintCalibConfig:
    window_half_s: float = 1.5
    stride_s: float = 0.5
    gyro_stride_s: float = 0.12
    share_time_offset: bool = False
    share_cross_sensor_tau: bool = False
    max_time_offset_s: float = 0.20
    max_acc_bias_m_s2: float = 0.15
    max_gyro_bias_rad_s: float = 0.05
    gyro_sigma_rad_s: float = 0.025
    pos_vel_sigma_m_s: float = 0.04
    acc_bias_prior_sigma_m_s2: float = 0.0
    gyro_bias_prior_sigma_rad_s: float = 0.0
    gravity_norm_ref: float = 9.80665
    gravity_norm_sigma: float = 0.015
    gravity_sigma_deg: float = 1.2
    gravity_chunk_s: float = 35.0
    gravity_continuity_sigma_m_s2: float = 0.12
    max_nfev: int = 150


def _prepare_segment(trace_path: Path, cfg: PreintCalibConfig) -> dict[str, Any]:
    bt = parse_batch_trace_arrays(trace_path)
    t_l = bt["lid_t"]
    R_wl = bt["lid_R"]
    p_l = bt["lid_p"]
    w_l = _zero_phase_smooth(bt["lid_w"], window=5)
    t_i = bt["imu_t"]
    w_i = _zero_phase_smooth(bt["imu_w"], window=11)
    a_i = bt["imu_a"]
    if len(t_i) > 1 and np.any(np.diff(t_i) <= 0.0):
        _, uniq_idx = np.unique(t_i, return_index=True)
        uniq_idx = np.sort(uniq_idx)
        t_i = t_i[uniq_idx]
        w_i = w_i[uniq_idx]
        a_i = a_i[uniq_idx]

    margin = min(0.22, cfg.max_time_offset_s + 0.02)
    valid = (t_l >= t_i[0] + margin) & (t_l <= t_i[-1] - margin)
    if int(np.sum(valid)) < 30:
        valid = (t_l >= t_i[0] + 0.02) & (t_l <= t_i[-1] - 0.02)
    t_lv = t_l[valid]
    p_lv = p_l[valid]
    R_lv = R_wl[valid]
    w_lv = w_l[valid]
    if len(t_lv) < 20:
        raise ValueError(f"Insufficient valid overlapping states in {trace_path}")

    dt_s = np.diff(t_lv)
    dt_med = float(np.median(dt_s))
    step = max(4, int(round(cfg.window_half_s / max(1e-4, dt_med))))
    if 2 * step >= len(t_lv):
        step = max(2, (len(t_lv) - 1) // 3)
    stride = max(1, int(round(cfg.stride_s / max(1e-4, dt_med))))
    idx0 = np.arange(0, len(t_lv) - 2 * step, stride)
    if len(idx0) == 0:
        idx0 = np.array([0], dtype=np.int64)
    idx1 = idx0 + step
    idx2 = idx0 + 2 * step
    dt01 = t_lv[idx1] - t_lv[idx0]
    dt12 = t_lv[idx2] - t_lv[idx1]
    gyro_stride = max(1, int(round(cfg.gyro_stride_s / max(1e-4, dt_med))))
    gyro_idx = np.arange(0, len(t_lv), gyro_stride, dtype=np.int64)
    if len(gyro_idx) < 20:
        gyro_idx = np.arange(len(t_lv), dtype=np.int64)

    cs_w = CubicSpline(t_i, w_i, axis=0, extrapolate=True) if len(t_i) >= 4 else None
    cs_a = CubicSpline(t_i, a_i, axis=0, extrapolate=True) if len(t_i) >= 4 else None

    t_mid_w = 0.5 * (t_lv[idx0] + t_lv[idx2])
    dur_w = float(t_mid_w[-1] - t_mid_w[0]) if len(t_mid_w) > 1 else 0.0
    if cfg.gravity_chunk_s > 0.0 and dur_w > cfg.gravity_chunk_s * 1.3:
        n_chunks = max(1, int(round(dur_w / cfg.gravity_chunk_s)))
    else:
        n_chunks = 1
    if n_chunks > 1:
        edges = np.linspace(t_mid_w[0] - 1e-6, t_mid_w[-1] + 1e-6, n_chunks + 1)
        chunk_of_win = np.clip(np.searchsorted(edges[1:-1], t_mid_w), 0, n_chunks - 1)
    else:
        chunk_of_win = np.zeros(len(idx0), dtype=np.int64)

    still_m = np.linalg.norm(w_i, axis=1) < 0.02
    g_est = (
        float(np.median(np.linalg.norm(a_i[still_m], axis=1)))
        if int(np.sum(still_m)) >= 10
        else None
    )

    # Estimate initial segment gravity direction in world frame W_s (~ -g_ref * Z)
    g_w0 = np.array([0.0, 0.0, -(g_est or cfg.gravity_norm_ref)], dtype=np.float64)
    return {
        "trace": str(Path(trace_path).resolve()),
        "t_lv": t_lv,
        "p_lv": p_lv,
        "R_lv": R_lv,
        "w_lv": w_lv,
        "dt_s": dt_s,
        "idx0": idx0,
        "idx1": idx1,
        "idx2": idx2,
        "gyro_idx": gyro_idx,
        "dt01": dt01,
        "dt12": dt12,
        "dt02": dt01 + dt12,
        "t_i": t_i,
        "w_i": w_i,
        "a_i": a_i,
        "cs_w": cs_w,
        "cs_a": cs_a,
        "chunk_of_win": chunk_of_win,
        "n_chunks": n_chunks,
        "g_est": g_est,
        "g_w0": g_w0,
    }


def _svd_procrustes_rotation(w_l: np.ndarray, w_i: np.ndarray) -> np.ndarray:
    """Solve R_LI minimizing ||R_LI w_l - w_i||_F."""
    H = w_i.T @ w_l
    U, _, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
    return _project_so3(U @ np.diag([1.0, 1.0, d]) @ Vt)


def _grid_search_lags(
    segs: list[dict[str, Any]],
    cfg: PreintCalibConfig,
) -> tuple[np.ndarray, list[float]]:
    taus_grid = np.linspace(
        -min(0.15, cfg.max_time_offset_s),
        min(0.15, cfg.max_time_offset_s),
        61,
    )
    tau_inits: list[float] = []
    R_cands: list[np.ndarray] = []
    for s in segs:
        t_lv, w_lv, t_i, w_i = s["t_lv"], s["w_lv"], s["t_i"], s["w_i"]
        best_tau, best_err, best_R = 0.0, 1e9, np.eye(3)
        for tau in taus_grid:
            wq = (
                s["cs_w"](t_lv + tau)
                if s["cs_w"] is not None
                else _interp_vec3(t_i, w_i, t_lv + tau, require_within_bounds=False)
            )
            m = np.linalg.norm(wq, axis=1) > 0.04
            if int(np.sum(m)) < 10:
                m = np.ones(len(t_lv), dtype=bool)
            R_try = _svd_procrustes_rotation(w_lv[m], wq[m])
            err = float(np.mean(np.sum((w_lv[m] @ R_try.T - wq[m]) ** 2, axis=1)))
            if err < best_err:
                best_err, best_tau, best_R = err, float(tau), R_try
        tau_inits.append(best_tau)
        R_cands.append(best_R)

    rvecs = np.array([Rot.from_matrix(R).as_rotvec() for R in R_cands])
    R_svd = Rot.from_rotvec(np.median(rvecs, axis=0)).as_matrix()
    return R_svd, tau_inits


def _init_rotation_and_lags(
    segs: list[dict[str, Any]],
    cfg: PreintCalibConfig,
) -> tuple[np.ndarray, list[float]]:
    R_svd, tau_inits = _grid_search_lags(segs, cfg)
    # Generate candidate R_LI seeds: Procrustes consensus + 8 yaw offsets
    # around R_svd so planar driving (where pure gyro locks roll/pitch but leaves
    # yaw unobservable) converges globally for any mounting angle (0, +-45, +-90, +-135, 180).
    candidates = [R_svd] + [
        Rot.from_euler("z", yaw, degrees=True).as_matrix() @ R_svd
        for yaw in (45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)
    ]

    # Pick lowest-cost seed via quick single-chunk evaluation using the unified solver
    best_R0, best_cost = R_svd, 1e18
    fast_cfg = replace(cfg, max_nfev=25)
    for R_cand in candidates:
        res_c = _solve_prepared_preint(
            {"lidar": segs},
            {"lidar": R_cand},
            {"lidar": np.zeros(3, dtype=np.float64)},
            {"lidar": tau_inits},
            cfg=fast_cfg,
            use_chunks=False,
            compute_obs=False,
        )
        if res_c["cost_final"] < best_cost:
            best_cost = res_c["cost_final"]
            best_R0 = np.asarray(
                res_c["result"]["rotation_LI_matrix"], dtype=np.float64
            )
    return best_R0, tau_inits


def _matrix_sqrt_info(info: np.ndarray) -> np.ndarray:
    sym = 0.5 * (info + info.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-12)
    return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T


def _se3_from_rt(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _solve_prepared_preint(
    segs_by_sensor: dict[str, list[dict[str, Any]]],
    R0_by_sensor: dict[str, np.ndarray],
    p_il0_by_sensor: dict[str, np.ndarray],
    tau0_by_sensor: dict[str, list[float]],
    *,
    l2l_edges: list[dict[str, Any]] | None = None,
    gravity_windows: list[dict[str, Any]] | None = None,
    z_cm_prior_m: float | None = None,
    z_cm_prior_sigma_m: float = 0.04,
    sensor_z_priors_m: dict[str, float] | None = None,
    cfg: PreintCalibConfig = PreintCalibConfig(),
    use_chunks: bool = True,
    compute_obs: bool = True,
) -> dict[str, Any]:
    sensor_names = list(segs_by_sensor.keys())
    n_sensors = len(sensor_names)
    n_segs = len(segs_by_sensor[sensor_names[0]])
    edges = list(l2l_edges or [])
    grav_wins = list(gravity_windows or [])
    whiteners = [
        _matrix_sqrt_info(np.asarray(e["info_matrix_6d"], dtype=np.float64))
        for e in edges
    ]
    sensor_index = {name: idx for idx, name in enumerate(sensor_names)}

    g_ests = [
        s["g_est"] for s in segs_by_sensor[sensor_names[0]] if s["g_est"] is not None
    ]
    g_ref = float(np.median(g_ests)) if g_ests else cfg.gravity_norm_ref

    # Normalize correlated odometry samples when L2L edges are coupled so
    # differential drift cannot overpower high-precision static L2L factors,
    # while keeping common-mode yaw stiffness intact.
    gyro_eff_sigma = cfg.gyro_sigma_rad_s * (2.5 if edges else 1.0)
    pos_eff_sigma = cfg.pos_vel_sigma_m_s * (2.0 if edges else 1.0)
    total_gyro_obs = sum(
        len(segs_by_sensor[sn][si]["gyro_idx"])
        for sn in sensor_names
        for si in range(n_segs)
    )
    w_grav = (
        math.sqrt(max(1.0, total_gyro_obs / (12.0 * max(1, len(grav_wins)))))
        / math.radians(max(0.05, cfg.gravity_sigma_deg))
        if grav_wins
        else 0.0
    )

    if cfg.share_cross_sensor_tau and not cfg.share_time_offset:
        raise ValueError(
            "PreintCalibConfig.share_cross_sensor_tau=True requires "
            "share_time_offset=True"
        )
    share_all_tau = bool(cfg.share_cross_sensor_tau and cfg.share_time_offset)
    n_tau_per_sensor = 1 if cfg.share_time_offset else n_segs
    n_tau_total = 1 if share_all_tau else n_sensors * n_tau_per_sensor
    ext_dim = 6 * n_sensors
    tau_start = ext_dim
    seg_bias_start = tau_start + n_tau_total
    gw_start = seg_bias_start + 6 * n_segs

    gw_offsets: dict[tuple[int, int], tuple[int, int]] = {}
    cur_dim = gw_start
    for seg_idx in range(n_segs):
        for k, s_name in enumerate(sensor_names):
            nc = int(segs_by_sensor[s_name][seg_idx]["n_chunks"]) if use_chunks else 1
            gw_offsets[(seg_idx, k)] = (cur_dim, nc)
            cur_dim += 3 * nc
    total_dim = cur_dim

    def _eval(x: np.ndarray, return_details: bool = False):
        R_list: list[np.ndarray] = []
        p_il_list: list[np.ndarray] = []
        t_li_list: list[np.ndarray] = []
        T_IK_list: list[np.ndarray] = []
        for k, s_name in enumerate(sensor_names):
            rk = x[6 * k : 6 * k + 3]
            pk = x[6 * k + 3 : 6 * k + 6]
            R_li = Rot.from_rotvec(rk).as_matrix() @ R0_by_sensor[s_name]
            t_li = -(R_li @ pk)
            R_list.append(R_li)
            p_il_list.append(pk)
            t_li_list.append(t_li)
            T_IK_list.append(_se3_from_rt(R_li, t_li))

        res_kin: list[np.ndarray] = []
        res_prior: list[np.ndarray] = []
        per_sensor_segs: dict[str, list[dict[str, Any]]] = {
            name: [] for name in sensor_names
        }

        for seg_idx in range(n_segs):
            b_off = seg_bias_start + seg_idx * 6
            bg = x[b_off : b_off + 3]
            ba = x[b_off + 3 : b_off + 6]
            for k, s_name in enumerate(sensor_names):
                s = segs_by_sensor[s_name][seg_idx]
                R_li = R_list[k]
                p_il = p_il_list[k]
                if share_all_tau:
                    tau = float(x[tau_start])
                elif cfg.share_time_offset:
                    tau = float(x[tau_start + k])
                else:
                    tau = float(x[tau_start + k * n_segs + seg_idx])
                g_off, nc = gw_offsets[(seg_idx, k)]
                gw_arr = x[g_off : g_off + 3 * nc].reshape(nc, 3)

                t_lv = s["t_lv"]
                t_q = t_lv + tau
                g_idx = s["gyro_idx"]
                w_iq_g = (
                    s["cs_w"](t_q[g_idx])
                    if s["cs_w"] is not None
                    else _interp_vec3(
                        s["t_i"], s["w_i"], t_q[g_idx], require_within_bounds=False
                    )
                )
                a_iq = (
                    s["cs_a"](t_q)
                    if s["cs_a"] is not None
                    else _interp_vec3(
                        s["t_i"], s["a_i"], t_q, require_within_bounds=False
                    )
                )
                e_gyro = s["w_lv"][g_idx] @ R_li.T - w_iq_g + bg
                r_gyro = (e_gyro / gyro_eff_sigma).reshape(-1)

                f_w = np.einsum("nij,nj->ni", s["R_lv"], (a_iq - ba) @ R_li)
                dt_s = s["dt_s"]
                V = np.zeros_like(f_w)
                V[1:] = np.cumsum(0.5 * (f_w[:-1] + f_w[1:]) * dt_s[:, None], axis=0)
                S = np.zeros_like(f_w)
                S[1:] = np.cumsum(0.5 * (V[:-1] + V[1:]) * dt_s[:, None], axis=0)

                i0, i1, i2 = s["idx0"], s["idx1"], s["idx2"]
                dt01, dt12, dt02 = s["dt01"], s["dt12"], s["dt02"]
                pI0 = s["p_lv"][i0] + np.einsum("nij,j->ni", s["R_lv"][i0], p_il)
                pI1 = s["p_lv"][i1] + np.einsum("nij,j->ni", s["R_lv"][i1], p_il)
                pI2 = s["p_lv"][i2] + np.einsum("nij,j->ni", s["R_lv"][i2], p_il)
                J1 = (S[i1] - S[i0]) - V[i0] * dt01[:, None]
                J2 = (S[i2] - S[i0]) - V[i0] * dt02[:, None]
                lhs = (pI2 - pI0) / dt02[:, None] - (pI1 - pI0) / dt01[:, None]
                gw_win = gw_arr[s["chunk_of_win"]] if nc > 1 else gw_arr[0][None, :]
                rhs = 0.5 * dt12[:, None] * gw_win + (
                    J2 / dt02[:, None] - J1 / dt01[:, None]
                )
                e_pos = lhs - rhs
                r_pos = (e_pos / pos_eff_sigma).reshape(-1)
                r_g = (np.linalg.norm(gw_arr, axis=1) - g_ref) / cfg.gravity_norm_sigma
                res_kin.extend([r_gyro, r_pos])
                res_prior.append(r_g)
                if nc > 1:
                    chunk_scale = math.sqrt(max(1.0, cfg.gravity_chunk_s) / 35.0)
                    res_prior.append(
                        (gw_arr[1:] - gw_arr[:-1]).reshape(-1)
                        / (cfg.gravity_continuity_sigma_m_s2 * chunk_scale)
                    )

                if return_details:
                    ba_lid = R_li.T @ ba
                    axes = ("x", "y", "z")
                    sat_a = [
                        ax
                        for ax, val in zip(axes, ba)
                        if abs(float(val)) >= cfg.max_acc_bias_m_s2 - 1e-4
                    ]
                    sat_g = [
                        ax
                        for ax, val in zip(axes, bg)
                        if abs(float(val)) >= cfg.max_gyro_bias_rad_s - 1e-4
                    ]
                    gw_mean = np.mean(gw_arr, axis=0)
                    per_sensor_segs[s_name].append(
                        {
                            "index": seg_idx,
                            "trace": s["trace"],
                            "states": int(len(t_lv)),
                            "effective_time_offset_s": float(tau),
                            "pos_vel_rms_m_s": float(np.sqrt(np.mean(e_pos**2))),
                            "gyro_rms_rad_s": float(np.sqrt(np.mean(e_gyro**2))),
                            "gyro_bias_imu_rad_s": [float(v) for v in bg],
                            "acc_bias_imu_m_s2": [float(v) for v in ba],
                            "acc_bias_lidar_m_s2": [float(v) for v in ba_lid],
                            "acc_bias_saturated_axes": sat_a,
                            "gyro_bias_saturated_axes": sat_g,
                            "gravity_world_m_s2": [float(v) for v in gw_mean],
                        }
                    )

            if cfg.acc_bias_prior_sigma_m_s2 > 0.0:
                res_prior.append(ba / cfg.acc_bias_prior_sigma_m_s2)
            if cfg.gyro_bias_prior_sigma_rad_s > 0.0:
                res_prior.append(bg / cfg.gyro_bias_prior_sigma_rad_s)

        for edge, W_edge in zip(edges, whiteners):
            sa = str(edge.get("sensor_a", sensor_names[0]))
            sb = str(
                edge.get(
                    "sensor_b", sensor_names[1] if n_sensors > 1 else sensor_names[0]
                )
            )
            ia = sensor_index[sa]
            ib = sensor_index[sb]
            T_AB_pred = np.linalg.inv(T_IK_list[ia]) @ T_IK_list[ib]
            T_meas = np.asarray(edge["transformation"], dtype=np.float64)
            res_kin.append(W_edge @ se3_log6(np.linalg.inv(T_meas) @ T_AB_pred))

        for gw in grav_wins:
            u_g = np.asarray(gw["u_g_imu"], dtype=np.float64)
            P_tan = np.eye(3, dtype=np.float64) - np.outer(u_g, u_g)
            if "sensor_normals" in gw:
                for sn_g, n_lid in gw["sensor_normals"].items():
                    if sn_g in sensor_index:
                        k_g = sensor_index[sn_g]
                        res_kin.append(
                            w_grav * (P_tan @ (R_list[k_g] @ np.asarray(n_lid)))
                        )
            else:
                if "n_a_lidar" in gw and n_sensors >= 1:
                    res_kin.append(
                        w_grav * (P_tan @ (R_list[0] @ np.asarray(gw["n_a_lidar"])))
                    )
                if "n_b_lidar" in gw and n_sensors >= 2:
                    res_kin.append(
                        w_grav * (P_tan @ (R_list[1] @ np.asarray(gw["n_b_lidar"])))
                    )

        if sensor_z_priors_m:
            sig_z = max(1e-4, z_cm_prior_sigma_m)
            for s_name, z_val in sensor_z_priors_m.items():
                if s_name in sensor_index:
                    k_z = sensor_index[s_name]
                    res_prior.append(
                        np.array([(float(t_li_list[k_z][2]) - float(z_val)) / sig_z])
                    )
        elif z_cm_prior_m is not None:
            z_mean = float(np.mean([t_li[2] for t_li in t_li_list]))
            res_prior.append(
                np.array(
                    [(z_mean - float(z_cm_prior_m)) / max(1e-4, z_cm_prior_sigma_m)]
                )
            )

        vec = np.concatenate(res_kin + res_prior)
        if return_details:
            return {
                "R_list": R_list,
                "t_list": t_li_list,
                "T_IK_list": T_IK_list,
                "per_sensor_segs": per_sensor_segs,
                "kinematic_dim": sum(len(v) for v in res_kin),
                "residual_vec": vec,
            }
        return vec

    x0 = np.zeros(total_dim, dtype=np.float64)
    lb: list[float] = []
    ub: list[float] = []
    for k, s_name in enumerate(sensor_names):
        x0[6 * k + 3 : 6 * k + 6] = p_il0_by_sensor[s_name]
        lb.extend([-2.5] * 3 + [-15.0] * 3)
        ub.extend([+2.5] * 3 + [+15.0] * 3)
    if share_all_tau:
        all_taus = [v for sn in sensor_names for v in tau0_by_sensor[sn]]
        x0[tau_start] = float(
            np.clip(np.median(all_taus), -cfg.max_time_offset_s, cfg.max_time_offset_s)
        )
        lb.append(-cfg.max_time_offset_s)
        ub.append(+cfg.max_time_offset_s)
    else:
        for k, s_name in enumerate(sensor_names):
            taus = tau0_by_sensor[s_name]
            if cfg.share_time_offset:
                x0[tau_start + k] = float(
                    np.clip(
                        np.median(taus), -cfg.max_time_offset_s, cfg.max_time_offset_s
                    )
                )
                lb.append(-cfg.max_time_offset_s)
                ub.append(+cfg.max_time_offset_s)
            else:
                for seg_idx in range(n_segs):
                    x0[tau_start + k * n_segs + seg_idx] = float(
                        np.clip(
                            taus[seg_idx],
                            -cfg.max_time_offset_s,
                            cfg.max_time_offset_s,
                        )
                    )
                    lb.append(-cfg.max_time_offset_s)
                    ub.append(+cfg.max_time_offset_s)
    for seg_idx in range(n_segs):
        lb.extend([-cfg.max_gyro_bias_rad_s] * 3 + [-cfg.max_acc_bias_m_s2] * 3)
        ub.extend([+cfg.max_gyro_bias_rad_s] * 3 + [+cfg.max_acc_bias_m_s2] * 3)
    for seg_idx in range(n_segs):
        for k, s_name in enumerate(sensor_names):
            g_off, nc = gw_offsets[(seg_idx, k)]
            gw0 = [0.0, 0.0, -g_ref]
            for c in range(nc):
                x0[g_off + 3 * c : g_off + 3 * c + 3] = gw0
                lb.extend([-3.0, -3.0, -11.5])
                ub.extend([+3.0, +3.0, -8.0])

    r_init = _eval(x0)
    cost_init = float(0.5 * np.dot(r_init, r_init))
    n_res = len(r_init)

    S_jac = lil_matrix((n_res, total_dim), dtype=np.int8)
    row = 0
    for seg_idx in range(n_segs):
        b_off = seg_bias_start + seg_idx * 6
        for k, s_name in enumerate(sensor_names):
            s = segs_by_sensor[s_name][seg_idx]
            rk_sl = slice(6 * k, 6 * k + 3)
            pk_sl = slice(6 * k + 3, 6 * k + 6)
            tau_col = (
                tau_start
                if share_all_tau
                else (
                    tau_start + k
                    if cfg.share_time_offset
                    else tau_start + k * n_segs + seg_idx
                )
            )
            g_off, nc = gw_offsets[(seg_idx, k)]
            ng = 3 * len(s["gyro_idx"])
            S_jac[row : row + ng, rk_sl] = 1
            S_jac[row : row + ng, tau_col] = 1
            S_jac[row : row + ng, b_off : b_off + 3] = 1
            row += ng

            nw = len(s["idx0"])
            S_jac[row : row + 3 * nw, rk_sl] = 1
            S_jac[row : row + 3 * nw, pk_sl] = 1
            S_jac[row : row + 3 * nw, tau_col] = 1
            S_jac[row : row + 3 * nw, b_off + 3 : b_off + 6] = 1
            if nc > 1:
                cw = s["chunk_of_win"]
                for c in range(nc):
                    rows_c = row + 3 * np.flatnonzero(cw == c)
                    for ax in range(3):
                        S_jac[rows_c + ax, g_off + 3 * c + ax] = 1
            else:
                for ax in range(3):
                    rows_ax = row + ax + 3 * np.arange(nw)
                    S_jac[rows_ax, g_off + ax] = 1
            row += 3 * nw

    for edge in edges:
        sa = str(edge.get("sensor_a", sensor_names[0]))
        sb = str(
            edge.get("sensor_b", sensor_names[1] if n_sensors > 1 else sensor_names[0])
        )
        ia = sensor_index[sa]
        ib = sensor_index[sb]
        S_jac[row : row + 6, 6 * ia : 6 * ia + 6] = 1
        S_jac[row : row + 6, 6 * ib : 6 * ib + 6] = 1
        row += 6

    for gw in grav_wins:
        if "sensor_normals" in gw:
            for sn_g in gw["sensor_normals"]:
                if sn_g in sensor_index:
                    k_g = sensor_index[sn_g]
                    S_jac[row : row + 3, 6 * k_g : 6 * k_g + 3] = 1
                    row += 3
        else:
            if "n_a_lidar" in gw and n_sensors >= 1:
                S_jac[row : row + 3, 0:3] = 1
                row += 3
            if "n_b_lidar" in gw and n_sensors >= 2:
                S_jac[row : row + 3, 6:9] = 1
                row += 3

    for seg_idx in range(n_segs):
        b_off = seg_bias_start + seg_idx * 6
        for k, s_name in enumerate(sensor_names):
            g_off, nc = gw_offsets[(seg_idx, k)]
            for c in range(nc):
                S_jac[row + c, g_off + 3 * c : g_off + 3 * c + 3] = 1
            row += nc
            if nc > 1:
                for c in range(nc - 1):
                    for ax in range(3):
                        S_jac[row + 3 * c + ax, g_off + 3 * c + ax] = 1
                        S_jac[row + 3 * c + ax, g_off + 3 * (c + 1) + ax] = 1
                row += 3 * (nc - 1)
        if cfg.acc_bias_prior_sigma_m_s2 > 0.0:
            S_jac[row : row + 3, b_off + 3 : b_off + 6] = 1
            row += 3
        if cfg.gyro_bias_prior_sigma_rad_s > 0.0:
            S_jac[row : row + 3, b_off : b_off + 3] = 1
            row += 3

    if sensor_z_priors_m:
        for s_name in sensor_z_priors_m:
            if s_name in sensor_index:
                k_z = sensor_index[s_name]
                S_jac[row, 6 * k_z : 6 * k_z + 6] = 1
                row += 1
    elif z_cm_prior_m is not None:
        S_jac[row, 0:ext_dim] = 1
        row += 1
    assert row == n_res

    lb_arr = np.asarray(lb, dtype=np.float64)
    ub_arr = np.asarray(ub, dtype=np.float64)
    x_scale = np.empty(total_dim, dtype=np.float64)
    for k in range(n_sensors):
        x_scale[6 * k : 6 * k + 3] = 0.02
        x_scale[6 * k + 3 : 6 * k + 6] = 2.0
    x_scale[tau_start:seg_bias_start] = 0.02
    for seg_idx in range(n_segs):
        b_off = seg_bias_start + seg_idx * 6
        x_scale[b_off : b_off + 3] = 0.005
        x_scale[b_off + 3 : b_off + 6] = 0.02
    x_scale[gw_start:total_dim] = 0.2

    abs_step = np.full(total_dim, 1e-6, dtype=np.float64)
    abs_step[tau_start : tau_start + n_tau_total] = 1e-5

    last_x: list[np.ndarray | None] = [None]
    last_f: list[np.ndarray | None] = [None]

    def _eval_cached(x: np.ndarray) -> np.ndarray:
        if last_x[0] is not None and np.array_equal(x, last_x[0]):
            assert last_f[0] is not None
            return last_f[0]
        val = _eval(x)
        last_x[0] = np.array(x, copy=True)
        last_f[0] = val
        return val

    # Colored finite differences over exact sparsity + dense exact SVD TRF step
    # avoids scipy's inaccurate lsmr solver on ill-conditioned lever-arm valleys.
    def _jac_dense(x: np.ndarray) -> np.ndarray:
        f0 = _eval_cached(x)
        return approx_derivative(
            _eval,
            x,
            method="2-point",
            abs_step=abs_step,
            f0=f0,
            bounds=(lb_arr, ub_arr),
            sparsity=S_jac,
        ).toarray()

    sol = least_squares(
        _eval_cached,
        x0,
        jac=_jac_dense,
        bounds=(lb_arr, ub_arr),
        x_scale=x_scale,
        method="trf",
        loss="huber",
        f_scale=2.0,
        max_nfev=cfg.max_nfev,
    )
    det = _eval(sol.x, return_details=True)

    H_ext = np.zeros((ext_dim, ext_dim), dtype=np.float64)
    if compute_obs:
        k_dim = int(det["kinematic_dim"])
        J_kin = sol.jac[:k_dim, :]
        H = J_kin.T @ J_kin
        H_cc = H[:ext_dim, :ext_dim]
        H_ca = H[:ext_dim, ext_dim:]
        H_aa = H[ext_dim:, ext_dim:] + 1e-6 * np.eye(H.shape[0] - ext_dim)
        H_marg = H_cc - H_ca @ np.linalg.solve(H_aa, H_ca.T)
        H_ext = 0.5 * (H_marg + H_marg.T)

    per_sensor_out: dict[str, Any] = {}
    for k, s_name in enumerate(sensor_names):
        R_li = det["R_list"][k]
        t_li = det["t_list"][k]
        R_il = R_li.T
        t_il = -(R_il @ t_li)
        q_il_xyzw = Rot.from_matrix(R_il).as_quat()
        q_il_wxyz = [
            float(q_il_xyzw[3]),
            float(q_il_xyzw[0]),
            float(q_il_xyzw[1]),
            float(q_il_xyzw[2]),
        ]
        eul_xyz = Rot.from_matrix(R_li).as_euler("xyz", degrees=True)
        segs_k = det["per_sensor_segs"][s_name]
        bg_mean = np.mean([s["gyro_bias_imu_rad_s"] for s in segs_k], axis=0)
        ba_mean = np.mean([s["acc_bias_imu_m_s2"] for s in segs_k], axis=0)
        if compute_obs:
            sub_H = H_ext[6 * k : 6 * k + 6, 6 * k : 6 * k + 6]
            eig_rot_k = np.sort(np.maximum(0.0, np.linalg.eigvalsh(sub_H[:3, :3])))
            # Map translation Hessian from LiDAR frame (p_IL) to IMU frame (t_LI = -R_LI p_IL)
            # before projecting out IMU vertical Z.
            H_t_imu = R_li @ sub_H[3:6, 3:6] @ R_li.T
            H_t_imu = 0.5 * (H_t_imu + H_t_imu.T)
            eig_tr3_k = np.sort(np.maximum(0.0, np.linalg.eigvalsh(H_t_imu)))
            H_xy_k = H_t_imu[:2, :2] - np.outer(H_t_imu[:2, 2], H_t_imu[:2, 2]) / max(
                1e-9, float(H_t_imu[2, 2])
            )
            eig_tr2_k = np.sort(
                np.maximum(0.0, np.linalg.eigvalsh(0.5 * (H_xy_k + H_xy_k.T)))
            )
            obs_k = {
                "total_states": int(sum(s["states"] for s in segs_k)),
                "rotation_hessian_eigenvalues": [float(v) for v in eig_rot_k],
                "translation_3d_singular_values": [
                    float(v) for v in np.sqrt(eig_tr3_k)[::-1]
                ],
                "translation_xy_singular_values": [
                    float(v) for v in np.sqrt(eig_tr2_k)[::-1]
                ],
            }
        else:
            obs_k = {}
        per_sensor_out[s_name] = {
            "rotation_xyz_deg": [float(v) for v in eul_xyz],
            "rotation_LI_matrix": R_li.tolist(),
            "translation_LI_m": [float(v) for v in t_li],
            "translation_IL_m": [float(v) for v in t_il],
            "T_I_L": det["T_IK_list"][k].tolist(),
            "q_IL_wxyz": q_il_wxyz,
            "time_offset_s": float(
                np.median([s["effective_time_offset_s"] for s in segs_k])
            ),
            "per_segment_time_offsets_s": [
                float(s["effective_time_offset_s"]) for s in segs_k
            ],
            "gyro_bias_rad_s": [float(v) for v in bg_mean],
            "acc_bias_m_s2": [float(v) for v in ba_mean],
            "observability": obs_k,
            "segments": segs_k,
        }

    obs_joint: dict[str, Any] = dict(per_sensor_out[sensor_names[0]]["observability"])
    if compute_obs and n_sensors == 2:
        # Express 12x12 dual-extrinsic Hessian in common-mode vs differential-mode coordinates
        s_half = 0.5**0.5
        I6 = np.eye(6, dtype=np.float64)
        Q_cd = np.block([[s_half * I6, s_half * I6], [-s_half * I6, s_half * I6]])
        H_cd = Q_cd @ H_ext @ Q_cd.T
        eig_cm = np.linalg.eigvalsh(0.5 * (H_cd[:6, :6] + H_cd[:6, :6].T))
        eig_diff = np.linalg.eigvalsh(0.5 * (H_cd[6:12, 6:12] + H_cd[6:12, 6:12].T))
        obs_joint["common_mode_6d_eigenvalues"] = [float(v) for v in eig_cm]
        obs_joint["differential_mode_6d_eigenvalues"] = [float(v) for v in eig_diff]

    s0 = per_sensor_out[sensor_names[0]]
    return {
        "schema_version": 1,
        "solver": "windowed_se3_preintegration",
        "sensor_count": n_sensors,
        "sensor_names": sensor_names,
        "segment_count": n_segs,
        "share_time_offset": bool(cfg.share_time_offset),
        "fixed_evaluation": False,
        "cost_initial": cost_init,
        "cost_final": float(sol.cost),
        "solver_usable": bool(sol.success or sol.status > 0),
        "result": {
            "rotation_xyz_deg": s0["rotation_xyz_deg"],
            "rotation_LI_matrix": s0["rotation_LI_matrix"],
            "translation_LI_m": s0["translation_LI_m"],
            "translation_IL_m": s0["translation_IL_m"],
            "q_IL_wxyz": s0["q_IL_wxyz"],
            "time_offset_s": s0["time_offset_s"],
            "gyro_bias_rad_s": s0["gyro_bias_rad_s"],
            "acc_bias_m_s2": s0["acc_bias_m_s2"],
        },
        "sensors": per_sensor_out,
        "observability": obs_joint,
        "segments": s0["segments"],
    }


def solve_preint_multi_lidar_joint(
    sensor_traces: dict[str, list[Path]],
    *,
    l2l_edges: list[dict[str, Any]] | None = None,
    gravity_windows: list[dict[str, Any]] | None = None,
    z_cm_prior_m: float | None = None,
    z_cm_prior_sigma_m: float = 0.04,
    sensor_z_priors_m: dict[str, float] | None = None,
    rotation_seeds: dict[str, np.ndarray] | None = None,
    translation_seeds: dict[str, np.ndarray] | None = None,
    cfg: PreintCalibConfig = PreintCalibConfig(),
) -> dict[str, Any]:
    """Unified SE(3) IMU preintegration (+ optional L2L graph) for 1..N LiDARs.

    When `len(sensor_traces) == 1` and `l2l_edges` is empty, reduces identically
    to single-LiDAR multi-segment calibration. When `len(sensor_traces) >= 2`,
    couples all K sensors across all S segments with shared per-segment IMU
    biases `(b_g,s, b_a,s)` and optional static/low-speed L2L SE(3) factors.
    """
    if not sensor_traces:
        raise ValueError("sensor_traces must not be empty")
    sensor_names = list(sensor_traces.keys())
    n_segs = len(sensor_traces[sensor_names[0]])
    if n_segs == 0:
        raise ValueError("Each sensor must provide at least one segment trace")
    for s_name in sensor_names:
        if len(sensor_traces[s_name]) != n_segs:
            raise ValueError(
                f"All sensors must share the same segment count; {s_name} has "
                f"{len(sensor_traces[s_name])} vs {n_segs}"
            )

    segs_by_sensor: dict[str, list[dict[str, Any]]] = {
        s_name: [_prepare_segment(Path(p), cfg) for p in sensor_traces[s_name]]
        for s_name in sensor_names
    }
    R0_by_sensor: dict[str, np.ndarray] = {}
    p_il0_by_sensor: dict[str, np.ndarray] = {}
    tau0_by_sensor: dict[str, list[float]] = {}
    for s_name in sensor_names:
        if rotation_seeds and s_name in rotation_seeds:
            R0 = _project_so3(np.asarray(rotation_seeds[s_name], dtype=np.float64))
            _, taus = _grid_search_lags(segs_by_sensor[s_name], cfg)
        else:
            R0, taus = _init_rotation_and_lags(segs_by_sensor[s_name], cfg)
        R0_by_sensor[s_name] = R0
        tau0_by_sensor[s_name] = taus
        if translation_seeds and s_name in translation_seeds:
            t_seed = np.asarray(translation_seeds[s_name], dtype=np.float64)
            p_il0_by_sensor[s_name] = -(R0.T @ t_seed)
        else:
            p_il0_by_sensor[s_name] = np.zeros(3, dtype=np.float64)

    return _solve_prepared_preint(
        segs_by_sensor,
        R0_by_sensor,
        p_il0_by_sensor,
        tau0_by_sensor,
        l2l_edges=l2l_edges,
        gravity_windows=gravity_windows,
        z_cm_prior_m=z_cm_prior_m,
        z_cm_prior_sigma_m=z_cm_prior_sigma_m,
        sensor_z_priors_m=sensor_z_priors_m,
        cfg=cfg,
        use_chunks=True,
        compute_obs=True,
    )


def solve_preint_multi_segment(
    trace_paths: list[Path],
    cfg: PreintCalibConfig = PreintCalibConfig(),
    *,
    rotation_seed: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve shared (R_LI, t_LI) across >=1 segments via SE(3) preintegration."""
    if not trace_paths:
        raise ValueError("trace_paths must not be empty")
    seeds = {"lidar": rotation_seed} if rotation_seed is not None else None
    return solve_preint_multi_lidar_joint(
        {"lidar": trace_paths}, cfg=cfg, rotation_seeds=seeds
    )


def evaluate_preint_holdout(
    joint_result: dict[str, Any],
    holdout_trace: Path,
    cfg: PreintCalibConfig = PreintCalibConfig(),
) -> dict[str, Any]:
    """Evaluate fixed (R_LI, t_LI) on an unseen holdout segment vs zero lever arm."""
    s = _prepare_segment(Path(holdout_trace), cfg)
    R_li = _project_so3(
        np.asarray(joint_result["rotation_LI_matrix"], dtype=np.float64)
    )
    t_li = np.asarray(joint_result["translation_LI_m"], dtype=np.float64)
    tau_init = float(joint_result.get("time_offset_s", 0.0))
    g_ref = s["g_est"] or cfg.gravity_norm_ref
    nc = int(s["n_chunks"])

    def _fit_nuisance(p_il_fixed: np.ndarray) -> dict[str, Any]:
        def res_fn(z: np.ndarray, ret: bool = False):
            tau = float(z[0])
            bg = z[1:4]
            ba = z[4:7]
            gw_arr = z[7 : 7 + 3 * nc].reshape(nc, 3)
            t_lv = s["t_lv"]
            t_q = t_lv + tau
            g_idx = s["gyro_idx"]
            w_iq_g = (
                s["cs_w"](t_q[g_idx])
                if s["cs_w"] is not None
                else _interp_vec3(
                    s["t_i"], s["w_i"], t_q[g_idx], require_within_bounds=False
                )
            )
            a_iq = (
                s["cs_a"](t_q)
                if s["cs_a"] is not None
                else _interp_vec3(s["t_i"], s["a_i"], t_q, require_within_bounds=False)
            )
            e_gyro = s["w_lv"][g_idx] @ R_li.T - w_iq_g + bg
            f_w = np.einsum("nij,nj->ni", s["R_lv"], (a_iq - ba) @ R_li)
            dt_s = s["dt_s"]
            V = np.zeros_like(f_w)
            V[1:] = np.cumsum(0.5 * (f_w[:-1] + f_w[1:]) * dt_s[:, None], axis=0)
            S = np.zeros_like(f_w)
            S[1:] = np.cumsum(0.5 * (V[:-1] + V[1:]) * dt_s[:, None], axis=0)
            i0, i1, i2 = s["idx0"], s["idx1"], s["idx2"]
            dt01, dt12, dt02 = s["dt01"], s["dt12"], s["dt02"]
            pI0 = s["p_lv"][i0] + np.einsum("nij,j->ni", s["R_lv"][i0], p_il_fixed)
            pI1 = s["p_lv"][i1] + np.einsum("nij,j->ni", s["R_lv"][i1], p_il_fixed)
            pI2 = s["p_lv"][i2] + np.einsum("nij,j->ni", s["R_lv"][i2], p_il_fixed)
            J1 = (S[i1] - S[i0]) - V[i0] * dt01[:, None]
            J2 = (S[i2] - S[i0]) - V[i0] * dt02[:, None]
            lhs = (pI2 - pI0) / dt02[:, None] - (pI1 - pI0) / dt01[:, None]
            gw_win = gw_arr[s["chunk_of_win"]] if nc > 1 else gw_arr[0][None, :]
            rhs = 0.5 * dt12[:, None] * gw_win + (
                J2 / dt02[:, None] - J1 / dt01[:, None]
            )
            e_pos = lhs - rhs
            r_g = (np.linalg.norm(gw_arr, axis=1) - g_ref) / cfg.gravity_norm_sigma
            if ret:
                return {
                    "tau_s": tau,
                    "pos_vel_rms_m_s": float(np.sqrt(np.mean(e_pos**2))),
                    "gyro_rms_rad_s": float(np.sqrt(np.mean(e_gyro**2))),
                    "acc_bias_saturated_axes": [
                        ax
                        for ax, val in zip(("x", "y", "z"), ba)
                        if abs(float(val)) >= cfg.max_acc_bias_m_s2 - 1e-4
                    ],
                }
            parts = [
                (e_gyro / cfg.gyro_sigma_rad_s).reshape(-1),
                (e_pos / cfg.pos_vel_sigma_m_s).reshape(-1),
                r_g,
            ]
            if nc > 1:
                chunk_scale = math.sqrt(max(1.0, cfg.gravity_chunk_s) / 35.0)
                parts.append(
                    (gw_arr[1:] - gw_arr[:-1]).reshape(-1)
                    / (cfg.gravity_continuity_sigma_m_s2 * chunk_scale)
                )
            return np.concatenate(parts)

        z0 = np.concatenate(
            [
                np.array(
                    [
                        np.clip(
                            tau_init, -cfg.max_time_offset_s, cfg.max_time_offset_s
                        ),
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                    ],
                    dtype=np.float64,
                ),
                np.tile(np.array([0.0, 0.0, -g_ref], dtype=np.float64), nc),
            ]
        )
        lb = np.array(
            [-cfg.max_time_offset_s]
            + [-cfg.max_gyro_bias_rad_s] * 3
            + [-cfg.max_acc_bias_m_s2] * 3
            + [-3.0, -3.0, -11.5] * nc,
            dtype=np.float64,
        )
        ub = np.array(
            [+cfg.max_time_offset_s]
            + [+cfg.max_gyro_bias_rad_s] * 3
            + [+cfg.max_acc_bias_m_s2] * 3
            + [+3.0, +3.0, -8.0] * nc,
            dtype=np.float64,
        )
        x_scale = np.array(
            [0.02] + [0.005] * 3 + [0.02] * 3 + [0.2] * (3 * nc), dtype=np.float64
        )
        abs_step = np.full(len(z0), 1e-6, dtype=np.float64)
        abs_step[0] = 1e-5
        sol = least_squares(
            res_fn,
            z0,
            jac=lambda x: approx_derivative(
                res_fn, x, method="2-point", abs_step=abs_step, bounds=(lb, ub)
            ),
            bounds=(lb, ub),
            x_scale=x_scale,
            loss="huber",
            f_scale=2.0,
            max_nfev=80,
        )
        return res_fn(sol.x, ret=True)

    p_il_cal = -(R_li.T @ t_li)
    cal = _fit_nuisance(p_il_cal)
    zero = _fit_nuisance(np.zeros(3, dtype=np.float64))
    return {
        "evaluated_states": int(len(s["t_lv"])),
        "tau_aligned_s": cal["tau_s"],
        "pos_vel_rms_m_s": cal["pos_vel_rms_m_s"],
        "pos_vel_rms_zero_translation_m_s": zero["pos_vel_rms_m_s"],
        "gyro_rms_rad_s": cal["gyro_rms_rad_s"],
        "lever_arm_improved_holdout_pos": bool(
            cal["pos_vel_rms_m_s"] + 1e-4 < zero["pos_vel_rms_m_s"]
        ),
        "acc_bias_saturated_axes": cal["acc_bias_saturated_axes"],
    }


def write_preint_result_txt(report: dict[str, Any], output_path: Path) -> Path:
    """Write GRIL-compatible `GRIL_Calib_result.txt` for shared downstream tools."""
    r = report["result"]
    R = np.asarray(r["rotation_LI_matrix"], dtype=np.float64)
    t = np.asarray(r["translation_LI_m"], dtype=np.float64)
    eul = r["rotation_xyz_deg"]
    bg = r["gyro_bias_rad_s"]
    ba = r["acc_bias_m_s2"]
    tau = float(r["time_offset_s"])
    lines = [
        f"Rotation LiDAR to IMU (degree)     = {eul[0]:10.6f} {eul[1]:10.6f} {eul[2]:10.6f}",
        f"Translation LiDAR to IMU (meter)   = {t[0]:10.6f} {t[1]:10.6f} {t[2]:10.6f}",
        f"Time Lag IMU to LiDAR (second)     = {tau:10.6f}",
        f"Bias of Gyroscope  (rad/s)         = {bg[0]:10.6f} {bg[1]:10.6f} {bg[2]:10.6f}",
        f"Bias of Accelerometer (meters/s^2) = {ba[0]:10.6f} {ba[1]:10.6f} {ba[2]:10.6f}",
        "",
        "Homogeneous Transformation Matrix from LiDAR frmae L to IMU frame I:",
        f" {R[0,0]:9.6f} {R[0,1]:9.6f} {R[0,2]:9.6f} {t[0]:9.6f}",
        f" {R[1,0]:9.6f} {R[1,1]:9.6f} {R[1,2]:9.6f} {t[1]:9.6f}",
        f" {R[2,0]:9.6f} {R[2,1]:9.6f} {R[2,2]:9.6f} {t[2]:9.6f}",
        "  0.000000  0.000000  0.000000  1.000000",
        "",
    ]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))
    return output_path
