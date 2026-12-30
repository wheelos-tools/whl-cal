from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

from lidar2imu.algorithms.joint_dual_calib import (
    DualSegmentSpec,
    JointCalibrationConfig,
    MultiSegmentSpec,
    run_joint_dual_calibration_segmented,
    run_joint_multi_calibration_segmented,
)
from lidar2imu.algorithms.preint_calib import (
    PreintCalibConfig,
    evaluate_preint_holdout,
    solve_preint_multi_lidar_joint,
    solve_preint_multi_segment,
)
from lidar2imu.algorithms.segmented_calib import (
    SegmentedCalibConfig,
    run_segmented_calibration,
)
from lidar2imu.cli import build_parser
from lidar2imu.dataset_io import write_dataset
from lidar2imu.evaluation.frontend_trace import summarize_frontend_data_accounting
from lidar2imu.models import CanonicalDataset, ImuBatch, LidarBatch
from lidar2imu.segmentation import SegmentScreeningConfig, audit_and_segment_dataset
from tests.test_joint_dual_calib import _build_synthetic_joint_capture

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_FRONTEND = REPO_ROOT / "third_party/gril_native/build/gril_native_full_frontend"
NATIVE_MULTI_BATCH = REPO_ROOT / "third_party/gril_native/build/gril_native_multi_batch"
HESAI_CONFIG = (
    REPO_ROOT / ".agents/skills/gril-calib-validation/resources/vanjeelidar16.yaml"
)


def _make_segmented_single_dataset(
    *,
    t0_s: float = 100.0,
    n_scans: int = 240,
    wz_sign: float = 1.0,
    inject_anomalies: bool = True,
) -> CanonicalDataset:
    """Create a 10 Hz LiDAR + 100 Hz IMU dataset with rich planar + turn motion."""
    rng = np.random.default_rng(7)
    R_LI_gt = Rot.from_euler("xyz", [0.0, 0.0, 90.0], degrees=True).as_matrix()
    T_LI_gt = np.array([0.05, 1.10, 0.50], dtype=np.float64)

    dt_imu = 0.01
    dur = n_scans * 0.1 + 1.0
    imu_t_rel = np.arange(0.0, dur, dt_imu, dtype=np.float64)
    # First 2s static, then S-curve motion
    wz = np.zeros_like(imu_t_rel)
    spd = np.zeros_like(imu_t_rel)
    m = imu_t_rel >= 2.0
    u = imu_t_rel[m] - 2.0
    wz[m] = wz_sign * 0.45 * np.sin(2.0 * np.pi * 0.25 * u)
    spd[m] = 3.0 + 0.8 * np.sin(1.2 * u)
    psi = np.cumsum(wz) * dt_imu
    vx_w = spd * np.cos(psi)
    vy_w = spd * np.sin(psi)
    vel_w = np.column_stack([vx_w, vy_w, np.zeros_like(vx_w)])
    pos_w = np.cumsum(vel_w, axis=0) * dt_imu
    acc_w = np.gradient(vel_w, dt_imu, axis=0)

    imu_w = np.column_stack([np.zeros_like(wz), np.zeros_like(wz), wz])
    imu_a = np.zeros_like(acc_w)
    g_w = np.array([0.0, 0.0, 9.81])
    for k in range(len(imu_t_rel)):
        R_wi = Rot.from_euler("z", float(psi[k])).as_matrix()
        imu_a[k] = R_wi.T @ (acc_w[k] + g_w)

    # Static 3D environment: dense local ground (0.15m spacing across [1, 5]m) + wide walls
    gx, gy = np.meshgrid(np.linspace(-6.0, 6.0, 81), np.linspace(-6.0, 6.0, 81))
    local_gnd = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -0.617)])
    wy, wz_g = np.meshgrid(np.linspace(-60.0, 100.0, 80), np.linspace(0.0, 4.0, 10))
    wall1 = np.column_stack([np.full(wy.size, -12.0), wy.ravel(), wz_g.ravel()])
    wall2 = np.column_stack([wy.ravel(), np.full(wy.size, 25.0), wz_g.ravel()])
    wall3 = np.column_stack([np.full(wy.size, 28.0), wy.ravel(), wz_g.ravel()])
    world_walls = np.vstack([wall1, wall2, wall3])

    scan_times_s = t0_s + 0.2 + np.arange(n_scans) * 0.1
    imu_times_ns = np.round((t0_s + imu_t_rel) * 1e9).astype(np.int64)

    xyz_chunks = []
    int_chunks = []
    ring_chunks = []
    pt_t_chunks = []
    offsets = [0]
    scan_ts_ns = []

    for s_idx, t_s in enumerate(scan_times_s):
        t_rel = t_s - t0_s
        psi_k = float(np.interp(t_rel, imu_t_rel, psi))
        pos_k = np.array(
            [
                float(np.interp(t_rel, imu_t_rel, pos_w[:, 0])),
                float(np.interp(t_rel, imu_t_rel, pos_w[:, 1])),
                0.0,
            ]
        )
        # Keep planar ground patch directly under moving vehicle (fixed world z=-0.617)
        gnd_world = local_gnd + np.array([pos_k[0], pos_k[1], 0.0])
        world_pts = np.vstack([gnd_world, world_walls])
        R_wi = Rot.from_euler("z", psi_k).as_matrix()
        p_i = (world_pts - pos_k) @ R_wi
        p_l = (p_i - T_LI_gt) @ R_LI_gt + rng.normal(0.0, 0.002, size=world_pts.shape)
        pt_t = np.linspace(0.0, 0.095, len(world_pts), dtype=np.float32)
        if inject_anomalies and s_idx == 135:
            # Inject single-scan backward point-time jump (keeping all times >= 0)
            pt_t[3000:] -= 0.015
            pt_t = np.maximum(pt_t, np.float32(0.0))
        xyz_chunks.append(p_l.astype(np.float32))
        int_chunks.append(np.full(len(world_pts), 20.0, dtype=np.float32))
        ring_chunks.append((np.arange(len(world_pts)) % 16).astype(np.uint16))
        pt_t_chunks.append(pt_t)
        offsets.append(offsets[-1] + len(world_pts))
        scan_ts_ns.append(int(round(t_s * 1e9)))

    if inject_anomalies:
        # Make scan 0 start before first IMU sample to exercise head bracketing
        imu_mask = imu_times_ns >= int(round((t0_s + 0.25) * 1e9))
        imu_times_ns = imu_times_ns[imu_mask]
        imu_w = imu_w[imu_mask]
        imu_a = imu_a[imu_mask]

    return CanonicalDataset(
        source_type="synthetic",
        source_files=("synthetic_capture",),
        lidar_topic="/velodyne_points",
        imu_topic="/imu/data",
        lidar=LidarBatch(
            frame_id="lidar",
            scan_timestamps_ns=np.asarray(scan_ts_ns, dtype=np.int64),
            scan_offsets=np.asarray(offsets, dtype=np.int64),
            xyz=np.vstack(xyz_chunks),
            intensity=np.concatenate(int_chunks),
            ring=np.concatenate(ring_chunks),
            point_time_s=np.concatenate(pt_t_chunks),
        ),
        imu=ImuBatch(
            frame_id="imu",
            timestamps_ns=imu_times_ns,
            angular_velocity=imu_w,
            linear_acceleration=imu_a,
        ),
    )


class SegmentedParadigmTests(unittest.TestCase):
    def test_anomaly_splitting_and_data_loss_accounting(self) -> None:
        raw = _make_segmented_single_dataset(n_scans=260, inject_anomalies=True)
        with self.assertRaisesRegex(ValueError, "monotonic"):
            raw.validate()

        audit = audit_and_segment_dataset(
            raw,
            source_label="cap0",
            config=SegmentScreeningConfig(
                min_segment_scans=50,
                min_segment_duration_s=5.0,
                min_eligible_duration_s=10.0,
                min_total_yaw_deg=10.0,
            ),
        )
        # Scan 0 (unbracketed head) and scan 135 (nonmonotonic point_time) must be dropped explicitly
        self.assertEqual(audit["total_source_scans"], 260)
        self.assertEqual(audit["dropped_scans_count"], 2)
        self.assertEqual(
            audit["dropped_reason_counts"],
            {"nonmonotonic_point_time": 1, "unbracketed_head_scan": 1},
        )
        self.assertEqual(len(audit["segments"]), 2)
        for seg in audit["segments"]:
            seg["dataset"].validate()
        self.assertEqual(audit["retained_in_segments_scans"], 258)

    def test_frontend_trace_accounting_detects_resets_and_early_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run"
            run_dir.mkdir()
            ds_dir = root / "dataset"
            ds_dir.mkdir()
            (ds_dir / "dataset.yaml").write_text(
                yaml.safe_dump({"counts": {"lidar_scans": 200, "imu_samples": 2000}})
            )
            (run_dir / "manifest.yaml").write_text(
                yaml.safe_dump(
                    {
                        "input": {"dataset": str(ds_dir / "dataset.yaml")},
                        "runtime_semantics": {
                            "stabilization": {"ahrs_dt_mode": "package_reset"}
                        },
                    }
                )
            )
            lines = [
                "GRIL_FULL_FRONTEND_TRACE 1",
                "imu_event 0 10.0 10.0 0 1 1",
                "imu_event 1 10.01 10.01 0 2 2",
                "imu_event 2 10.02 10.02 0 3 3",
                "lidar_event 3 1 1 10.00 100 50 1 10 40 0 0 0 1",
                "package 1 1 10.00 10.015 2 50 1",
                "odometry 1 1 1 0 30 0 10 100 0.01 0 0 0 1 1",
                "package 2 1 10.015 10.025 1 50 2",
                "odometry 0 1 1 0 30 0 10 100 0.01 0 0 0 1 1",
                "motion_start 10.025",
                "calibration_push 1 1",
                "data_sufficiency 1",
            ]
            (run_dir / "GRIL_full_frontend_trace_v1.txt").write_text(
                "\n".join(lines) + "\n"
            )
            acct = summarize_frontend_data_accounting(run_dir)
        self.assertEqual(acct["consumed_lidar_scans"], 1)
        self.assertTrue(acct["data_sufficiency_triggered_early"])
        self.assertEqual(acct["early_stop_truncated_scans"], 199)
        self.assertEqual(acct["pre_motion_start_discarded_packages"], 1)
        self.assertEqual(acct["ahrs_zeroed_cross_package_intervals"], 1)
        self.assertAlmostEqual(
            acct["ahrs_zeroed_cross_package_duration_s"], 0.01, places=5
        )

    @unittest.skipUnless(
        NATIVE_FRONTEND.is_file() and NATIVE_MULTI_BATCH.is_file(),
        "requires built native GRIL binaries",
    )
    def test_single_lidar_segmented_pipeline_and_paradigm_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds1 = _make_segmented_single_dataset(
                t0_s=100.0, n_scans=260, wz_sign=1.0, inject_anomalies=True
            )
            ds2 = _make_segmented_single_dataset(
                t0_s=500.0, n_scans=160, wz_sign=-1.0, inject_anomalies=False
            )
            # Persist ds1 manually without validate since it contains scan 135 anomaly
            raw1_dir = root / "raw_1"
            raw1_dir.mkdir()
            np.savez(
                raw1_dir / "lidar.npz",
                scan_timestamps_ns=ds1.lidar.scan_timestamps_ns,
                scan_offsets=ds1.lidar.scan_offsets,
                xyz=ds1.lidar.xyz,
                intensity=ds1.lidar.intensity,
                ring=ds1.lidar.ring,
                point_time_s=ds1.lidar.point_time_s,
            )
            np.savez(
                raw1_dir / "imu.npz",
                timestamps_ns=ds1.imu.timestamps_ns,
                angular_velocity=ds1.imu.angular_velocity,
                linear_acceleration=ds1.imu.linear_acceleration,
            )
            from lidar2imu.dataset_io import file_sha256

            (raw1_dir / "dataset.yaml").write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 1,
                        "source": {"type": "synthetic", "files": ["raw_1"]},
                        "topics": {"lidar": "/velodyne_points", "imu": "/imu/data"},
                        "frames": {"lidar": "lidar", "imu": "imu"},
                        "counts": {
                            "lidar_scans": len(ds1.lidar.scan_timestamps_ns),
                            "lidar_points": len(ds1.lidar.xyz),
                            "imu_samples": len(ds1.imu.timestamps_ns),
                        },
                        "arrays": {
                            "lidar": {
                                "path": "lidar.npz",
                                "sha256": file_sha256(raw1_dir / "lidar.npz"),
                            },
                            "imu": {
                                "path": "imu.npz",
                                "sha256": file_sha256(raw1_dir / "imu.npz"),
                            },
                        },
                        "transforms": [],
                        "metadata": {},
                    },
                    sort_keys=False,
                )
            )
            m2 = write_dataset(ds2, root / "raw_2")

            cfg = SegmentedCalibConfig(
                gril_config=HESAI_CONFIG,
                full_frontend_executable=NATIVE_FRONTEND,
                multi_batch_executable=NATIVE_MULTI_BATCH,
                input_type="canonical",
                screening=SegmentScreeningConfig(
                    min_segment_scans=50,
                    min_segment_duration_s=5.0,
                    min_eligible_duration_s=8.0,
                    min_total_yaw_deg=15.0,
                    min_max_abs_wz_rad_s=0.10,
                    min_acc_xy_std_m_s2=0.10,
                ),
                odom_ground_mode="disabled",
                ahrs_imu_hz=100,
                ahrs_dt_mode="continuous",
                eof_policy="calibrate",
                imu_sensor_height=0.5,
                normalize_butterworth_gain=True,
                world_frame_gravity_in_acc_cost=True,
                ground_plane_imu_to_ground=True,
                use_imu_angular_in_acc_cost=True,
                skip_secondary_acc_norm=True,
                max_xcorr_lag_s=0.3,
                max_time_lag_2_s=0.1,
                solver_mode="gril",
            )
            out_dir = root / "segmented_out"
            res = run_segmented_calibration(
                train_inputs=[(raw1_dir / "dataset.yaml",)],
                holdout_inputs=[(m2,)],
                output_dir=out_dir,
                cfg=cfg,
            )
            self.assertEqual(res["coarse_metrics"]["dropped_scans_count"], 2)
            self.assertEqual(res["coarse_metrics"]["included_train_segments"], 2)
            self.assertEqual(res["coarse_metrics"]["holdout_segments"], 1)
            for rel in (
                "calibrated_tf.yaml",
                "metrics.yaml",
                "customer_summary.yaml",
                "diagnostics/standardized_data.yaml",
                "diagnostics/data_quality.yaml",
                "diagnostics/acceptance_report.yaml",
                "diagnostics/status_summary.csv",
                "diagnostics/segment_ledger.csv",
                "diagnostics/analysis_details.yaml",
                "diagnostics/visualization_index.yaml",
                "diagnostics/dropped_scans.csv",
                "diagnostics/fig1_segments_and_consistency.png",
                "diagnostics/fig2_turn_imu_submap_sharpness.png",
                "diagnostics/fig3_dynamics_gravity_and_scorecard.png",
                "diagnostics/pointclouds/turn_submap_calibrated_imu.pcd",
            ):
                self.assertTrue((out_dir / rel).is_file(), f"missing {rel}")
            acc_rep = yaml.safe_load(
                (out_dir / "diagnostics/acceptance_report.yaml").read_text()
            )
            self.assertEqual(len(acc_rep["gates"]), 5)

            # Reuse completed Stage-2 frontend runs in SE(3) preint mode
            preint_out = root / "segmented_preint_out"
            cfg_pre = SegmentedCalibConfig(
                gril_config=HESAI_CONFIG,
                full_frontend_executable=NATIVE_FRONTEND,
                multi_batch_executable=NATIVE_MULTI_BATCH,
                input_type="canonical",
                screening=cfg.screening,
                odom_ground_mode="disabled",
                ahrs_imu_hz=100,
                ahrs_dt_mode="continuous",
                eof_policy="calibrate",
                imu_sensor_height=0.5,
                solver_mode="preint",
                share_time_offset=False,
                reuse_frontend_runs_dir=out_dir,
            )
            res_pre = run_segmented_calibration(
                train_inputs=[(raw1_dir / "dataset.yaml",)],
                holdout_inputs=[(m2,)],
                output_dir=preint_out,
                cfg=cfg_pre,
            )
            self.assertEqual(
                res_pre["joint_report"]["solver"], "windowed_se3_preintegration"
            )
            self.assertTrue((preint_out / "calibrated_tf.yaml").is_file())
            self.assertTrue(
                (preint_out / "diagnostics/fig1_segments_and_consistency.png").is_file()
            )

    def test_preint_solver_recovers_3d_extrinsics_and_per_segment_lags(self) -> None:
        def _write_synthetic_trace(
            path: Path,
            *,
            t0: float,
            R_LI_gt: np.ndarray,
            t_LI_gt: np.ndarray,
            tau_s: float,
            ba_gt: np.ndarray,
            bg_gt: np.ndarray,
            turn_sign: float,
        ) -> None:
            dt_imu = 0.01
            dur = 24.0
            ti = np.arange(0.0, dur, dt_imu)
            u = ti
            wx = 0.14 * np.sin(1.7 * u)
            wy = 0.12 * np.cos(1.3 * u)
            wz = turn_sign * 0.45 * np.sin(0.9 * u)
            vx = 4.0 + 1.5 * np.sin(1.1 * u)
            R_wl_list = []
            p_l_list = []
            R_cur = np.eye(3)
            p_cur = np.zeros(3)
            for k in range(len(ti)):
                w_k = np.array([wx[k], wy[k], wz[k]])
                R_cur = R_cur @ Rot.from_rotvec(w_k * dt_imu).as_matrix()
                v_w = R_cur @ np.array([vx[k], 0.0, 0.0])
                p_cur = p_cur + v_w * dt_imu
                R_wl_list.append(R_cur)
                p_l_list.append(p_cur)
            R_wl_arr = np.asarray(R_wl_list)
            p_l_arr = np.asarray(p_l_list)
            p_il = -(R_LI_gt.T @ t_LI_gt)
            p_I_arr = p_l_arr + np.einsum("nij,j->ni", R_wl_arr, p_il)
            v_I_arr = np.gradient(p_I_arr, dt_imu, axis=0)
            a_I_w = np.gradient(v_I_arr, dt_imu, axis=0)
            g_w = np.array([0.0, 0.0, -9.80665])

            # IMU at t_imu = t0 + ti + tau_s measures body quantities at t0 + ti
            # so sample at t_true = t_imu - tau_s!
            t_imu_meas = t0 + ti
            t_true = ti - tau_s
            imu_rows = []
            for k in range(len(ti)):
                # Use smooth analytical evaluation via linear interpolation of p_I_w/R_wl
                tf = float(np.clip(t_true[k], 0.0, dur - dt_imu))
                i0 = min(len(ti) - 2, max(0, int(tf / dt_imu)))
                a_frac = (tf - ti[i0]) / dt_imu
                R_w_l = Rot.from_matrix(R_wl_arr[i0]).as_matrix()
                dR = Rot.from_rotvec(
                    Rot.from_matrix(R_wl_arr[i0].T @ R_wl_arr[i0 + 1]).as_rotvec()
                    * a_frac
                ).as_matrix()
                R_w_l = R_w_l @ dR
                w_l_k = np.array(
                    [
                        0.14 * np.sin(1.7 * tf),
                        0.12 * np.cos(1.3 * tf),
                        turn_sign * 0.45 * np.sin(0.9 * tf),
                    ]
                )
                w_i_k = R_LI_gt @ w_l_k - bg_gt
                a_w_k = (1.0 - a_frac) * a_I_w[i0] + a_frac * a_I_w[i0 + 1]
                a_i_k = R_LI_gt @ (R_w_l.T @ (a_w_k - g_w)) + ba_gt
                imu_rows.append((t_imu_meas[k], w_i_k, a_i_k))

            lid_idx = np.arange(3, len(ti) - 3, 3)  # ~33 Hz LiDAR states
            lines = [
                "GRIL_BATCH_TRACE 1",
                "timediff_imu_wrt_lidar 0",
                "coarse_lag 0",
                f"imu_count {len(imu_rows)}",
                f"lidar_count {len(lid_idx)}",
            ]
            for ts, wi, ai in imu_rows:
                vals = [0.0] * 25
                vals[0] = ts
                vals[13:16] = [float(wi[0]), float(wi[1]), float(wi[2])]
                vals[22:25] = [float(ai[0]), float(ai[1]), float(ai[2])]
                lines.append("imu " + " ".join(f"{v:.9f}" for v in vals))
            for idx in lid_idx:
                ts = t0 + ti[idx]
                vals = [0.0] * 25
                vals[0] = ts
                vals[1:10] = [float(v) for v in R_wl_arr[idx].reshape(-1)]
                vals[10:13] = [float(v) for v in p_l_arr[idx]]
                vals[13:16] = [float(wx[idx]), float(wy[idx]), float(wz[idx])]
                lines.append("lidar " + " ".join(f"{v:.9f}" for v in vals))
            path.write_text("\n".join(lines) + "\n")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            R_gt = Rot.from_euler("xyz", [1.5, -2.2, 88.5], degrees=True).as_matrix()
            t_gt = np.array([-0.12, 1.15, 1.28], dtype=np.float64)
            tr0 = root / "seg0.txt"
            tr1 = root / "seg1.txt"
            tr_h = root / "hold.txt"
            _write_synthetic_trace(
                tr0,
                t0=100.0,
                R_LI_gt=R_gt,
                t_LI_gt=t_gt,
                tau_s=-0.022,
                ba_gt=np.array([0.03, -0.04, -0.02]),
                bg_gt=np.array([0.002, -0.001, 0.001]),
                turn_sign=1.0,
            )
            _write_synthetic_trace(
                tr1,
                t0=200.0,
                R_LI_gt=R_gt,
                t_LI_gt=t_gt,
                tau_s=-0.065,
                ba_gt=np.array([0.025, -0.035, -0.025]),
                bg_gt=np.array([-0.001, 0.002, 0.001]),
                turn_sign=-1.0,
            )
            _write_synthetic_trace(
                tr_h,
                t0=300.0,
                R_LI_gt=R_gt,
                t_LI_gt=t_gt,
                tau_s=-0.035,
                ba_gt=np.array([0.02, -0.03, -0.02]),
                bg_gt=np.zeros(3),
                turn_sign=1.0,
            )
            rep = solve_preint_multi_segment(
                [tr0, tr1], PreintCalibConfig(share_time_offset=False)
            )
            R_est = np.asarray(rep["result"]["rotation_LI_matrix"])
            t_est = np.asarray(rep["result"]["translation_LI_m"])
            rot_err = np.degrees(
                np.linalg.norm(Rot.from_matrix(R_gt.T @ R_est).as_rotvec())
            )
            trans_err = float(np.linalg.norm(t_est - t_gt))
            self.assertLess(rot_err, 0.35)
            self.assertLess(trans_err, 0.03)
            self.assertAlmostEqual(
                rep["segments"][0]["effective_time_offset_s"], -0.022, delta=0.003
            )
            self.assertAlmostEqual(
                rep["segments"][1]["effective_time_offset_s"], -0.065, delta=0.003
            )
            hold = evaluate_preint_holdout(
                rep["result"], tr_h, PreintCalibConfig(share_time_offset=False)
            )
            self.assertTrue(hold["lever_arm_improved_holdout_pos"])
            self.assertLess(hold["pos_vel_rms_m_s"], 0.02)

    def test_dual_joint_segmented_produces_shared_paradigm_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sim = _build_synthetic_joint_capture(root)
            p = sim["paths"]
            z_cm = 0.5 * float(sim["T_I_A_gt"][2, 3] + sim["T_I_B_gt"][2, 3])
            out_dir = root / "dual_seg_out"
            # Run two segment specs + holdout over the synthetic dual-LiDAR session
            ho_spec = DualSegmentSpec(
                segment_id="holdout_00",
                dataset_a=p["ds_left_front"],
                run_dir_a=p["run_left_front"],
                dataset_b=p["ds_right_back"],
                run_dir_b=p["run_right_back"],
            )
            report = run_joint_dual_calibration_segmented(
                output_dir=out_dir,
                segments=[
                    DualSegmentSpec(
                        segment_id="seg_00",
                        dataset_a=p["ds_left_front"],
                        run_dir_a=p["run_left_front"],
                        dataset_b=p["ds_right_back"],
                        run_dir_b=p["run_right_back"],
                    ),
                    DualSegmentSpec(
                        segment_id="seg_01",
                        dataset_a=p["ds_left_front"],
                        run_dir_a=p["run_left_front"],
                        dataset_b=p["ds_right_back"],
                        run_dir_b=p["run_right_back"],
                    ),
                ],
                mode="v2",
                solver_mode="gril",
                config=JointCalibrationConfig(z_cm_prior_m=z_cm, max_static_windows=2),
                holdout_segment=ho_spec,
            )
            self.assertTrue(report["segmented"])
            self.assertEqual(report["solver_mode"], "gril")
            self.assertEqual(report["segment_count"], 2)
            self.assertIn(
                report["holdout_validation"]["verdict"], {"accepted", "review_only"}
            )
            for rel in (
                "calibration_report.html",
                "joint_calibration_result.yaml",
                "calibrated_tf.yaml",
                "metrics.yaml",
                "customer_summary.yaml",
                "diagnostics/standardized_data.yaml",
                "diagnostics/data_quality.yaml",
                "diagnostics/acceptance_report.yaml",
                "diagnostics/status_summary.csv",
                "diagnostics/segment_ledger.csv",
                "diagnostics/analysis_details.yaml",
                "diagnostics/visualization_index.yaml",
                "diagnostics/holdout_validation/dual_diagnostics.yaml",
            ):
                self.assertTrue((out_dir / rel).is_file(), f"missing {rel}")
            cust = yaml.safe_load((out_dir / "customer_summary.yaml").read_text())
            self.assertIn("extrinsics_summary", cust)
            self.assertIn("capture_guidance", cust)
            self.assertIn("output_layout", cust)
            self.assertIn("customer_deliverables", cust["output_layout"])
            html_txt = (out_dir / "calibration_report.html").read_text(encoding="utf-8")
            self.assertIn("fig1_static_dual_pcd_and_slices.png", html_txt)

            # Verify 3-LiDAR unified preintegration + multi-segment pipeline
            # using consistent world-frame LiDAR traces
            multi_out = root / "multi_3lidar_out"
            rep_multi = run_joint_multi_calibration_segmented(
                output_dir=multi_out,
                sensor_names=["left_front", "right_back", "top_aux"],
                segments=[
                    MultiSegmentSpec(
                        segment_id="seg_00",
                        sensor_datasets={
                            "left_front": p["ds_left_front"],
                            "right_back": p["ds_right_back"],
                            "top_aux": p["ds_left_front"],
                        },
                        sensor_run_dirs={
                            "left_front": p["run_left_front"],
                            "right_back": p["run_right_back"],
                            "top_aux": p["run_left_front"],
                        },
                    ),
                    MultiSegmentSpec(
                        segment_id="seg_01",
                        sensor_datasets={
                            "left_front": p["ds_left_front"],
                            "right_back": p["ds_right_back"],
                            "top_aux": p["ds_left_front"],
                        },
                        sensor_run_dirs={
                            "left_front": p["run_left_front"],
                            "right_back": p["run_right_back"],
                            "top_aux": p["run_left_front"],
                        },
                    ),
                ],
                solver_mode="gril",
                config=JointCalibrationConfig(z_cm_prior_m=z_cm, max_static_windows=2),
            )
            self.assertEqual(rep_multi["sensor_count"], 3)
            self.assertEqual(rep_multi["solver_mode"], "gril")
            self.assertTrue((multi_out / "calibrated_tf.yaml").is_file())
            self.assertTrue((multi_out / "metrics.yaml").is_file())

    def test_preint_multi_lidar_joint_recovers_3_sensors_and_l2l_edges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            R_a = Rot.from_euler("xyz", [1.0, -1.5, 90.0], degrees=True).as_matrix()
            t_a = np.array([-0.10, 1.15, 1.25])
            R_b = Rot.from_euler("xyz", [-0.8, 1.2, -90.0], degrees=True).as_matrix()
            t_b = np.array([0.15, -1.10, 1.20])
            R_c = Rot.from_euler("xyz", [0.4, 0.6, 0.0], degrees=True).as_matrix()
            t_c = np.array([0.02, 0.10, 1.45])

            def _gen_rig_traces(
                seg_tag: str, t0: float, taus: tuple[float, float, float]
            ):
                dt = 0.01
                ti = np.arange(0.0, 20.0, dt)
                wx = 0.14 * np.sin(1.7 * ti)
                wy = 0.12 * np.cos(1.3 * ti)
                wz = 0.42 * np.sin(0.9 * ti)
                vx = 4.0 + 1.4 * np.sin(1.1 * ti)
                R_wi = np.eye(3)
                p_i = np.zeros(3)
                R_wi_arr, p_i_arr = [], []
                for k in range(len(ti)):
                    w_k = np.array([wx[k], wy[k], wz[k]])
                    R_wi = R_wi @ Rot.from_rotvec(w_k * dt).as_matrix()
                    p_i = p_i + (R_wi @ np.array([vx[k], 0.0, 0.0])) * dt
                    R_wi_arr.append(R_wi)
                    p_i_arr.append(p_i)
                R_wi_arr = np.asarray(R_wi_arr)
                p_i_arr = np.asarray(p_i_arr)
                v_i_arr = np.gradient(p_i_arr, dt, axis=0)
                a_i_w = np.gradient(v_i_arr, dt, axis=0)
                g_w = np.array([0.0, 0.0, -9.80665])

                out_paths = []
                for s_idx, (R_li, t_li, tau_s) in enumerate(
                    ((R_a, t_a, taus[0]), (R_b, t_b, taus[1]), (R_c, t_c, taus[2]))
                ):
                    # R_wl = R_wi @ R_li, p_l = p_i + R_wi @ t_li
                    R_wl_arr = R_wi_arr @ R_li
                    p_l_arr = p_i_arr + np.einsum("nij,j->ni", R_wi_arr, t_li)
                    # w_l = R_li^T @ w_i
                    w_i_arr = np.column_stack([wx, wy, wz])
                    w_l_arr = w_i_arr @ R_li
                    lines = [
                        "GRIL_BATCH_TRACE 1",
                        "timediff_imu_wrt_lidar 0",
                        "coarse_lag 0",
                    ]
                    for k in range(len(ti)):
                        tf = float(np.clip(ti[k] - tau_s, 0.0, ti[-1] - dt))
                        i0 = min(len(ti) - 2, max(0, int(tf / dt)))
                        af = (tf - ti[i0]) / dt
                        dR = Rot.from_rotvec(
                            Rot.from_matrix(
                                R_wi_arr[i0].T @ R_wi_arr[i0 + 1]
                            ).as_rotvec()
                            * af
                        ).as_matrix()
                        Rw = R_wi_arr[i0] @ dR
                        wk = np.array(
                            [
                                0.14 * np.sin(1.7 * tf),
                                0.12 * np.cos(1.3 * tf),
                                0.42 * np.sin(0.9 * tf),
                            ]
                        )
                        ak = Rw.T @ (
                            ((1.0 - af) * a_i_w[i0] + af * a_i_w[i0 + 1]) - g_w
                        )
                        vals = [0.0] * 25
                        vals[0] = t0 + ti[k]
                        vals[13:16] = wk.tolist()
                        vals[22:25] = ak.tolist()
                        lines.append("imu " + " ".join(f"{v:.9f}" for v in vals))
                    for idx in range(3, len(ti) - 3, 3):
                        vals = [0.0] * 25
                        vals[0] = t0 + ti[idx]
                        vals[1:10] = [float(v) for v in R_wl_arr[idx].reshape(-1)]
                        vals[10:13] = [float(v) for v in p_l_arr[idx]]
                        vals[13:16] = [float(v) for v in w_l_arr[idx]]
                        lines.append("lidar " + " ".join(f"{v:.9f}" for v in vals))
                    p_tr = root / f"{seg_tag}_s{s_idx}.txt"
                    p_tr.write_text("\n".join(lines) + "\n")
                    out_paths.append(p_tr)
                return out_paths

            s0 = _gen_rig_traces("seg0", 100.0, (-0.020, -0.045, -0.015))
            s1 = _gen_rig_traces("seg1", 200.0, (-0.055, -0.070, -0.030))
            T_A = np.eye(4)
            T_A[:3, :3] = R_a
            T_A[:3, 3] = t_a
            T_B = np.eye(4)
            T_B[:3, :3] = R_b
            T_B[:3, 3] = t_b
            T_C = np.eye(4)
            T_C[:3, :3] = R_c
            T_C[:3, 3] = t_c
            edges = [
                {
                    "sensor_a": "front_left",
                    "sensor_b": "rear_right",
                    "transformation": np.linalg.inv(T_A) @ T_B,
                    "info_matrix_6d": np.eye(6) * 1e4,
                },
                {
                    "sensor_a": "front_left",
                    "sensor_b": "top_main",
                    "transformation": np.linalg.inv(T_A) @ T_C,
                    "info_matrix_6d": np.eye(6) * 1e4,
                },
            ]
            rep = solve_preint_multi_lidar_joint(
                {
                    "front_left": [s0[0], s1[0]],
                    "rear_right": [s0[1], s1[1]],
                    "top_main": [s0[2], s1[2]],
                },
                l2l_edges=edges,
                cfg=PreintCalibConfig(share_time_offset=False),
            )
            self.assertEqual(rep["sensor_count"], 3)
            for name, R_gt, t_gt in (
                ("front_left", R_a, t_a),
                ("rear_right", R_b, t_b),
                ("top_main", R_c, t_c),
            ):
                s_out = rep["sensors"][name]
                R_est = np.asarray(s_out["rotation_LI_matrix"])
                t_est = np.asarray(s_out["translation_LI_m"])
                self.assertLess(
                    np.degrees(
                        np.linalg.norm(Rot.from_matrix(R_gt.T @ R_est).as_rotvec())
                    ),
                    0.4,
                )
                self.assertLess(float(np.linalg.norm(t_est - t_gt)), 0.035)

    def test_cli_exposes_segmented_single_and_dual_commands(self) -> None:
        parser = build_parser()
        args_prep = parser.parse_args(
            ["prepare-segments", "--input", "cap0", "--output-dir", "out"]
        )
        self.assertEqual(args_prep.input, [Path("cap0")])
        args_single = parser.parse_args(
            [
                "calibrate-segmented",
                "--input",
                "cap0",
                "--config",
                "cfg.yaml",
                "--executable",
                "exe",
                "--solver-mode",
                "preint",
                "--reuse-frontend-runs",
                "prev_out",
                "--output-dir",
                "out",
            ]
        )
        self.assertEqual(args_single.solver_mode, "preint")
        self.assertEqual(args_single.reuse_frontend_runs, Path("prev_out"))
        self.assertEqual(args_single.output_dir, Path("out"))
        args_dual = parser.parse_args(
            [
                "calibrate-dual-joint",
                "--segment",
                "da,ra,db,rb",
                "--holdout-segment",
                "hda,hra,hdb,hrb",
                "--holdout-a",
                "ha",
                "--holdout-b",
                "hb",
                "--solver-mode",
                "preint",
                "--cut-mode",
                "equal_time",
                "--min-cut-points",
                "80",
                "--min-effective-features",
                "30",
                "--output-dir",
                "out_dual",
            ]
        )
        self.assertEqual(args_dual.segment, ["da,ra,db,rb"])
        self.assertEqual(args_dual.holdout_segment, "hda,hra,hdb,hrb")
        self.assertEqual(args_dual.holdout_a, [Path("ha")])
        self.assertEqual(args_dual.holdout_b, [Path("hb")])
        self.assertEqual(args_dual.solver_mode, "preint")
        self.assertEqual(args_dual.cut_mode, "equal_time")
        self.assertEqual(args_dual.min_cut_points, 80)
        self.assertEqual(args_dual.min_effective_features, 30)
        self.assertEqual(args_dual.min_eligible_duration_s, 12.0)
        args_dual_default = parser.parse_args(
            [
                "calibrate-dual-joint",
                "--segment",
                "da,ra,db,rb",
                "--output-dir",
                "out_dual_def",
            ]
        )
        self.assertEqual(args_dual_default.solver_mode, "gril")
        args_single_default = parser.parse_args(
            [
                "calibrate-segmented",
                "--input",
                "cap0",
                "--config",
                "cfg.yaml",
                "--output-dir",
                "out_def",
            ]
        )
        self.assertEqual(args_single_default.solver_mode, "preint")
        self.assertIsNone(args_single_default.executable)

        args_dual_short = parser.parse_args(
            [
                "calibrate-dual-joint",
                "--input",
                "cap0",
                "--holdout",
                "ho0",
                "--gril-config-a",
                "a.yaml",
                "--gril-config-b",
                "b.yaml",
                "--output-dir",
                "out_dual_short",
            ]
        )
        self.assertEqual(args_dual_short.input, [Path("cap0")])
        self.assertEqual(args_dual_short.holdout, [Path("ho0")])
        self.assertIsNone(args_dual_short.executable)

        from unittest.mock import patch

        from lidar2imu import cli as lidar2imu_cli
        from lidar2imu.adapters import core_record
        from lidar2imu.adapters.base import AdapterConfig

        with tempfile.TemporaryDirectory() as tmp:
            fake_exe = Path(tmp) / "gril_native_full_frontend"
            fake_exe.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_exe.chmod(0o755)
            with patch.object(
                lidar2imu_cli, "_default_gril_executable", return_value=fake_exe
            ):
                with patch.dict("os.environ", {}, clear=True):
                    self.assertEqual(
                        lidar2imu_cli._resolve_gril_executable(None), fake_exe
                    )
            with patch.dict("os.environ", {"GRIL_EXECUTABLE": str(fake_exe)}):
                self.assertEqual(lidar2imu_cli._resolve_gril_executable(None), fake_exe)

            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaises(ValueError):
                    lidar2imu_cli._calibrate_dual_joint(
                        parser.parse_args(
                            [
                                "calibrate-dual-joint",
                                "--input",
                                "cap0",
                                "--input-a",
                                "cap_a",
                                "--input-b",
                                "cap_b",
                                "--gril-config-a",
                                "a.yaml",
                                "--gril-config-b",
                                "b.yaml",
                                "--output-dir",
                                str(Path(tmp) / "out"),
                            ]
                        )
                    )

            cfg_in = AdapterConfig(
                inputs=(str(fake_exe),),
                lidar_topic="/lidar",
                imu_topic="/imu",
                scan_lines=32,
                core_record_ingress=fake_exe,
            )
            self.assertEqual(
                core_record._resolve_executable(cfg_in), fake_exe.resolve()
            )
        args_multi = parser.parse_args(
            [
                "calibrate-multi-joint",
                "--segment",
                "a=da:ra,b=db:rb,c=dc:rc",
                "--output-dir",
                "out_multi",
            ]
        )
        self.assertEqual(args_multi.segment, ["a=da:ra,b=db:rb,c=dc:rc"])

    def test_inter_scan_jitter_overlap_preserved_and_large_overlap_rejected(
        self,
    ) -> None:
        raw = _make_segmented_single_dataset(n_scans=160, inject_anomalies=False)
        scan_ts = raw.lidar.scan_timestamps_ns.copy()
        pt_t = raw.lidar.point_time_s.copy()
        # 100 ms period with 100.7 ms scan end -> 0.7 ms jitter overlap (< 2.0 ms)
        scan_ts_jit = scan_ts[0] + np.arange(len(scan_ts), dtype=np.int64) * 100_000_000
        pt_t[:] = np.clip(pt_t * (0.1007 / 0.095), 0.0, 0.1007).astype(np.float32)
        ds_jit = CanonicalDataset(
            source_type=raw.source_type,
            source_files=raw.source_files,
            lidar_topic=raw.lidar_topic,
            imu_topic=raw.imu_topic,
            lidar=LidarBatch(
                frame_id=raw.lidar.frame_id,
                scan_timestamps_ns=scan_ts_jit,
                scan_offsets=raw.lidar.scan_offsets,
                xyz=raw.lidar.xyz,
                intensity=raw.lidar.intensity,
                ring=raw.lidar.ring,
                point_time_s=pt_t,
            ),
            imu=raw.imu,
        )
        audit_ok = audit_and_segment_dataset(
            ds_jit,
            source_label="jit",
            config=SegmentScreeningConfig(
                min_segment_scans=50, min_segment_duration_s=5.0
            ),
        )
        self.assertEqual(audit_ok["dropped_scans_count"], 0)
        self.assertGreater(audit_ok["scan_jitter_overlap_count"], 50)
        self.assertEqual(len(audit_ok["segments"]), 1)

        # Inject a 12 ms real overlap on scan 80 (> 2.0 ms tolerance) -> must split
        scan_ts_big = scan_ts_jit.copy()
        scan_ts_big[80:] -= 12_000_000
        ds_big = CanonicalDataset(
            source_type=raw.source_type,
            source_files=raw.source_files,
            lidar_topic=raw.lidar_topic,
            imu_topic=raw.imu_topic,
            lidar=LidarBatch(
                frame_id=raw.lidar.frame_id,
                scan_timestamps_ns=scan_ts_big,
                scan_offsets=raw.lidar.scan_offsets,
                xyz=raw.lidar.xyz,
                intensity=raw.lidar.intensity,
                ring=raw.lidar.ring,
                point_time_s=pt_t,
            ),
            imu=raw.imu,
        )
        audit_split = audit_and_segment_dataset(
            ds_big,
            source_label="big",
            config=SegmentScreeningConfig(
                min_segment_scans=50, min_segment_duration_s=5.0
            ),
        )
        self.assertEqual(
            audit_split["dropped_reason_counts"].get("inter_scan_overlap", 0), 1
        )
        self.assertEqual(len(audit_split["segments"]), 2)


if __name__ == "__main__":
    unittest.main()
