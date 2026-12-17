from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from lidar2imu.algorithms.segmented_calib import (
    SegmentedCalibrationConfig,
    _integrate_imu_dv_with_jac,
    _run_scan_to_submap_odometry,
    calibrate_segments,
)
from lidar2imu.cli import build_parser
from lidar2imu.dataset_io import write_dataset
from lidar2imu.evaluation.quality_gates import (
    QualityGateThresholds,
    evaluate_run_quality_gates,
)
from lidar2imu.evaluation.segment_diagnostics import (
    SegmentScreeningConfig,
    _inventory_record_channels,
    screen_segments,
)
from lidar2imu.models import CanonicalDataset, ImuBatch, LidarBatch
from lidar2lidar.extrinsic_io import save_extrinsics_yaml


def _make_canonical_segment(
    root: Path,
    name: str,
    *,
    duration_s: float,
    wz_fn,
    ay_fn,
    wx_fn=None,
    gap_at_s: float | None = None,
    gap_len_s: float = 0.0,
) -> Path:
    t_imu = np.arange(0.0, duration_s + 0.005, 0.01, dtype=np.float64)
    if gap_at_s is not None and gap_len_s > 0.0:
        t_imu = t_imu[(t_imu < gap_at_s) | (t_imu >= gap_at_s + gap_len_s)]
    wx = np.zeros_like(t_imu) if wx_fn is None else wx_fn(t_imu)
    wz = wz_fn(t_imu)
    ay = ay_fn(t_imu)
    imu_w = np.column_stack([wx, np.zeros_like(t_imu), wz])
    imu_a = np.column_stack([np.zeros_like(t_imu), ay, np.full_like(t_imu, 9.81)])

    t_scans = np.arange(0.1, duration_s - 0.1, 0.10, dtype=np.float64)
    gx, gy = np.meshgrid(np.linspace(-10.0, 10.0, 10), np.linspace(3.0, 14.0, 8))
    gnd = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.0)])
    wy, wz_p = np.meshgrid(np.linspace(-6.0, 10.0, 12), np.linspace(0.0, 2.5, 6))
    wall1 = np.column_stack([np.full(wy.size, 8.0), wy.ravel(), wz_p.ravel()])
    wall2 = np.column_stack([wy.ravel(), np.full(wy.size, 8.0), wz_p.ravel()])
    scan_pts = np.vstack([gnd, wall1, wall2]).astype(np.float32)

    xyz = np.tile(scan_pts, (len(t_scans), 1))
    offsets = np.arange(
        0, (len(t_scans) + 1) * len(scan_pts), len(scan_pts), dtype=np.int64
    )
    pt_t = np.tile(
        np.linspace(0.0, 0.09, len(scan_pts), dtype=np.float32), len(t_scans)
    )
    rings = np.tile(np.arange(len(scan_pts), dtype=np.uint16) % 32, len(t_scans))
    ds = CanonicalDataset(
        source_type="synthetic",
        source_files=(f"{name}.record.00000",),
        lidar_topic="/apollo/sensor/vanjeelidar/left_front/PointCloud2",
        imu_topic="/apollo/sensor/gnss/corrected_imu",
        lidar=LidarBatch(
            frame_id="left_front",
            scan_timestamps_ns=np.round((1000.0 + t_scans) * 1e9).astype(np.int64),
            scan_offsets=offsets,
            xyz=xyz,
            intensity=np.ones(len(xyz), dtype=np.float32),
            ring=rings,
            point_time_s=pt_t,
        ),
        imu=ImuBatch(
            frame_id="imu",
            timestamps_ns=np.round((1000.0 + t_imu) * 1e9).astype(np.int64),
            angular_velocity=imu_w,
            linear_acceleration=imu_a,
        ),
        metadata={"scan_lines": 32},
    )
    out = root / name
    write_dataset(ds, out)
    return out


def _write_kinematic_batch_trace(
    trace_path: Path,
    *,
    t_offset_s: float,
    duration_s: float,
    R_LI_gt: np.ndarray,
    T_LI_gt: np.ndarray,
    tau_gt_s: float,
    turn_amp: float,
    acc_amp: float,
    stationary: bool = False,
) -> None:
    t_imu = np.arange(
        t_offset_s, t_offset_s + duration_s + 0.005, 0.01, dtype=np.float64
    )
    t_lid = np.arange(
        t_offset_s + 0.5, t_offset_s + duration_s - 0.5, 0.1, dtype=np.float64
    )
    tau_rel = t_imu - t_offset_s
    if stationary:
        wz_i = np.zeros_like(t_imu)
        spd_i = np.zeros_like(t_imu)
    else:
        wz_i = turn_amp * np.sin(0.6 * tau_rel)
        spd_i = 1.5 + acc_amp * np.sin(0.8 * tau_rel)
    dt_i = 0.01
    psi_i = np.cumsum(wz_i) * dt_i
    vx_w = -spd_i * np.sin(psi_i)
    vy_w = spd_i * np.cos(psi_i)
    vel_w = np.column_stack([vx_w, vy_w, np.zeros_like(vx_w)])
    pos_w = np.cumsum(vel_w, axis=0) * dt_i
    acc_w = np.gradient(vel_w, dt_i, axis=0)

    imu_w = np.column_stack([np.zeros_like(wz_i), np.zeros_like(wz_i), wz_i])
    imu_f = np.zeros_like(acc_w)
    g_w = np.array([0.0, 0.0, -9.81])
    for k in range(len(t_imu)):
        R_wi = Rot.from_euler("z", float(psi_i[k])).as_matrix()
        imu_f[k] = R_wi.T @ (acc_w[k] - g_w)

    t_IL = -(R_LI_gt.T @ T_LI_gt)
    lines = [
        "GRIL_BATCH_TRACE 1",
        "orig_odom_freq 10",
        "cut_frame_num 1",
        "timediff_imu_wrt_lidar 0.0",
        f"move_start_time {t_lid[0]:.6f}",
        f"imu_states {len(t_imu)}",
    ]
    for k in range(len(t_imu)):
        w = imu_w[k]
        f = imu_f[k]
        lines.append(
            f"imu {t_imu[k]:.6f} 1 0 0 0 1 0 0 0 1 0 0 0 "
            f"{w[0]:.8f} {w[1]:.8f} {w[2]:.8f} 0 0 0 0 0 0 "
            f"{f[0]:.8f} {f[1]:.8f} {f[2]:.8f}"
        )
    lines.append(f"lidar_states {len(t_lid)}")
    for tl in t_lid:
        tp = tl + tau_gt_s
        psi_k = float(np.interp(tp, t_imu, psi_i))
        wz_k = float(np.interp(tp, t_imu, wz_i))
        R_wi = Rot.from_euler("z", psi_k).as_matrix()
        R_wl = R_wi @ R_LI_gt
        p_wi = np.array(
            [
                np.interp(tp, t_imu, pos_w[:, 0]),
                np.interp(tp, t_imu, pos_w[:, 1]),
                0.0,
            ]
        )
        v_wi = np.array(
            [
                np.interp(tp, t_imu, vel_w[:, 0]),
                np.interp(tp, t_imu, vel_w[:, 1]),
                0.0,
            ]
        )
        w_l = R_LI_gt.T @ np.array([0.0, 0.0, wz_k])
        p_wl = p_wi - R_wl @ t_IL
        v_wl = v_wi - R_wl @ np.cross(w_l, t_IL)
        r_flat = " ".join(f"{v:.8f}" for v in R_wl.ravel())
        lines.append(
            f"lidar {tl:.6f} {r_flat} "
            f"{p_wl[0]:.6f} {p_wl[1]:.6f} {p_wl[2]:.6f} "
            f"{w_l[0]:.8f} {w_l[1]:.8f} {w_l[2]:.8f} "
            f"{v_wl[0]:.8f} {v_wl[1]:.8f} {v_wl[2]:.8f} 0 0 0 0 0 0"
        )
    lines.append(f"ground_constraints {len(t_lid)}")
    n_l = R_LI_gt.T @ np.array([0.0, 0.0, 1.0])
    for _ in t_lid:
        lines.append(
            f"ground 1 0 0 0 1 0 0 0 {n_l[0]:.6f} {n_l[1]:.6f} {n_l[2]:.6f} 1.0"
        )
    trace_path.write_text("\n".join(lines) + "\n")


class SegmentedWorkflowTest(unittest.TestCase):
    def test_record_channel_inventory_uses_supported_cyber_record_metadata(
        self,
    ) -> None:
        channels = {
            "/apollo/sensor/gnss/corrected_imu": SimpleNamespace(
                message_number=123, message_type="apollo.drivers.gnss.Imu"
            ),
            "/apollo/sensor/vanjeelidar/left_front/PointCloud2": SimpleNamespace(
                message_number=45,
                message_type="apollo.drivers.flat.PointCloud",
            ),
        }

        class FakeRecord:
            _impl = SimpleNamespace(_py_reader=SimpleNamespace(channels=channels))

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read_raw_messages(self, topics=None):
                raise AssertionError("channel metadata should avoid scanning messages")

        with patch(
            "lidar2imu.evaluation.segment_diagnostics.Record", return_value=FakeRecord()
        ):
            counts, types = _inventory_record_channels(["capture.record.00000"])

        self.assertEqual(counts["/apollo/sensor/gnss/corrected_imu"], 123)
        self.assertEqual(
            types["/apollo/sensor/vanjeelidar/left_front/PointCloud2"],
            "apollo.drivers.flat.PointCloud",
        )

    def test_quality_gates_planar_2x2_rejects_straight_pitch_jitter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "straight_jitter"
            run_dir.mkdir()
            (run_dir / "GRIL_Calib_result.txt").write_text(
                "Rotation LiDAR to IMU (degree) = 0 0 0\n"
                "Translation LiDAR to IMU (meter) = 0 0 0\n"
                "Time Lag IMU to LiDAR (second) = 0.0\n"
                "Bias of Gyroscope (rad/s) = 0 0 0\n"
                "Bias of Accelerometer (meters/s^2) = 0 0 0\n"
            )
            n = 200
            dt = 0.1
            t = 100.0 + np.arange(n) * dt
            # Straight-line pitch wobble (wx != 0, wz == 0) must not show XY lever
            wx = 0.15 * np.sin(3.0 * (t - 100.0))
            ay = 1.2 * np.sin(1.2 * (t - 100.0))
            lines = [
                "GRIL_BATCH_TRACE 1",
                "orig_odom_freq 10",
                "cut_frame_num 1",
                "timediff_imu_wrt_lidar 0.0",
                "move_start_time 100.0",
                f"imu_states {n}",
            ]
            for i in range(n):
                lines.append(
                    f"imu {t[i]:.6f} 1 0 0 0 1 0 0 0 1 0 0 0 "
                    f"{wx[i]:.8f} 0.0 0.0 0 0 0 0 0 0 0.0 {ay[i]:.8f} 9.81"
                )
            lines.append(f"lidar_states {n}")
            for i in range(n):
                lines.append(
                    f"lidar {t[i]:.6f} 1 0 0 0 1 0 0 0 1 0 {i*0.2:.4f} 0 "
                    f"{wx[i]:.8f} 0.0 0.0 0.0 2.0 0.0 0 0 0 0 0 0"
                )
            lines.append(f"ground_constraints {n}")
            for _ in range(n):
                lines.append("ground 1 0 0 0 1 0 0 0 0 0 1 1.0")
            (run_dir / "GRIL_batch_trace_v1.txt").write_text("\n".join(lines) + "\n")

            rep = evaluate_run_quality_gates(
                run_dir,
                thresholds=QualityGateThresholds(
                    min_lidar_states=100, min_accum_duration_s=10.0
                ),
            )
            obs = rep["pillars"]["parameter_observability"]
            self.assertEqual(obs["translation"]["xy_status"], "unobservable_or_clamped")
            self.assertLess(obs["translation"]["singular_values_xy"][-1], 0.1)
            self.assertLess(min(obs["rotation"]["gyro_only_hessian_eigenvalues"]), 0.05)
            self.assertGreater(obs["rotation"]["acc_yaw_info_zz"], 10.0)

    def test_screen_segments_classifies_static_anchor_gap_and_2seg_gain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            z_fn = lambda t: np.zeros_like(t)  # noqa: E731
            s_static = _make_canonical_segment(
                root, "01_static_anchor", duration_s=4.5, wz_fn=z_fn, ay_fn=z_fn
            )
            s_short = _make_canonical_segment(
                root, "02_short_clip", duration_s=2.0, wz_fn=z_fn, ay_fn=z_fn
            )
            s_gap = _make_canonical_segment(
                root,
                "03_gapped",
                duration_s=12.0,
                wz_fn=lambda t: 0.2 * np.sin(t),
                ay_fn=z_fn,
                gap_at_s=5.0,
                gap_len_s=0.5,
            )
            s_straight = _make_canonical_segment(
                root,
                "04_straight_accel",
                duration_s=18.0,
                wz_fn=z_fn,
                ay_fn=lambda t: 1.4 * np.sin(1.2 * t),
            )
            s_turn = _make_canonical_segment(
                root,
                "05_turn_bidir",
                duration_s=25.0,
                wz_fn=lambda t: 0.45 * np.sin(0.6 * t),
                ay_fn=lambda t: 0.6 * np.cos(0.6 * t),
            )

            out_dir = root / "screen_out"
            report = screen_segments(
                [s_static, s_short, s_gap, s_straight, s_turn],
                out_dir,
                SegmentScreeningConfig(),
            )
            classes = {s["segment_id"]: s["classification"] for s in report["segments"]}
            self.assertEqual(classes["01_static_anchor"], "STATIC_ANCHOR")
            self.assertEqual(classes["02_short_clip"], "STATIC_SHORT")
            self.assertEqual(classes["03_gapped"], "REJECT_GAP")
            self.assertEqual(classes["04_straight_accel"], "STRAIGHT_ACCEL")
            self.assertEqual(classes["05_turn_bidir"], "TURN_BIDIR")

            self.assertIn("01_static_anchor", report["static_anchor_segments"])
            self.assertTrue((out_dir / "segment_report.yaml").is_file())
            self.assertTrue((out_dir / "recommendations.yaml").is_file())
            self.assertTrue((out_dir / "segment_summary.md").is_file())
            self.assertTrue((out_dir / "diagnostics" / "segment_review.html").is_file())
            self.assertIn("合格", report["segments"][0]["qualified_status"])
            self.assertGreater(len(report["incremental_progression"]), 1)
            first_xy = report["incremental_progression"][0]["xy_normalized_min_eig"]
            last_xy = report["incremental_progression"][-1]["xy_normalized_min_eig"]
            self.assertGreaterEqual(last_xy, first_xy)

    def test_analytical_j_tau_matches_finite_difference(self) -> None:
        t_imu = np.arange(0.0, 5.0, 0.01)
        imu_w = np.column_stack(
            [
                0.1 * np.sin(2 * t_imu),
                0.05 * np.cos(3 * t_imu),
                0.4 * np.sin(1.7 * t_imu),
            ]
        )
        imu_a = np.column_stack(
            [
                0.8 * np.sin(1.3 * t_imu),
                1.5 * np.cos(1.9 * t_imu),
                np.full_like(t_imu, 9.81),
            ]
        )
        bg = np.array([0.002, -0.001, 0.003])
        ba = np.array([0.05, -0.04, 0.02])
        _, _, _, _, j_ana = _integrate_imu_dv_with_jac(
            t_imu, imu_w, imu_a, 1.0, 2.5, -0.04, bg, ba
        )
        _, dv_p, _, _, _ = _integrate_imu_dv_with_jac(
            t_imu, imu_w, imu_a, 1.0, 2.5, -0.038, bg, ba
        )
        _, dv_m, _, _, _ = _integrate_imu_dv_with_jac(
            t_imu, imu_w, imu_a, 1.0, 2.5, -0.042, bg, ba
        )
        j_fd = (dv_p - dv_m) / 0.004
        self.assertLess(float(np.max(np.abs(j_ana - j_fd))), 0.02)

    def test_calibrate_segments_recovers_extrinsics_with_loso_and_holdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            R_LI_gt = Rot.from_euler("xyz", [0.5, -0.4, 90.0], degrees=True).as_matrix()
            T_LI_gt = np.array([-0.25, 1.85, 0.45], dtype=np.float64)
            tau_gt = -0.024

            seg_specs = [
                ("seg1_static", 5.0, 0.0, 0.0, True),
                ("seg2_straight", 18.0, 0.0, 1.4, False),
                ("seg3_turn_a", 26.0, 0.45, 0.5, False),
                ("seg4_turn_b", 26.0, 0.48, 0.6, False),
                ("seg5_holdout", 24.0, 0.42, 0.7, False),
            ]
            canon_dirs = []
            traces = {}
            for sid, dur, w_amp, a_amp, is_stat in seg_specs:
                cdir = _make_canonical_segment(
                    root,
                    sid,
                    duration_s=dur,
                    wz_fn=(
                        (lambda t, w=w_amp: w * np.sin(0.6 * t))
                        if not is_stat
                        else (lambda t: np.zeros_like(t))
                    ),
                    ay_fn=(
                        (lambda t, a=a_amp: a * np.cos(0.8 * t))
                        if not is_stat
                        else (lambda t: np.zeros_like(t))
                    ),
                )
                canon_dirs.append(cdir)
                tpath = root / f"{sid}_trace.txt"
                _write_kinematic_batch_trace(
                    tpath,
                    t_offset_s=1000.0,
                    duration_s=dur,
                    R_LI_gt=R_LI_gt,
                    T_LI_gt=T_LI_gt,
                    tau_gt_s=tau_gt,
                    turn_amp=w_amp,
                    acc_amp=a_amp,
                    stationary=is_stat,
                )
                traces[sid] = tpath

            ext_ref = root / "cad_ref.yaml"
            T_gt_mat = np.eye(4)
            T_gt_mat[:3, :3] = R_LI_gt
            T_gt_mat[:3, 3] = T_LI_gt
            save_extrinsics_yaml(
                str(ext_ref),
                parent_frame="imu",
                child_frame="left_front",
                matrix=T_gt_mat,
            )
            seed_mat = np.eye(4)
            seed_mat[:3, :3] = Rot.from_euler("z", 82.0, degrees=True).as_matrix()
            seed_mat[:3, 3] = np.array([0.0, 1.2, 0.45])
            seed_path = root / "seed.yaml"
            save_extrinsics_yaml(
                str(seed_path),
                parent_frame="imu",
                child_frame="left_front",
                matrix=seed_mat,
            )

            out_dir = root / "calib_out"
            report = calibrate_segments(
                canon_dirs,
                out_dir,
                SegmentedCalibrationConfig(
                    holdout_segment="seg5_holdout",
                    external_extrinsic_yaml=ext_ref,
                    initial_extrinsic_yaml=seed_path,
                    t_z_prior_m=0.45,
                ),
                batch_traces=traces,
            )
            ext_diff = report["validation"]["external_reference_comparison"]
            self.assertLess(ext_diff["rotation_error_deg"], 0.8)
            self.assertLess(ext_diff["planar_translation_diff_m"], 0.08)
            self.assertAlmostEqual(
                report["result"]["time_offset_s"], tau_gt, delta=0.004
            )
            self.assertGreater(
                report["validation"]["holdout"]["vel_preint_improvement_pct"], 20.0
            )
            self.assertGreaterEqual(
                len(report["validation"]["leave_one_segment_out"]), 2
            )
            self.assertGreaterEqual(len(report["validation"]["sensitivity"]), 5)
            self.assertTrue((out_dir / "segmented_calibration_report.yaml").is_file())
            self.assertTrue((out_dir / "calibration_summary.md").is_file())
            self.assertTrue(
                (out_dir / "diagnostics" / "calibration_review.html").is_file()
            )
            self.assertIn("per_dof", report["result_usability"])
            self.assertIn("translation_z", report["result_usability"]["per_dof"])

            # Verify auto-holdout never strips the sole turn segment when omitted
            out_keep = root / "calib_keep_turn"
            sub_traces = {
                k: traces[k] for k in ("seg1_static", "seg2_straight", "seg3_turn_a")
            }
            rep_keep = calibrate_segments(
                canon_dirs[:3],
                out_keep,
                SegmentedCalibrationConfig(
                    run_loso=False,
                    run_sensitivity=False,
                    run_seed_repeatability=False,
                    t_z_prior_m=0.45,
                ),
                batch_traces=sub_traces,
            )
            self.assertIn("seg3_turn_a", rep_keep["train_segments"])

    def test_calibrate_segments_canonical_direct_and_cache_determinism(self) -> None:
        gx, gy = np.meshgrid(np.linspace(-10, 10, 20), np.linspace(-10, 10, 20))
        gnd = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.0)])
        wy, wz_p = np.meshgrid(np.linspace(-8, 8, 24), np.linspace(0.0, 2.5, 6))
        wall1 = np.column_stack([np.full(wy.size, 8.0), wy.ravel(), wz_p.ravel()])
        wall2 = np.column_stack([wy.ravel(), np.full(wy.size, 8.0), wz_p.ravel()])
        world = np.vstack([gnd, wall1, wall2])
        R_LI_gt = Rot.from_euler("z", 90.0, degrees=True).as_matrix()

        def _make_moving_canon(root: Path, name: str, w_amp: float, a_amp: float):
            t_imu = np.arange(0.0, 6.005, 0.01, dtype=np.float64)
            wz_i = w_amp * np.sin(1.2 * t_imu)
            spd_i = 1.2 + a_amp * np.cos(1.4 * t_imu)
            psi_i = np.cumsum(wz_i) * 0.01
            vel_w = np.column_stack(
                [-spd_i * np.sin(psi_i), spd_i * np.cos(psi_i), np.zeros_like(psi_i)]
            )
            pos_w = np.cumsum(vel_w, axis=0) * 0.01
            acc_w = np.gradient(vel_w, 0.01, axis=0)
            imu_f = np.zeros_like(acc_w)
            for k in range(len(t_imu)):
                R_wi = Rot.from_euler("z", float(psi_i[k])).as_matrix()
                imu_f[k] = R_wi.T @ (acc_w[k] - np.array([0.0, 0.0, -9.81]))
            imu_w = np.column_stack([np.zeros_like(wz_i), np.zeros_like(wz_i), wz_i])

            t_scans = np.arange(0.2, 5.8, 0.1, dtype=np.float64)
            scan_chunks = []
            offsets = [0]
            pt_t_list = []
            for ts in t_scans:
                psi_s = float(np.interp(ts, t_imu, psi_i))
                p_s = np.array(
                    [
                        np.interp(ts, t_imu, pos_w[:, 0]),
                        np.interp(ts, t_imu, pos_w[:, 1]),
                        0.0,
                    ]
                )
                R_wl = Rot.from_euler("z", psi_s).as_matrix() @ R_LI_gt
                pts_l = ((world - p_s) @ R_wl).astype(np.float32)
                scan_chunks.append(pts_l)
                offsets.append(offsets[-1] + len(pts_l))
                pt_t_list.append(np.full(len(pts_l), 0.05, dtype=np.float32))
            xyz = np.vstack(scan_chunks)
            pt_t = np.concatenate(pt_t_list)
            ds = CanonicalDataset(
                source_type="synthetic",
                source_files=(f"{name}.record.00000",),
                lidar_topic="/apollo/sensor/vanjeelidar/left_front/PointCloud2",
                imu_topic="/apollo/sensor/gnss/corrected_imu",
                lidar=LidarBatch(
                    frame_id="left_front",
                    scan_timestamps_ns=np.round((2000.0 + t_scans) * 1e9).astype(
                        np.int64
                    ),
                    scan_offsets=np.asarray(offsets, dtype=np.int64),
                    xyz=xyz,
                    intensity=np.ones(len(xyz), dtype=np.float32),
                    ring=np.arange(len(xyz), dtype=np.uint16) % 32,
                    point_time_s=pt_t,
                ),
                imu=ImuBatch(
                    frame_id="imu",
                    timestamps_ns=np.round((2000.0 + t_imu) * 1e9).astype(np.int64),
                    angular_velocity=imu_w,
                    linear_acceleration=imu_f,
                ),
            )
            out = root / name
            write_dataset(ds, out)
            return out

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1 = _make_moving_canon(root, "c1_turn", 0.55, 0.3)
            c2 = _make_moving_canon(root, "c2_turn", 0.60, 0.4)
            c3 = _make_moving_canon(root, "c3_ho", 0.50, 0.3)
            cache = root / "cache"
            cfg = SegmentedCalibrationConfig(
                holdout_segment="c3_ho",
                run_loso=False,
                run_sensitivity=False,
                run_seed_repeatability=False,
                cache_dir=cache,
            )
            rep_cold = calibrate_segments([c1, c2, c3], root / "cold", cfg)
            rep_warm = calibrate_segments([c1, c2, c3], root / "warm", cfg)
            self.assertAlmostEqual(
                rep_cold["result"]["rotation_xyz_deg"][2], 90.0, delta=2.5
            )
            self.assertEqual(
                rep_cold["validation"]["holdout"][
                    "deskew_wall_thickness_calibrated_cm"
                ],
                rep_warm["validation"]["holdout"][
                    "deskew_wall_thickness_calibrated_cm"
                ],
            )

    def test_scan_to_submap_odometry_recovers_planar_motion(self) -> None:
        gx, gy = np.meshgrid(np.linspace(-10, 10, 40), np.linspace(-10, 10, 40))
        gnd = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.0)])
        wy, wz_p = np.meshgrid(np.linspace(-8, 8, 48), np.linspace(0.0, 2.5, 10))
        wall1 = np.column_stack([np.full(wy.size, 8.0), wy.ravel(), wz_p.ravel()])
        wall2 = np.column_stack([wy.ravel(), np.full(wy.size, 8.0), wz_p.ravel()])
        world = np.vstack([gnd, wall1, wall2])
        scan_t = np.arange(0.0, 1.2, 0.1)
        scans = []
        for idx in range(len(scan_t)):
            psi = 0.04 * idx
            pos = np.array([0.15 * idx, 0.0, 0.0])
            R_wl = Rot.from_euler("z", psi).as_matrix()
            scans.append((world - pos) @ R_wl)
        odom = _run_scan_to_submap_odometry(scan_t, scans, voxel_m=0.35)
        self.assertEqual(len(odom["lid_t"]), len(scan_t))
        self.assertGreater(float(np.linalg.norm(odom["lid_p"][-1])), 1.2)

    def test_cli_parses_screen_and_calibrate_segments(self) -> None:
        parser = build_parser()
        args_s = parser.parse_args(
            ["screen-segments", "--input", "bag", "--output-dir", "out"]
        )
        self.assertEqual(args_s.output_dir, Path("out"))
        args_c = parser.parse_args(
            [
                "calibrate-segments",
                "--input",
                "bag",
                "--output-dir",
                "out",
                "--cache-dir",
                "cache",
                "--holdout-segment",
                "seg_01",
                "--t-z-prior-m",
                "0.48",
            ]
        )
        self.assertEqual(args_c.holdout_segment, "seg_01")
        self.assertEqual(args_c.t_z_prior_m, 0.48)
        self.assertEqual(args_c.cache_dir, Path("cache"))


if __name__ == "__main__":
    unittest.main()
