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

    def test_dual_canonical_partition_keeps_lf_and_rb_routes_separate(self) -> None:
        from lidar2imu.algorithms.segmented_calib import SegmentedCalibrationConfig
        from lidar2imu.algorithms.segmented_dual_calib import (
            SegmentedDualCalibrationConfig,
            _collect_sensor_segments,
            _partition_canonical_dual_inputs,
        )
        from lidar2imu.evaluation.segment_diagnostics import _canonical_segment_id

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            topic_a = "/apollo/sensor/vanjeelidar/left_front/PointCloud2"
            topic_b = "/apollo/sensor/vanjeelidar/right_back/PointCloud2"

            def write_sensor_segment(name: str, topic: str, frame: str) -> Path:
                ds = CanonicalDataset(
                    source_type="synthetic",
                    source_files=(f"{name}.record.00000",),
                    lidar_topic=topic,
                    imu_topic="/apollo/sensor/gnss/corrected_imu",
                    lidar=LidarBatch(
                        frame_id=frame,
                        scan_timestamps_ns=np.array([1_000_000_000, 1_000_100_000]),
                        scan_offsets=np.array([0, 2, 4]),
                        xyz=np.zeros((4, 3), dtype=np.float32),
                        intensity=np.ones(4, dtype=np.float32),
                        ring=np.array([0, 1, 0, 1], dtype=np.uint16),
                        point_time_s=np.array(
                            [0.01, 0.02, 0.01, 0.02], dtype=np.float32
                        ),
                    ),
                    imu=ImuBatch(
                        frame_id="imu",
                        timestamps_ns=np.array([999_000_000, 1_000_000_000]),
                        angular_velocity=np.zeros((2, 3)),
                        linear_acceleration=np.zeros((2, 3)),
                    ),
                )
                return write_dataset(ds, root / name)

            lf_dir = write_sensor_segment("lf_segment", topic_a, "left_front")
            rb_dir = write_sensor_segment("rb_segment", topic_b, "right_back")
            cfg = SegmentedDualCalibrationConfig(
                lidar_a_topic=topic_a,
                lidar_b_topic=topic_b,
            )
            (
                inputs_a,
                inputs_b,
                canon_a,
                canon_b,
            ) = _partition_canonical_dual_inputs([lf_dir, rb_dir], cfg)

            self.assertEqual(inputs_a, [lf_dir])
            self.assertEqual(inputs_b, [rb_dir])
            self.assertEqual(canon_a["lf_segment"], lf_dir)
            self.assertEqual(canon_b["rb_segment"], rb_dir)
            self.assertNotIn("rb_segment", canon_a)
            self.assertNotIn("lf_segment", canon_b)
            self.assertEqual(
                _canonical_segment_id(lf_dir),
                "lf_segment",
            )

            screen_report = {
                "segments": [
                    {
                        "segment_id": "lf_segment",
                        "usable_for_calibration": True,
                        "classification": "TURN_BIDIR",
                        "clock_and_contract": {"imu_topic": "/imu"},
                        "lidar_info": {"sample": {"frame_id": "left_front"}},
                    }
                ]
            }
            bundle_result = {
                "lidar_frame": "left_front",
                "imu_frame": "imu",
                "bg_sample": None,
                "static_anchor": None,
                "dyn_state": None,
            }
            bundle_loader = (
                "lidar2imu.algorithms.segmented_dual_calib."
                "_load_or_build_segment_bundle"
            )
            with patch(
                bundle_loader,
                return_value=bundle_result,
            ) as loader:
                _collect_sensor_segments(
                    screen_report,
                    by_id={},
                    by_files={},
                    canon_by_id=canon_a,
                    kind="canonical",
                    lidar_topic=topic_a,
                    imu_topic_override="/imu",
                    cfg_single=SegmentedCalibrationConfig(),
                    cache_dir=root / "cache_a",
                )
                self.assertEqual(loader.call_args.kwargs["canonical_path"], lf_dir)

            screen_report["segments"][0]["segment_id"] = "rb_segment"
            screen_report["segments"][0]["lidar_info"]["sample"][
                "frame_id"
            ] = "right_back"
            bundle_result["lidar_frame"] = "right_back"
            with patch(
                bundle_loader,
                return_value=bundle_result,
            ) as loader:
                _collect_sensor_segments(
                    screen_report,
                    by_id={},
                    by_files={},
                    canon_by_id=canon_b,
                    kind="canonical",
                    lidar_topic=topic_b,
                    imu_topic_override="/imu",
                    cfg_single=SegmentedCalibrationConfig(),
                    cache_dir=root / "cache_b",
                )
                self.assertEqual(loader.call_args.kwargs["canonical_path"], rb_dir)

    def test_dual_canonical_partition_handles_multi_segment_same_leaf_name(
        self,
    ) -> None:
        from lidar2imu.algorithms.segmented_calib import SegmentedCalibrationConfig
        from lidar2imu.algorithms.segmented_dual_calib import (
            SegmentedDualCalibrationConfig,
            _collect_sensor_segments,
            _partition_canonical_dual_inputs,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            topic_a = "/apollo/sensor/vanjeelidar/left_front/PointCloud2"
            topic_b = "/apollo/sensor/vanjeelidar/right_back/PointCloud2"

            def write_seg(parent: str, leaf: str, topic: str, frame: str, t0: float):
                t_imu = np.arange(0.0, 5.005, 0.01, dtype=np.float64)
                t_scans = np.arange(0.1, 4.9, 0.1, dtype=np.float64)
                gx, gy = np.meshgrid(
                    np.linspace(-10.0, 10.0, 10), np.linspace(3.0, 14.0, 8)
                )
                gnd = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.0)])
                wy, wz_p = np.meshgrid(
                    np.linspace(-6.0, 10.0, 12), np.linspace(0.0, 2.5, 6)
                )
                wall1 = np.column_stack(
                    [np.full(wy.size, 8.0), wy.ravel(), wz_p.ravel()]
                )
                wall2 = np.column_stack(
                    [wy.ravel(), np.full(wy.size, 8.0), wz_p.ravel()]
                )
                pts = np.vstack([gnd, wall1, wall2]).astype(np.float32)
                xyz = np.tile(pts, (len(t_scans), 1))
                offs = np.arange(0, (len(t_scans) + 1) * len(pts), len(pts))
                ds = CanonicalDataset(
                    source_type="synthetic",
                    source_files=(f"{parent}_{leaf}.record.00000",),
                    lidar_topic=topic,
                    imu_topic="/apollo/sensor/gnss/corrected_imu",
                    lidar=LidarBatch(
                        frame_id=frame,
                        scan_timestamps_ns=np.round((t0 + t_scans) * 1e9).astype(
                            np.int64
                        ),
                        scan_offsets=offs.astype(np.int64),
                        xyz=xyz,
                        intensity=np.ones(len(xyz), dtype=np.float32),
                        ring=np.arange(len(xyz), dtype=np.uint16) % 16,
                        point_time_s=np.full(len(xyz), 0.05, dtype=np.float32),
                    ),
                    imu=ImuBatch(
                        frame_id="imu",
                        timestamps_ns=np.round((t0 + t_imu) * 1e9).astype(np.int64),
                        angular_velocity=np.zeros((len(t_imu), 3)),
                        linear_acceleration=np.tile(
                            np.array([0.0, 0.0, 9.81]), (len(t_imu), 1)
                        ),
                    ),
                )
                return write_dataset(ds, root / parent / leaf)

            lf1 = write_seg("seg01", "left_front", topic_a, "left_front", 1000.0)
            lf2 = write_seg("seg02", "left_front", topic_a, "left_front", 2000.0)
            rb1 = write_seg("seg01", "right_back", topic_b, "right_back", 1000.0)
            rb2 = write_seg("seg02", "right_back", topic_b, "right_back", 2000.0)

            cfg = SegmentedDualCalibrationConfig(
                lidar_a_topic=topic_a,
                lidar_b_topic=topic_b,
            )
            inputs_a, inputs_b, canon_a, canon_b = _partition_canonical_dual_inputs(
                [lf1, lf2, rb1, rb2], cfg
            )
            self.assertEqual(inputs_a, [lf1, lf2])
            self.assertEqual(inputs_b, [rb1, rb2])
            self.assertEqual(set(canon_a.values()), {lf1, lf2})
            self.assertEqual(set(canon_b.values()), {rb1, rb2})
            self.assertEqual(len(canon_a), 2)
            self.assertEqual(len(canon_b), 2)
            self.assertNotIn("left_front", canon_a)
            self.assertNotIn(topic_a, canon_a)
            self.assertNotIn("right_back", canon_b)
            self.assertNotIn(topic_b, canon_b)

            screen_a = screen_segments(
                inputs_a, root / "scr_a", SegmentScreeningConfig(lidar_topic=topic_a)
            )
            scr_ids_a = [s["segment_id"] for s in screen_a["segments"]]
            self.assertEqual(len(set(scr_ids_a)), 2)
            self.assertEqual(set(scr_ids_a), set(canon_a.keys()))

            collected_a = _collect_sensor_segments(
                screen_a,
                by_id={},
                by_files={},
                canon_by_id=canon_a,
                kind="canonical",
                lidar_topic=topic_a,
                imu_topic_override="/apollo/sensor/gnss/corrected_imu",
                cfg_single=SegmentedCalibrationConfig(),
                cache_dir=None,
            )
            self.assertEqual(
                {r["canonical_path"] for r in collected_a["static_records"]},
                {lf1, lf2},
            )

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
        args_d = parser.parse_args(
            [
                "calibrate-dual-segments",
                "--input",
                "bag",
                "--output-dir",
                "out",
                "--l2l-extrinsic-yaml",
                "l2l.yaml",
                "--t-z-prior-a-m",
                "0.48",
                "--deskew-refine",
            ]
        )
        self.assertEqual(args_d.l2l_extrinsic_yaml, Path("l2l.yaml"))
        self.assertEqual(args_d.t_z_prior_a_m, 0.48)
        self.assertTrue(args_d.deskew_refine)
        args_b = parser.parse_args(
            [
                "calibrate-imu2base",
                "--imu-lidar-a-yaml",
                "a.yaml",
                "--imu-height-m",
                "0.76",
                "--output-dir",
                "imu2base_out",
            ]
        )
        self.assertEqual(args_b.imu_height_m, 0.76)
        self.assertEqual(args_b.yaw_source, "auto")

    def test_calibrate_imu2base_exports_bidirectional_tf_and_gates(self) -> None:
        from lidar2imu.algorithms.imu2base_calib import (
            Imu2BaseConfig,
            calibrate_imu2base,
        )
        from lidar2lidar.extrinsic_io import load_extrinsics_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            l2l_dir = root / "l2l"
            l2l_dir.mkdir()
            corners_imu = {
                "left_front": [-1.0, 6.0, 0.0],
                "right_front": [1.0, 6.0, 0.0],
                "left_back": [-1.0, -6.0, 0.0],
                "right_back": [1.0, -6.0, 0.0],
            }
            R_skew = Rot.from_euler("z", 1.5, degrees=True).as_matrix()
            T_map = {}
            for cname, xyz in corners_imu.items():
                T_m = np.eye(4)
                T_m[:3, :3] = R_skew
                T_m[:3, 3] = R_skew @ (np.asarray(xyz) + np.array([0.9, 0.0, 0.0]))
                T_map[cname] = T_m

            p_lf = root / "imu_left_front_extrinsics.yaml"
            save_extrinsics_yaml(
                str(p_lf),
                parent_frame="imu",
                child_frame="left_front",
                matrix=T_map["left_front"],
            )
            T_inv_lf = np.linalg.inv(T_map["left_front"])
            for cname in ("right_front", "left_back", "right_back"):
                save_extrinsics_yaml(
                    str(l2l_dir / f"left_front_{cname}_extrinsics.yaml"),
                    parent_frame="left_front",
                    child_frame=cname,
                    matrix=T_inv_lf @ T_map[cname],
                )
            T_lf_cam = np.eye(4)
            T_lf_cam[:3, 3] = np.array([0.1, 0.2, 0.3])
            p_l2c = root / "left_front_cam_front_extrinsics.yaml"
            save_extrinsics_yaml(
                str(p_l2c),
                parent_frame="left_front",
                child_frame="cam_front",
                matrix=T_lf_cam,
            )

            out_dir = root / "imu2base_out"
            rep = calibrate_imu2base(
                p_lf,
                out_dir,
                Imu2BaseConfig(
                    imu_height_m=0.76,
                    ground_normal_imu=(0.0, 0.0, 1.0),
                    ground_offset_d=1.00,
                    l2l_dir=l2l_dir,
                    l2c_yamls=(p_l2c,),
                    yaw_source="rectangle",
                ),
            )
            T_B_I, *_ = load_extrinsics_file(rep["extrinsics"]["base_link_imu"])
            T_B_LF, *_ = load_extrinsics_file(rep["extrinsics"]["base_link_left_front"])
            T_B_CAM, *_ = load_extrinsics_file(rep["extrinsics"]["base_link_cam_front"])
            self.assertEqual(
                sorted(rep["extrinsics"].keys()),
                [
                    "base_link_cam_front",
                    "base_link_imu",
                    "base_link_left_back",
                    "base_link_left_front",
                    "base_link_right_back",
                    "base_link_right_front",
                ],
            )
            T_I_LF_shifted = T_map["left_front"].copy()
            T_I_LF_shifted[2, 3] += 0.24
            np.testing.assert_allclose(T_B_I @ T_I_LF_shifted, T_B_LF, atol=1e-6)
            np.testing.assert_allclose(T_B_LF @ T_lf_cam, T_B_CAM, atol=1e-6)
            self.assertAlmostEqual(float(T_B_I[2, 3]), 0.76, places=4)
            self.assertAlmostEqual(float(T_B_LF[2, 3]), 1.00, places=4)
            self.assertAlmostEqual(float(T_B_I[0, 3]), -0.90, places=3)
            self.assertEqual(rep["yaw_source"], "rectangle")
            self.assertEqual(rep["gates"]["lidar_z_coplanarity_cm"]["status"], "PASS")
            self.assertEqual(rep["verdict"], "accepted")
            self.assertTrue((out_dir / "imu2base_report.yaml").is_file())
            self.assertTrue((out_dir / "imu2base_summary.md").is_file())
            self.assertTrue((out_dir / "diagnostics" / "imu2base_review.png").is_file())
            html_txt = (out_dir / "diagnostics" / "imu2base_review.html").read_text()
            self.assertIn("原因定位与建议", html_txt)
            # Explicit unavailable yaw_source must raise rather than silently fall back
            with self.assertRaises(ValueError):
                calibrate_imu2base(
                    p_lf,
                    root / "bad_yaw_out",
                    Imu2BaseConfig(
                        imu_height_m=0.76,
                        ground_normal_imu=(0.0, 0.0, 1.0),
                        ground_offset_d=1.00,
                        l2l_dir=l2l_dir,
                        yaw_source="motion",
                    ),
                )

    def test_recover_gap_windows_and_dual_joint_end_to_end(self) -> None:
        from lidar2imu.algorithms.segmented_calib import _deskew_scans_and_refine_odom
        from lidar2imu.algorithms.segmented_dual_calib import (
            SegmentedDualCalibrationConfig,
            calibrate_dual_segments,
        )

        # 1) Gap-window recovery recovers continuous >= 10s sub-window
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s_gap = _make_canonical_segment(
                root,
                "gap_accel",
                duration_s=20.0,
                wz_fn=lambda t: np.zeros_like(t),
                ay_fn=lambda t: 1.3 * np.sin(1.2 * t),
                gap_at_s=15.0,
                gap_len_s=0.4,
            )
            rep_rec = screen_segments(
                [s_gap],
                root / "rec_out",
                SegmentScreeningConfig(recover_gap_windows=True),
            )
            ids_usable = [
                s["segment_id"]
                for s in rep_rec["segments"]
                if s["usable_for_calibration"]
            ]
            self.assertIn("gap_accel_win0", ids_usable)

        # 2) Point-wise IMU deskewing sharpens rotating wall scan
        wy, wz_p = np.meshgrid(np.linspace(-6.0, 6.0, 20), np.linspace(0.0, 2.5, 5))
        wall = np.column_stack([np.full(wy.size, 8.0), wy.ravel(), wz_p.ravel()])
        gx, gy = np.meshgrid(np.linspace(-8.0, 8.0, 12), np.linspace(-8.0, 8.0, 12))
        world = np.vstack(
            [
                np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.0)]),
                wall,
            ]
        )
        wz_const = 0.5
        t_imu = np.arange(0.0, 2.005, 0.01)
        imu_w = np.column_stack(
            [np.zeros_like(t_imu), np.zeros_like(t_imu), np.full_like(t_imu, wz_const)]
        )
        imu_a = np.column_stack(
            [np.zeros_like(t_imu), np.zeros_like(t_imu), np.full_like(t_imu, 9.81)]
        )
        scan_t = np.arange(0.2, 1.8, 0.1)
        scans_skew, scans_dt, lid_R, lid_p, lid_v, lid_w = [], [], [], [], [], []
        for ts in scan_t:
            dt_pts = np.linspace(-0.05, 0.05, len(world))
            pts_meas = np.empty_like(world)
            for j, (xw, dp) in enumerate(zip(world, dt_pts)):
                R_wt = Rot.from_euler("z", wz_const * (ts + dp)).as_matrix()
                pts_meas[j] = xw @ R_wt
            scans_skew.append(pts_meas)
            scans_dt.append(dt_pts)
            lid_R.append(Rot.from_euler("z", wz_const * ts).as_matrix())
            lid_p.append(np.zeros(3))
            lid_v.append(np.zeros(3))
            lid_w.append(np.array([0.0, 0.0, wz_const]))
        dyn_test = {
            "segment_id": "rot",
            "classification": "TURN_BIDIR",
            "imu_t": t_imu,
            "imu_w": imu_w,
            "imu_a": imu_a,
            "lid_t": scan_t,
            "lid_R": np.asarray(lid_R),
            "lid_p": np.asarray(lid_p),
            "lid_v": np.asarray(lid_v),
            "lid_w": np.asarray(lid_w),
            "scans_xyz": scans_skew,
            "scans_pt_dt": scans_dt,
        }
        refined = _deskew_scans_and_refine_odom(
            dyn_test,
            record_files=[],
            canonical_path=None,
            lidar_topic="a",
            imu_topic="b",
            R_LI=np.eye(3),
            tau_s=0.0,
            bg_0=np.zeros(3),
        )
        raw_wall = scans_skew[5][scans_skew[5][:, 2] > 0.0]
        dsk_wall = refined["scans_xyz"][5][refined["scans_xyz"][5][:, 2] > 0.0]
        raw_w = raw_wall @ lid_R[5].T
        dsk_w = dsk_wall @ lid_R[5].T
        self.assertGreater(float(np.std(raw_w[:, 0])), 0.05)
        self.assertLess(float(np.std(dsk_w[:, 0])), 0.005)

        # 3) Dual segmented pipeline end-to-end on synthetic center-IMU data
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            R_A_gt = Rot.from_euler("z", 135.0, degrees=True).as_matrix()
            T_A_gt = np.array([0.0, 4.0, 0.2], dtype=np.float64)
            gx, gy = np.meshgrid(np.linspace(-10, 10, 18), np.linspace(-10, 10, 18))
            wy, wz_p = np.meshgrid(np.linspace(-8, 8, 20), np.linspace(0.0, 2.5, 5))
            world_d = np.vstack(
                [
                    np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, -1.0)]),
                    np.column_stack([np.full(wy.size, 8.0), wy.ravel(), wz_p.ravel()]),
                    np.column_stack([wy.ravel(), np.full(wy.size, 8.0), wz_p.ravel()]),
                ]
            )
            seg_dirs = []
            for sname, is_stat, dur, w_amp, a_amp in [
                ("s0_stat", True, 4.5, 0.0, 0.0),
                ("s1_turn1", False, 6.0, 0.50, 0.3),
                ("s2_turn2", False, 6.0, 0.55, 0.4),
                ("s3_ho", False, 5.5, 0.48, 0.3),
            ]:
                t_imu = np.arange(0.0, dur + 0.005, 0.01)
                wz_i = np.zeros_like(t_imu) if is_stat else w_amp * np.sin(1.2 * t_imu)
                spd_i = (
                    np.zeros_like(t_imu)
                    if is_stat
                    else 1.2 + a_amp * np.cos(1.4 * t_imu)
                )
                psi_i = np.cumsum(wz_i) * 0.01
                vel_w = np.column_stack(
                    [
                        -spd_i * np.sin(psi_i),
                        spd_i * np.cos(psi_i),
                        np.zeros_like(psi_i),
                    ]
                )
                pos_w = np.cumsum(vel_w, axis=0) * 0.01
                acc_w = np.gradient(vel_w, 0.01, axis=0)
                imu_f = np.zeros_like(acc_w)
                for k in range(len(t_imu)):
                    R_wi = Rot.from_euler("z", float(psi_i[k])).as_matrix()
                    imu_f[k] = R_wi.T @ (acc_w[k] - np.array([0.0, 0.0, -9.81]))
                imu_w = np.column_stack(
                    [np.zeros_like(wz_i), np.zeros_like(wz_i), wz_i]
                )
                t_scans = np.arange(0.2, dur - 0.2, 0.1)
                chunks, offs, pt_ts = [], [0], []
                t_il_a = -(R_A_gt.T @ T_A_gt)
                for ts in t_scans:
                    psi_s = float(np.interp(ts, t_imu, psi_i))
                    p_i = np.array(
                        [
                            np.interp(ts, t_imu, pos_w[:, 0]),
                            np.interp(ts, t_imu, pos_w[:, 1]),
                            0.0,
                        ]
                    )
                    R_wi = Rot.from_euler("z", psi_s).as_matrix()
                    R_wl = R_wi @ R_A_gt
                    p_wl = p_i - R_wl @ t_il_a
                    pts_l = ((world_d - p_wl) @ R_wl).astype(np.float32)
                    chunks.append(pts_l)
                    offs.append(offs[-1] + len(pts_l))
                    pt_ts.append(np.full(len(pts_l), 0.05, dtype=np.float32))
                xyz = np.vstack(chunks)
                ds = CanonicalDataset(
                    source_type="synthetic",
                    source_files=(f"{sname}.record.00000",),
                    lidar_topic="/apollo/sensor/vanjeelidar/left_front/PointCloud2",
                    imu_topic="/apollo/sensor/gnss/corrected_imu",
                    lidar=LidarBatch(
                        frame_id="left_front",
                        scan_timestamps_ns=np.round((3000.0 + t_scans) * 1e9).astype(
                            np.int64
                        ),
                        scan_offsets=np.asarray(offs, dtype=np.int64),
                        xyz=xyz,
                        intensity=np.ones(len(xyz), dtype=np.float32),
                        ring=np.arange(len(xyz), dtype=np.uint16) % 32,
                        point_time_s=np.concatenate(pt_ts),
                    ),
                    imu=ImuBatch(
                        frame_id="imu",
                        timestamps_ns=np.round((3000.0 + t_imu) * 1e9).astype(np.int64),
                        angular_velocity=imu_w,
                        linear_acceleration=imu_f,
                    ),
                )
                d_out = root / sname
                write_dataset(ds, d_out)
                seg_dirs.append(d_out)

            l2l_p = root / "left_front_left_front_extrinsics.yaml"
            save_extrinsics_yaml(
                str(l2l_p),
                parent_frame="left_front",
                child_frame="left_front",
                matrix=np.eye(4),
            )
            dual_out = root / "dual_out"
            rep_d = calibrate_dual_segments(
                seg_dirs,
                dual_out,
                SegmentedDualCalibrationConfig(
                    l2l_extrinsic_yaml=l2l_p,
                    lidar_b_topic="/apollo/sensor/vanjeelidar/left_front/PointCloud2",
                    holdout_segment="s3_ho",
                    t_z_prior_a_m=0.2,
                    t_z_prior_b_m=0.2,
                    deskew_refine=False,
                    run_loso=True,
                ),
            )
            self.assertIn(
                rep_d["verdict"],
                {"usable_joint_candidate", "review_only_joint_candidate"},
            )
            self.assertLess(
                rep_d["validation"]["l2l_cycle_consistency"]["joint_trans_xy_error_m"],
                0.01,
            )
            self.assertAlmostEqual(
                rep_d["result"]["sensor_a"]["rotation_xyz_deg"][2], 135.0, delta=2.0
            )
            self.assertAlmostEqual(
                rep_d["result"]["sensor_a"]["translation_LI_m"][1], 4.0, delta=0.25
            )
            self.assertTrue((dual_out / "dual_calibration_summary.md").is_file())
            self.assertTrue(
                (dual_out / "diagnostics" / "dual_calibration_review.html").is_file()
            )
            self.assertTrue(
                (dual_out / "pointclouds" / "static_dual_joint_imu.pcd").is_file()
            )
            self.assertTrue(
                (dual_out / "pointclouds" / "turn_dual_pure_imu_deskew.pcd").is_file()
            )
            self.assertGreaterEqual(len(rep_d["validation"]["plots"]), 4)

            from lidar2imu.algorithms.segmented_dual_calib import (
                _analyze_chassis_rectangle,
            )

            R_skew = Rot.from_euler("z", 1.0, degrees=True).as_matrix()
            corners_mock = {}
            for cname, xy in [
                ("left_front", [-1.0, 6.0, 0.4]),
                ("left_back", [-1.0, -6.0, 0.4]),
                ("right_front", [1.0, 6.0, 0.4]),
                ("right_back", [1.0, -6.0, 0.4]),
            ]:
                T_m = np.eye(4)
                T_m[:3, 3] = R_skew @ np.asarray(xy)
                corners_mock[cname] = T_m
            geom = _analyze_chassis_rectangle(corners_mock)
            self.assertTrue(geom["has_four_corners"])
            self.assertAlmostEqual(geom["chassis_yaw_in_imu_deg"], 1.0, delta=0.01)
            self.assertLess(geom["left_collinear_x_diff_mm"], 0.1)
            self.assertLess(geom["right_collinear_x_diff_mm"], 0.1)

    def test_imu2base_4panel_figure_with_static_cloud_and_review_figures(self) -> None:
        from lidar2imu.algorithms.imu2base_calib import (
            _load_binary_pcd_xyz_rgb,
            _render_imu2base_figure,
            _write_binary_pcd_xyz_rgb,
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "imu2base_out"
            T_B_I = np.eye(4, dtype=np.float64)
            T_B_I[:3, 3] = [-0.90, -0.07, 0.76]
            base_lidars = {
                "left_front": np.array(
                    [[1, 0, 0, -1.16], [0, 1, 0, 6.27], [0, 0, 1, 1.05], [0, 0, 0, 1]],
                    dtype=np.float64,
                ),
                "right_front": np.array(
                    [[1, 0, 0, 1.16], [0, 1, 0, 6.27], [0, 0, 1, 1.02], [0, 0, 0, 1]],
                    dtype=np.float64,
                ),
                "left_back": np.array(
                    [[1, 0, 0, -1.16], [0, 1, 0, -6.27], [0, 0, 1, 1.04], [0, 0, 0, 1]],
                    dtype=np.float64,
                ),
                "right_back": np.array(
                    [[1, 0, 0, 1.16], [0, 1, 0, -6.27], [0, 0, 1, 1.01], [0, 0, 0, 1]],
                    dtype=np.float64,
                ),
            }
            rng = np.random.default_rng(7)
            pts = np.column_stack(
                [
                    rng.uniform(-10, 10, 600),
                    rng.uniform(-12, 12, 600),
                    np.concatenate([np.zeros(300), rng.uniform(0.2, 2.5, 300)]),
                ]
            )
            rgb = np.full(len(pts), 0x001F77B4, dtype=np.uint32)
            pcd_path = Path(tmp) / "cloud.pcd"
            _write_binary_pcd_xyz_rgb(pts, rgb, pcd_path)
            pts_loaded, rgb_loaded = _load_binary_pcd_xyz_rgb(pcd_path)
            fig_path = _render_imu2base_figure(
                T_B_I=T_B_I,
                base_lidars=base_lidars,
                rect_info={},
                motion_info={},
                heading_audit={},
                yaw_source="rectangle",
                output_dir=out_dir,
                static_cloud_base_xyz=pts_loaded,
                static_cloud_rgb=rgb_loaded,
                z_spread_cm=4.0,
                ground_depth_shift_m=0.0,
            )
            self.assertIsNotNone(fig_path)
            diag_png = out_dir / "diagnostics" / "imu2base_review.png"
            rev_png = out_dir / "review_figures" / "imu2base_review.png"
            self.assertTrue(diag_png.is_file())
            self.assertTrue(rev_png.is_file())
            self.assertGreater(rev_png.stat().st_size, 20000)

    def test_paradigm_three_tier_review_figures_separation(self) -> None:
        from lidar2imu.evaluation.paradigm import (
            render_before_after_bev_and_cdf,
            write_lidar2imu_paradigm_outputs,
        )
        from lidar2imu.evaluation.rig_review import render_rig_review_board

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "paradigm_out"
            diag_dir = out_dir / "diagnostics"
            diag_dir.mkdir(parents=True, exist_ok=True)
            fake_png = diag_dir / "sample_plot.png"
            fake_png.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            res = write_lidar2imu_paradigm_outputs(
                output_dir=out_dir,
                module_name="test_three_tier",
                representation="se3_dual",
                frames={"imu_frame": "imu", "lidar_a_frame": "left_front"},
                extrinsics_list=[
                    {
                        "parent_frame": "imu",
                        "child_frame": "left_front",
                        "matrix": np.eye(4, dtype=np.float64),
                        "time_offset_ms": 0.0,
                    }
                ],
                data_accounting={
                    "segment_count": 2,
                    "included_segments": 2,
                    "coverage_ratio_all_segments": 1.0,
                    "dropped_scans_count": 0,
                },
                segment_rows=[
                    {"segment_id": "s1", "included_in_joint": True},
                    {"segment_id": "s2", "included_in_joint": True},
                ],
                gates=[
                    {
                        "name": "sample_gate",
                        "status": "pass",
                        "severity": "required",
                        "evidence": "ok",
                    }
                ],
                coarse_metrics={"healthy_l2l_edges": 4, "total_l2l_edges": 15},
                fine_metrics={
                    "holdout_wall_gap_cm": 4.99,
                    "holdout_p3_rot_deg": 0.33,
                    "holdout_p3_trans_cm": 3.85,
                    "cross_segment_trans_std_cm": 1.8,
                    "delta_z_cm": 1.2,
                },
                pass_recommendation="accepted",
                review_recommendation="review_only",
                fail_recommendation="rejected",
                custom_plots=[str(fake_png)],
            )
            rev_dir = out_dir / "review_figures"
            self.assertTrue(rev_dir.is_dir())
            rev_files = list(rev_dir.iterdir())
            self.assertEqual(len(rev_files), 1)
            self.assertEqual(rev_files[0].suffix, ".png")
            # Hard-linked single source (same inode when on same filesystem)
            self.assertEqual(rev_files[0].stat().st_ino, fake_png.stat().st_ino)
            self.assertEqual(res["review_figures_dir"], str(rev_dir.resolve()))
            self.assertTrue((out_dir / "debug" / "debug_index.yaml").is_file())
            self.assertIn("git_sha", res["provenance"])
            html_txt = Path(res["customer_report_html"]).read_text(encoding="utf-8")
            self.assertIn("review_figures/01_sample_plot.png", html_txt)
            self.assertIn("4.99 cm", html_txt)
            self.assertIn("4 / 15", html_txt)
            self.assertIn("溯源：git=", html_txt)
            self.assertIn("<details>", html_txt)
            self.assertLess(
                html_txt.index("review_figures/01_sample_plot.png"),
                html_txt.index("<details>"),
            )

            # P0/P1: 2x3 4-corner board + Before/After residual CDF
            rng = np.random.default_rng(11)
            wall_x = np.full(120, 8.0) + rng.normal(0, 0.03, 120)
            wall_y = rng.uniform(-2.0, 2.0, 120)
            wall_z = rng.uniform(0.5, 2.2, 120)
            gnd = np.column_stack(
                [
                    rng.uniform(-6, 6, 150),
                    rng.uniform(-6, 6, 150),
                    rng.normal(0.0, 0.02, 150),
                ]
            )
            pts_c = np.vstack([np.column_stack([wall_x, wall_y, wall_z]), gnd])
            clouds_4 = {
                name: pts_c + rng.normal(0, 0.01, pts_c.shape)
                for name in ("left_front", "right_front", "left_back", "right_back")
            }
            base_lidars = {
                "left_front": np.array(
                    [[1, 0, 0, -1.16], [0, 1, 0, 6.27], [0, 0, 1, 1.04], [0, 0, 0, 1]],
                    dtype=np.float64,
                ),
                "right_front": np.array(
                    [[1, 0, 0, 1.16], [0, 1, 0, 6.27], [0, 0, 1, 1.01], [0, 0, 0, 1]],
                    dtype=np.float64,
                ),
                "left_back": np.array(
                    [[1, 0, 0, -1.16], [0, 1, 0, -6.27], [0, 0, 1, 1.04], [0, 0, 0, 1]],
                    dtype=np.float64,
                ),
                "right_back": np.array(
                    [[1, 0, 0, 1.16], [0, 1, 0, -6.27], [0, 0, 1, 0.99], [0, 0, 0, 1]],
                    dtype=np.float64,
                ),
            }
            T_B_I = np.eye(4, dtype=np.float64)
            T_B_I[:3, 3] = [-0.90, -0.07, 0.76]
            rig_out = Path(tmp) / "rig_board"
            board_p = render_rig_review_board(
                T_B_I=T_B_I,
                base_lidars=base_lidars,
                rect_info={},
                motion_info={},
                heading_audit={},
                yaw_source="rectangle",
                output_dir=rig_out,
                sensor_clouds_base=clouds_4,
                z_spread_cm=5.0,
                ground_depth_shift_m=0.0,
            )
            self.assertIsNotNone(board_p)
            self.assertTrue(
                (rig_out / "review_figures" / "imu2base_review.png").is_file()
            )
            self.assertEqual(
                (rig_out / "review_figures" / "imu2base_review.png").stat().st_ino,
                (rig_out / "diagnostics" / "imu2base_review.png").stat().st_ino,
            )
            ba_out = rig_out / "review_figures" / "imu2base_before_after_cdf.png"
            ba_p = render_before_after_bev_and_cdf(
                before_xyz=pts_c + np.array([0.0, 0.0, 0.12]),
                after_xyz=pts_c,
                out_path=ba_out,
            )
            self.assertIsNotNone(ba_p)
            self.assertGreater(ba_out.stat().st_size, 15000)

    def test_review_fixes_cdf_ground_mask_config_hash_and_stale_prune(self) -> None:
        import yaml

        from lidar2imu.algorithms.segmented_dual_calib import (
            SegmentedDualCalibrationConfig,
            _partition_canonical_dual_inputs,
        )
        from lidar2imu.evaluation.paradigm import (
            collect_run_provenance,
            render_before_after_bev_and_cdf,
            write_lidar2imu_paradigm_outputs,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1) config_hash changes when solver config changes
            p1 = collect_run_provenance(config_summary={"imu_height_m": 0.76})
            p2 = collect_run_provenance(config_summary={"imu_height_m": 0.90})
            self.assertNotEqual(p1["config_hash"], p2["config_hash"])

            # 2) Stale PNG pruning + structured KPI dict fallback
            out_dir = root / "p_out"
            diag_dir = out_dir / "diagnostics"
            rev_dir = out_dir / "review_figures"
            diag_dir.mkdir(parents=True, exist_ok=True)
            rev_dir.mkdir(parents=True, exist_ok=True)
            stale = rev_dir / "99_stale.png"
            stale.write_bytes(b"old")
            cur_png = diag_dir / "fresh.png"
            cur_png.write_bytes(b"\x89PNG\r\n\x1a\nfresh")
            res = write_lidar2imu_paradigm_outputs(
                output_dir=out_dir,
                module_name="test_fix",
                representation="se3_dual",
                frames={"imu": "imu"},
                extrinsics_list=[
                    {
                        "parent_frame": "imu",
                        "child_frame": "left_front",
                        "matrix": np.eye(4, dtype=np.float64),
                    }
                ],
                data_accounting={
                    "segment_count": 1,
                    "included_segments": 1,
                    "coverage_ratio_all_segments": 1.0,
                    "dropped_scans_count": 0,
                },
                segment_rows=[{"segment_id": "s1", "included_in_joint": True}],
                gates=[
                    {
                        "name": "g1",
                        "status": "pass",
                        "severity": "required",
                        "evidence": "ok",
                    }
                ],
                coarse_metrics={},
                fine_metrics={
                    "l2l_edge_count": 15,
                    "healthy_l2l_edge_count": 4,
                    "cross_segment_spread": {"rot_std_deg": 0.12, "trans_std_cm": 1.5},
                },
                pass_recommendation="accepted",
                review_recommendation="review_only",
                fail_recommendation="rejected",
                custom_plots=[str(cur_png)],
                config_summary={"shared_dual_tau": False, "imu_height_m": 0.76},
            )
            self.assertFalse(stale.exists())
            html_txt = Path(res["customer_report_html"]).read_text(encoding="utf-8")
            self.assertIn("4 / 15", html_txt)
            self.assertIn("0.12° / 1.5 cm", html_txt)

            # 3) Before/After CDF accepts raw ground at z=-1.2m + body at z=0
            rng = np.random.default_rng(42)
            gnd_after = np.column_stack(
                [
                    rng.uniform(-5, 5, 100),
                    rng.uniform(-5, 5, 100),
                    rng.normal(0.0, 0.02, 100),
                ]
            )
            body_after = np.column_stack(
                [
                    rng.uniform(-1, 1, 80),
                    rng.uniform(-2, 2, 80),
                    rng.uniform(1.0, 1.4, 80),
                ]
            )
            after = np.vstack([gnd_after, body_after])
            before = after - np.array([0.0, 0.0, 1.2])
            ba_p = render_before_after_bev_and_cdf(
                before_xyz=before,
                after_xyz=after,
                out_path=root / "ba.png",
                ground_mask=np.abs(after[:, 2]) <= 0.25,
            )
            self.assertIsNotNone(ba_p)
            self.assertTrue((root / "ba.png").is_file())

            # 4) dual-LiDAR cross_segment_spread keys (including valid 0.0)
            from lidar2imu.evaluation.paradigm import _build_precision_kpis

            kpis_dual = _build_precision_kpis(
                final_acceptance={"status": "pass", "gates": []},
                fine_metrics={
                    "cross_segment_spread": {
                        "sensor_a_rot_spread_deg": 0.0,
                        "sensor_b_rot_spread_deg": 0.25,
                        "sensor_a_trans_xy_spread_m": 0.032,
                        "sensor_b_trans_xy_spread_m": 0.015,
                    }
                },
            )
            self.assertEqual(kpis_dual[1][1], "0.25° / 3.2 cm")

            # 5) _partition_canonical_dual_inputs uses manifest only & rejects unknown
            bad_ds = root / "bad_canon"
            bad_ds.mkdir(parents=True, exist_ok=True)
            (bad_ds / "dataset.yaml").write_text(
                yaml.safe_dump({"topics": {"lidar": "/unknown/topic"}})
            )
            with self.assertRaises(ValueError):
                _partition_canonical_dual_inputs(
                    [bad_ds],
                    SegmentedDualCalibrationConfig(
                        lidar_a_topic="/a", lidar_b_topic="/b"
                    ),
                )
            good_a = root / "good_a"
            good_a.mkdir(parents=True, exist_ok=True)
            (good_a / "dataset.yaml").write_text(
                yaml.safe_dump({"topics": {"lidar": "/a"}})
            )
            sa, sb, ma, mb = _partition_canonical_dual_inputs(
                [good_a],
                SegmentedDualCalibrationConfig(lidar_a_topic="/a", lidar_b_topic="/b"),
            )
            self.assertEqual(len(sa), 1)
            self.assertEqual(len(sb), 0)
            self.assertEqual(len(ma), 1)
            self.assertEqual(len(mb), 0)

    def test_imu2base_gravity_leveling_and_l2l_rigid_chain(self) -> None:
        from lidar2imu.algorithms.imu2base_calib import (
            Imu2BaseConfig,
            calibrate_imu2base,
        )
        from lidar2imu.cli import build_parser
        from lidar2lidar.extrinsic_io import load_extrinsics_file, save_extrinsics_yaml

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Sloped road ground normal (~1.33 deg) vs true level gravity (~0.26 deg)
            n_slope = np.array([-0.02314, 0.00495, 0.99972], dtype=np.float64)
            u_grav = np.array([-0.00461, 0.00311, 0.99998], dtype=np.float64)
            u_grav /= np.linalg.norm(u_grav)

            # Build ideal 4-corner rig perpendicular to u_grav (width=2.32, rear=2.33)
            def _mk_corner(x: float, y: float, h_above: float) -> np.ndarray:
                # Plane u_grav · p = h_above
                z = (h_above - (u_grav[0] * x + u_grav[1] * y)) / u_grav[2]
                T = np.eye(4, dtype=np.float64)
                T[:3, 3] = [x, y, z]
                return T

            T_map = {
                "left_front": _mk_corner(-1.16, 6.27, 0.28),
                "right_front": _mk_corner(1.16, 6.27, 0.26),
                "left_back": _mk_corner(-1.16, -6.27, 0.28),
                "right_back": _mk_corner(1.17, -6.27, 0.27),
            }
            p_lf = root / "imu_left_front_extrinsics.yaml"
            save_extrinsics_yaml(
                str(p_lf),
                parent_frame="imu",
                child_frame="left_front",
                matrix=T_map["left_front"],
                metadata={"imu_height_anchored": True, "imu_height_m": 0.76},
            )
            # Inject [+3.4, +0.7, -3.1] cm residual onto T_I_B vs L2L
            T_I_B_bad = T_map["right_back"].copy()
            T_I_B_bad[:3, 3] += np.array([0.034, 0.007, -0.031])
            p_rb = root / "imu_right_back_extrinsics.yaml"
            save_extrinsics_yaml(
                str(p_rb),
                parent_frame="imu",
                child_frame="right_back",
                matrix=T_I_B_bad,
                metadata={"imu_height_anchored": True, "imu_height_m": 0.76},
            )
            l2l_dir = root / "l2l"
            l2l_dir.mkdir()
            for child in ("right_front", "left_back", "right_back"):
                T_rel = np.linalg.inv(T_map["left_front"]) @ T_map[child]
                save_extrinsics_yaml(
                    str(l2l_dir / f"left_front_{child}_extrinsics.yaml"),
                    parent_frame="left_front",
                    child_frame=child,
                    matrix=T_rel,
                )

            # 1) Legacy ground leveling + mixed corners exposes width warp & residual
            rep_mix = calibrate_imu2base(
                p_lf,
                root / "out_mix",
                Imu2BaseConfig(
                    imu_height_m=0.76,
                    ground_normal_imu=tuple(n_slope),
                    ground_offset_d=1.00,
                    gravity_normal_imu=tuple(u_grav),
                    leveling_source="ground",
                    l2l_rigid_chain=False,
                    l2l_dir=l2l_dir,
                    yaw_source="rectangle",
                ),
                imu_lidar_b_yaml=p_rb,
            )
            self.assertGreater(abs(rep_mix["checks"]["rig_width_diff_cm"]), 4.0)
            self.assertEqual(rep_mix["gates"]["rig_width_diff_cm"]["status"], "WARN")
            self.assertAlmostEqual(
                rep_mix["checks"]["l2i_vs_l2l_residual"]["xy_cm"], 3.47, delta=0.15
            )
            self.assertAlmostEqual(
                rep_mix["checks"]["l2i_vs_l2l_residual"]["dz_cm"], -3.1, delta=0.25
            )
            self.assertGreater(rep_mix["checks"]["ground_vs_gravity_deg"], 0.9)
            self.assertEqual(
                rep_mix["gates"]["ground_vs_gravity_deg"]["status"], "WARN"
            )

            # 2) Gravity leveling + L2L rigid chain eliminates tilt & width warp
            rep_grav = calibrate_imu2base(
                p_lf,
                root / "out_grav",
                Imu2BaseConfig(
                    imu_height_m=0.76,
                    ground_normal_imu=tuple(n_slope),
                    ground_offset_d=1.00,
                    gravity_normal_imu=tuple(u_grav),
                    leveling_source="gravity",
                    l2l_rigid_chain=True,
                    l2l_dir=l2l_dir,
                    yaw_source="rectangle",
                ),
                imu_lidar_b_yaml=p_rb,
            )
            self.assertEqual(
                rep_grav["dof_provenance"]["roll_pitch"], "stationary_imu_gravity"
            )
            self.assertAlmostEqual(
                rep_grav["base_to_imu"]["rpy_xyz_deg"][1], 0.264, delta=0.05
            )
            self.assertAlmostEqual(
                rep_grav["checks"]["rig_width_diff_cm"], 1.0, delta=0.15
            )
            self.assertEqual(rep_grav["gates"]["rig_width_diff_cm"]["status"], "PASS")
            self.assertLess(rep_grav["checks"]["lidar_z_spread_cm"], 3.0)
            self.assertEqual(
                rep_grav["gates"]["lidar_z_coplanarity_cm"]["status"], "PASS"
            )
            # Residual is STILL honestly reported (never hidden)
            self.assertEqual(rep_grav["gates"]["l2i_vs_l2l_xy_cm"]["status"], "REVIEW")
            T_B_I, *_ = load_extrinsics_file(rep_grav["extrinsics"]["base_link_imu"])
            T_B_LF, *_ = load_extrinsics_file(
                rep_grav["extrinsics"]["base_link_left_front"]
            )
            T_B_RB, *_ = load_extrinsics_file(
                rep_grav["extrinsics"]["base_link_right_back"]
            )
            T_LF_RB_l2l = np.linalg.inv(T_map["left_front"]) @ T_map["right_back"]
            np.testing.assert_allclose(T_B_LF @ T_LF_RB_l2l, T_B_RB, atol=1e-6)
            self.assertAlmostEqual(float(T_B_I[2, 3]), 0.76, places=4)

            # 3) Explicit unavailable leveling_source='gravity' must raise ValueError
            with self.assertRaises(ValueError):
                calibrate_imu2base(
                    p_lf,
                    root / "out_bad_grav",
                    Imu2BaseConfig(
                        imu_height_m=0.76,
                        ground_normal_imu=tuple(n_slope),
                        ground_offset_d=1.00,
                        leveling_source="gravity",
                        l2l_dir=l2l_dir,
                        yaw_source="rectangle",
                    ),
                )

            # 4) CLI parser supports new gravity/rigid flags
            args = build_parser().parse_args(
                [
                    "calibrate-imu2base",
                    "--imu-lidar-a-yaml",
                    str(p_lf),
                    "--imu-height-m",
                    "0.76",
                    "--gravity-normal",
                    "-0.00461",
                    "0.00311",
                    "0.99998",
                    "--leveling-source",
                    "gravity",
                    "--l2l-rigid-chain",
                    "--output-dir",
                    str(root / "cli_out"),
                ]
            )
            self.assertEqual(args.leveling_source, "gravity")
            self.assertTrue(args.l2l_rigid_chain)
            self.assertEqual(len(args.gravity_normal), 3)

    def test_compute_gravity_tilt_correction_and_sota_pipeline(self) -> None:
        import math

        from lidar2imu.algorithms.imu2base_calib import (
            Imu2BaseConfig,
            calibrate_imu2base,
            compute_gravity_tilt_correction,
        )
        from lidar2lidar.extrinsic_io import load_extrinsics_file, save_extrinsics_yaml

        # Exact synthetic recovery across multiple headings/slopes
        R_bias = Rot.from_rotvec(
            [math.radians(-0.22), math.radians(-0.41), 0.0]
        ).as_matrix()
        true_us = [
            np.array([0.002, 0.003, 1.0]),
            np.array([-0.006, 0.001, 1.0]),
            np.array([0.004, -0.005, 1.0]),
        ]
        true_us = [u / np.linalg.norm(u) for u in true_us]
        pairs = [(R_bias @ u, u) for u in true_us]
        R_corr, info = compute_gravity_tilt_correction(pairs)
        self.assertAlmostEqual(info["rx_deg"], 0.22, delta=0.01)
        self.assertAlmostEqual(info["ry_deg"], 0.41, delta=0.01)
        for n_i, u_i in pairs:
            ang = math.degrees(
                math.acos(np.clip(float((R_corr @ n_i) @ u_i), -1.0, 1.0))
            )
            self.assertLess(ang, 0.02)

        # Reject implausible (> max_deg) tilt correction (frame/sign bug guard)
        with self.assertRaises(ValueError):
            compute_gravity_tilt_correction(
                [(np.array([0.3, 0.0, 0.9539]), np.array([0.0, 0.0, 1.0]))],
                max_correction_deg=5.0,
            )

        # End-to-end calibrate_imu2base with refine_gravity_tilt + rigid L2L chain
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            u_g = np.array([-0.00461, 0.00311, 0.99998], dtype=np.float64)
            u_g /= np.linalg.norm(u_g)
            # True flat rig perpendicular to u_g
            T_true_lf = np.eye(4, dtype=np.float64)
            T_true_lf[:3, 3] = [-1.16, 6.27, 0.28]
            T_true_rf = np.eye(4, dtype=np.float64)
            T_true_rf[:3, 3] = [1.16, 6.27, 0.27]
            T_true_lb = np.eye(4, dtype=np.float64)
            T_true_lb[:3, 3] = [-1.16, -6.27, 0.28]
            T_true_rb = np.eye(4, dtype=np.float64)
            T_true_rb[:3, 3] = [1.17, -6.27, 0.27]
            # Inject common-mode tilt bias on T_I_A / T_I_B
            T_bias = np.eye(4, dtype=np.float64)
            T_bias[:3, :3] = R_bias
            p_lf = root / "imu_left_front_extrinsics.yaml"
            save_extrinsics_yaml(
                str(p_lf),
                parent_frame="imu",
                child_frame="left_front",
                matrix=T_bias @ T_true_lf,
                metadata={"imu_height_anchored": True, "imu_height_m": 0.76},
            )
            l2l_dir = root / "l2l"
            l2l_dir.mkdir()
            for child, T_c in (
                ("right_front", T_true_rf),
                ("left_back", T_true_lb),
                ("right_back", T_true_rb),
            ):
                save_extrinsics_yaml(
                    str(l2l_dir / f"left_front_{child}_extrinsics.yaml"),
                    parent_frame="left_front",
                    child_frame=child,
                    matrix=np.linalg.inv(T_true_lf) @ T_c,
                )
            rep = calibrate_imu2base(
                p_lf,
                root / "sota_out",
                Imu2BaseConfig(
                    imu_height_m=0.76,
                    ground_normal_imu=tuple(R_bias @ u_g),
                    ground_offset_d=1.00,
                    gravity_normal_imu=tuple(u_g),
                    leveling_source="gravity",
                    l2l_rigid_chain=True,
                    refine_gravity_tilt=True,
                    gravity_tilt_pairs=tuple(pairs),
                    l2l_dir=l2l_dir,
                    yaw_source="rectangle",
                ),
            )
            self.assertTrue(rep["checks"]["gravity_tilt_correction"]["applied"])
            self.assertAlmostEqual(
                rep["checks"]["gravity_tilt_correction"]["rx_deg"], 0.22, delta=0.02
            )
            self.assertAlmostEqual(
                rep["checks"]["gravity_tilt_correction"]["ry_deg"], 0.41, delta=0.02
            )
            # Refined imu_left_front exported cleanly and agrees with T_true_lf
            T_I_A_ref, *_ = load_extrinsics_file(
                str(root / "sota_out" / "extrinsics" / "imu_left_front_extrinsics.yaml")
            )
            np.testing.assert_allclose(T_I_A_ref, T_true_lf, atol=1e-3)
            self.assertLess(rep["checks"]["ground_vs_gravity_deg"], 0.05)
            self.assertGreater(
                rep["checks"]["pre_correction_ground_vs_gravity_deg"], 0.4
            )
            # Single-pair refine_gravity_tilt must reject (road slope hazard)
            with self.assertRaises(ValueError):
                calibrate_imu2base(
                    p_lf,
                    root / "bad_single_pair",
                    Imu2BaseConfig(
                        imu_height_m=0.76,
                        ground_normal_imu=tuple(R_bias @ u_g),
                        ground_offset_d=1.00,
                        gravity_normal_imu=tuple(u_g),
                        leveling_source="gravity",
                        refine_gravity_tilt=True,
                        l2l_dir=l2l_dir,
                        yaw_source="rectangle",
                    ),
                )
            # Non-existent imu_lidar_b_yaml must not export refined imu_right_back
            self.assertNotIn("imu_right_back", rep["extrinsics"])
            # l2l_rigid_chain=True with missing L2L edge must raise explicitly
            p_rb_miss = root / "imu_right_back_extrinsics.yaml"
            save_extrinsics_yaml(
                str(p_rb_miss),
                parent_frame="imu",
                child_frame="right_back",
                matrix=T_true_rb,
            )
            empty_l2l = root / "empty_l2l"
            empty_l2l.mkdir()
            with self.assertRaises(ValueError):
                calibrate_imu2base(
                    p_lf,
                    root / "bad_rigid",
                    Imu2BaseConfig(
                        imu_height_m=0.76,
                        ground_normal_imu=(0.0, 0.0, 1.0),
                        ground_offset_d=1.00,
                        l2l_dir=empty_l2l,
                        l2l_rigid_chain=True,
                        yaw_source="imu",
                    ),
                    imu_lidar_b_yaml=p_rb_miss,
                )
            # Missing imu_lidar_b_yaml path must not trigger spurious imu_right_back
            rep_missing_b = calibrate_imu2base(
                p_lf,
                root / "missing_b_out",
                Imu2BaseConfig(
                    imu_height_m=0.76,
                    ground_normal_imu=tuple(R_bias @ u_g),
                    ground_offset_d=1.00,
                    gravity_normal_imu=tuple(u_g),
                    leveling_source="gravity",
                    refine_gravity_tilt=True,
                    gravity_tilt_pairs=tuple(pairs),
                    l2l_dir=l2l_dir,
                    yaw_source="rectangle",
                ),
                imu_lidar_b_yaml=root / "does_not_exist.yaml",
            )
            self.assertNotIn("imu_right_back", rep_missing_b["extrinsics"])


if __name__ == "__main__":
    unittest.main()
