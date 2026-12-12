import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from lidar2lidar.bev_diagnostics import (
    render_methods_comparison_sheet,
    render_pair_bev_comparison,
    render_scene_rig_bev,
    render_scenes_comparison_grid,
    select_overlap_rois,
)
from lidar2lidar.coarse_init import coarse_align_bev_pair
from lidar2lidar.lidar2lidar import calibrate_lidar_extrinsic
from lidar2lidar.loop_closure import (
    compose_topic_transforms,
    compute_visual_plane_metrics,
    evaluate_graph_consistency,
    optimize_loop_closure,
)
from lidar2lidar.record_utils import (
    compute_anisotropic_information_matrix,
    compute_scene_observability,
    distance_overlap_ratio,
    group_record_scenes,
    select_se3_medoid_index,
)
from lidar2lidar.scene_diagnostics import (
    build_auto_raw4_workflow_config,
    detect_raw4_corner_topics,
    select_synchronized_pairs_across_scenes,
    write_customer_summary_and_markdown,
)


def _corner_scene_points(rng: np.random.Generator) -> np.ndarray:
    gx, gy = np.meshgrid(np.linspace(-18, 18, 55), np.linspace(-18, 18, 55))
    ground = np.column_stack([gx.ravel(), gy.ravel(), rng.normal(0, 0.005, gx.size)])
    wy1 = np.linspace(-8, 12, 60)
    wz1 = np.linspace(0.2, 3.2, 16)
    yy1, zz1 = np.meshgrid(wy1, wz1)
    wall_x = np.column_stack([np.full(yy1.size, 12.0), yy1.ravel(), zz1.ravel()])
    wx2 = np.linspace(-6, 12, 60)
    xx2, zz2 = np.meshgrid(wx2, wz1)
    wall_y = np.column_stack([xx2.ravel(), np.full(xx2.size, 12.0), zz2.ravel()])
    return np.vstack([ground, wall_x, wall_y])


def test_compose_topic_transforms_preserves_chain_direction():
    T_lf_rf = np.eye(4)
    T_lf_rf[:3, :3] = Rotation.from_euler("z", -90, degrees=True).as_matrix()
    T_lf_rf[:3, 3] = [-1.5, -1.7, 0.0]

    T_rf_rb = np.eye(4)
    T_rf_rb[:3, :3] = Rotation.from_euler("z", -90, degrees=True).as_matrix()
    T_rf_rb[:3, 3] = [-8.7, -9.0, 0.0]

    edges = [
        {
            "source_topic": "rf",
            "target_topic": "lf",
            "source_frame": "rf",
            "target_frame": "lf",
            "overlap_ratio": 0.5,
            "best_run": {
                "transformation": T_lf_rf.tolist(),
                "fitness": 0.6,
                "inlier_rmse": 0.05,
            },
        },
        {
            "source_topic": "rb",
            "target_topic": "rf",
            "source_frame": "rb",
            "target_frame": "rf",
            "overlap_ratio": 0.5,
            "best_run": {
                "transformation": T_rf_rb.tolist(),
                "fitness": 0.5,
                "inlier_rmse": 0.05,
            },
        },
    ]
    composed = compose_topic_transforms("lf", edges, required_topics=["lf", "rf", "rb"])
    np.testing.assert_allclose(composed["topic_transforms"]["rf"], T_lf_rf, atol=1e-9)
    np.testing.assert_allclose(
        composed["topic_transforms"]["rb"], T_lf_rf @ T_rf_rb, atol=1e-9
    )
    consistency = evaluate_graph_consistency(edges, composed["topic_transforms"])
    assert consistency["translation_residual_m"]["max"] < 1e-9
    assert consistency["rotation_residual_deg"]["max"] < 1e-9


def test_group_record_scenes_splits_distinct_bags_and_keeps_shards(tmp_path):
    for name in (
        "bag_a.record.00000",
        "bag_a.record.00001",
        "bag_b.record.00000",
    ):
        (tmp_path / name).write_text("stub")
    scenes = group_record_scenes(str(tmp_path))
    assert [s["scene_id"] for s in scenes] == ["bag_a", "bag_b"]
    assert len(scenes[0]["record_files"]) == 2
    assert len(scenes[1]["record_files"]) == 1


def test_distance_overlap_and_medoid_and_observability():
    rng = np.random.default_rng(7)
    pts = _corner_scene_points(rng)
    c_tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    T_true = np.eye(4)
    T_true[:3, 3] = [0.1, -0.05, 0.0]
    src_pts = (pts - T_true[:3, 3]) @ T_true[:3, :3]
    c_src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(src_pts))

    assert distance_overlap_ratio(c_src, c_tgt, T_true, 0.4) > 0.9
    obs_ok = compute_scene_observability(c_src, c_tgt, T_true)
    assert obs_ok["feature_status"] == "healthy"
    assert obs_ok["wall_direction_bins"] >= 2

    # Single-wall corridor scene should flag weak horizontal direction diversity
    gx, gy = np.meshgrid(np.linspace(-15, 15, 45), np.linspace(-15, 15, 45))
    wx, wz = np.meshgrid(np.linspace(-12, 12, 50), np.linspace(0.3, 3.0, 12))
    one_wall = np.vstack(
        [
            np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)]),
            np.column_stack([wx.ravel(), np.full(wx.size, 8.0), wz.ravel()]),
        ]
    )
    c_wall = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(one_wall))
    obs_weak = compute_scene_observability(c_wall, c_wall, np.eye(4))
    assert obs_weak["feature_status"] == "weak_features"

    T0 = np.eye(4)
    T1 = np.eye(4)
    T1[0, 3] = 0.02
    T_out = np.eye(4)
    T_out[0, 3] = 3.5
    assert select_se3_medoid_index([T0, T1, T_out]) in (0, 1)


def test_coarse_bev_recovers_large_shift_and_yaw():
    rng = np.random.default_rng(11)
    tgt_pts = _corner_scene_points(rng)
    T_true = np.eye(4)
    T_true[:3, :3] = Rotation.from_euler("z", -14.0, degrees=True).as_matrix()
    T_true[:3, 3] = [-4.2, 2.8, 0.05]
    src_pts = (tgt_pts - T_true[:3, 3]) @ T_true[:3, :3]

    c_src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(src_pts))
    c_tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(tgt_pts))
    T_coarse = coarse_align_bev_pair(c_src, c_tgt, np.eye(4))
    assert T_coarse is not None
    T_final, _, reg = calibrate_lidar_extrinsic(
        c_src,
        c_tgt,
        preprocessing_params={"voxel_size": 0.16},
        method=2,
        initial_transform=np.eye(4),
        auto_coarse_fallback=True,
    )
    assert T_final is not None and reg is not None
    assert np.linalg.norm(T_final[:3, 3] - T_true[:3, 3]) < 0.05


def test_bev_roi_selection_and_rendering(tmp_path):
    rng = np.random.default_rng(21)
    pts = _corner_scene_points(rng)
    T = np.eye(4)
    T[0, 3] = 0.25
    rois = select_overlap_rois(pts, pts, max_rois=2, sensor_origins_xy=[(0.0, 0.0)])
    assert rois
    # Should zoom near the walls around (12, 12) rather than (0, 0)
    assert np.hypot(*rois[0]["center_xy"]) > 3.0

    pair_png = tmp_path / "pair.png"
    render_pair_bev_comparison(
        pts, pts, {"initial": T, "gicp_robust": np.eye(4)}, pair_png
    )
    assert pair_png.is_file()

    rig_png = tmp_path / "rig.png"
    render_scene_rig_bev(
        "scene_1",
        {"left_front": pts, "right_front": pts},
        {"left_front": np.eye(4), "right_front": T},
        "left_front",
        rig_png,
        loop_error=(0.03, 0.2),
    )
    assert rig_png.is_file()

    grid_png = tmp_path / "grid.png"
    render_scenes_comparison_grid(
        [
            {
                "scene_id": "scene_1",
                "sensor_clouds": {"left_front": pts, "right_front": pts},
                "transforms": {"left_front": np.eye(4), "right_front": np.eye(4)},
                "status": "healthy",
                "loop_error": (0.03, 0.2),
                "min_ng_matches": 500,
            }
        ],
        grid_png,
    )
    assert grid_png.is_file()

    methods_png = tmp_path / "methods.png"
    render_methods_comparison_sheet(
        pts,
        pts,
        {"initial": T, "gicp_robust": np.eye(4)},
        {
            "gicp_robust": {
                "healthy_scene_translation_spread_m": 0.03,
                "median_loop_translation_m": 0.04,
            }
        },
        methods_png,
        edge_label="rf->lf",
    )
    assert methods_png.is_file()


def test_raw4_topology_and_multiscene_sampling():
    topics = [
        "/apollo/sensor/vanjeelidar/left_front/PointCloud2",
        "/apollo/sensor/vanjeelidar/right_front/PointCloud2",
        "/apollo/sensor/vanjeelidar/left_back/PointCloud2",
        "/apollo/sensor/vanjeelidar/right_back/PointCloud2",
        "/apollo/sensor/lidar/fusion/PointCloud2",
    ]
    corners = detect_raw4_corner_topics(topics)
    assert corners is not None and len(corners) == 4
    wf = build_auto_raw4_workflow_config(corners)
    assert wf["planner"]["enable_global_optimization"] is True
    assert len(wf["planner"]["relations"]) == 5

    class _Meta:
        def __init__(self, ts, rec):
            self.timestamp_ns = ts
            self.record_path = rec

    src = [_Meta(100, "a"), _Meta(200, "a"), _Meta(1000, "b"), _Meta(1100, "b")]
    tgt = [_Meta(101, "a"), _Meta(201, "a"), _Meta(1001, "b"), _Meta(1101, "b")]
    selected = select_synchronized_pairs_across_scenes(
        src,
        tgt,
        int(10e6),
        max_pairs=1,
        record_to_scene={"a": "scene_a", "b": "scene_b"},
        samples_per_scene=1,
    )
    assert {item[3] for item in selected} == {"scene_a", "scene_b"}


def test_anisotropic_info_and_loop_closure_and_customer_summary(tmp_path):
    rng = np.random.default_rng(31)
    pts = _corner_scene_points(rng)
    c_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))

    # Build a single-wall cloud with normal along +X to verify anisotropic stiffness
    yy, zz = np.meshgrid(np.linspace(-4, 4, 30), np.linspace(0.5, 3.0, 12))
    wall_x = np.column_stack([np.full(yy.size, 6.0), yy.ravel(), zz.ravel()])
    c_wall = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(wall_x))
    H_aniso = compute_anisotropic_information_matrix(c_wall, c_wall, np.eye(4))
    assert H_aniso is not None
    # Translation stiffness along X (normal) must dwarf tangential Y/Z stiffness
    assert H_aniso[3, 3] > 10.0 * H_aniso[4, 4]

    # Anisotropic loop closure on a 3-sensor cycle with slight error on edge 2
    T1 = np.eye(4)
    T1[0, 3] = 2.0
    T2 = np.eye(4)
    T2[1, 3] = 3.0
    T3_meas = np.eye(4)
    T3_meas[:3, 3] = [2.04, 3.0, 0.0]
    H_full = compute_anisotropic_information_matrix(c_cloud, c_cloud, np.eye(4))
    graph_edges = [
        {
            "source_topic": "b",
            "target_topic": "a",
            "source_frame": "b",
            "target_frame": "a",
            "overlap_ratio": 0.6,
            "best_run": {
                "transformation": T1.tolist(),
                "fitness": 0.6,
                "inlier_rmse": 0.05,
                "information_matrix": {"anisotropic_matrix": H_full.tolist()},
            },
        },
        {
            "source_topic": "c",
            "target_topic": "b",
            "source_frame": "c",
            "target_frame": "b",
            "overlap_ratio": 0.6,
            "best_run": {
                "transformation": T2.tolist(),
                "fitness": 0.6,
                "inlier_rmse": 0.05,
                "information_matrix": {"anisotropic_matrix": H_aniso.tolist()},
            },
        },
        {
            "source_topic": "c",
            "target_topic": "a",
            "source_frame": "c",
            "target_frame": "a",
            "overlap_ratio": 0.6,
            "best_run": {
                "transformation": T3_meas.tolist(),
                "fitness": 0.6,
                "inlier_rmse": 0.05,
                "information_matrix": {"anisotropic_matrix": H_full.tolist()},
            },
        },
    ]
    res = optimize_loop_closure(
        "a",
        {"a": np.eye(4), "b": T1, "c": T1 @ T2},
        graph_edges,
    )
    assert res["success"]
    assert (
        res["optimized_consistency"]["translation_residual_m"]["max"]
        < res["baseline_consistency"]["translation_residual_m"]["max"]
    )

    # Verify wall_slice_sharpness_score is populated cleanly
    snap = {
        "target_topic": "a",
        "target_timestamp_ns": 1,
        "aligned_clouds": [{"topic": "a", "cloud": c_cloud}],
        "merged_cloud": c_cloud,
        "colored_merged_cloud": c_cloud,
    }
    vis = compute_visual_plane_metrics(snap, min_plane_points=200)
    assert vis["wall_plane_count"] >= 2
    assert vis["wall_slice_sharpness_score"] is not None
    assert vis["wall_slice_sharpness_score"] > 6.0

    # Verify customer_summary.yaml and summary.md
    # (1 healthy scene -> review_required; >=2 healthy scenes -> accepted)
    c_yaml_1, _ = write_customer_summary_and_markdown(
        output_dir=tmp_path / "one_scene",
        target_topic="a",
        target_frame="a",
        topic_infos={"a": {"frame_id": "a"}, "b": {"frame_id": "b"}},
        final_topic_transforms={"a": np.eye(4), "b": T1},
        metrics_output={
            "summary": {
                "calibrated_edges": 1,
                "average_fitness": 0.6,
                "average_inlier_rmse": 0.05,
            },
            "coarse_metrics": {
                "edge_repeatability_translation_p95_m": 0.02,
                "edge_repeatability_rotation_p95_deg": 0.2,
            },
            "final_acceptance": {"status": "pass", "release_ready": True},
        },
        scene_comparison={
            "scene_count": 1,
            "healthy_scene_count": 1,
            "scenes": [
                {
                    "scene_id": "s1",
                    "status": "healthy",
                    "primary_loop_translation_m": 0.02,
                    "primary_loop_rotation_deg": 0.2,
                    "min_non_ground_matches": 500,
                    "recapture_advice": "ok",
                    "rig_bev_image": "visuals/s1.png",
                }
            ],
            "scenes_comparison_bev": "visuals/grid.png",
        },
        method_comparison={"methods": [], "methods_comparison_image": None},
        loop_closure_report=res,
        final_bev_image="visuals/final.png",
    )
    assert "review_required" in c_yaml_1.read_text(encoding="utf-8")

    c_yaml, s_md = write_customer_summary_and_markdown(
        output_dir=tmp_path,
        target_topic="a",
        target_frame="a",
        topic_infos={"a": {"frame_id": "a"}, "b": {"frame_id": "b"}},
        final_topic_transforms={"a": np.eye(4), "b": T1},
        metrics_output={
            "summary": {
                "calibrated_edges": 1,
                "average_fitness": 0.6,
                "average_inlier_rmse": 0.05,
            },
            "coarse_metrics": {
                "edge_repeatability_translation_p95_m": 0.02,
                "edge_repeatability_rotation_p95_deg": 0.2,
            },
            "final_acceptance": {"status": "pass", "release_ready": True},
        },
        scene_comparison={
            "scene_count": 2,
            "healthy_scene_count": 2,
            "scenes": [
                {
                    "scene_id": "s1",
                    "status": "healthy",
                    "primary_loop_translation_m": 0.02,
                    "primary_loop_rotation_deg": 0.2,
                    "min_non_ground_matches": 500,
                    "recapture_advice": "ok",
                    "rig_bev_image": "visuals/s1.png",
                },
                {
                    "scene_id": "s2",
                    "status": "healthy",
                    "primary_loop_translation_m": 0.02,
                    "primary_loop_rotation_deg": 0.2,
                    "min_non_ground_matches": 500,
                    "recapture_advice": "ok",
                    "rig_bev_image": "visuals/s2.png",
                },
            ],
            "scenes_comparison_bev": "visuals/grid.png",
        },
        method_comparison={"methods": [], "methods_comparison_image": None},
        loop_closure_report=res,
        final_bev_image="visuals/final.png",
    )
    assert c_yaml.is_file() and s_md.is_file()
    assert "accepted" in c_yaml.read_text(encoding="utf-8")
