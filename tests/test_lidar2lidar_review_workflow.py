import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from lidar2lidar import cli
from lidar2lidar.review import finite_cloud, write_pair_review
from tools.lidar2lidar.summarize_registration import main, summarize


def _result(fitness=0.5):
    return SimpleNamespace(
        fitness=fitness, inlier_rmse=0.01, correspondence_set=[(0, 0)]
    )


def test_pcd_comparison_saves_actual_runs_without_selecting_by_fitness(
    tmp_path, monkeypatch
):
    points = np.random.default_rng(42).normal(size=(120, 3))
    cloud = finite_cloud(points)
    seed = np.eye(4)
    initial = tmp_path / "initial.json"
    initial.write_text(json.dumps({"extrinsic_matrix": seed.tolist()}))
    calls = []

    def calibrate(source, target, draw, params, method, initial_transform, **kwargs):
        calls.append((method, np.asarray(initial_transform).copy()))
        transform = seed.copy()
        transform[0, 3] = method * 0.01
        return transform, seed.copy(), _result(0.1 if method == 2 else 0.9)

    monkeypatch.setattr(cli, "load_point_clouds", lambda *args: (cloud, cloud))
    monkeypatch.setattr(cli.lc, "calibrate_lidar_extrinsic", calibrate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lidar2lidar-calibrate",
            "--source-pcd",
            "source.pcd",
            "--target-pcd",
            "target.pcd",
            "--initial-transform",
            str(initial),
            "--compare-methods",
            "--output-dir",
            str(tmp_path / "run"),
        ],
    )
    cli.main()
    assert [call[0] for call in calls] == [2, 3, 1, 4]
    for _, transform in calls:
        np.testing.assert_array_equal(transform, seed)
    result = json.loads((tmp_path / "run" / "calibration_result.json").read_text())
    assert np.isclose(result["extrinsic_matrix"][0][3], 0.02)
    comparison = next((tmp_path / "run" / "diagnostics").glob("*/comparison.json"))
    report = json.loads(comparison.read_text())
    assert set(report["methods"]) == {
        "gicp_robust",
        "point_to_point",
        "plane_robust",
        "semantic_xyz",
    }
    assert np.isclose(report["methods"]["gicp_robust"]["transform"][0][3], 0.02)
    assert (comparison.parent / "pair.npz").is_file()
    assert (comparison.parent / "comparison.png").is_file()


def test_pcd_primary_failure_is_persisted_without_fallback(tmp_path, monkeypatch):
    cloud = finite_cloud(np.random.default_rng(42).normal(size=(100, 3)))
    initial = tmp_path / "initial.json"
    initial.write_text(json.dumps({"extrinsic_matrix": np.eye(4).tolist()}))

    def calibrate(source, target, draw, params, method, initial_transform, **kwargs):
        if method == 2:
            raise RuntimeError("primary failed")
        return np.eye(4), np.eye(4), _result()

    monkeypatch.setattr(cli, "load_point_clouds", lambda *args: (cloud, cloud))
    monkeypatch.setattr(cli.lc, "calibrate_lidar_extrinsic", calibrate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lidar2lidar-calibrate",
            "--source-pcd",
            "source.pcd",
            "--target-pcd",
            "target.pcd",
            "--initial-transform",
            str(initial),
            "--compare-methods",
            "--output-dir",
            str(tmp_path / "run"),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code != 0
    comparison = next((tmp_path / "run" / "diagnostics").glob("*/comparison.json"))
    report = json.loads(comparison.read_text())
    assert report["methods"]["gicp_robust"]["reason"] == "primary failed"
    assert report["methods"]["point_to_point"]["status"] == "success"
    assert not (tmp_path / "run" / "calibration_result.json").exists()


def test_pcd_comparison_uses_one_coarse_initialization(tmp_path, monkeypatch):
    cloud = finite_cloud(np.random.default_rng(42).normal(size=(100, 3)))
    seed = np.eye(4)
    seed[0, 3] = 0.25
    inputs = []

    def calibrate(source, target, draw, params, method, initial_transform, **kwargs):
        inputs.append(initial_transform)
        return seed, seed, _result()

    monkeypatch.setattr(cli, "load_point_clouds", lambda *args: (cloud, cloud))
    monkeypatch.setattr(cli.lc, "calibrate_lidar_extrinsic", calibrate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lidar2lidar-calibrate",
            "--source-pcd",
            "source.pcd",
            "--target-pcd",
            "target.pcd",
            "--compare-methods",
            "--output-dir",
            str(tmp_path / "run"),
        ],
    )
    cli.main()
    assert inputs[0] is None
    assert len(inputs) == 4
    for initial in inputs[1:]:
        np.testing.assert_array_equal(initial, seed)


def test_saved_runs_render_on_same_pair_without_registration(tmp_path, monkeypatch):
    cloud = finite_cloud(np.random.default_rng(1).normal(size=(100, 3)))
    params = {"voxel_size": 0.04}
    paths = []
    for i in range(2):
        transform = np.eye(4)
        transform[0, 3] = 0.1 * i
        paths.append(
            write_pair_review(
                tmp_path / f"run{i}",
                cloud,
                cloud,
                np.eye(4),
                {"gicp_robust": {"status": "success", "transform": transform.tolist()}},
                params,
                {"source_frame": "src", "target_frame": "dst"},
            )
        )
    monkeypatch.setattr(
        cli.lc,
        "calibrate_lidar_extrinsic",
        lambda *args, **kwargs: pytest.fail("rendering must not run registration"),
    )
    summary_path = tmp_path / "summary.json"
    assert (
        main(
            [
                "--comparisons",
                *(str(path) for path in paths),
                "--output",
                str(summary_path),
                "--render-dir",
                str(tmp_path / "render"),
            ]
        )
        == 0
    )
    summary = json.loads(summary_path.read_text())
    assert np.isclose(summary["methods"]["gicp_robust"]["max_translation_m"], 0.1)
    assert (tmp_path / "render" / "comparison.png").is_file()
    report = json.loads(paths[1].read_text())
    report["metadata"]["source_frame"] = "other"
    paths[1].write_text(json.dumps(report))
    with pytest.raises(ValueError, match="different source/target frames"):
        summarize(paths)


def test_review_records_plot_failure_and_keeps_transform(tmp_path, monkeypatch):
    from lidar2lidar import review

    cloud = finite_cloud(np.random.default_rng(1).normal(size=(30, 3)))

    def fail_plot(*args, **kwargs):
        raise RuntimeError("plot failed")

    monkeypatch.setattr(review, "plot_overlays", fail_plot)
    path = write_pair_review(
        tmp_path / "run",
        cloud,
        cloud,
        np.eye(4),
        {"gicp_robust": {"status": "success", "transform": np.eye(4).tolist()}},
        {"voxel_size": 0.04},
        {},
    )
    report = json.loads(path.read_text())
    assert report["visualization"]["status"] == "unavailable"
    assert report["visualization"]["reason"] == "plot failed"
    assert report["methods"]["gicp_robust"]["status"] == "success"


@pytest.mark.parametrize("gicp_fails", [False, True])
def test_auto_comparison_keeps_primary_and_failure(tmp_path, monkeypatch, gicp_fails):
    pytest.importorskip("flatbuffers")
    from lidar2lidar import auto_calib

    cloud = finite_cloud(np.random.default_rng(2).normal(size=(100, 3)))
    source = SimpleNamespace(timestamp_ns=100)
    target = SimpleNamespace(timestamp_ns=101)
    monkeypatch.setattr(
        auto_calib, "find_synchronized_pairs", lambda *a, **k: [(source, target, 1)]
    )
    monkeypatch.setattr(auto_calib, "load_cached_cloud", lambda *a: cloud)
    monkeypatch.setattr(
        auto_calib,
        "compute_information_metrics",
        lambda *a, **k: {"degenerate": False, "condition_number": 1.0},
    )

    def calibrate(*args, method, **kwargs):
        if method == 2 and gicp_fails:
            raise RuntimeError("primary failed")
        if method == 1:
            raise RuntimeError("comparison failed")
        transform = np.eye(4)
        transform[0, 3] = method * 0.01
        return transform, np.eye(4), _result(0.1 if method == 2 else 0.9)

    monkeypatch.setattr(auto_calib, "calibrate_lidar_extrinsic", calibrate)
    edge = {
        "source_topic": "src",
        "target_topic": "dst",
        "registration_target_topic": "dst",
        "source_frame": "src_frame",
        "target_frame": "dst_frame",
        "overlap_ratio": 0.4,
        "initial_transform": np.eye(4).tolist(),
    }
    args = SimpleNamespace(
        voxel_size=0.04,
        max_height=None,
        remove_ground=False,
        remove_walls=False,
        max_samples=1,
        methods=[2, 3, 1, 4],
        compare_methods=True,
        normal_mode="robust",
        max_condition_number=1e6,
        min_fitness=0.0,
    )
    paths = []
    edges, skipped = auto_calib.calibrate_selected_edges(
        [edge],
        {"src": [source], "dst": [target]},
        10,
        args,
        review_dir=tmp_path / "reviews",
        review_paths=paths,
    )
    report = json.loads((tmp_path / paths[0]).read_text())
    assert len(report["methods"]) == 4
    assert report["methods"]["plane_robust"]["reason"] == "comparison failed"
    if gicp_fails:
        assert not edges and skipped[0]["reason"] == "primary_gicp_failed"
        assert report["methods"]["gicp_robust"]["status"] == "no_result"
    else:
        assert not skipped and edges[0]["chosen_method"] == 2
        assert report["methods"]["gicp_robust"]["status"] == "success"
    assert (tmp_path / paths[0]).parent.joinpath("comparison.png").is_file()
