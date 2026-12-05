import json

import numpy as np
import open3d as o3d

from tools.lidar2lidar.compare_registration import _cloud, _evaluate, main
from tools.lidar2lidar.summarize_registration import summarize


def test_comparison_replays_one_pair(tmp_path):
    rng = np.random.default_rng(42)
    points = rng.uniform(-2.0, 2.0, (500, 3))
    pair = tmp_path / "pair.npz"
    np.savez(pair, source=points, target=points + [0.08, -0.02, 0.01])
    initial = tmp_path / "initial.json"
    initial.write_text(json.dumps({"extrinsic_matrix": np.eye(4).tolist()}))
    reference = np.eye(4)
    reference[:3, 3] = [0.08, -0.02, 0.01]
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(json.dumps({"extrinsic_matrix": reference.tolist()}))
    output = tmp_path / "comparison"
    status = main(
        [
            "--pair-npz",
            str(pair),
            "--initial-transform",
            str(initial),
            "--reference-transform",
            str(reference_path),
            "--output-dir",
            str(output),
            "--methods",
            "gicp_robust",
            "point_to_point",
        ]
    )
    assert status == 0
    data = json.loads((output / "comparison.json").read_text())
    assert len(data["input_files"]) == 3
    assert all(len(entry["sha256"]) == 64 for entry in data["input_files"])
    assert set(data["methods"]) == {"gicp_robust", "point_to_point"}
    for record in data["methods"].values():
        assert record["status"] == "success"
        assert len(record["stages"]) == 3
        assert record["evaluation"]["matched"] > 0
        assert record["error_to_reference"]["translation_m"] < 0.01
        np.testing.assert_allclose(
            np.asarray(record["transform"])[:3, 3], [0.08, -0.02, 0.01], atol=0.01
        )
    assert (output / "comparison.png").is_file()
    assert (output / "initial.ply").is_file()
    assert (output / "gicp_robust.ply").is_file()


def test_evaluation_without_correspondences_has_no_rmse():
    source = _cloud([[0.0, 0.0, 0.0]])
    target = _cloud([[10.0, 0.0, 0.0]])
    result = _evaluate(source, target, np.eye(4), 0.1)
    assert result["matched"] == 0
    assert result["inlier_rmse_m"] is None


def test_comparison_preserves_no_correspondence_failure(tmp_path):
    pair = tmp_path / "pair.npz"
    rng = np.random.default_rng(42)
    points = rng.normal(size=(100, 3))
    np.savez(pair, source=points, target=points + [100.0, 0.0, 0.0])
    initial = tmp_path / "initial.json"
    initial.write_text(json.dumps({"extrinsic_matrix": np.eye(4).tolist()}))
    output = tmp_path / "failure"
    status = main(
        [
            "--pair-npz",
            str(pair),
            "--initial-transform",
            str(initial),
            "--output-dir",
            str(output),
            "--methods",
            "point_to_point",
        ]
    )
    record = json.loads((output / "comparison.json").read_text())["methods"][
        "point_to_point"
    ]
    assert status == 1
    assert record["reason"] == "no_final_correspondences"
    assert record["stages"][0]["inlier_rmse_m"] is None
    assert not (output / "point_to_point.ply").exists()


def test_default_refinement_uses_robust_gicp(monkeypatch):
    from lidar2lidar import lidar2lidar as registration

    source = _cloud(np.random.default_rng(1).normal(size=(30, 3)))
    source.normals = o3d.utility.Vector3dVector(np.ones((30, 3)))
    calls = []

    def fake_icp(src, tgt, transform, distance, iterations, method):
        calls.append((method, src.has_normals(), tgt.has_normals()))
        return type(
            "Result",
            (),
            {"transformation": transform, "fitness": 1.0, "inlier_rmse": 0.0},
        )()

    monkeypatch.setattr(
        registration,
        "_preprocess_point_cloud_cached",
        lambda cloud, params, cache: cloud,
    )
    monkeypatch.setattr(registration, "perform_icp_registration", fake_icp)
    registration.calibrate_lidar_extrinsic(source, source, initial_transform=np.eye(4))
    assert calls == [(2, False, False)] * 3


def test_summary_keeps_failures_and_scores_fixed_holdout(tmp_path):
    pair = tmp_path / "holdout.npz"
    np.savez(pair, source=np.zeros((1, 3)), target=np.zeros((1, 3)))
    params = {"voxel_size": 0.12, "evaluation_voxel": 0.15, "evaluation_distance": 0.35}
    runs = []
    for i in range(2):
        transform = np.eye(4)
        transform[0, 3] = i * 0.1
        initial = np.eye(4)
        initial[1, 3] = i * 0.02
        run = {
            "initial_transform": initial.tolist(),
            "parameters": params,
            "methods": {
                "gicp_robust": {"status": "success", "transform": transform.tolist()},
                "plane_robust": {"status": "no_result", "reason": "no_correspondences"},
            },
        }
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps(run))
        runs.append(path)
    summary = summarize(runs, pair)
    gicp = summary["methods"]["gicp_robust"]
    assert np.isclose(gicp["max_translation_m"], 0.1)
    assert len(summary["methods"]["plane_robust"]["missing_or_failed_runs"]) == 2
    assert gicp["estimates"][0]["fixed_holdout_evaluation"]["matched"] == 1
    assert summary["warnings"]
