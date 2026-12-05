from unittest.mock import patch

import numpy as np
import open3d as o3d
import pytest

from lidar2lidar.lidar2lidar import (
    calibrate_lidar_extrinsic,
    perform_multistage_refinement,
)


def sparse_wall():
    cloud = o3d.geometry.PointCloud()
    y, z = np.meshgrid(np.arange(6) * 0.2, np.arange(6) * 0.2)
    cloud.points = o3d.utility.Vector3dVector(
        np.column_stack((np.zeros(y.size), y.ravel(), z.ravel()))
    )
    cloud.normals = o3d.utility.Vector3dVector(
        np.tile([0.0, 0.0, 1.0], (len(cloud.points), 1))
    )
    return cloud


@pytest.mark.parametrize("method,mode", [(1, "robust"), (2, "robust"), (3, "robust")])
def test_robust_refinement_preserves_cached_clouds(method, mode):
    source, target = sparse_wall(), sparse_wall()
    for cloud in (source, target):
        cloud.covariances = o3d.utility.Matrix3dVector(
            np.tile(np.eye(3), (len(cloud.points), 1, 1))
        )
    original_normals = np.asarray(target.normals).copy()
    calls = []

    def register(src, tgt, transform, distance, iterations, chosen_method):
        calls.append((src, tgt))
        return type("Result", (), {"transformation": transform.copy()})()

    with patch(
        "lidar2lidar.lidar2lidar._preprocess_point_cloud_cached",
        side_effect=lambda cloud, params, cache: cloud,
    ), patch("lidar2lidar.lidar2lidar.perform_icp_registration", side_effect=register):
        perform_multistage_refinement(
            source, target, np.eye(4), {"voxel_size": 0.04}, method, {}, mode
        )

    np.testing.assert_array_equal(np.asarray(target.normals), original_normals)
    assert source.has_normals() and target.has_normals()
    assert source.has_covariances() and target.has_covariances()
    assert len(calls) == 3
    for src, tgt in calls:
        if method == 1:
            assert src is source and tgt is not target
            assert np.median(np.abs(np.asarray(tgt.normals)[:, 0])) > 0.99
        elif method == 2:
            assert src is not source and tgt is not target
            assert not src.has_normals() and not tgt.has_normals()
            assert not src.has_covariances() and not tgt.has_covariances()
        else:
            assert src is source and tgt is target


def test_invalid_normal_mode_is_rejected():
    with pytest.raises(ValueError, match="normal mode"):
        calibrate_lidar_extrinsic(sparse_wall(), sparse_wall(), normal_mode="typo")


def test_legacy_refinement_passes_existing_normals():
    source, target = sparse_wall(), sparse_wall()
    with patch(
        "lidar2lidar.lidar2lidar._preprocess_point_cloud_cached",
        side_effect=lambda cloud, params, cache: cloud,
    ), patch("lidar2lidar.lidar2lidar.perform_icp_registration") as register:
        register.return_value.transformation = np.eye(4)
        perform_multistage_refinement(
            source, target, np.eye(4), {"voxel_size": 0.04}, 2, normal_mode="legacy"
        )
    for call in register.call_args_list:
        assert call.args[0] is source and call.args[1] is target
