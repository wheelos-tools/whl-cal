#!/usr/bin/env python3
"""Compare LiDAR registration methods on one fixed, synchronized cloud pair."""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import logging
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import scipy
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from lidar2lidar.extrinsic_io import load_extrinsics_file
from lidar2lidar.lidar2lidar import calibrate_lidar_extrinsic

METHODS = {
    "plane_legacy": (1, "legacy"),
    "plane_robust": (1, "robust"),
    "gicp_legacy": (2, "legacy"),
    "gicp_robust": (2, "robust"),
    "point_to_point": (3, "robust"),
}


def _file_metadata(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest()}


def _load_transform(path):
    matrix, *_ = load_extrinsics_file(path)
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{path}: transform must be a finite 4x4 matrix")
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
        or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=0)
    ):
        raise ValueError(f"{path}: transform must be a proper rigid transformation")
    return matrix


def _cloud(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Point arrays must have shape (N, 3).")
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        raise ValueError("Point cloud contains no finite points.")
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    return cloud


def _delta(a, b):
    return {
        "translation_m": float(np.linalg.norm(a[:3, 3] - b[:3, 3])),
        "rotation_deg": float(
            np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())
        ),
    }


def _evaluate(source, target, transform, distance):
    result = o3d.pipelines.registration.evaluate_registration(
        source, target, distance, transform
    )
    count = len(result.correspondence_set)
    return {
        "source_points": len(source.points),
        "target_points": len(target.points),
        "matched": count,
        "fitness": float(result.fitness),
        "inlier_rmse_m": float(result.inlier_rmse) if count else None,
    }


def _stage_collector(initial, stages):
    def collect(index, voxel, distance, source, target, before, result):
        source_points = np.asarray(source.points)
        target_points = np.asarray(target.points)
        aligned = source_points @ before[:3, :3].T + before[:3, 3]
        tree = cKDTree(target_points)
        nearest_distance, indices = tree.query(aligned)
        matched = indices[nearest_distance <= distance]
        neighborhoods = {}
        for label, radius in (("legacy_radius", voxel * 2), ("radius_0_5m", 0.5)):
            if len(matched):
                counts = tree.query_ball_point(
                    target_points[matched], radius, return_length=True
                )
                neighborhoods[label] = {
                    "radius_m": radius,
                    "under_3_fraction": float(np.mean(counts < 3)),
                    "under_5_fraction": float(np.mean(counts < 5)),
                }
            else:
                neighborhoods[label] = {
                    "radius_m": radius,
                    "under_3_fraction": None,
                    "under_5_fraction": None,
                }
        transform = np.asarray(result.transformation).copy()
        count = len(result.correspondence_set)
        stages.append(
            {
                "stage": index,
                "voxel_m": voxel,
                "correspondence_distance_m": distance,
                "source_points": len(source_points),
                "target_points": len(target_points),
                "seed_matches": len(matched),
                "target_neighbors_at_seed": neighborhoods,
                "fitness": float(result.fitness),
                "inlier_rmse_m": float(result.inlier_rmse) if count else None,
                "correspondences": count,
                "before_transform": before.tolist(),
                "transform": transform.tolist(),
                "delta_from_initial": _delta(transform, initial),
            }
        )

    return collect


def _write_cloud(source, target, transform, path):
    source = copy.deepcopy(source)
    target = copy.deepcopy(target)
    source.transform(transform)
    source.paint_uniform_color([0.95, 0.25, 0.12])
    target.paint_uniform_color([0.1, 0.55, 0.95])
    if not o3d.io.write_point_cloud(str(path), source + target):
        raise RuntimeError(f"Could not write {path}")


def _plot(source, target, transforms, path, xy_limit):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = np.asarray(source.points)
    target = np.asarray(target.points)
    transformed = {
        name: source @ transform[:3, :3].T + transform[:3, 3]
        for name, transform in transforms.items()
    }
    all_points = np.concatenate([target, *transformed.values()])
    limits = [
        (float(np.min(all_points[:, axis])), float(np.max(all_points[:, axis])))
        for axis in range(3)
    ]
    if xy_limit is not None:
        limits[0] = limits[1] = (-xy_limit, xy_limit)
    fig, axes = plt.subplots(
        len(transforms), 2, figsize=(12, 4 * len(transforms)), squeeze=False
    )
    for row, (name, points) in enumerate(transformed.items()):
        for col, (a, b, label) in enumerate(((0, 1, "XY"), (0, 2, "XZ"))):
            ax = axes[row, col]
            ax.scatter(target[:, a], target[:, b], s=0.3, c="tab:blue", alpha=0.5)
            ax.scatter(points[:, a], points[:, b], s=0.3, c="tab:orange", alpha=0.5)
            ax.set_title(f"{name} {label}")
            ax.set_xlim(limits[a])
            ax.set_ylim(limits[b])
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.2)
    fig.suptitle("Target blue; transformed source orange. Shared axis limits.")
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-npz", help="NPZ with source and target Nx3 arrays.")
    parser.add_argument("--source-pcd", help="Source cloud PCD/PLY.")
    parser.add_argument("--target-pcd", help="Target cloud PCD/PLY.")
    parser.add_argument(
        "--initial-transform", required=True, help="Source-to-target JSON/YAML."
    )
    parser.add_argument(
        "--reference-transform",
        help="Optional independently verified source-to-target reference JSON/YAML.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--voxel-size", type=float, default=0.12)
    parser.add_argument("--evaluation-voxel", type=float, default=0.15)
    parser.add_argument("--evaluation-distance", type=float, default=0.35)
    parser.add_argument(
        "--plot-xy-limit",
        type=float,
        help="Crop plots to +/- this distance in X and Y (PLY remains uncropped).",
    )
    parser.add_argument(
        "--methods", nargs="+", choices=list(METHODS), default=list(METHODS)
    )
    args = parser.parse_args(argv)
    if bool(args.pair_npz) == bool(args.source_pcd or args.target_pcd):
        parser.error("Provide --pair-npz OR both --source-pcd and --target-pcd.")
    if not args.pair_npz and not (args.source_pcd and args.target_pcd):
        parser.error("Both --source-pcd and --target-pcd are required.")
    distances = [args.voxel_size, args.evaluation_voxel, args.evaluation_distance]
    if args.plot_xy_limit is not None:
        distances.append(args.plot_xy_limit)
    if not np.isfinite(distances).all() or min(distances) <= 0:
        parser.error("Voxel sizes and evaluation distance must be positive.")
    if len(set(args.methods)) != len(args.methods):
        parser.error("Each method may only be specified once.")
    if args.pair_npz:
        with np.load(args.pair_npz, allow_pickle=False) as data:
            source, target = _cloud(data["source"]), _cloud(data["target"])
    else:
        source = _cloud(np.asarray(o3d.io.read_point_cloud(args.source_pcd).points))
        target = _cloud(np.asarray(o3d.io.read_point_cloud(args.target_pcd).points))
    try:
        initial = _load_transform(args.initial_transform)
        reference = (
            _load_transform(args.reference_transform)
            if args.reference_transform
            else None
        )
    except ValueError as exc:
        parser.error(str(exc))

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "comparison.json").exists():
        parser.error(
            "Output already contains comparison.json; choose a fresh directory."
        )
    params = {
        "voxel_size": args.voxel_size,
        "remove_ground": False,
        "remove_walls": False,
    }
    source_eval = source.voxel_down_sample(args.evaluation_voxel)
    target_eval = target.voxel_down_sample(args.evaluation_voxel)
    results = {
        "source": args.pair_npz or args.source_pcd,
        "target": args.pair_npz or args.target_pcd,
        "initial_transform_file": args.initial_transform,
        "convention": "p_target = T_target_source @ p_source",
        "initial_transform": initial.tolist(),
        "parameters": vars(args),
        "versions": {
            "open3d": o3d.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "input_files": [
            _file_metadata(path)
            for path in (
                [args.pair_npz] if args.pair_npz else [args.source_pcd, args.target_pcd]
            )
            + [args.initial_transform]
            + ([args.reference_transform] if args.reference_transform else [])
        ],
        "source_files": [
            _file_metadata(inspect.getfile(calibrate_lidar_extrinsic)),
            _file_metadata(__file__),
        ],
        "limitations": [
            "Diagnostics are review-only; initial transform is not ground truth.",
            "Input synchronization, motion and deskew are not checked.",
            "Neighborhood probes include the query point and are not GICP covariances.",
        ],
        "initial_evaluation": _evaluate(
            source_eval, target_eval, initial, args.evaluation_distance
        ),
        "methods": {},
    }
    if reference is not None:
        results["reference_transform"] = reference.tolist()
        results["initial_error_to_reference"] = _delta(initial, reference)
    transforms = {"initial": initial}
    cache = {}
    for name in args.methods:
        method, normal_mode = METHODS[name]
        stages = []
        start = time.monotonic()
        try:
            transform, _, result = calibrate_lidar_extrinsic(
                source,
                target,
                preprocessing_params=params,
                method=method,
                initial_transform=initial,
                preprocessing_cache=cache,
                normal_mode=normal_mode,
                stage_callback=_stage_collector(initial, stages),
            )
            status = "success"
            reason = None
            if transform is None or result is None or not np.isfinite(transform).all():
                status, reason = "no_result", "invalid_or_missing_transform"
            elif len(result.correspondence_set) == 0:
                status, reason = "no_result", "no_final_correspondences"
            record = {"status": status, "reason": reason, "stages": stages}
            if status == "success":
                transforms[name] = np.asarray(transform).copy()
                record.update(
                    transform=transform.tolist(),
                    delta_from_initial=_delta(transform, initial),
                    evaluation=_evaluate(
                        source_eval, target_eval, transform, args.evaluation_distance
                    ),
                )
                if reference is not None:
                    record["error_to_reference"] = _delta(transform, reference)
        except Exception as exc:
            record = {"status": "no_result", "reason": repr(exc), "stages": stages}
        record["method"] = method
        record["normal_mode"] = normal_mode
        record["seconds_including_diagnostics"] = time.monotonic() - start
        results["methods"][name] = record
    (output / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    for name, transform in transforms.items():
        _write_cloud(source_eval, target_eval, transform, output / f"{name}.ply")
    _plot(
        source_eval,
        target_eval,
        transforms,
        output / "comparison.png",
        args.plot_xy_limit,
    )
    print(f"Diagnostics written to {output}")
    return (
        0 if any(x["status"] == "success" for x in results["methods"].values()) else 1
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    raise SystemExit(main())
