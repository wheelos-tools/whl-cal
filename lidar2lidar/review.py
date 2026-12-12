"""Reusable, solver-independent LiDAR pair review artifacts."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

METHOD_NAMES = {1: "plane", 2: "gicp", 3: "point_to_point", 4: "semantic_xyz"}


def method_name(method: int, normal_mode: str) -> str:
    name = METHOD_NAMES[method]
    return f"{name}_{normal_mode}" if method in (1, 2) else name


def finite_cloud(points) -> o3d.geometry.PointCloud:
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    return cloud


def transform_delta(a, b) -> dict:
    return {
        "translation_m": float(np.linalg.norm(a[:3, 3] - b[:3, 3])),
        "rotation_deg": float(
            np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())
        ),
    }


def evaluate(source, target, transform, distance) -> dict:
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


def result_record(method, normal_mode, transform, result, reason=None) -> dict:
    record = {"method": method, "normal_mode": normal_mode}
    if transform is None or result is None or not np.isfinite(transform).all():
        record.update(status="no_result", reason=reason or "invalid_or_missing_result")
    elif len(result.correspondence_set) == 0:
        record.update(status="no_result", reason="no_final_correspondences")
    else:
        record.update(
            status="success", reason=None, transform=np.asarray(transform).tolist()
        )
    return record


def stage_collector(initial, stages):
    def collect_stage(index, voxel, distance, source, target, before, result):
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
        stage = {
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
        }
        if initial is not None:
            stage["delta_from_initial"] = transform_delta(transform, initial)
        stages.append(stage)

    def collect(index, voxel, distance, source, target, before, result):
        try:
            collect_stage(index, voxel, distance, source, target, before, result)
        except Exception as exc:
            logging.exception("Could not collect registration stage diagnostics")
            stages.append(
                {"stage": index, "status": "diagnostic_error", "reason": str(exc)}
            )

    return collect


def write_cloud(source, target, transform, path):
    source = copy.deepcopy(source)
    target = copy.deepcopy(target)
    source.transform(transform)
    source.paint_uniform_color([0.95, 0.25, 0.12])
    target.paint_uniform_color([0.1, 0.55, 0.95])
    if not o3d.io.write_point_cloud(str(path), source + target):
        raise RuntimeError(f"Could not write {path}")


def plot_overlays(
    source,
    target,
    transforms,
    path,
    xy_limit=None,
    *,
    primary_name: str | None = None,
    roi_half_width_m: float = 4.5,
):
    from lidar2lidar.bev_diagnostics import render_pair_bev_comparison

    source_pts = np.asarray(source.points)
    target_pts = np.asarray(target.points)
    render_pair_bev_comparison(
        source_pts,
        target_pts,
        transforms,
        path,
        xy_limit=xy_limit,
        primary_name=primary_name,
        roi_half_width_m=roi_half_width_m,
    )


def write_pair_review(
    output_dir,
    source,
    target,
    initial,
    records,
    params,
    metadata,
    *,
    evaluation_voxel=0.15,
    evaluation_distance=0.35,
    plot_xy_limit=None,
):
    """Persist the actual solver outputs and source pair for later review."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    pair_path = output / "pair.npz"
    np.savez_compressed(
        pair_path, source=np.asarray(source.points), target=np.asarray(target.points)
    )
    source_eval = finite_cloud(source.points).voxel_down_sample(evaluation_voxel)
    target_eval = finite_cloud(target.points).voxel_down_sample(evaluation_voxel)
    if not source_eval.has_points() or not target_eval.has_points():
        raise ValueError("Cannot review an empty point cloud")
    initial = np.asarray(initial, dtype=float) if initial is not None else None
    transforms = {"initial": initial} if initial is not None else {}
    methods = {}
    for name, record in records.items():
        record = dict(record)
        if record["status"] == "success":
            transform = np.asarray(record["transform"], dtype=float)
            if initial is not None:
                record["delta_from_initial"] = transform_delta(transform, initial)
            record["evaluation"] = evaluate(
                source_eval, target_eval, transform, evaluation_distance
            )
            transforms[name] = transform
        methods[name] = record
    report = {
        "schema_version": 1,
        "source": str(pair_path),
        "target": str(pair_path),
        "pair_file": "pair.npz",
        "initial_transform": initial.tolist() if initial is not None else None,
        "convention": "p_target = T_target_source @ p_source",
        "parameters": {
            **params,
            "evaluation_voxel": evaluation_voxel,
            "evaluation_distance": evaluation_distance,
        },
        "metadata": metadata,
        "initial_evaluation": (
            evaluate(source_eval, target_eval, initial, evaluation_distance)
            if initial is not None
            else None
        ),
        "methods": methods,
        "limitations": [
            "Review only; finite solver result and fitness are not accuracy.",
            "Scene synchronization and motion require separate validation.",
        ],
    }
    report["ply_errors"] = {}
    for name, transform in transforms.items():
        try:
            write_cloud(source_eval, target_eval, transform, output / f"{name}.ply")
        except Exception as exc:
            logging.exception("PLY review unavailable for %s", name)
            report["ply_errors"][name] = str(exc)
    if transforms:
        try:
            plot_voxel = min(float(evaluation_voxel), 0.06)
            source_plot = finite_cloud(source.points).voxel_down_sample(plot_voxel)
            target_plot = finite_cloud(target.points).voxel_down_sample(plot_voxel)
            plot_overlays(
                source_plot if source_plot.has_points() else source_eval,
                target_plot if target_plot.has_points() else target_eval,
                transforms,
                output / "comparison.png",
                plot_xy_limit,
            )
            report["visualization"] = {"status": "available", "file": "comparison.png"}
        except Exception as exc:
            logging.warning("PNG review unavailable: %s", exc)
            report["visualization"] = {"status": "unavailable", "reason": str(exc)}
    else:
        report["visualization"] = {"status": "unavailable", "reason": "no_transform"}
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    return output / "comparison.json"
