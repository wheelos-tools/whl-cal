#!/usr/bin/env python3

# Copyright 2026 The WheelOS Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Created Date: 2026-02-09
# Author: daohu527

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import open3d as o3d
import yaml

try:
    from lidar2lidar import lidar2lidar as lc
    from lidar2lidar.extrinsic_io import build_extrinsics_payload, load_extrinsics_file
    from lidar2lidar.review import (
        method_name,
        result_record,
        stage_collector,
        write_pair_review,
    )
except ImportError:
    from extrinsic_io import build_extrinsics_payload, load_extrinsics_file
    from review import method_name, result_record, stage_collector, write_pair_review

    import lidar2lidar as lc

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def load_point_clouds(
    source_path: str, target_path: str
) -> tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud]:
    """Load point clouds from specified file paths.

    Args:
        source_path (str): Path to the source point cloud file.
        target_path (str): Path to the target point cloud file.

    Returns:
        tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud]:
            Loaded source and target point clouds.

    Raises:
        SystemExit: If either point cloud cannot be loaded or is empty.
    """
    logging.info("Loading point cloud files: %s and %s", source_path, target_path)
    source_cloud = o3d.io.read_point_cloud(source_path)
    target_cloud = o3d.io.read_point_cloud(target_path)

    if not source_cloud.has_points() or not target_cloud.has_points():
        logging.error("Failed to load point cloud files or point clouds are empty.")
        sys.exit(1)

    return source_cloud, target_cloud


def format_matrix_for_logging(matrix: np.ndarray) -> str:
    """Format a 4x4 transformation matrix as a NumPy-style string.

    Args:
        matrix (np.ndarray): Transformation matrix.

    Returns:
        str: Formatted matrix string.
    """
    return np.array2string(matrix, precision=6, suppress_small=True)


def detect_transform_format(path: str) -> str:
    """Detect transform serialization format from the file extension."""
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix in {".yaml", ".yml"}:
        return "yaml"

    logging.error(
        "Unsupported transform file format for %s. Use .json, .yaml, or .yml.", path
    )
    sys.exit(1)


def load_initial_transform(path: str) -> np.ndarray:
    """Load a 4x4 transform matrix from a JSON or YAML file.

    YAML inputs may use either the legacy compact transform form or the
    standardized extrinsics schema under `lidar2lidar/conf/`.
    """
    try:
        transform, _, _, _, _ = load_extrinsics_file(path)
    except Exception as exc:
        logging.error("Failed to load initial transform from %s: %s", path, exc)
        sys.exit(1)

    if transform.shape != (4, 4):
        logging.error("Initial transform must be a 4x4 matrix, got %s", transform.shape)
        sys.exit(1)
    if not np.isfinite(transform).all():
        logging.error("Initial transform contains non-finite values.")
        sys.exit(1)
    return transform


def build_yaml_result_payload(
    transformation: np.ndarray,
    fitness: float,
    inlier_rmse: float,
    source_frame: str,
    target_frame: str,
) -> dict:
    """Build a YAML payload using the standardized extrinsics schema."""
    return build_extrinsics_payload(
        parent_frame=target_frame,
        child_frame=source_frame,
        matrix=transformation,
        metrics={
            "fitness": float(fitness),
            "inlier_rmse": float(inlier_rmse),
        },
    )


def save_transform_result(
    path: str,
    transformation: np.ndarray,
    fitness: float,
    inlier_rmse: float,
    source_frame: str,
    target_frame: str,
) -> None:
    """Save calibration results to JSON or YAML based on file extension."""
    transform_format = detect_transform_format(path)

    if transform_format == "json":
        payload = {
            "extrinsic_matrix": transformation.tolist(),
            "fitness": float(fitness),
            "inlier_rmse": float(inlier_rmse),
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=4)
        return

    payload = build_yaml_result_payload(
        transformation,
        fitness,
        inlier_rmse,
        source_frame=source_frame,
        target_frame=target_frame,
    )
    with open(path, "w", encoding="utf-8") as file:
        yaml.safe_dump(payload, file, sort_keys=False)


def save_registered_point_cloud(
    source_cloud: o3d.geometry.PointCloud,
    target_cloud: o3d.geometry.PointCloud,
    transformation: np.ndarray,
    output_path: str,
) -> None:
    """Save merged point cloud after applying the final transform to source."""
    transformed_source = copy.deepcopy(source_cloud)
    transformed_source.transform(transformation)
    merged_cloud = transformed_source + target_cloud
    if not o3d.io.write_point_cloud(output_path, merged_cloud):
        logging.error("Failed to save merged point cloud to %s", output_path)
        sys.exit(1)
    logging.info("Merged registered point cloud saved to %s", output_path)


def main() -> None:
    """Command-line tool for LiDAR-to-LiDAR extrinsic calibration."""
    parser = argparse.ArgumentParser(
        description="LiDAR to LiDAR Extrinsic Calibration Tool."
    )
    parser.add_argument(
        "--source-pcd",
        type=str,
        required=True,
        help="Path to the source LiDAR point cloud file (e.g., lidar1.pcd).",
    )
    parser.add_argument(
        "--target-pcd",
        type=str,
        required=True,
        help="Path to the target LiDAR point cloud file (e.g., lidar2.pcd).",
    )
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--output-transform",
        dest="output_transform",
        type=str,
        default=None,
        help="Path to save the final extrinsic result (.json or .yaml).",
    )
    output_group.add_argument(
        "--output-json",
        dest="output_transform",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    output_group.add_argument(
        "--output-yaml",
        dest="output_transform",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--output-pcd",
        type=str,
        default=None,
        help="Optional path to save merged point cloud.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for result and BEV review outputs.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Open interactive Open3D window after registration.",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.16,
        help="Base voxel size in meters (default: 0.16).",
    )
    parser.add_argument(
        "--coarse-mode",
        choices=["auto", "bev", "fpfh"],
        default="auto",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--auto-coarse-fallback",
        action="store_true",
        help="Recover from weak initial transform using bounded 4-DoF BEV alignment.",
    )
    parser.add_argument(
        "--max-height",
        type=float,
        default=None,
        help=argparse.SUPPRESS,
    )
    method_group = parser.add_mutually_exclusive_group()
    method_group.add_argument(
        "--compare-methods",
        action="store_true",
        help="Compare GICP, P2P, point-to-plane and semantic L2L; output GICP.",
    )
    method_group.add_argument(
        "--method",
        type=int,
        choices=[1, 2, 3, 4],
        default=2,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--normal-mode",
        choices=["legacy", "robust"],
        default="robust",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--remove-ground", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--remove-walls", action="store_true", help=argparse.SUPPRESS)
    initial_group = parser.add_mutually_exclusive_group()
    initial_group.add_argument(
        "--initial-transform",
        dest="initial_transform_path",
        type=str,
        default=None,
        help="Initial source-to-target transform (.yaml/.json); auto BEV if omitted.",
    )
    initial_group.add_argument(
        "--initial-transform-json",
        dest="initial_transform_path",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    initial_group.add_argument(
        "--initial-transform-yaml",
        dest="initial_transform_path",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    if args.output_transform is None:
        args.output_transform = str(
            (output_dir or Path(".")) / "calibration_result.json"
        )
    if args.output_pcd is None:
        args.output_pcd = str((output_dir or Path(".")) / "registered_merged.pcd")

    # Load point clouds
    source_cloud, target_cloud = load_point_clouds(args.source_pcd, args.target_pcd)
    initial_transform = (
        load_initial_transform(args.initial_transform_path)
        if args.initial_transform_path is not None
        else None
    )

    # Modify the original parameters
    preprocessing_params = {
        "voxel_size": args.voxel_size,
        "nb_neighbors": 20,
        "std_ratio": 2.0,
        "plane_dist_thresh": 0.05,
        "height_range": args.max_height,
        "remove_ground": args.remove_ground,
        "remove_walls": args.remove_walls,
    }

    # Load the method
    method = args.method

    # Perform calibration
    logging.info("--- Starting LiDAR extrinsic calibration ---")
    stages = []
    primary_error = None
    try:
        final_extrinsic_transform, coarse_transform, reg_result = (
            lc.calibrate_lidar_extrinsic(
                source_cloud,
                target_cloud,
                args.visualize,
                preprocessing_params,
                method,
                initial_transform,
                normal_mode=args.normal_mode,
                stage_callback=stage_collector(initial_transform, stages),
                coarse_mode=args.coarse_mode,
                auto_coarse_fallback=args.auto_coarse_fallback,
            )
        )
    except Exception as exc:
        logging.exception("Primary registration failed")
        primary_error = str(exc)
        final_extrinsic_transform, coarse_transform, reg_result = (
            None,
            initial_transform,
            None,
        )

    records = {
        method_name(method, args.normal_mode): result_record(
            method,
            args.normal_mode,
            final_extrinsic_transform,
            reg_result,
            primary_error,
        )
    }
    records[method_name(method, args.normal_mode)]["stages"] = stages
    if args.compare_methods:
        if coarse_transform is None:
            for other in (3, 1, 4):
                records[method_name(other, args.normal_mode)] = result_record(
                    other, args.normal_mode, None, None, "no_common_initial_transform"
                )
        else:
            for other in (3, 1, 4):
                stages = []
                try:
                    transform, _, result = lc.calibrate_lidar_extrinsic(
                        source_cloud,
                        target_cloud,
                        False,
                        preprocessing_params,
                        other,
                        coarse_transform,
                        normal_mode=args.normal_mode,
                        stage_callback=stage_collector(coarse_transform, stages),
                    )
                    records[method_name(other, args.normal_mode)] = result_record(
                        other, args.normal_mode, transform, result
                    )
                except Exception as exc:
                    logging.exception("Comparison method %d failed", other)
                    records[method_name(other, args.normal_mode)] = result_record(
                        other, args.normal_mode, None, None, str(exc)
                    )
                records[method_name(other, args.normal_mode)]["stages"] = stages
    review_root = (output_dir or Path("outputs/lidar2lidar/pair_runs")) / "diagnostics"
    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"
    try:
        review_path = write_pair_review(
            review_root / run_id,
            source_cloud,
            target_cloud,
            coarse_transform,
            records,
            preprocessing_params,
            {
                "source_pcd": args.source_pcd,
                "target_pcd": args.target_pcd,
                "initial_source": args.initial_transform_path or "fpfh_ransac",
            },
        )
        logging.info("Reusable pair review: %s", review_path)
    except Exception:
        logging.exception("Could not save reusable pair review")

    if records[method_name(method, args.normal_mode)]["status"] != "success":
        logging.error("Calibration failed.")
        sys.exit(1)

    # Print results
    logging.info("\n--- Final calibration result ---")
    logging.info(
        "Computed final extrinsic matrix:\n%s",
        format_matrix_for_logging(final_extrinsic_transform),
    )
    logging.info("Fitness: %.6f", reg_result.fitness)
    logging.info("Inlier RMSE: %.6f", reg_result.inlier_rmse)

    # Save result to JSON or YAML
    save_transform_result(
        args.output_transform,
        final_extrinsic_transform,
        reg_result.fitness,
        reg_result.inlier_rmse,
        source_frame=Path(args.source_pcd).stem,
        target_frame=Path(args.target_pcd).stem,
    )

    logging.info("Final extrinsic matrix saved to %s", args.output_transform)

    if not args.visualize:
        save_registered_point_cloud(
            source_cloud,
            target_cloud,
            final_extrinsic_transform,
            args.output_pcd,
        )


if __name__ == "__main__":
    main()
