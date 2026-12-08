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

"""Fast 4-DoF oriented BEV FFT coarse alignment for partial-overlap LiDAR pairs."""

from __future__ import annotations

import math

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as R

from lidar2lidar.semantic_registration import _fit_dominant_ground


def _level_from_ground(
    src_pts: np.ndarray,
    tgt_pts: np.ndarray,
    base_transform: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    R0 = base_transform[:3, :3].copy()
    t0 = base_transform[:3, 3].copy()
    g_src_mask, n_src = _fit_dominant_ground(src_pts)
    g_tgt_mask, n_tgt = _fit_dominant_ground(tgt_pts)
    if np.sum(g_src_mask) >= 30 and np.sum(g_tgt_mask) >= 30:
        n_src_rot = R0 @ n_src
        n_src_rot /= max(1e-9, float(np.linalg.norm(n_src_rot)))
        n_tgt_unit = n_tgt / max(1e-9, float(np.linalg.norm(n_tgt)))
        v = np.cross(n_src_rot, n_tgt_unit)
        s = float(np.linalg.norm(v))
        c = float(np.clip(n_src_rot @ n_tgt_unit, -1.0, 1.0))
        if s > 1e-6:
            vx, vy, vz = v / s
            K = np.array(
                [[0.0, -vz, vy], [vz, 0.0, -vx], [-vy, vx, 0.0]],
                dtype=np.float64,
            )
            R0 = (np.eye(3) + s * K + (1.0 - c) * (K @ K)) @ R0
        z_src = float(np.median((src_pts[g_src_mask] @ R0.T + t0)[:, 2]))
        z_tgt = float(np.median(tgt_pts[g_tgt_mask][:, 2]))
        t0[2] += z_tgt - z_src
    return R0, t0, g_src_mask, g_tgt_mask


def _prepare_nonground_normals(
    pts: np.ndarray,
    ground_mask: np.ndarray,
    *,
    min_range_m: float = 2.0,
    max_range_m: float = 48.0,
    voxel_m: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    ng = pts[~ground_mask] if len(ground_mask) == len(pts) else pts
    if len(ng) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    r = np.linalg.norm(ng[:, :2], axis=1)
    ng = ng[(r >= min_range_m) & (r <= max_range_m)]
    if len(ng) < 10:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ng)).voxel_down_sample(
        voxel_m
    )
    if len(cloud.points) < 10:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    cloud.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=max(voxel_m * 2.5, 1.0), max_nn=20)
    )
    points = np.asarray(cloud.points, dtype=np.float64)
    normals = np.asarray(cloud.normals, dtype=np.float64)
    normals[np.sum(points * normals, axis=1) > 0.0] *= -1.0
    return points, normals


def _rasterize_5ch(
    pts: np.ndarray,
    normals: np.ndarray,
    *,
    grid_n: int,
    fft_n: int,
    cell_m: float,
    half_extent_m: float,
) -> np.ndarray:
    grid = np.zeros((5, fft_n, fft_n), dtype=np.float64)
    ix = np.floor((pts[:, 0] + half_extent_m) / cell_m).astype(int)
    iy = np.floor((pts[:, 1] + half_extent_m) / cell_m).astype(int)
    ok = (ix >= 0) & (ix < grid_n) & (iy >= 0) & (iy < grid_n)
    if not np.any(ok):
        return grid
    ix, iy = ix[ok], iy[ok]
    n2 = normals[ok, :2]
    nz = np.abs(normals[ok, 2])
    facade = nz < 0.5
    if np.any(facade):
        ixf, iyf, nf = ix[facade], iy[facade], n2[facade]
        domx = np.abs(nf[:, 0]) >= np.abs(nf[:, 1])
        ch = np.where(
            domx,
            np.where(nf[:, 0] >= 0.0, 0, 1),
            np.where(nf[:, 1] >= 0.0, 2, 3),
        )
        np.add.at(grid, (ch, ixf, iyf), 1.5)
        np.clip(grid[:4], 0.0, 3.0, out=grid[:4])
    np.add.at(grid, (4, ix, iy), 1.0)
    np.clip(grid[4], 0.0, 2.0, out=grid[4])
    return grid


def _bev_candidates(
    src_pts: np.ndarray,
    tgt_pts: np.ndarray,
    base_transform: np.ndarray,
    *,
    yaw_range_deg: float,
    yaw_step_deg: float,
    max_shift_m: float,
    shift_origin_at_sensor: bool,
    cell_m: float,
    half_extent_m: float,
    topk: int,
) -> tuple[list[tuple[float, float, np.ndarray]], np.ndarray, np.ndarray]:
    R0, t0, g_src_mask, g_tgt_mask = _level_from_ground(
        src_pts, tgt_pts, base_transform
    )
    ps, ns = _prepare_nonground_normals(src_pts, g_src_mask)
    pt, nt = _prepare_nonground_normals(tgt_pts, g_tgt_mask)
    if len(ps) < 15 or len(pt) < 15:
        return [], ps, pt

    ps0 = ps @ R0.T + t0
    ns0 = ns @ R0.T
    pivot_xy = (
        np.zeros(2, dtype=np.float64)
        if shift_origin_at_sensor
        else np.mean(ps0[:, :2], axis=0)
    )

    grid_n = int(round((2.0 * half_extent_m) / cell_m))
    fft_n = 1 << (grid_n * 2 - 1).bit_length()
    fft_tgt = np.fft.rfft2(
        _rasterize_5ch(
            pt,
            nt,
            grid_n=grid_n,
            fft_n=fft_n,
            cell_m=cell_m,
            half_extent_m=half_extent_m,
        ),
        axes=(-2, -1),
    )

    idx1 = np.arange(fft_n)
    sidx = np.where(idx1 <= fft_n // 2, idx1, idx1 - fft_n)
    if shift_origin_at_sensor:
        sx_g, sy_g = np.meshgrid(sidx * cell_m, sidx * cell_m, indexing="ij")
        mask2d = (sx_g**2 + sy_g**2) <= max_shift_m**2
    else:
        max_cells = int(round(max_shift_m / cell_m))
        valid = np.abs(sidx) <= max_cells
        mask2d = np.outer(valid, valid)

    if yaw_range_deg >= 180.0:
        yaw_grid = np.arange(-180.0, 180.0, yaw_step_deg)
    else:
        yaw_grid = np.arange(-yaw_range_deg, yaw_range_deg + 1e-6, yaw_step_deg)

    p3 = np.array([pivot_xy[0], pivot_xy[1], 0.0], dtype=np.float64)
    raw: list[tuple[float, float, np.ndarray]] = []
    for dyaw in yaw_grid:
        rad = math.radians(float(dyaw))
        cy, sy = math.cos(rad), math.sin(rad)
        rot2 = np.array([[cy, -sy], [sy, cy]], dtype=np.float64)
        pxy = (ps0[:, :2] - pivot_xy) @ rot2.T + pivot_xy
        nxy = ns0[:, :2] @ rot2.T
        p_try = np.column_stack([pxy, ps0[:, 2]])
        n_try = np.column_stack([nxy, ns0[:, 2]])
        fft_src = np.fft.rfft2(
            _rasterize_5ch(
                p_try,
                n_try,
                grid_n=grid_n,
                fft_n=fft_n,
                cell_m=cell_m,
                half_extent_m=half_extent_m,
            ),
            axes=(-2, -1),
        )
        corr = np.sum(
            np.fft.irfft2(fft_tgt * np.conj(fft_src), s=(fft_n, fft_n), axes=(-2, -1)),
            axis=0,
        )
        corr = np.where(mask2d, corr, -1.0)
        flat_idx = int(np.argmax(corr))
        px, py = divmod(flat_idx, fft_n)
        sx = px if px <= fft_n // 2 else px - fft_n
        sy = py if py <= fft_n // 2 else py - fft_n
        Rz = R.from_euler("z", float(dyaw), degrees=True).as_matrix()
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rz @ R0
        T[:3, 3] = Rz @ (t0 - p3) + p3 + np.array([sx * cell_m, sy * cell_m, 0.0])
        raw.append((float(corr[px, py]), float(dyaw), T))

    raw.sort(key=lambda item: -item[0])
    picked: list[tuple[float, float, np.ndarray]] = []
    for score, dyaw, T in raw:
        if all(abs((dyaw - p[1] + 180.0) % 360.0 - 180.0) > 12.0 for p in picked):
            picked.append((score, dyaw, T))
            if len(picked) >= topk:
                break
    return picked, ps, pt


def coarse_align_bev_pair(
    source_cloud: o3d.geometry.PointCloud,
    target_cloud: o3d.geometry.PointCloud,
    initial_transform: np.ndarray | None = None,
    *,
    yaw_range_deg: float = 30.0,
    yaw_step_deg: float = 3.0,
    max_shift_m: float = 12.0,
    cell_m: float = 0.55,
    half_extent_m: float = 55.0,
) -> np.ndarray | None:
    """Fast 4-DoF oriented-BEV coarse alignment for a single scan pair."""
    src_pts = np.asarray(source_cloud.points, dtype=np.float64)
    tgt_pts = np.asarray(target_cloud.points, dtype=np.float64)
    if len(src_pts) < 30 or len(tgt_pts) < 30:
        return None

    blind = initial_transform is None
    base = (
        np.eye(4, dtype=np.float64)
        if blind
        else np.asarray(initial_transform, dtype=np.float64)
    )
    cands, ps, pt = _bev_candidates(
        src_pts,
        tgt_pts,
        base,
        yaw_range_deg=180.0 if blind else yaw_range_deg,
        yaw_step_deg=yaw_step_deg,
        max_shift_m=max_shift_m,
        shift_origin_at_sensor=blind,
        cell_m=cell_m,
        half_extent_m=half_extent_m,
        topk=4 if blind else 2,
    )
    if not cands:
        return None
    sc_eval = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ps))
    tc_eval = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pt))
    best_T = cands[0][2]
    best_fit = -1.0
    for _, _, T in cands:
        ev = o3d.pipelines.registration.evaluate_registration(
            sc_eval, tc_eval, max(cell_m * 1.3, 0.65), T
        )
        if ev.fitness > best_fit:
            best_fit = float(ev.fitness)
            best_T = T
    return best_T


def coarse_align_bev_multiscene(
    cloud_pairs: list[tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud]],
    *,
    yaw_step_deg: float = 3.0,
    max_dist_m: float = 18.0,
    cell_m: float = 0.6,
    half_extent_m: float = 50.0,
    topk_per_scene: int = 4,
) -> np.ndarray | None:
    """Estimate a blind 360-deg 4-DoF initial transform via multi-scene consensus."""
    if not cloud_pairs:
        return None
    if len(cloud_pairs) == 1:
        return coarse_align_bev_pair(
            cloud_pairs[0][0],
            cloud_pairs[0][1],
            None,
            yaw_step_deg=yaw_step_deg,
            max_shift_m=max_dist_m,
            cell_m=cell_m,
            half_extent_m=half_extent_m,
        )

    ng_eval: list[tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud]] = []
    pool: list[np.ndarray] = []
    for source_cloud, target_cloud in cloud_pairs:
        src_pts = np.asarray(source_cloud.points, dtype=np.float64)
        tgt_pts = np.asarray(target_cloud.points, dtype=np.float64)
        cands, ps, pt = _bev_candidates(
            src_pts,
            tgt_pts,
            np.eye(4, dtype=np.float64),
            yaw_range_deg=180.0,
            yaw_step_deg=yaw_step_deg,
            max_shift_m=max_dist_m,
            shift_origin_at_sensor=True,
            cell_m=cell_m,
            half_extent_m=half_extent_m,
            topk=topk_per_scene,
        )
        if len(ps) >= 10 and len(pt) >= 10:
            ng_eval.append(
                (
                    o3d.geometry.PointCloud(o3d.utility.Vector3dVector(ps)),
                    o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pt)),
                )
            )
        for _, _, T in cands:
            pool.append(T)

    if not pool or not ng_eval:
        return None

    unique: list[np.ndarray] = []
    for T in pool:
        if all(
            np.linalg.norm(T[:3, 3] - U[:3, 3]) > 1.0
            or np.degrees(R.from_matrix(T[:3, :3].T @ U[:3, :3]).magnitude()) > 10.0
            for U in unique
        ):
            unique.append(T)

    best_T = unique[0]
    best_score = -1.0
    for T in unique:
        fits = [
            o3d.pipelines.registration.evaluate_registration(sc, tc, 0.8, T).fitness
            for sc, tc in ng_eval
        ]
        score = float(np.median(fits))
        if score > best_score:
            best_score = score
            best_T = T
    return best_T
