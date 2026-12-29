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

"""BEV diagnostic rendering with non-ground emphasis and zoomed overlap ROIs."""

from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from lidar2lidar.semantic_registration import _fit_dominant_ground

matplotlib.use("Agg")

PALETTE = (
    "#1f77b4",  # blue
    "#ff5722",  # orange-red
    "#2ca02c",  # green
    "#9c27b0",  # purple
    "#00acc1",  # cyan
    "#d81b60",  # magenta
)


def split_ground_mask(points: np.ndarray, dist_thresh: float = 0.22) -> np.ndarray:
    """Return boolean mask marking dominant horizontal ground points."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 30:
        return np.zeros(len(pts), dtype=bool)
    mask, _ = _fit_dominant_ground(pts, dist_thresh_m=dist_thresh)
    return mask


def compute_robust_bev_bounds(
    point_sets: list[np.ndarray],
    *,
    hard_cap_m: float = 42.0,
    pad_m: float = 2.0,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Compute tight square XY bounds and Z bounds ignoring far single outliers."""
    all_pts = np.vstack([p for p in point_sets if len(p) > 0])
    if len(all_pts) == 0:
        return (-30.0, 30.0), (-30.0, 30.0), (-3.0, 8.0)

    r_xy = np.linalg.norm(all_pts[:, :2], axis=1)
    core = all_pts[r_xy <= hard_cap_m]
    if len(core) < 50:
        core = all_pts

    x_lo, x_hi = np.percentile(core[:, 0], [1.0, 99.0])
    y_lo, y_hi = np.percentile(core[:, 1], [1.0, 99.0])
    cx = 0.5 * float(x_lo + x_hi)
    cy = 0.5 * float(y_lo + y_hi)
    half_span = max(
        0.5 * float(x_hi - x_lo) + pad_m,
        0.5 * float(y_hi - y_lo) + pad_m,
        8.0,
    )
    half_span = min(half_span, hard_cap_m + pad_m)
    z_lo, z_hi = np.percentile(core[:, 2], [0.5, 99.5])
    z_lo = max(float(z_lo) - 0.5, -4.0)
    z_hi = min(float(z_hi) + 1.0, 14.0)
    if z_hi - z_lo < 3.0:
        z_hi = z_lo + 3.0
    return (
        (cx - half_span, cx + half_span),
        (cy - half_span, cy + half_span),
        (z_lo, z_hi),
    )


def _local_overlap_stats(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    center_xy: np.ndarray,
    half_width_m: float,
    match_dist_m: float = 0.60,
) -> dict:
    mask_a = (np.abs(pts_a[:, 0] - center_xy[0]) <= half_width_m) & (
        np.abs(pts_a[:, 1] - center_xy[1]) <= half_width_m
    )
    mask_b = (np.abs(pts_b[:, 0] - center_xy[0]) <= half_width_m) & (
        np.abs(pts_b[:, 1] - center_xy[1]) <= half_width_m
    )
    sub_a = pts_a[mask_a]
    sub_b = pts_b[mask_b]
    if len(sub_a) < 5 or len(sub_b) < 5:
        return {"count": 0, "p50_cm": None, "p95_cm": None}
    dists, _ = cKDTree(sub_b).query(sub_a, k=1)
    inliers = dists[dists <= match_dist_m]
    if len(inliers) == 0:
        return {"count": 0, "p50_cm": None, "p95_cm": None}
    return {
        "count": int(len(inliers)),
        "p50_cm": float(np.median(inliers) * 100.0),
        "p95_cm": float(np.percentile(inliers, 95) * 100.0),
    }


def select_overlap_rois(
    target_points: np.ndarray,
    aligned_source_points: np.ndarray,
    *,
    max_rois: int = 2,
    roi_half_width_m: float = 4.5,
    min_separation_m: float = 10.0,
    match_dist_m: float = 0.60,
    cell_m: float = 3.0,
    max_radius_m: float = 42.0,
    sensor_origins_xy: list[tuple[float, float]] | None = None,
    min_sensor_clearance_m: float = 2.8,
) -> list[dict]:
    """Select spatially separated overlap ROIs emphasizing non-ground walls/corners."""
    tgt = np.asarray(target_points, dtype=np.float64).reshape(-1, 3)
    src = np.asarray(aligned_source_points, dtype=np.float64).reshape(-1, 3)
    if len(tgt) < 10 or len(src) < 10:
        return []

    g_tgt = split_ground_mask(tgt)
    g_src = split_ground_mask(src)
    tgt_ng = tgt[~g_tgt]
    src_ng = src[~g_src]
    # Keep within inspectable range where lidar density supports detail zoom
    tgt_ng = tgt_ng[np.linalg.norm(tgt_ng[:, :2], axis=1) <= max_radius_m]
    src_ng = src_ng[np.linalg.norm(src_ng[:, :2], axis=1) <= max_radius_m]

    if sensor_origins_xy:
        for ox, oy in sensor_origins_xy:
            if len(tgt_ng) > 0:
                tgt_ng = tgt_ng[
                    np.hypot(tgt_ng[:, 0] - ox, tgt_ng[:, 1] - oy)
                    >= min_sensor_clearance_m
                ]
            if len(src_ng) > 0:
                src_ng = src_ng[
                    np.hypot(src_ng[:, 0] - ox, src_ng[:, 1] - oy)
                    >= min_sensor_clearance_m
                ]

    used_nonground = True
    if len(tgt_ng) >= 15 and len(src_ng) >= 15:
        d_st, _ = cKDTree(tgt_ng).query(src_ng, k=1)
        overlap_pts = src_ng[d_st <= match_dist_m]
    else:
        overlap_pts = np.empty((0, 3), dtype=np.float64)

    if len(overlap_pts) < 15:
        used_nonground = False
        tgt_sub = tgt[np.linalg.norm(tgt[:, :2], axis=1) <= max_radius_m]
        src_sub = src[np.linalg.norm(src[:, :2], axis=1) <= max_radius_m]
        if len(tgt_sub) < 10 or len(src_sub) < 10:
            return []
        d_st, _ = cKDTree(tgt_sub).query(src_sub, k=1)
        overlap_pts = src_sub[d_st <= match_dist_m]
        if len(overlap_pts) < 10:
            return []

    keys = np.floor(overlap_pts[:, :2] / cell_m).astype(int)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    scored: list[tuple[float, np.ndarray]] = []
    for idx in range(len(unique_keys)):
        cell_pts = overlap_pts[inverse == idx]
        if len(cell_pts) < 5:
            continue
        z_span = float(
            np.percentile(cell_pts[:, 2], 95) - np.percentile(cell_pts[:, 2], 5)
        )
        if used_nonground and z_span < 0.30 and len(unique_keys) > 3:
            continue
        center = np.mean(cell_pts[:, :2], axis=0)
        if sensor_origins_xy and any(
            np.hypot(center[0] - ox, center[1] - oy) < min_sensor_clearance_m
            for ox, oy in sensor_origins_xy
        ):
            continue
        # Prefer regions with geometric spread (walls/corners) and high density
        cov_xy = np.cov(cell_pts[:, :2].T) if len(cell_pts) >= 4 else np.eye(2) * 0.01
        eigs = np.linalg.eigvalsh(cov_xy)
        spread_bonus = (
            1.0 + min(float(eigs[-1]), 2.0) + 2.0 * min(float(max(eigs[0], 0.0)), 1.0)
        )
        z_bonus = 1.0 + 0.5 * min(z_span, 3.0)
        score = float(len(cell_pts)) * spread_bonus * z_bonus
        scored.append((score, center))

    scored.sort(key=lambda item: -item[0])
    rois: list[dict] = []
    pts_a = tgt_ng if used_nonground else tgt
    pts_b = src_ng if used_nonground else src
    for score, center in scored:
        if all(
            np.linalg.norm(center - r["center_xy"]) >= min_separation_m for r in rois
        ):
            stats = _local_overlap_stats(
                pts_a, pts_b, center, roi_half_width_m, match_dist_m=match_dist_m
            )
            rois.append(
                {
                    "id": len(rois) + 1,
                    "center_xy": center,
                    "half_width_m": float(roi_half_width_m),
                    "score": float(score),
                    "nonground": used_nonground,
                    **stats,
                }
            )
            if len(rois) >= max_rois:
                break
    return rois


def select_multisenor_rois(
    aligned_clouds: dict[str, np.ndarray],
    *,
    max_rois: int = 3,
    roi_half_width_m: float = 4.5,
    min_separation_m: float = 9.0,
    sensor_origins_xy: list[tuple[float, float]] | None = None,
) -> list[dict]:
    """Select shared-structure ROIs across multiple sensors in target frame."""
    names = list(aligned_clouds)
    if len(names) < 2:
        return []
    merged_rois: list[dict] = []
    for a, b in itertools.combinations(names, 2):
        pair_rois = select_overlap_rois(
            aligned_clouds[a],
            aligned_clouds[b],
            max_rois=2,
            roi_half_width_m=roi_half_width_m,
            min_separation_m=min_separation_m,
            sensor_origins_xy=sensor_origins_xy,
        )
        for roi in pair_rois:
            roi["pair_label"] = f"{a[:2]}↔{b[:2]}"
            merged_rois.append(roi)
    merged_rois.sort(key=lambda r: -r["score"])
    selected: list[dict] = []
    for roi in merged_rois:
        if all(
            np.linalg.norm(roi["center_xy"] - s["center_xy"]) >= min_separation_m
            for s in selected
        ):
            selected.append({**roi, "id": len(selected) + 1})
            if len(selected) >= max_rois:
                break
    return selected


def _scatter_layered_xy(
    ax,
    pts: np.ndarray,
    gnd_mask: np.ndarray,
    *,
    color: str,
    s_gnd: float = 0.3,
    s_ng: float = 1.0,
    alpha_gnd: float = 0.14,
    alpha_ng: float = 0.80,
    label: str | None = None,
) -> None:
    if len(pts) == 0:
        return
    if np.any(gnd_mask):
        ax.scatter(
            pts[gnd_mask, 0],
            pts[gnd_mask, 1],
            s=s_gnd,
            c=color,
            alpha=alpha_gnd,
            edgecolors="none",
        )
    ng_mask = ~gnd_mask
    if np.any(ng_mask):
        ax.scatter(
            pts[ng_mask, 0],
            pts[ng_mask, 1],
            s=s_ng,
            c=color,
            alpha=alpha_ng,
            edgecolors="none",
            label=label,
        )
    elif label is not None:
        ax.scatter([], [], s=s_ng, c=color, label=label)


def _draw_roi_boxes(ax, rois: list[dict]) -> None:
    for roi in rois:
        cx, cy = roi["center_xy"]
        hw = roi["half_width_m"]
        rect = patches.Rectangle(
            (cx - hw, cy - hw),
            2.0 * hw,
            2.0 * hw,
            linewidth=1.3,
            edgecolor="#111111",
            facecolor="none",
            linestyle="--",
        )
        ax.add_patch(rect)
        ax.text(
            cx - hw + 0.3,
            cy + hw - 0.3,
            f"R{roi['id']}",
            fontsize=8,
            fontweight="bold",
            color="#111111",
            va="top",
            ha="left",
            bbox={
                "boxstyle": "round,pad=0.15",
                "fc": "white",
                "alpha": 0.75,
                "ec": "none",
            },
        )


def render_pair_bev_comparison(
    source_pts: np.ndarray,
    target_pts: np.ndarray,
    transforms: dict[str, np.ndarray],
    path: str | Path,
    *,
    xy_limit: float | None = None,
    primary_name: str | None = None,
    roi_half_width_m: float = 4.5,
) -> None:
    """Render 4-column BEV + zoomed overlap ROIs + XZ side comparison for a pair."""
    src = np.asarray(source_pts, dtype=np.float64).reshape(-1, 3)
    tgt = np.asarray(target_pts, dtype=np.float64).reshape(-1, 3)
    transformed = {
        name: src @ np.asarray(T, dtype=np.float64)[:3, :3].T
        + np.asarray(T, dtype=np.float64)[:3, 3]
        for name, T in transforms.items()
    }
    if not transformed:
        return

    g_tgt = split_ground_mask(tgt)
    g_src = split_ground_mask(src)

    # Pick ROI reference from primary final method (or last non-initial transform)
    if primary_name and primary_name in transformed:
        roi_ref_pts = transformed[primary_name]
    else:
        non_init = [k for k in transformed if k != "initial"]
        roi_ref_pts = transformed[non_init[0] if non_init else next(iter(transformed))]

    rois = select_overlap_rois(
        tgt,
        roi_ref_pts,
        max_rois=2,
        roi_half_width_m=roi_half_width_m,
    )
    xlim, ylim, zlim = compute_robust_bev_bounds([tgt, *transformed.values()])
    if xy_limit is not None:
        xlim = ylim = (-float(xy_limit), float(xy_limit))

    n_rows = len(transformed)
    fig, axes = plt.subplots(n_rows, 4, figsize=(20.0, 4.3 * n_rows), squeeze=False)
    for row, (name, pts) in enumerate(transformed.items()):
        # Col 0: Overview BEV
        ax0 = axes[row, 0]
        _scatter_layered_xy(
            ax0, tgt, g_tgt, color="#1f77b4", s_gnd=0.25, s_ng=0.9, label="target"
        )
        _scatter_layered_xy(
            ax0, pts, g_src, color="#ff5722", s_gnd=0.25, s_ng=0.9, label="source"
        )
        _draw_roi_boxes(ax0, rois)
        ax0.set(xlim=xlim, ylim=ylim, aspect="equal", title=f"{name} | BEV Overview")
        ax0.grid(alpha=0.2)
        if row == 0:
            ax0.legend(markerscale=6, loc="upper right", fontsize=8)

        # Col 1 & 2: Zoomed Overlap ROIs
        for col_idx in range(2):
            ax = axes[row, 1 + col_idx]
            if col_idx < len(rois):
                roi = rois[col_idx]
                hw = roi["half_width_m"]
                cx, cy = roi["center_xy"]
            elif rois:
                # Tighter 2.5m close-up on ROI 1 when only 1 ROI exists
                roi = rois[0]
                hw = max(roi["half_width_m"] * 0.55, 2.2)
                cx, cy = roi["center_xy"]
            else:
                hw = 8.0
                cx = 0.5 * (xlim[0] + xlim[1])
                cy = 0.5 * (ylim[0] + ylim[1])

            m_tgt = (np.abs(tgt[:, 0] - cx) <= hw) & (np.abs(tgt[:, 1] - cy) <= hw)
            m_src = (np.abs(pts[:, 0] - cx) <= hw) & (np.abs(pts[:, 1] - cy) <= hw)
            _scatter_layered_xy(
                ax,
                tgt[m_tgt],
                g_tgt[m_tgt],
                color="#1f77b4",
                s_gnd=1.2,
                s_ng=5.5,
                alpha_gnd=0.20,
                alpha_ng=0.88,
            )
            _scatter_layered_xy(
                ax,
                pts[m_src],
                g_src[m_src],
                color="#ff5722",
                s_gnd=1.2,
                s_ng=5.5,
                alpha_gnd=0.20,
                alpha_ng=0.88,
            )
            # Compute local NN p50/p95 in this crop for this method
            pts_t_crop = (
                tgt[m_tgt & (~g_tgt)] if np.any(m_tgt & (~g_tgt)) else tgt[m_tgt]
            )
            pts_s_crop = (
                pts[m_src & (~g_src)] if np.any(m_src & (~g_src)) else pts[m_src]
            )
            local_note = "no overlap"
            if len(pts_t_crop) >= 3 and len(pts_s_crop) >= 3:
                d_crop, _ = cKDTree(pts_t_crop).query(pts_s_crop, k=1)
                inl = d_crop[d_crop <= 0.60]
                if len(inl) > 0:
                    local_note = (
                        f"n={len(inl)}, p50={np.median(inl)*100:.1f}cm, "
                        f"p95={np.percentile(inl,95)*100:.1f}cm"
                    )
            tag = (
                f"ROI {col_idx+1}"
                if col_idx < len(rois)
                else ("ROI 1 Tight" if rois else "Center Zoom")
            )
            ax.set(
                xlim=(cx - hw, cx + hw),
                ylim=(cy - hw, cy + hw),
                aspect="equal",
                title=f"{name} | {tag} ({local_note})",
            )
            ax.grid(True, which="both", linestyle=":", alpha=0.45)

        # Col 3: Tight XZ Side Profile
        ax3 = axes[row, 3]
        ax3.scatter(tgt[g_tgt, 0], tgt[g_tgt, 2], s=0.3, c="#1f77b4", alpha=0.15)
        ax3.scatter(pts[g_src, 0], pts[g_src, 2], s=0.3, c="#ff5722", alpha=0.15)
        ax3.scatter(tgt[~g_tgt, 0], tgt[~g_tgt, 2], s=0.8, c="#1f77b4", alpha=0.7)
        ax3.scatter(pts[~g_src, 0], pts[~g_src, 2], s=0.8, c="#ff5722", alpha=0.7)
        ax3.set(xlim=xlim, ylim=zlim, title=f"{name} | XZ Profile")
        ax3.grid(alpha=0.2)

    fig.suptitle(
        "Target blue, transformed source orange | "
        "Ground faded, structures emphasized | Zoom ROIs ~9m",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def render_scene_rig_bev(
    scene_id: str,
    sensor_clouds: dict[str, np.ndarray],
    transforms_to_target: dict[str, np.ndarray],
    target_sensor: str,
    path: str | Path,
    *,
    loop_error: tuple[float, float] | None = None,
    edge_obs: dict[str, dict] | None = None,
    roi_half_width_m: float = 4.5,
) -> dict:
    """Render full-rig merged BEV + 3 zoomed wall/corner ROIs for one static scene."""
    aligned: dict[str, np.ndarray] = {}
    ground_masks: dict[str, np.ndarray] = {}
    for name, pts in sensor_clouds.items():
        T = np.asarray(transforms_to_target.get(name, np.eye(4)), dtype=np.float64)
        p_arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        p_t = p_arr @ T[:3, :3].T + T[:3, 3]
        aligned[name] = p_t
        ground_masks[name] = split_ground_mask(p_t)

    sensor_origins = [
        (
            float(transforms_to_target.get(name, np.eye(4))[0, 3]),
            float(transforms_to_target.get(name, np.eye(4))[1, 3]),
        )
        for name in aligned
    ]
    rois = select_multisenor_rois(
        aligned,
        max_rois=3,
        roi_half_width_m=roi_half_width_m,
        sensor_origins_xy=sensor_origins,
    )
    xlim, ylim, _ = compute_robust_bev_bounds(list(aligned.values()))

    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.15, 1.15, 1.0])
    ax_main = fig.add_subplot(gs[:, :2])

    sensor_names = sorted(aligned)
    for idx, name in enumerate(sensor_names):
        col = PALETTE[idx % len(PALETTE)]
        _scatter_layered_xy(
            ax_main,
            aligned[name],
            ground_masks[name],
            color=col,
            s_gnd=0.3,
            s_ng=1.1,
            alpha_gnd=0.14,
            alpha_ng=0.80,
            label=name,
        )
        T = np.asarray(transforms_to_target.get(name, np.eye(4)), dtype=np.float64)
        ox, oy = T[0, 3], T[1, 3]
        ax_main.scatter(
            [ox], [oy], s=60, c=col, marker="^", edgecolors="black", zorder=6
        )
        ax_main.annotate(
            "",
            xy=(ox + T[0, 0] * 1.8, oy + T[1, 0] * 1.8),
            xytext=(ox, oy),
            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.8},
        )

    _draw_roi_boxes(ax_main, rois)
    ax_main.set(
        xlim=xlim,
        ylim=ylim,
        aspect="equal",
        title=f"{scene_id} | Merged Rig BEV ({target_sensor} frame)",
    )
    ax_main.grid(alpha=0.22)
    ax_main.legend(markerscale=6, loc="upper right", fontsize=9)

    for r_idx in range(3):
        ax_z = fig.add_subplot(gs[r_idx, 2])
        if r_idx < len(rois):
            roi = rois[r_idx]
            cx, cy = roi["center_xy"]
            hw = roi["half_width_m"]
            for idx, name in enumerate(sensor_names):
                col = PALETTE[idx % len(PALETTE)]
                pts = aligned[name]
                gm = ground_masks[name]
                m = (np.abs(pts[:, 0] - cx) <= hw) & (np.abs(pts[:, 1] - cy) <= hw)
                _scatter_layered_xy(
                    ax_z,
                    pts[m],
                    gm[m],
                    color=col,
                    s_gnd=1.2,
                    s_ng=5.0,
                    alpha_gnd=0.18,
                    alpha_ng=0.88,
                )
            p50 = roi.get("p50_cm")
            p95 = roi.get("p95_cm")
            stat_txt = (
                f"p50={p50:.1f}cm, p95={p95:.1f}cm" if p50 is not None else "sparse"
            )
            ax_z.set(
                xlim=(cx - hw, cx + hw),
                ylim=(cy - hw, cy + hw),
                aspect="equal",
                title=f"ROI {roi['id']} ({roi.get('pair_label', '')}) | {stat_txt}",
            )
            ax_z.grid(True, which="both", linestyle=":", alpha=0.45)
        else:
            ax_z.axis("off")

    banner_parts = [f"Scene: {scene_id}"]
    if loop_error is not None:
        banner_parts.append(f"Loop: {loop_error[0]*100:.2f} cm / {loop_error[1]:.2f}°")
    if edge_obs:
        weak = [k for k, v in edge_obs.items() if v.get("feature_status") != "healthy"]
        ng_min = min(v.get("non_ground_matched_count", 0) for v in edge_obs.values())
        banner_parts.append(f"Min NG matches: {ng_min}")
        banner_parts.append("HEALTHY" if not weak else f"WEAK: {', '.join(weak)}")
    fig.suptitle("  |  ".join(banner_parts), fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {
        "file": str(path),
        "rois": [
            {
                "id": int(r["id"]),
                "center_xy": [float(r["center_xy"][0]), float(r["center_xy"][1])],
                "half_width_m": float(r["half_width_m"]),
                "p50_cm": r.get("p50_cm"),
                "p95_cm": r.get("p95_cm"),
                "count": r.get("count"),
            }
            for r in rois
        ],
    }


def render_scenes_comparison_grid(
    scene_entries: list[dict],
    path: str | Path,
    *,
    roi_half_width_m: float = 4.5,
) -> None:
    """Compare all static scenes side-by-side (Overview BEV + best overlap ROI zoom)."""
    if not scene_entries:
        return
    n_scenes = len(scene_entries)
    fig, axes = plt.subplots(n_scenes, 2, figsize=(13.5, 4.4 * n_scenes), squeeze=False)
    for row, entry in enumerate(scene_entries):
        aligned: dict[str, np.ndarray] = {}
        ground_masks: dict[str, np.ndarray] = {}
        for name, pts in entry["sensor_clouds"].items():
            T = np.asarray(entry["transforms"].get(name, np.eye(4)), dtype=np.float64)
            p_arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
            p_t = p_arr @ T[:3, :3].T + T[:3, 3]
            aligned[name] = p_t
            ground_masks[name] = split_ground_mask(p_t)
        xlim, ylim, _ = compute_robust_bev_bounds(list(aligned.values()))
        sensor_origins = [
            (
                float(entry["transforms"].get(name, np.eye(4))[0, 3]),
                float(entry["transforms"].get(name, np.eye(4))[1, 3]),
            )
            for name in aligned
        ]
        rois = select_multisenor_rois(
            aligned,
            max_rois=1,
            roi_half_width_m=roi_half_width_m,
            sensor_origins_xy=sensor_origins,
        )

        ax0, ax1 = axes[row, 0], axes[row, 1]
        for idx, name in enumerate(sorted(aligned)):
            col = PALETTE[idx % len(PALETTE)]
            _scatter_layered_xy(
                ax0,
                aligned[name],
                ground_masks[name],
                color=col,
                s_gnd=0.25,
                s_ng=0.9,
                label=name if row == 0 else None,
            )
            if rois:
                cx, cy = rois[0]["center_xy"]
                hw = rois[0]["half_width_m"]
                m = (np.abs(aligned[name][:, 0] - cx) <= hw) & (
                    np.abs(aligned[name][:, 1] - cy) <= hw
                )
                _scatter_layered_xy(
                    ax1,
                    aligned[name][m],
                    ground_masks[name][m],
                    color=col,
                    s_gnd=1.2,
                    s_ng=5.0,
                )
        if rois:
            _draw_roi_boxes(ax0, rois)
            cx, cy = rois[0]["center_xy"]
            hw = rois[0]["half_width_m"]
            ax1.set(xlim=(cx - hw, cx + hw), ylim=(cy - hw, cy + hw), aspect="equal")
            ax1.grid(True, linestyle=":", alpha=0.45)
        else:
            ax1.set(xlim=xlim, ylim=ylim, aspect="equal")
        ax0.set(xlim=xlim, ylim=ylim, aspect="equal")
        ax0.grid(alpha=0.2)
        if row == 0:
            ax0.legend(markerscale=6, loc="upper right", fontsize=8)

        status = entry.get("status", "unknown").upper()
        loop = entry.get("loop_error")
        loop_txt = f"loop={loop[0]*100:.1f}cm/{loop[1]:.2f}°" if loop else "no-loop"
        ng_txt = f"min_NG={entry.get('min_ng_matches', '-')}"
        ax0.set_title(
            f"{entry['scene_id']} | {status} | {loop_txt} | {ng_txt}", fontsize=10
        )
        roi_stat = (
            f"Best ROI p50={rois[0]['p50_cm']:.1f}cm"
            if rois and rois[0].get("p50_cm") is not None
            else "Best ROI"
        )
        ax1.set_title(f"{entry['scene_id']} | {roi_stat}", fontsize=10)

    fig.suptitle(
        "Multi-Scene Comparison (Overview BEV + Zoomed Shared Structure ROI)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def render_methods_comparison_sheet(
    source_pts: np.ndarray,
    target_pts: np.ndarray,
    method_transforms: dict[str, np.ndarray],
    method_summaries: dict[str, dict],
    path: str | Path,
    *,
    edge_label: str = "",
    roi_half_width_m: float = 4.0,
) -> None:
    """Render zoomed wall-detail ROI across methods + spread/loop bar charts."""
    src = np.asarray(source_pts, dtype=np.float64).reshape(-1, 3)
    tgt = np.asarray(target_pts, dtype=np.float64).reshape(-1, 3)
    g_tgt = split_ground_mask(tgt)
    g_src = split_ground_mask(src)

    ref_key = (
        "gicp_robust"
        if "gicp_robust" in method_transforms
        else next(iter(method_transforms))
    )
    ref_T = np.asarray(method_transforms[ref_key], dtype=np.float64)
    ref_pts = src @ ref_T[:3, :3].T + ref_T[:3, 3]
    rois = select_overlap_rois(
        tgt, ref_pts, max_rois=1, roi_half_width_m=roi_half_width_m
    )
    if rois:
        cx, cy = rois[0]["center_xy"]
        hw = rois[0]["half_width_m"]
    else:
        cx, cy, hw = 0.0, 0.0, 10.0

    names = list(method_transforms)
    n_cols = max(len(names), 2)
    fig = plt.figure(figsize=(4.4 * n_cols, 8.6))
    gs = fig.add_gridspec(2, n_cols, height_ratios=[1.25, 1.0])

    m_tgt = (np.abs(tgt[:, 0] - cx) <= hw) & (np.abs(tgt[:, 1] - cy) <= hw)
    for col, name in enumerate(names):
        ax = fig.add_subplot(gs[0, col])
        T = np.asarray(method_transforms[name], dtype=np.float64)
        pts = src @ T[:3, :3].T + T[:3, 3]
        m_src = (np.abs(pts[:, 0] - cx) <= hw) & (np.abs(pts[:, 1] - cy) <= hw)
        _scatter_layered_xy(
            ax, tgt[m_tgt], g_tgt[m_tgt], color="#1f77b4", s_gnd=1.2, s_ng=5.5
        )
        _scatter_layered_xy(
            ax, pts[m_src], g_src[m_src], color="#ff5722", s_gnd=1.2, s_ng=5.5
        )
        ax.set(
            xlim=(cx - hw, cx + hw), ylim=(cy - hw, cy + hw), aspect="equal", title=name
        )
        ax.grid(True, linestyle=":", alpha=0.45)

    # Bottom charts: Cross-scene translation spread (cm) & Loop residual (cm)
    stat_names = [n for n in method_summaries]
    if stat_names:
        ax_sp = fig.add_subplot(gs[1, : max(1, n_cols // 2)])
        use_healthy = any(
            method_summaries[n].get("healthy_scene_translation_spread_m") is not None
            for n in stat_names
        )
        spread_vals = [
            float(
                (
                    method_summaries[n].get("healthy_scene_translation_spread_m")
                    if use_healthy
                    else method_summaries[n].get("max_scene_translation_spread_m")
                )
                or 0.0
            )
            * 100.0
            for n in stat_names
        ]
        bars = ax_sp.bar(stat_names, spread_vals, color="#1f77b4")
        ax_sp.set_ylabel("Max Spread (cm)")
        ax_sp.set_title(
            "Healthy-Scene Repeatability Spread (Lower Better)"
            if use_healthy
            else "Cross-Scene Repeatability Spread (Lower Better)"
        )
        ax_sp.tick_params(axis="x", rotation=18)
        for bar, v in zip(bars, spread_vals):
            ax_sp.text(
                bar.get_x() + bar.get_width() / 2,
                v,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        ax_lp = fig.add_subplot(gs[1, max(1, n_cols // 2) :])
        loop_vals = [
            float(method_summaries[n].get("median_loop_translation_m") or 0.0) * 100.0
            for n in stat_names
        ]
        bars2 = ax_lp.bar(stat_names, loop_vals, color="#2ca02c")
        ax_lp.set_ylabel("Median Loop Error (cm)")
        ax_lp.set_title("Per-Scene Loop Closure Residual (Lower Better)")
        ax_lp.tick_params(axis="x", rotation=18)
        for bar, v in zip(bars2, loop_vals):
            ax_lp.text(
                bar.get_x() + bar.get_width() / 2,
                v,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle(
        f"Algorithm Comparison ({edge_label}) — "
        "Zoomed Wall/Corner Detail + Quantitative Consistency",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=2.4)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_l2l_review_html(output_dir: Path) -> Path:
    """Write a standalone customer-facing L2L diagnostic HTML page."""
    import html as _html

    import yaml

    output_dir = Path(output_dir)
    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    acc_p = diag_dir / "acceptance_report.yaml"
    met_p = output_dir / "metrics.yaml"
    acc = yaml.safe_load(acc_p.read_text()) if acc_p.is_file() else {}
    met = yaml.safe_load(met_p.read_text()) if met_p.is_file() else {}
    acc = acc if isinstance(acc, dict) else {}
    met = met if isinstance(met, dict) else {}

    status = str(acc.get("status") or "review").lower()
    badge_col = (
        "#1b9e77"
        if status == "pass"
        else ("#d95f02" if status in {"warning", "fail"} else "#c28e00")
    )
    badge = (
        f'<span style="background:{badge_col};color:#fff;padding:2px 8px;'
        f'border-radius:4px;font-size:13px;">{_html.escape(status.upper())}</span>'
    )

    suggestions: list[str] = []
    gate_rows = []
    for g in acc.get("gates", []):
        gn = str(g.get("name", ""))
        gs = str(g.get("status", ""))
        ev = str(g.get("evidence", ""))
        act = str(g.get("action", ""))
        gate_rows.append(
            f"<tr><td><code>{_html.escape(gn)}</code></td>"
            f"<td><b>{_html.escape(gs.upper())}</b></td>"
            f"<td>{_html.escape(ev)}</td><td>{_html.escape(act)}</td></tr>"
        )
        if gs in {"warning", "fail"}:
            if gn == "visual_geometry":
                suggestions.append(
                    f"<b>视觉几何告警</b>（{_html.escape(ev)}）："
                    "优先查看下方墙角放大图；若边缘清晰仅少数远距噪点拉高 p95 可结合业务评估；"
                    "若存在双影建议剔除低重叠窗口或补采近距墙角场景。"
                )
            elif gn == "scene_sufficiency":
                suggestions.append(
                    "<b>场景充分性提示</b>：部分窗口共享墙角或重叠偏少，"
                    "补采多方向墙面/柱体静态场景可提升收敛稳定性。"
                )
            else:
                suggestions.append(
                    f"<b>{_html.escape(gn)} ({_html.escape(gs)})</b>："
                    f"{_html.escape(act or ev)}"
                )
    if not suggestions:
        suggestions.append("所有门限均已通过，请复核下方墙角放大图确认无局部错位。")

    s = met.get("summary", {})
    min_ov = s.get("min_overlap_ratio")
    ov_str = f"{round(float(min_ov) * 100, 1)}%" if min_ov is not None else "n/a"
    summary_line = (
        f"校准边数: <b>{s.get('calibrated_edges', '-')}</b> | "
        f"健康场景: <b>{s.get('healthy_scene_count', '-')}/"
        f"{s.get('scene_count', '-')}</b> | "
        f"最小重叠: <b>{ov_str}</b>"
        if s
        else ""
    )

    imgs_html = []
    for rel, cap in [
        ("bev/methods_comparison.png", "算法对比（墙角放大 + 重复性 & 闭环残差）"),
        ("bev/scenes_comparison_bev.png", "多场景融合 BEV 对比"),
    ]:
        if (diag_dir / rel).is_file():
            imgs_html.append(
                f'<figure style="margin:14px 0;"><figcaption><b>{cap}</b></figcaption>'
                f'<img src="{rel}" style="max-width:100%;border:1px solid #ddd;"/>'
                "</figure>"
            )

    pcd_p = diag_dir / "merged_cloud_loop_closure.pcd"
    pcd_html = (
        "<details><summary>"
        "<b>按需查看 3D 融合点云（中间 .ply/.npz 已隔离在 pair_reviews/）</b>"
        "</summary>"
        f'<p><code>cloudcompare "{_html.escape(str(pcd_p.resolve()))}"</code></p>'
        "</details>"
        if pcd_p.is_file()
        else ""
    )
    html_text = (
        '<!doctype html><html><head><meta charset="utf-8">'
        "<title>LiDAR2LiDAR 诊断与建议</title>"
        "<style>body{font-family:sans-serif;margin:24px;color:#222;}"
        "table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0;}"
        "th,td{border:1px solid #ccc;padding:6px 8px;text-align:left;}"
        "th{background:#f5f5f5;}</style></head><body>"
        f"<h1>LiDAR2LiDAR 标定诊断与建议 {badge}</h1>"
        f"<p>{summary_line}</p>"
        "<h2>1. 原因定位与建议</h2><ul>"
        + "".join(f"<li>{x}</li>" for x in suggestions)
        + "</ul><h2>2. 关键诊断图（先看图片，无需先开点云）</h2>"
        + "\n".join(imgs_html)
        + "<h2>3. 门限明细</h2>"
        "<table><tr><th>门限</th><th>状态</th><th>证据</th><th>建议</th></tr>"
        + "".join(gate_rows)
        + f"</table>{pcd_html}</body></html>\n"
    )
    out_p = diag_dir / "l2l_review.html"
    out_p.write_text(html_text)
    return out_p
