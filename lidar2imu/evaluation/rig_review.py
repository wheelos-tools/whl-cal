"""Reusable 2x3 rig visual review board (4-corner cloud, ROI zoom, Z dist)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from lidar2imu.evaluation.paradigm import _materialize_review_figure

SENSOR_PALETTE: dict[str, str] = {
    "left_front": "#e11d48",
    "right_front": "#f59e0b",
    "left_back": "#2563eb",
    "right_back": "#0d9488",
}
_FALLBACK_COLORS = ("#7c3aed", "#059669", "#ea580c", "#0284c7", "#be123c", "#475569")


def _sensor_color(name: str, idx: int = 0) -> str:
    return SENSOR_PALETTE.get(name, _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)])


def _unpack_rgb_float(rgb_u32: np.ndarray | None) -> np.ndarray | None:
    if rgb_u32 is None or len(rgb_u32) == 0:
        return None
    r = ((rgb_u32 >> 16) & 0xFF).astype(np.float32) / 255.0
    g = ((rgb_u32 >> 8) & 0xFF).astype(np.float32) / 255.0
    b = (rgb_u32 & 0xFF).astype(np.float32) / 255.0
    return np.stack([r, g, b], axis=1)


def _draw_axes_2d(
    ax: Any,
    T_B_F: np.ndarray,
    *,
    col_x: int = 0,
    col_y: int = 1,
    length: float = 1.2,
    head_width: float = 0.18,
    lw: float = 1.8,
    zorder: int = 8,
) -> None:
    o = np.array([float(T_B_F[col_x, 3]), float(T_B_F[col_y, 3])])
    vx = np.array([float(T_B_F[col_x, 0]), float(T_B_F[col_y, 0])]) * length
    vy = np.array([float(T_B_F[col_x, 1]), float(T_B_F[col_y, 1])]) * length
    ax.arrow(
        o[0],
        o[1],
        vx[0],
        vx[1],
        head_width=head_width,
        color="#d62728",
        lw=lw,
        alpha=0.95,
        length_includes_head=True,
        zorder=zorder,
    )
    ax.arrow(
        o[0],
        o[1],
        vy[0],
        vy[1],
        head_width=head_width,
        color="#2ca02c",
        lw=lw,
        alpha=0.95,
        length_includes_head=True,
        zorder=zorder,
    )


def auto_select_wall_roi(
    pts_xyz: np.ndarray,
    *,
    min_z: float = 0.35,
    max_z: float = 2.6,
    max_xy: float = 22.0,
) -> tuple[float, float] | None:
    """Pick the densest vertical-structure BEV cell outside the vehicle origin."""
    if len(pts_xyz) == 0:
        return None
    m = (
        (pts_xyz[:, 2] >= min_z)
        & (pts_xyz[:, 2] <= max_z)
        & (np.abs(pts_xyz[:, 0]) <= max_xy)
        & (np.abs(pts_xyz[:, 1]) <= max_xy)
    )
    pw = pts_xyz[m]
    if len(pw) < 40:
        return None
    grid_res = 2.0
    gx = np.floor(pw[:, 0] / grid_res).astype(int)
    gy = np.floor(pw[:, 1] / grid_res).astype(int)
    keys, counts = np.unique(np.stack([gx, gy], axis=1), axis=0, return_counts=True)
    order = np.argsort(-counts)
    for idx in order:
        cx = (float(keys[idx, 0]) + 0.5) * grid_res
        cy = (float(keys[idx, 1]) + 0.5) * grid_res
        if math.hypot(cx, cy) >= 1.5:
            return cx, cy
    idx0 = int(order[0])
    return (float(keys[idx0, 0]) + 0.5) * grid_res, (
        float(keys[idx0, 1]) + 0.5
    ) * grid_res


def render_rig_review_board(
    *,
    T_B_I: np.ndarray,
    base_lidars: dict[str, np.ndarray],
    rect_info: dict[str, Any],
    motion_info: dict[str, Any],
    heading_audit: dict[str, Any],
    yaw_source: str,
    output_dir: Path,
    static_cloud_base_xyz: np.ndarray | None = None,
    static_cloud_rgb: np.ndarray | None = None,
    sensor_clouds_base: dict[str, np.ndarray] | None = None,
    z_spread_cm: float | None = None,
    ground_depth_shift_m: float | None = None,
) -> str | None:
    """Render 2x3 rig review board (or 2x2 when no static cloud is supplied)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Rectangle
    except ImportError:
        return None

    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    review_dir = output_dir / "review_figures"
    review_dir.mkdir(parents=True, exist_ok=True)

    per_sensor: dict[str, tuple[np.ndarray, str]] = {}
    if sensor_clouds_base:
        for s_idx, (sname, arr) in enumerate(sorted(sensor_clouds_base.items())):
            if arr is None or len(arr) == 0:
                continue
            fin = np.isfinite(arr).all(axis=1)
            pts_s = arr[fin]
            if len(pts_s) > 22000:
                pts_s = pts_s[:: max(1, len(pts_s) // 22000)]
            if len(pts_s) > 0:
                per_sensor[sname] = (pts_s, _sensor_color(sname, s_idx))

    pts_bg: np.ndarray | None = None
    cols_bg: np.ndarray | None = None
    if per_sensor:
        pts_bg = np.vstack([v[0] for v in per_sensor.values()])
    elif static_cloud_base_xyz is not None and len(static_cloud_base_xyz) > 0:
        fin = np.isfinite(static_cloud_base_xyz).all(axis=1)
        pts_bg = static_cloud_base_xyz[fin]
        rgb_f = (
            _unpack_rgb_float(static_cloud_rgb[fin])
            if static_cloud_rgb is not None and len(static_cloud_rgb) == len(fin)
            else None
        )
        if len(pts_bg) > 45000:
            step = max(1, len(pts_bg) // 45000)
            pts_bg = pts_bg[::step]
            rgb_f = rgb_f[::step] if rgb_f is not None else None
        cols_bg = rgb_f

    has_cloud = pts_bg is not None and len(pts_bg) > 0
    if has_cloud:
        fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.6), dpi=150)
        ax_bev, ax_side, ax_rear = axes[0, 0], axes[0, 1], axes[0, 2]
        ax_roi, ax_cdf, ax_chk = axes[1, 0], axes[1, 1], axes[1, 2]
    else:
        fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.6), dpi=150)
        ax_bev, ax_side = axes[0, 0], axes[0, 1]
        ax_rear, ax_chk = axes[1, 0], axes[1, 1]
        ax_roi = ax_cdf = None

    xs = [float(T[0, 3]) for T in base_lidars.values()]
    ys = [float(T[1, 3]) for T in base_lidars.values()]
    zs = [float(T[2, 3]) for T in base_lidars.values()]
    ix, iy, iz = float(T_B_I[0, 3]), float(T_B_I[1, 3]), float(T_B_I[2, 3])
    z_sp = (
        float(z_spread_cm)
        if z_spread_cm is not None
        else ((max(zs) - min(zs)) * 100.0 if zs else 0.0)
    )
    roi_center = (
        auto_select_wall_roi(pts_bg) if has_cloud and pts_bg is not None else None
    )
    roi_half = 2.8

    legend_handles = [
        Line2D([0], [0], color="#d62728", lw=2, label="Frame +X"),
        Line2D([0], [0], color="#2ca02c", lw=2, label="Frame +Y"),
        Line2D(
            [0],
            [0],
            marker="*",
            color="w",
            markerfacecolor="#d95f02",
            markersize=10,
            label="IMU",
        ),
    ]

    # Panel A: BEV (X-Y)
    if per_sensor:
        for sname, (pts_s, scol) in per_sensor.items():
            bm = (
                (np.abs(pts_s[:, 0]) <= 24.0)
                & (np.abs(pts_s[:, 1]) <= 24.0)
                & (pts_s[:, 2] >= -0.4)
                & (pts_s[:, 2] <= 4.0)
            )
            pb = pts_s[bm]
            if len(pb) > 0:
                ax_bev.scatter(pb[:, 0], pb[:, 1], s=0.9, c=scol, alpha=0.45, zorder=1)
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker=".",
                        color="w",
                        markerfacecolor=scol,
                        markersize=8,
                        label=sname,
                    )
                )
    elif has_cloud and pts_bg is not None:
        bm = (
            (np.abs(pts_bg[:, 0]) <= 24.0)
            & (np.abs(pts_bg[:, 1]) <= 24.0)
            & (pts_bg[:, 2] >= -0.4)
            & (pts_bg[:, 2] <= 4.0)
        )
        pb = pts_bg[bm]
        if len(pb) > 0:
            c_bev = cols_bg[bm] if cols_bg is not None else "#3b82f6"
            ax_bev.scatter(pb[:, 0], pb[:, 1], s=0.9, c=c_bev, alpha=0.42, zorder=1)

    if len(base_lidars) >= 3:
        pts_poly = np.array(
            [[float(T[0, 3]), float(T[1, 3])] for T in base_lidars.values()]
        )
        ctr = pts_poly.mean(axis=0)
        ord_i = np.argsort(np.arctan2(pts_poly[:, 1] - ctr[1], pts_poly[:, 0] - ctr[0]))
        poly = np.vstack([pts_poly[ord_i], pts_poly[ord_i[0]]])
        ax_bev.fill(
            poly[:, 0],
            poly[:, 1],
            color="#e9eef5",
            alpha=0.45,
            edgecolor="#334155",
            ls="--",
            lw=1.4,
            zorder=2,
        )

    if roi_center is not None and ax_roi is not None:
        rx, ry = roi_center
        ax_bev.add_patch(
            Rectangle(
                (rx - roi_half, ry - roi_half),
                2 * roi_half,
                2 * roi_half,
                fill=False,
                edgecolor="#eab308",
                lw=2.0,
                zorder=9,
            )
        )
        ax_bev.text(
            rx,
            ry + roi_half + 0.45,
            "ROI (D)",
            fontsize=6.8,
            color="#a16207",
            ha="center",
            weight="bold",
            bbox={"fc": "#fef9c3", "alpha": 0.9, "pad": 1.2, "ec": "#eab308"},
            zorder=10,
        )

    _draw_axes_2d(ax_bev, np.eye(4), length=2.2, head_width=0.30, lw=2.2)
    ax_bev.scatter([0.0], [0.0], c="#0f172a", marker="+", s=160, lw=2.2, zorder=7)
    ax_bev.text(
        0.35,
        -0.55,
        "base_link\n(0,0,0)",
        fontsize=6.9,
        color="#0f172a",
        weight="bold",
        bbox={"fc": "white", "alpha": 0.8, "pad": 1.3, "ec": "none"},
        zorder=8,
    )
    _draw_axes_2d(ax_bev, T_B_I, length=1.6, head_width=0.22, lw=1.9)
    ax_bev.scatter([ix], [iy], c="#d95f02", marker="*", s=190, zorder=8)
    ax_bev.text(
        ix - 0.3,
        iy + 0.55,
        f"IMU\n({ix:+.2f},{iy:+.2f},{iz:+.2f})",
        fontsize=6.8,
        color="#b45309",
        weight="bold",
        ha="right" if ix < 0 else "left",
        bbox={"fc": "white", "alpha": 0.82, "pad": 1.3, "ec": "#f59e0b", "lw": 0.5},
        zorder=9,
    )
    for c_idx, (cname, T_l) in enumerate(sorted(base_lidars.items())):
        px, py, pz = float(T_l[0, 3]), float(T_l[1, 3]), float(T_l[2, 3])
        _draw_axes_2d(ax_bev, T_l, length=1.75, head_width=0.25, lw=2.0)
        scol = (
            per_sensor[cname][1] if cname in per_sensor else _sensor_color(cname, c_idx)
        )
        ax_bev.scatter([px], [py], c=scol, edgecolor="#0f172a", s=72, lw=0.9, zorder=9)
        is_left = px < 0.0
        ax_bev.text(
            px + (-0.55 if is_left else 0.55),
            py + (0.65 if py >= 0 else -0.75),
            f"{cname}\n({px:+.2f},{py:+.2f},z={pz:+.2f})",
            fontsize=6.3,
            ha="right" if is_left else "left",
            va="bottom" if py >= 0 else "top",
            bbox={"fc": "white", "alpha": 0.82, "pad": 1.2, "ec": "#94a3b8", "lw": 0.5},
            zorder=10,
        )
    pad_xy = 4.2 if not has_cloud else 11.5
    ax_bev.set_xlim(min(xs + [ix, -2.0]) - pad_xy, max(xs + [ix, 2.0]) + pad_xy)
    ax_bev.set_ylim(min(ys + [-7.0]) - pad_xy, max(ys + [7.0]) + pad_xy)
    ax_bev.set_aspect("equal")
    sub_bev = (
        f" · {len(per_sensor)} sensors ({len(pts_bg):,} pts)"
        if per_sensor and pts_bg is not None
        else (
            f" · merged ({len(pts_bg):,} pts)"
            if has_cloud and pts_bg is not None
            else " · no static cloud"
        )
    )
    ax_bev.set_title(
        f"A. BEV (base_link X-Y, yaw={yaw_source}){sub_bev}",
        fontsize=9.8,
        weight="bold",
    )
    ax_bev.set_xlabel("base_link +X Right (m)")
    ax_bev.set_ylabel("base_link +Y Forward (m)")
    ax_bev.grid(True, alpha=0.28)
    ax_bev.legend(
        handles=legend_handles, fontsize=6.5, loc="lower right", framealpha=0.9
    )

    # Panel B & C: Side (Y-Z) and Rear (X-Z)
    for ax, c_idx, lbl_x, title_t, lim_x, is_side in (
        (
            ax_side,
            1,
            "base_link +Y Forward (m)",
            f"B. Side Elevation (Y-Z) · Ground Z=0 · spread={z_sp:.2f} cm",
            (min(ys + [-7.5]) - 3.5, max(ys + [7.5]) + 3.5),
            True,
        ),
        (
            ax_rear,
            0,
            "base_link +X Right (m)",
            f"C. Rear Elevation (X-Z) · IMU X={ix:+.3f} m & L-R Heights",
            (min(xs + [ix, -2.0]) - 3.5, max(xs + [ix, 2.0]) + 3.5),
            False,
        ),
    ):
        if per_sensor:
            for _, (pts_s, scol) in per_sensor.items():
                ms = (
                    (np.abs(pts_s[:, 0]) <= 14.0)
                    & (np.abs(pts_s[:, 1]) <= 18.0)
                    & (pts_s[:, 2] >= -0.6)
                    & (pts_s[:, 2] <= 3.8)
                )
                ps = pts_s[ms]
                if len(ps) > 0:
                    ax.scatter(
                        ps[:, c_idx], ps[:, 2], s=0.8, c=scol, alpha=0.32, zorder=1
                    )
        elif has_cloud and pts_bg is not None:
            ms = (
                (np.abs(pts_bg[:, 0]) <= 14.0)
                & (np.abs(pts_bg[:, 1]) <= 18.0)
                & (pts_bg[:, 2] >= -0.6)
                & (pts_bg[:, 2] <= 3.8)
            )
            ps = pts_bg[ms]
            if len(ps) > 0:
                c_el = cols_bg[ms] if cols_bg is not None else "#64748b"
                ax.scatter(ps[:, c_idx], ps[:, 2], s=0.8, c=c_el, alpha=0.32, zorder=1)
        ax.axhline(0.0, color="#0f172a", lw=1.6, zorder=2, label="Ground Z=0")
        coords = ys if is_side else xs
        if coords:
            z_hi = max(zs + [iz, 1.0])
            ax.fill_between(
                [min(coords), max(coords)],
                [0.15, 0.15],
                [z_hi + 0.15, z_hi + 0.15],
                color="#e2e8f0",
                alpha=0.35,
                edgecolor="#475569",
                ls="--",
                zorder=2,
            )
        imu_c = iy if is_side else ix
        ax.scatter([imu_c], [iz], c="#d95f02", marker="*", s=160, zorder=6)
        ax.plot([imu_c, imu_c], [0.0, iz], color="#d95f02", ls=":", lw=1.1, zorder=4)
        ax.text(
            imu_c if is_side else imu_c + 0.12,
            0.26,
            f"IMU {iz:.2f}m" if is_side else f"IMU ({ix:+.2f}, {iz:.2f}m)",
            fontsize=6.7,
            ha="center" if is_side else "left",
            va="bottom",
            color="#b45309",
            weight="bold",
            bbox={"fc": "white", "alpha": 0.86, "pad": 1.2, "ec": "#f59e0b", "lw": 0.5},
            zorder=8,
        )
        for s_idx, (cname, T_l) in enumerate(sorted(base_lidars.items())):
            pc = float(T_l[c_idx, 3])
            pz = float(T_l[2, 3])
            up_lbl = float(T_l[0, 3]) < 0.0 if is_side else float(T_l[1, 3]) >= 0.0
            col = (
                per_sensor[cname][1]
                if cname in per_sensor
                else _sensor_color(cname, s_idx)
            )
            ax.scatter([pc], [pz], c=col, edgecolor="#0f172a", s=65, lw=0.7, zorder=6)
            ax.plot([pc, pc], [0.0, pz], color=col, ls=":", lw=1.0, zorder=4)
            ax.text(
                pc,
                pz + (0.26 if up_lbl else -0.42),
                f"{cname} {pz:.2f}m",
                fontsize=6.5,
                ha="center",
                va="bottom" if up_lbl else "top",
                color=col,
                weight="bold",
                bbox={"fc": "white", "alpha": 0.78, "pad": 1.0, "ec": "none"},
            )
        ax.set_xlim(*lim_x)
        ax.set_ylim(-0.55, max(zs + [2.2]) + 1.1)
        ax.set_title(title_t, fontsize=9.8, weight="bold")
        ax.set_xlabel(lbl_x)
        ax.set_ylabel("base_link +Z Up (m)")
        ax.grid(True, alpha=0.28)
        ax.legend(fontsize=7.2, loc="upper right")

    # Panel D: Wall / Structure ROI Zoom
    if ax_roi is not None and has_cloud and pts_bg is not None:
        if roi_center is not None:
            rx, ry = roi_center
            n_roi = 0
            if per_sensor:
                for sname, (pts_s, scol) in per_sensor.items():
                    rm = (
                        (np.abs(pts_s[:, 0] - rx) <= roi_half)
                        & (np.abs(pts_s[:, 1] - ry) <= roi_half)
                        & (pts_s[:, 2] >= 0.35)
                        & (pts_s[:, 2] <= 2.6)
                    )
                    pr = pts_s[rm]
                    if len(pr) > 0:
                        n_roi += len(pr)
                        ax_roi.scatter(
                            pr[:, 0], pr[:, 1], s=4.5, c=scol, alpha=0.65, label=sname
                        )
            else:
                rm = (
                    (np.abs(pts_bg[:, 0] - rx) <= roi_half)
                    & (np.abs(pts_bg[:, 1] - ry) <= roi_half)
                    & (pts_bg[:, 2] >= 0.35)
                    & (pts_bg[:, 2] <= 2.6)
                )
                pr = pts_bg[rm]
                n_roi = len(pr)
                if len(pr) > 0:
                    c_roi = cols_bg[rm] if cols_bg is not None else "#2563eb"
                    ax_roi.scatter(pr[:, 0], pr[:, 1], s=4.5, c=c_roi, alpha=0.65)
            ax_roi.set_xlim(rx - roi_half, rx + roi_half)
            ax_roi.set_ylim(ry - roi_half, ry + roi_half)
            ax_roi.set_aspect("equal")
            ax_roi.set_title(
                f"D. Wall/Structure ROI Zoom (Z=0.35–2.6 m) · {n_roi} pts",
                fontsize=9.8,
                weight="bold",
            )
            ax_roi.set_xlabel("base_link +X (m)")
            ax_roi.set_ylabel("base_link +Y (m)")
            ax_roi.grid(True, alpha=0.32)
            if per_sensor:
                ax_roi.legend(fontsize=6.8, loc="upper right")
        else:
            ax_roi.text(
                0.5, 0.5, "Insufficient vertical wall points for ROI", ha="center"
            )
            ax_roi.set_title("D. Wall/Structure ROI Zoom", fontsize=9.8, weight="bold")
            ax_roi.axis("off")

    # Panel E: Ground Z distribution (p50 / |p95| / sigma)
    if ax_cdf is not None and has_cloud and pts_bg is not None:
        all_gz = pts_bg[np.abs(pts_bg[:, 2]) <= 0.25, 2] * 100.0
        if len(all_gz) >= 20:
            if per_sensor:
                for sname, (pts_s, scol) in per_sensor.items():
                    gz = pts_s[np.abs(pts_s[:, 2]) <= 0.25, 2] * 100.0
                    if len(gz) >= 10:
                        ax_cdf.hist(
                            gz,
                            bins=50,
                            range=(-25, 25),
                            density=True,
                            alpha=0.32,
                            color=scol,
                            label=f"{sname} (med={np.median(gz):+.1f}cm)",
                        )
            else:
                ax_cdf.hist(
                    all_gz,
                    bins=50,
                    range=(-25, 25),
                    density=True,
                    alpha=0.45,
                    color="#0284c7",
                    label="Ground points",
                )
            p50 = float(np.median(all_gz))
            p95_abs = float(np.percentile(np.abs(all_gz), 95))
            sig = float(np.std(all_gz))
            ax_cdf.axvline(0.0, color="#0f172a", lw=1.4)
            ax_cdf.set_xlim(-25, 25)
            ax_cdf.set_xlabel("Ground Point Z (cm, target 0)")
            ax_cdf.set_ylabel("Density")
            ax_cdf.set_title(
                f"E. Ground Z · p50={p50:+.1f} / |p95|={p95_abs:.1f} / σ={sig:.1f} cm",
                fontsize=9.5,
                weight="bold",
            )
            ax_cdf.grid(True, alpha=0.28)
            ax_cdf.legend(fontsize=6.7, loc="upper right")
        else:
            ax_cdf.text(0.5, 0.5, "Insufficient ground points (|Z|≤25cm)", ha="center")
            ax_cdf.axis("off")

    # Panel F (or D when no cloud): Cross-checks or physical KPI summary
    prefix = "F." if has_cloud else "D."
    labels: list[str] = []
    values: list[float] = []
    colors: list[str] = []
    if heading_audit.get("fwd_heading_minus_cog_deg") is not None:
        labels.append("gnss hdg-COG\n(FWD)")
        values.append(float(heading_audit["fwd_heading_minus_cog_deg"]))
        colors.append("#386cb0")
    if heading_audit.get("rev_heading_minus_cog_deg") is not None:
        labels.append("gnss hdg-COG\n(REV)")
        values.append(float(heading_audit["rev_heading_minus_cog_deg"]))
        colors.append("#4eb3d3")
    if motion_info.get("motion_yaw_in_imu_deg") is not None:
        labels.append("motion yaw\n(in IMU)")
        values.append(float(motion_info["motion_yaw_in_imu_deg"]))
        colors.append("#1b9e77")
    if rect_info.get("rect_yaw_in_imu_deg") is not None:
        labels.append("rect yaw\n(in IMU)")
        values.append(float(rect_info["rect_yaw_in_imu_deg"]))
        colors.append("#d95f02")
    if motion_info.get("motion_minus_rect_imu_free_deg") is not None:
        labels.append("motion - rect\n(no IMU)")
        values.append(float(motion_info["motion_minus_rect_imu_free_deg"]))
        colors.append("#e7298a")

    if len(values) >= 2:
        xp = np.arange(len(labels))
        ax_chk.bar(xp, values, color=colors, width=0.58)
        ax_chk.axhline(0.0, color="#333333", lw=0.8)
        ax_chk.axhline(0.3, color="#888888", ls="--", lw=0.8, label="±0.3° target")
        ax_chk.axhline(-0.3, color="#888888", ls="--", lw=0.8)
        v_max = max(abs(v) for v in values)
        pad = max(0.06, 0.08 * v_max)
        ax_chk.set_ylim(
            min(values + [-0.35]) - 0.25 * max(v_max, 0.5),
            max(values + [0.35]) + 0.25 * max(v_max, 0.5),
        )
        for i, v in enumerate(values):
            ax_chk.text(
                i,
                v + (pad if v >= 0 else -pad),
                f"{v:+.3f}°",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=8,
            )
        ax_chk.set_xticks(xp)
        ax_chk.set_xticklabels(labels, fontsize=8)
        ax_chk.set_ylabel("Angle (deg, +CCW)")
        ax_chk.set_title(
            f"{prefix} Heading / Motion / Rectangle Cross-Checks",
            fontsize=9.8,
            weight="bold",
        )
        ax_chk.legend(fontsize=8)
        ax_chk.grid(True, axis="y", alpha=0.3)
    else:
        shift_txt = (
            f"{ground_depth_shift_m:+.4f} m"
            if ground_depth_shift_m is not None
            else "n/a"
        )
        rect_txt = (
            f"{float(rect_info['rect_yaw_in_imu_deg']):+.3f}°"
            if rect_info.get("rect_yaw_in_imu_deg") is not None
            else "n/a"
        )
        kpi_lines = [
            "Physical Calibration Summary",
            "────────────────────────────────────",
            f"base → imu : [{ix:+.4f}, {iy:+.4f}, {iz:+.4f}] m",
            f"yaw_source : {yaw_source}  (rect yaw={rect_txt})",
            f"Z spread   : {z_sp:.2f} cm  (PASS ≤3 / REVIEW ≤5)",
            f"ground ΔZ  : {shift_txt}",
            "",
            "Corner LiDARs in base_link (RFU):",
        ]
        for cname, T_l in sorted(base_lidars.items()):
            px, py, pz = float(T_l[0, 3]), float(T_l[1, 3]), float(T_l[2, 3])
            kpi_lines.append(f"  {cname:<11s} ({px:+.2f}, {py:+.2f})  Z = {pz:.3f} m")
        kpi_lines += [
            "",
            "Checklist:",
            "  • BEV/ROI: walls crisp (no double-wall)",
            "  • Y-Z & X-Z: ground flat along Z=0",
            "  • Ground Z p50 ≈ 0 cm, |p95| tight",
            "  • IMU offset matches tape measure",
        ]
        ax_chk.text(
            0.04,
            0.94,
            "\n".join(kpi_lines),
            va="top",
            ha="left",
            family="monospace",
            fontsize=8.9,
            bbox={
                "boxstyle": "round,pad=0.6",
                "fc": "#f8fafc",
                "ec": "#cbd5e1",
                "lw": 1.1,
            },
        )
        ax_chk.set_title(
            f"{prefix} Physical Cross-Check Summary", fontsize=9.8, weight="bold"
        )
        ax_chk.axis("off")

    fig.suptitle(
        f"base_link → imu Rig Review  |  IMU=({ix:+.3f}, {iy:+.3f}, {iz:+.3f}) m  "
        f"|  Z spread={z_sp:.2f} cm",
        fontsize=12.5,
        weight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    out_p = diag_dir / "imu2base_review.png"
    fig.savefig(out_p)
    _materialize_review_figure(out_p, review_dir / "imu2base_review.png")
    plt.close(fig)
    return str(out_p.resolve())
