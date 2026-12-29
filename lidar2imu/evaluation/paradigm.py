"""Shared Evaluation & Paradigm output writer for single-LiDAR and joint LiDAR-IMU.

Aligns `lidar2imu` (both single-LiDAR segmented calibration and dual-LiDAR joint
calibration) to the repository's shared `common/evaluation.py` review contract:
- `calibrated_tf.yaml` + `extrinsics/`
- `metrics.yaml`
- `customer_summary.yaml`
- `diagnostics/standardized_data.yaml`
- `diagnostics/data_quality.yaml`
- `diagnostics/acceptance_report.yaml`
- `diagnostics/status_summary.csv`
- `diagnostics/segment_ledger.csv`
- `diagnostics/visualization_index.yaml`
- diagnostic review plots
"""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

from common.evaluation import (
    build_final_acceptance,
    write_acceptance_artifacts,
    write_paradigm_artifacts,
    write_table_csv,
)
from lidar2lidar.extrinsic_io import (
    build_extrinsics_payload,
    extrinsics_filename,
    save_extrinsics_yaml,
)


def _sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def render_segment_plots(
    diagnostics_dir: Path,
    *,
    segment_rows: list[dict[str, Any]],
    joint_summary: dict[str, Any] | None = None,
    holdout_summary: dict[str, Any] | None = None,
) -> list[str]:
    """Generate headless review plots summarizing segments, drops, spread, and holdout."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    diagnostics_dir = Path(diagnostics_dir)
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    if segment_rows:
        labels = [str(r.get("segment_id", idx)) for idx, r in enumerate(segment_rows)]
        x = np.arange(len(labels))
        fig, axs = plt.subplots(
            3, 1, figsize=(max(9, len(labels) * 1.15), 9), sharex=True
        )

        durations = [float(r.get("duration_s") or 0.0) for r in segment_rows]
        motion_drop = [
            float(r.get("pre_motion_start_discarded_s") or 0.0) for r in segment_rows
        ]
        early_drop = [
            float(r.get("early_stop_truncated_s") or 0.0) for r in segment_rows
        ]
        colors = [
            "#2ca02c" if r.get("included_in_joint") else "#d62728" for r in segment_rows
        ]
        axs[0].bar(x, durations, color=colors, alpha=0.82, label="segment duration (s)")
        if any(v > 0 for v in motion_drop):
            axs[0].bar(
                x,
                motion_drop,
                color="#ff7f0e",
                alpha=0.85,
                label="pre-motion_start discarded (s)",
            )
        if any(v > 0 for v in early_drop):
            axs[0].bar(
                x,
                early_drop,
                bottom=motion_drop,
                color="#9467bd",
                alpha=0.85,
                label="early-stop truncated (s)",
            )
        axs[0].set_ylabel("seconds")
        axs[0].set_title("Per-segment duration, inclusion (green/red) & internal drops")
        axs[0].grid(True, alpha=0.3)
        axs[0].legend(loc="upper right", fontsize=8)

        left_deg = [float(r.get("left_turn_yaw_deg") or 0.0) for r in segment_rows]
        right_deg = [float(r.get("right_turn_yaw_deg") or 0.0) for r in segment_rows]
        w_bar = 0.36
        axs[1].bar(x - w_bar / 2, left_deg, width=w_bar, label="left turn (deg)")
        axs[1].bar(x + w_bar / 2, right_deg, width=w_bar, label="right turn (deg)")
        axs[1].axhline(60.0, color="gray", linestyle="--", linewidth=0.9)
        axs[1].set_ylabel("yaw (deg)")
        axs[1].set_title("Per-segment left/right turn excitation")
        axs[1].grid(True, alpha=0.3)
        axs[1].legend(loc="upper right", fontsize=8)

        acc_std = [float(r.get("acc_xy_std_m_s2") or 0.0) for r in segment_rows]
        max_wz = [float(r.get("max_abs_wz_rad_s") or 0.0) for r in segment_rows]
        ax2_r = axs[2].twinx()
        axs[2].bar(
            x - w_bar / 2,
            acc_std,
            width=w_bar,
            color="#1f77b4",
            label="acc_xy_std (m/s^2)",
        )
        ax2_r.bar(
            x + w_bar / 2, max_wz, width=w_bar, color="#17becf", label="max|wz| (rad/s)"
        )
        axs[2].set_ylabel("acc_xy_std (m/s^2)")
        ax2_r.set_ylabel("max|wz| (rad/s)")
        axs[2].set_xticks(x)
        axs[2].set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        axs[2].set_title("Planar acceleration & peak yaw-rate excitation")
        axs[2].grid(True, alpha=0.3)

        fig.tight_layout()
        p_overview = diagnostics_dir / "segment_overview.png"
        fig.savefig(p_overview, dpi=150)
        plt.close(fig)
        generated.append(str(p_overview))

    solved_rows = [
        r for r in segment_rows if r.get("single_translation_LI_m") is not None
    ]
    if solved_rows:
        labels = [str(r.get("segment_id")) for r in solved_rows]
        x = np.arange(len(labels))
        trans = np.asarray(
            [r["single_translation_LI_m"] for r in solved_rows], dtype=float
        )
        rot = np.asarray(
            [r["single_rotation_xyz_deg"] for r in solved_rows], dtype=float
        )
        taus = np.asarray(
            [float(r.get("single_time_offset_s") or 0.0) * 1e3 for r in solved_rows]
        )

        fig, axs = plt.subplots(
            3, 1, figsize=(max(9, len(labels) * 1.15), 8.5), sharex=True
        )
        for ax_idx, name in enumerate(("tx", "ty", "tz")):
            axs[0].plot(x, trans[:, ax_idx], "o-", label=f"{name} (m)")
        if joint_summary and joint_summary.get("translation_LI_m") is not None:
            jt = joint_summary["translation_LI_m"]
            for ax_idx, c in enumerate(("#1f77b4", "#ff7f0e", "#2ca02c")):
                axs[0].axhline(float(jt[ax_idx]), color=c, linestyle="--", alpha=0.6)
        axs[0].set_ylabel("translation (m)")
        axs[0].set_title("Per-segment T_LI vs joint estimate (dashed)")
        axs[0].grid(True, alpha=0.3)
        axs[0].legend(fontsize=8)

        for ax_idx, name in enumerate(("rx", "ry", "rz")):
            axs[1].plot(x, rot[:, ax_idx], "o-", label=f"{name} (deg)")
        axs[1].set_ylabel("Euler XYZ (deg)")
        axs[1].set_title("Per-segment rotation stability")
        axs[1].grid(True, alpha=0.3)
        axs[1].legend(fontsize=8)

        axs[2].plot(x, taus, "s-", color="#9467bd", label="single time offset (ms)")
        if joint_summary and joint_summary.get("time_offset_s") is not None:
            axs[2].axhline(
                float(joint_summary["time_offset_s"]) * 1e3,
                color="#9467bd",
                linestyle="--",
                label="joint time offset (ms)",
            )
        axs[2].set_ylabel("time offset (ms)")
        axs[2].set_xticks(x)
        axs[2].set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        axs[2].grid(True, alpha=0.3)
        axs[2].legend(fontsize=8)

        fig.tight_layout()
        p_cons = diagnostics_dir / "cross_segment_consistency.png"
        fig.savefig(p_cons, dpi=150)
        plt.close(fig)
        generated.append(str(p_cons))

    if holdout_summary and (
        holdout_summary.get("comparisons")
        or holdout_summary.get("acc_rmse_m_s2") is not None
    ):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        comps = holdout_summary.get("comparisons") or [
            {
                "label": "joint",
                "acc_rmse_m_s2": holdout_summary.get("acc_rmse_m_s2"),
                "acc_rmse_zero_translation_m_s2": holdout_summary.get(
                    "acc_rmse_zero_translation_m_s2"
                ),
            }
        ]
        names = [str(c.get("label", i)) for i, c in enumerate(comps)]
        vals = [float(c.get("acc_rmse_m_s2") or 0.0) for c in comps]
        zeros = [float(c.get("acc_rmse_zero_translation_m_s2") or 0.0) for c in comps]
        x = np.arange(len(names))
        ax.bar(x - 0.18, vals, width=0.36, label="calibrated acc RMSE (m/s^2)")
        if any(z > 0 for z in zeros):
            ax.bar(
                x + 0.18, zeros, width=0.36, label="zero-translation baseline (m/s^2)"
            )
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
        ax.set_ylabel("Holdout Acc RMSE (m/s^2)")
        ax.set_title("Out-of-sample Holdout Residual Comparison")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        p_hold = diagnostics_dir / "holdout_comparison.png"
        fig.savefig(p_hold, dpi=150)
        plt.close(fig)
        generated.append(str(p_hold))

    return generated


def _build_extrinsics_summary(
    extrinsics_list: list[dict[str, Any]],
) -> dict[str, Any]:
    sensors: list[dict[str, Any]] = []
    imu_origins: list[tuple[str, np.ndarray]] = []
    for item in extrinsics_list:
        parent = str(item["parent_frame"])
        child = str(item["child_frame"])
        mat = np.asarray(item["matrix"], dtype=np.float64)
        eul = Rot.from_matrix(mat[:3, :3]).as_euler("xyz", degrees=True)
        trans = mat[:3, 3]
        meta = item.get("metadata") or {}
        tau_s = meta.get("time_offset_s")
        sensors.append(
            {
                "parent_frame": parent,
                "child_frame": child,
                "rotation_xyz_deg": [round(float(v), 3) for v in eul],
                "translation_LI_m": [round(float(v), 4) for v in trans],
                "time_offset_ms": (
                    round(float(tau_s) * 1e3, 3) if tau_s is not None else None
                ),
            }
        )
        imu_origins.append((child, trans))

    baselines: list[dict[str, Any]] = []
    for i in range(len(imu_origins)):
        for j in range(i + 1, len(imu_origins)):
            c_i, t_i = imu_origins[i]
            c_j, t_j = imu_origins[j]
            baselines.append(
                {
                    "pair": f"{c_i} <-> {c_j}",
                    "distance_m": round(float(np.linalg.norm(t_i - t_j)), 4),
                }
            )
    return {"sensors": sensors, "baselines": baselines}


def _build_customer_guidance(
    final_acceptance: dict[str, Any],
) -> tuple[list[str], list[str], str]:
    reasons: list[str] = []
    guidance: list[str] = []
    vertical_z_note = "已具备垂直/俯仰激励或实测高度约束。"

    def _add_guide(text: str) -> None:
        if text not in guidance:
            guidance.append(text)

    for g in final_acceptance.get("gates", []):
        name = str(g.get("name", ""))
        status = str(g.get("status", "unknown"))
        ev = str(g.get("evidence", ""))
        if status == "pass":
            continue

        tag = "失败" if status == "fail" else "提示"
        if name == "l2l_coupling_health":
            reasons.append(f"[{tag}] 雷达间共同视野静态/低速结构耦合不足 ({ev})")
            _add_guide(
                "请在两雷达共同视野内包含垂直墙面、立柱或路灯杆的区域静止停放 5–10 秒"
                "（或以 <1 m/s 低速平稳通过），避免纯空旷无特征场地。"
            )
        elif name == "common_mode_excitation":
            reasons.append(f"[{tag}] 整体运动激励不足 ({ev})")
            if (
                "insufficient_bidirectional_turns" in ev
                or "asymmetric_turn_ratio" in ev
            ):
                _add_guide(
                    "请补充双向充分转弯动作（左转与右转累计均 >=90°，建议至少 2 个完整 8 字或 S 弯，"
                    "且左右转比例 >= 0.25）。"
                )
            if "low_planar_acceleration" in ev:
                _add_guide(
                    "请增加明显的起步加速与平稳刹车动作（水平加速度 95% 分位 >= 0.50 m/s²），"
                    "避免全程匀速行驶。"
                )
            if "low_peak_yaw_rate" in ev:
                _add_guide(
                    "请适当提高过弯角速度（峰值角速度 >= 0.20 rad/s ≈ 11.5°/s）。"
                )
            if "no_healthy_l2l_edge" in ev:
                _add_guide("请包含结构化静止/低速共视锚点段以约束雷达间相对外参。")
        elif name == "z_cm_observability":
            vertical_z_note = (
                "平地行驶无法仅凭平面运动独立观测整体高度 T_LI.z；当前 z 值依赖配置/地面高度先验，"
                "上车部署前请结合卷尺实测 IMU 与雷达离地高度核对。"
            )
            reasons.append(f"[{tag}] 平路采集垂直高度 T_LI.z 处于平面零空间 ({ev})")
            _add_guide(
                "若需动力学独立约束垂直高度，请补充带明显坡度起伏或连续减速带的路段；"
                "否则请实测 IMU 离地高度并传入 --imu-sensor-height 或 --z-cm-prior-m。"
            )
        elif name == "cross_segment_consistency":
            if (
                "single_segment" in ev
                or "segment_count=1" in ev
                or "'segment_count': 1" in ev
            ):
                reasons.append(f"[{tag}] 仅使用单段数据，缺少跨段重复性交叉验证 ({ev})")
                _add_guide(
                    "建议至少采集 2 段独立行程（或拆分多段）用于跨段一致性检验。"
                )
            elif "requires_joint_coupling" in ev or "weak_independent" in ev:
                reasons.append(
                    f"[{tag}] 短片段独立求解离散度较高，当前依赖多段联合耦合约束 ({ev})"
                )
                _add_guide(
                    "如条件允许，建议单次连续采集 >=45 秒且同时含左右转向的序列以增强单段独立可观性。"
                )
            else:
                reasons.append(f"[{tag}] 各段独立外参/时间偏移一致性偏差较大 ({ev})")
                if "Δτ=" in ev:
                    _add_guide(
                        "检测到段间时间偏移不一致，请检查雷达/IMU 的 PPS/PTP/NTP 硬件时间同步稳定性。"
                    )
                else:
                    _add_guide(
                        "请核对诊断图 cross_segment_consistency.png 中异常片段的运动激励或传感器安装稳固性。"
                    )
        elif name in ("data_coverage_and_retention", "segment_coverage"):
            reasons.append(f"[{tag}] 有效数据覆盖率不足或存在丢帧/截断 ({ev})")
            _add_guide(
                "请检查 diagnostics/segment_ledger.csv 与 dropped_scans.csv，排查雷达/IMU 断流、"
                "时间跳变或静止阶段过长问题后补采完整连续数据。"
            )
        elif name == "dynamics_and_gravity":
            reasons.append(f"[{tag}] 动力学拟合残差或加速度计零偏饱和异常 ({ev})")
            _add_guide(
                "请确认 IMU 坐标系与重力设置是否正确；如使用 GRIL 出现零偏饱和，建议优先使用 --solver-mode preint。"
            )
        elif name == "turn_imu_submap_sharpness":
            reasons.append(f"[{tag}] 纯 IMU 积分转弯子图墙面清晰度未达标 ({ev})")
            _add_guide(
                "请在包含清晰垂直建筑墙面的转弯路段重新验证或补采高结构化转弯数据。"
            )
        elif name == "independent_holdout":
            if "not_provided" in ev or "segs=0" in ev or ev.strip() == "segs=0":
                reasons.append(f"[{tag}] 尚未在独立未见留出集上完成五支柱验证 ({ev})")
                _add_guide(
                    "建议额外采集 1 段独立未参与标定的验证数据（含静止结构物+急转弯），"
                    "通过 --holdout-a / --holdout-b 或 --holdout-input 完成盲测验收。"
                )
            elif status == "warning":
                reasons.append(
                    f"[{tag}] 独立留出集存在复核告警，请查看五支柱图与点云 ({ev})"
                )
                _add_guide(
                    "请打开 calibration_report.html 下方留出集五支柱图及 "
                    "diagnostics/holdout_validation/pointclouds/*.pcd 复核墙面叠合与闭环残差。"
                )
            else:
                reasons.append(f"[{tag}] 独立留出集泛化检验未通过 ({ev})")
                _add_guide(
                    "外参未通过未见留出集检验，请勿直接上车；请按其它失败原因补采训练数据后重算。"
                )

    if not guidance:
        guidance.append(
            "所有必选与建议门禁均已通过，数据质量与几何一致性良好，可直接交付或归档。"
        )
    return reasons, guidance, vertical_z_note


def _write_customer_html_report(
    *,
    output_dir: Path,
    module_name: str,
    final_acceptance: dict[str, Any],
    extrinsics_summary: dict[str, Any],
    reasons: list[str],
    guidance: list[str],
    vertical_z_note: str,
    plot_paths: list[str],
    customer_summary_path: Path,
    calibrated_tf_path: Path,
) -> Path:
    status = str(final_acceptance.get("status", "warning"))
    badge_map = {
        "pass": ("PASS · 可直接交付使用", "#146c43", "#d1e7dd"),
        "warning": ("REVIEW · 有条件通过（请核对提示项）", "#997404", "#fff3cd"),
        "fail": ("REJECTED · 不通过（请按建议补采/排查）", "#b02a37", "#f8d7da"),
    }
    badge_text, fg_color, bg_color = badge_map.get(status, badge_map["warning"])

    ext_rows_html = []
    for s in extrinsics_summary.get("sensors", []):
        tau_str = (
            f"{s['time_offset_ms']:.3f} ms"
            if s["time_offset_ms"] is not None
            else "N/A"
        )
        ext_rows_html.append(
            "<tr>"
            f"<td>{html.escape(s['parent_frame'])} &rarr; {html.escape(s['child_frame'])}</td>"
            f"<td>{html.escape(str(s['rotation_xyz_deg']))}</td>"
            f"<td>{html.escape(str(s['translation_LI_m']))}</td>"
            f"<td>{html.escape(tau_str)}</td>"
            "</tr>"
        )
    for b in extrinsics_summary.get("baselines", []):
        ext_rows_html.append(
            "<tr>"
            f"<td>基线距离 ({html.escape(b['pair'])})</td>"
            "<td colspan='3'>"
            f"<b>{b['distance_m']:.4f} m</b>"
            "</td>"
            "</tr>"
        )

    gate_rows_html = []
    for g in final_acceptance.get("gates", []):
        st = str(g.get("status", "unknown"))
        st_color = {"pass": "#146c43", "warning": "#997404", "fail": "#b02a37"}.get(
            st, "#555"
        )
        gate_rows_html.append(
            "<tr>"
            f"<td>{html.escape(str(g.get('name')))}</td>"
            f"<td style='color:{st_color};font-weight:bold'>{html.escape(st.upper())}</td>"
            f"<td>{html.escape(str(g.get('severity', 'required')))}</td>"
            f"<td><code>{html.escape(str(g.get('evidence', '')))}</code></td>"
            "</tr>"
        )

    rel_plots: list[tuple[str, str]] = []
    seen_rel: set[str] = set()
    for p_str in plot_paths:
        p = Path(p_str)
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}:
            rel = os.path.relpath(p, output_dir)
            if rel not in seen_rel:
                seen_rel.add(rel)
                rel_plots.append((p.name, rel))

    img_blocks = [
        f"<div class='fig'><h4>{html.escape(name)}</h4>"
        f"<img src='{html.escape(rel)}' alt='{html.escape(name)}'/></div>"
        for name, rel in rel_plots
    ]
    reasons_li = (
        "".join(f"<li>{html.escape(r)}</li>" for r in reasons)
        or "<li>无异常告警项。</li>"
    )
    guide_li = "".join(f"<li>{html.escape(g)}</li>" for g in guidance)

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>LiDAR-IMU 标定验收报告 ({html.escape(module_name)})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px auto; max-width: 1100px; color: #222; line-height: 1.5; padding: 0 16px; }}
  .banner {{ padding: 16px 20px; border-radius: 8px; background: {bg_color}; color: {fg_color}; border: 1px solid {fg_color}; margin-bottom: 20px; }}
  .banner h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  .card {{ border: 1px solid #ddd; border-radius: 8px; padding: 16px; margin-bottom: 18px; background: #fff; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; }}
  th, td {{ border: 1px solid #e2e2e2; padding: 8px 10px; text-align: left; font-size: 13px; }}
  th {{ background: #f7f7f7; }}
  code {{ background: #f4f4f4; padding: 2px 5px; border-radius: 4px; font-size: 12px; }}
  .fig {{ margin: 14px 0; text-align: center; }}
  .fig img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 6px; }}
  .muted {{ color: #666; font-size: 13px; }}
</style>
</head>
<body>
  <div class="banner">
    <h1>{html.escape(badge_text)}</h1>
    <div>模块：<code>{html.escape(module_name)}</code> &nbsp;|&nbsp; 推荐结论：<code>{html.escape(str(final_acceptance.get('recommendation', '')))}</code></div>
  </div>

  <div class="card">
    <h2>1. 标定结果外参摘要</h2>
    <p class="muted">垂直高度说明：{html.escape(vertical_z_note)}</p>
    <table>
      <thead><tr><th>变换方向</th><th>旋转 XYZ (deg)</th><th>平移 t_LI (m)</th><th>时间同步偏移 τ</th></tr></thead>
      <tbody>{"".join(ext_rows_html)}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>2. 失败/告警原因与继续采集数据建议</h2>
    <h3>异常/告警说明</h3>
    <ul>{reasons_li}</ul>
    <h3>下一步操作与数据采集建议</h3>
    <ul>{guide_li}</ul>
  </div>

  <div class="card">
    <h2>3. 质量门禁明细</h2>
    <table>
      <thead><tr><th>门禁项</th><th>状态</th><th>级别</th><th>实测依据</th></tr></thead>
      <tbody>{"".join(gate_rows_html)}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>4. 文件目录说明（客户交付 vs 调试中间结果）</h2>
    <ul>
      <li><b>客户直接交付结果（当前目录）</b>：<code>calibration_report.html</code>（本报告）、<code>{html.escape(customer_summary_path.name)}</code>（验收单）、<code>{html.escape(calibrated_tf_path.name)}</code>、<code>extrinsics/</code>（可直接上车的外参 YAML）</li>
      <li><b>详细诊断图表与点云</b>：<code>diagnostics/</code>（含五支柱验证、<code>segment_ledger.csv</code>、<code>*.png</code> 图像及 <code>pointclouds/*.pcd</code> 点云，可用 CloudCompare 查看）</li>
      <li><b>研发调试与中间产物（隔离目录）</b>：<code>metrics.yaml</code>、<code>train_segments/</code>、<code>holdout_segments/</code>、<code>dual_segments/</code>、<code>runs/</code></li>
    </ul>
  </div>

  <div class="card">
    <h2>5. 可视化诊断图</h2>
    {"".join(img_blocks) if img_blocks else "<p class='muted'>本次未生成图片，请查看 diagnostics/ 目录。</p>"}
  </div>
</body>
</html>
"""
    report_path = output_dir / "calibration_report.html"
    report_path.write_text(html_doc, encoding="utf-8")
    return report_path


def write_lidar2imu_paradigm_outputs(
    *,
    output_dir: Path,
    module_name: str,
    representation: str,
    frames: dict[str, str],
    extrinsics_list: list[dict[str, Any]],
    data_accounting: dict[str, Any],
    segment_rows: list[dict[str, Any]],
    gates: list[dict[str, Any]],
    coarse_metrics: dict[str, Any],
    fine_metrics: dict[str, Any],
    pass_recommendation: str,
    review_recommendation: str,
    fail_recommendation: str,
    extra_visual_artifacts: list[str] | None = None,
    custom_plots: list[str] | None = None,
    analysis_details: dict[str, Any] | None = None,
    joint_plot_summary: dict[str, Any] | None = None,
    holdout_plot_summary: dict[str, Any] | None = None,
    customer_next_action: str = "review_lidar2imu_diagnostics",
) -> dict[str, Any]:
    """Emit the repository-wide standardized outputs and acceptance reports."""
    output_dir = Path(output_dir)
    diagnostics_dir = output_dir / "diagnostics"
    ext_dir = output_dir / "extrinsics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    ext_dir.mkdir(parents=True, exist_ok=True)

    # 1. Calibrated extrinsics (calibrated_tf.yaml + extrinsics/*.yaml)
    tf_entries = []
    ext_paths = {}
    for item in extrinsics_list:
        parent = str(item["parent_frame"])
        child = str(item["child_frame"])
        matrix = np.asarray(item["matrix"], dtype=np.float64)
        meta = _sanitize(item.get("metadata") or {})
        out_path = ext_dir / extrinsics_filename(parent, child)
        save_extrinsics_yaml(
            str(out_path),
            parent_frame=parent,
            child_frame=child,
            matrix=matrix,
            metrics=_sanitize(coarse_metrics),
            metadata=meta,
        )
        ext_paths[f"{parent}_to_{child}"] = str(out_path.resolve())
        tf_entries.append(
            build_extrinsics_payload(
                parent_frame=parent,
                child_frame=child,
                matrix=matrix,
                metrics=_sanitize(coarse_metrics),
                metadata=meta,
            )
        )

    calibrated_tf_path = output_dir / "calibrated_tf.yaml"
    calibrated_tf_path.write_text(
        yaml.safe_dump(
            {
                "base_frame": frames.get("imu", "imu"),
                "extrinsics": tf_entries,
            },
            sort_keys=False,
        )
    )

    # 2. Final acceptance & status_summary.csv via common.evaluation
    final_acceptance = build_final_acceptance(
        module=module_name,
        gates=gates,
        pass_recommendation=pass_recommendation,
        review_recommendation=review_recommendation,
        fail_recommendation=fail_recommendation,
    )
    acceptance_artifacts = write_acceptance_artifacts(
        diagnostics_dir, _sanitize(final_acceptance)
    )

    # 3. Segment ledger CSV & plots
    ledger_csv_path = write_table_csv(
        diagnostics_dir / "segment_ledger.csv",
        [_sanitize(row) for row in segment_rows],
    )
    if custom_plots is not None:
        plot_paths = list(custom_plots)
    else:
        plot_paths = render_segment_plots(
            diagnostics_dir,
            segment_rows=segment_rows,
            joint_summary=joint_plot_summary,
            holdout_summary=holdout_plot_summary,
        )
    analysis_details_path = None
    if analysis_details is not None:
        analysis_details_path = diagnostics_dir / "analysis_details.yaml"
        analysis_details_path.write_text(
            yaml.safe_dump(_sanitize(analysis_details), sort_keys=False)
        )

    # 4. Standardized data, data quality, visualization index via common.evaluation
    standardized_data = _sanitize(
        {
            "schema_version": 1,
            "module": module_name,
            "representation": representation,
            "frames": frames,
            "data_accounting": data_accounting,
            "segments": [
                {
                    "segment_id": r.get("segment_id"),
                    "source": r.get("source"),
                    "raw_scans": r.get("raw_scans"),
                    "retained_scans": r.get("retained_scans"),
                    "dropped_scans": r.get("dropped_scans"),
                    "eligible": r.get("eligible"),
                    "included_in_joint": r.get("included_in_joint"),
                }
                for r in segment_rows
            ],
        }
    )
    data_quality = _sanitize(
        {
            "schema_version": 1,
            "module": module_name,
            "status": final_acceptance["status"],
            "release_ready": final_acceptance["release_ready"],
            "quality_gates": final_acceptance["gates"],
            "coarse_statuses": coarse_metrics.get("statuses", {}),
            "data_accounting": {
                k: v for k, v in data_accounting.items() if k != "dropped_scans"
            },
            "segment_summary": segment_rows,
            "recommendation": final_acceptance["recommendation"],
        }
    )
    visual_review = list(plot_paths) + list(extra_visual_artifacts or [])
    if not visual_review:
        visual_review.append(
            "No plot artifacts were generated; inspect segment_ledger.csv and "
            "per-segment diagnostics."
        )
    visualization_index = _sanitize(
        {
            "schema_version": 1,
            "module": module_name,
            "layers": {
                "conclusion": [
                    acceptance_artifacts["acceptance_report"],
                    acceptance_artifacts["status_summary_csv"],
                ],
                "detail_metrics": [
                    str((output_dir / "metrics.yaml").resolve()),
                    ledger_csv_path,
                    *(
                        [str(analysis_details_path.resolve())]
                        if analysis_details_path is not None
                        else []
                    ),
                ],
                "visual_review": visual_review,
            },
            "manual_review": [
                "Inspect diagnostics/segment_ledger.csv for dropped scans, frontend skips, and per-segment gates.",
                "Verify cross-segment consistency and out-of-sample holdout residuals before trusting any extrinsic.",
                "Confirm IMU sensor height and gravity alignment independently; planar motion alone cannot observe T_LI.z.",
            ],
        }
    )
    paradigm_artifacts = write_paradigm_artifacts(
        diagnostics_dir,
        standardized_data=standardized_data,
        data_quality=data_quality,
        visualization_index=visualization_index,
    )

    # 5. metrics.yaml
    metrics_payload = _sanitize(
        {
            "schema_version": 1,
            "module": module_name,
            "summary": {
                **coarse_metrics,
                "final_acceptance_status": final_acceptance["status"],
                "release_ready": final_acceptance["release_ready"],
            },
            "coarse_metrics": coarse_metrics,
            "fine_metrics": fine_metrics,
            "final_acceptance": final_acceptance,
            "artifacts": {
                "calibrated_tf": str(calibrated_tf_path.resolve()),
                "extrinsics": ext_paths,
                "segment_ledger_csv": ledger_csv_path,
                **acceptance_artifacts,
                **paradigm_artifacts,
            },
        }
    )
    metrics_path = output_dir / "metrics.yaml"
    metrics_path.write_text(
        yaml.safe_dump(metrics_payload, sort_keys=False, allow_unicode=True)
    )

    # 6. customer_summary.yaml + standalone calibration_report.html
    verdict_map = {
        "pass": "accepted",
        "warning": "review_required",
        "fail": "rejected",
    }
    ext_summary = _build_extrinsics_summary(extrinsics_list)
    reasons, guidance, vertical_z_note = _build_customer_guidance(final_acceptance)
    all_plot_imgs = list(plot_paths) + [
        p
        for p in (extra_visual_artifacts or [])
        if str(p).lower().endswith((".png", ".jpg", ".jpeg", ".svg"))
    ]
    customer_summary_path = output_dir / "customer_summary.yaml"
    customer_report_html_path = _write_customer_html_report(
        output_dir=output_dir,
        module_name=module_name,
        final_acceptance=final_acceptance,
        extrinsics_summary=ext_summary,
        reasons=reasons,
        guidance=guidance,
        vertical_z_note=vertical_z_note,
        plot_paths=all_plot_imgs,
        customer_summary_path=customer_summary_path,
        calibrated_tf_path=calibrated_tf_path,
    )
    customer_summary = _sanitize(
        {
            "schema_version": 1,
            "module": module_name,
            "verdict": verdict_map.get(final_acceptance["status"], "review_required"),
            "release_ready": bool(final_acceptance["release_ready"]),
            "recommendation": final_acceptance["recommendation"],
            "customer_report_html": str(customer_report_html_path.resolve()),
            "extrinsics_summary": {
                **ext_summary,
                "vertical_z_note": vertical_z_note,
            },
            "gate_overview": [
                {
                    "gate": g.get("name"),
                    "status": g.get("status"),
                    "severity": g.get("severity"),
                    "evidence": g.get("evidence"),
                }
                for g in final_acceptance.get("gates", [])
            ],
            "failure_and_warning_reasons": reasons,
            "capture_guidance": guidance,
            "key_metrics": {
                "segment_count": len(segment_rows),
                "included_segments": sum(
                    1 for r in segment_rows if r.get("included_in_joint")
                ),
                "coverage_ratio_all_segments": data_accounting.get(
                    "coverage_ratio_all_segments"
                ),
                "dropped_scans_count": data_accounting.get("dropped_scans_count"),
                "acceptance_status": final_acceptance["status"],
            },
            "next_action": customer_next_action,
            "output_layout": {
                "customer_deliverables": [
                    str(customer_report_html_path.resolve()),
                    str(customer_summary_path.resolve()),
                    str(calibrated_tf_path.resolve()),
                    str(ext_dir.resolve()),
                ],
                "developer_debug_and_intermediates": [
                    str(diagnostics_dir.resolve()),
                    str(metrics_path.resolve()),
                    "train_segments/ | holdout_segments/ | dual_segments/ | runs/",
                ],
            },
            "developer_diagnostics": {
                "metrics": str(metrics_path.resolve()),
                "standardized_data": paradigm_artifacts["standardized_data"],
                "data_quality": paradigm_artifacts["data_quality"],
                "acceptance_report": acceptance_artifacts["acceptance_report"],
                "segment_ledger": ledger_csv_path,
                "visualization_index": paradigm_artifacts["visualization_index"],
            },
        }
    )
    customer_summary_path.write_text(
        yaml.safe_dump(customer_summary, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    return {
        "calibrated_tf": str(calibrated_tf_path.resolve()),
        "metrics": str(metrics_path.resolve()),
        "customer_summary": str(customer_summary_path.resolve()),
        "customer_report_html": str(customer_report_html_path.resolve()),
        "extrinsics": ext_paths,
        "segment_ledger_csv": ledger_csv_path,
        "final_acceptance": final_acceptance,
        **acceptance_artifacts,
        **paradigm_artifacts,
        "plots": plot_paths,
    }
