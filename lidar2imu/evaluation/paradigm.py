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

from pathlib import Path
from typing import Any

import numpy as np
import yaml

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
    metrics_path.write_text(yaml.safe_dump(metrics_payload, sort_keys=False))

    # 6. customer_summary.yaml
    verdict_map = {
        "pass": "accepted",
        "warning": "review_required",
        "fail": "rejected",
    }
    customer_summary = _sanitize(
        {
            "schema_version": 1,
            "module": module_name,
            "verdict": verdict_map.get(final_acceptance["status"], "review_required"),
            "release_ready": bool(final_acceptance["release_ready"]),
            "recommendation": final_acceptance["recommendation"],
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
    customer_summary_path = output_dir / "customer_summary.yaml"
    customer_summary_path.write_text(yaml.safe_dump(customer_summary, sort_keys=False))

    return {
        "calibrated_tf": str(calibrated_tf_path.resolve()),
        "metrics": str(metrics_path.resolve()),
        "customer_summary": str(customer_summary_path.resolve()),
        "extrinsics": ext_paths,
        "segment_ledger_csv": ledger_csv_path,
        "final_acceptance": final_acceptance,
        **acceptance_artifacts,
        **paradigm_artifacts,
        "plots": plot_paths,
    }
