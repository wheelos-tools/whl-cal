"""Command-line entrypoint for GRIL migration and A/B evidence."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

from common.evaluation import write_table_csv
from lidar2imu.adapters import create_adapter, supported_input_types
from lidar2imu.adapters.base import AdapterConfig
from lidar2imu.algorithms.gril.frontend_runner import (
    NativeFrontendRunConfig,
    run_native_frontend,
)
from lidar2imu.algorithms.gril.full_runner import NativeFullRunConfig, run_full_native
from lidar2imu.algorithms.gril.native_runner import (
    NativeBatchRunConfig,
    run_native_batch,
)
from lidar2imu.algorithms.imu2base_calib import Imu2BaseConfig, calibrate_imu2base
from lidar2imu.algorithms.joint_dual_calib import (
    DualSegmentSpec,
    JointCalibrationConfig,
    MultiSegmentSpec,
    run_joint_dual_calibration,
    run_joint_dual_calibration_segmented,
    run_joint_multi_calibration_segmented,
)
from lidar2imu.algorithms.segmented_calib import (
    SegmentedCalibConfig,
    SegmentedCalibrationConfig,
    calibrate_segments,
    run_segmented_calibration,
)
from lidar2imu.algorithms.segmented_dual_calib import (
    SegmentedDualCalibrationConfig,
    calibrate_dual_segments,
)
from lidar2imu.dataset_io import load_dataset, write_dataset
from lidar2imu.evaluation import write_input_contract
from lidar2imu.evaluation.abtest import build_abtest_report, write_abtest_report
from lidar2imu.evaluation.comparison import (
    compare_datasets,
    compare_results,
    parse_gril_result,
)
from lidar2imu.evaluation.dual_sensor_diagnostics import (
    evaluate_dual_lidar2imu_diagnostics,
)
from lidar2imu.evaluation.migration_review import (
    build_full_ab_review,
    write_full_ab_review,
)
from lidar2imu.evaluation.quality_gates import (
    evaluate_run_quality_gates,
    write_quality_gate_report,
)
from lidar2imu.evaluation.segment_diagnostics import (
    SegmentScreeningConfig as DiagnosticSegmentScreeningConfig,
)
from lidar2imu.evaluation.segment_diagnostics import screen_segments
from lidar2imu.reference.gril.identity import REFERENCE
from lidar2imu.reference.gril.runner import ReferenceRunConfig, run_reference
from lidar2imu.segmentation import SegmentScreeningConfig, prepare_segmented_inputs
from lidar2imu.segments import extract_segment


def _default_gril_executable() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "third_party"
        / "gril_native"
        / "build"
        / "gril_native_full_frontend"
    )


def _resolve_gril_executable(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    env_exec = os.environ.get("GRIL_EXECUTABLE")
    if env_exec:
        return Path(env_exec)
    candidate = _default_gril_executable()
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate
    raise FileNotFoundError(
        "Native GRIL executable is required; build "
        "third_party/gril_native/build/gril_native_full_frontend and pass "
        "--executable or set GRIL_EXECUTABLE"
    )


def _write_yaml(value: dict, path: Path | None) -> None:
    text = yaml.safe_dump(value, sort_keys=False)
    if path is None:
        print(text, end="")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(path)


def _prepare(args: argparse.Namespace) -> None:
    config = AdapterConfig(
        inputs=tuple(args.input),
        lidar_topic=args.lidar_topic,
        imu_topic=args.imu_topic,
        scan_lines=args.scan_lines,
        start_ns=None if args.start_sec is None else int(args.start_sec * 1e9),
        end_ns=None if args.end_sec is None else int(args.end_sec * 1e9),
        core_record_ingress=args.core_record_ingress,
    )
    dataset = create_adapter(args.input_type, config).read()
    manifest = write_dataset(dataset, args.output_dir)
    write_input_contract(dataset, args.output_dir)
    print(manifest)


def _prepare_segment(args: argparse.Namespace) -> None:
    manifest_path = args.input if args.input.is_file() else args.input / "dataset.yaml"
    if args.output_dir.exists():
        raise FileExistsError(f"Segment output already exists: {args.output_dir}")
    dataset = load_dataset(manifest_path)
    segment = extract_segment(
        dataset,
        start_ns=args.start_ns,
        end_ns=args.end_ns,
        max_lidar_gap_ns=args.max_lidar_gap_ns,
        max_imu_gap_ns=args.max_imu_gap_ns,
        parent_manifest=manifest_path,
    )
    manifest = write_dataset(segment, args.output_dir)
    write_input_contract(segment, args.output_dir)
    print(manifest)


def _compare_datasets(args: argparse.Namespace) -> None:
    result = compare_datasets(
        load_dataset(args.left),
        load_dataset(args.right),
        point_tolerance=args.point_tolerance,
        point_time_tolerance_s=args.point_time_tolerance_s,
        imu_tolerance=args.imu_tolerance,
    )
    _write_yaml(result, args.output)
    if result["verdict"] != "equivalent":
        raise SystemExit(2)


def _compare_results(args: argparse.Namespace) -> None:
    result = compare_results(
        parse_gril_result(args.reference),
        parse_gril_result(args.candidate),
        rotation_tolerance_deg=args.rotation_tolerance_deg,
        translation_tolerance_m=args.translation_tolerance_m,
        time_tolerance_s=args.time_tolerance_s,
    )
    _write_yaml(result, args.output)
    if result["verdict"] != "equivalent":
        raise SystemExit(2)


def _abtest(args: argparse.Namespace) -> None:
    report = build_abtest_report(
        args.reference_dataset,
        args.candidate_dataset,
        args.reference_result,
        args.candidate_result,
        args.reference_config,
        args.candidate_config,
        args.reference_trace,
        args.candidate_trace,
        point_tolerance=args.point_tolerance,
        point_time_tolerance_s=args.point_time_tolerance_s,
        imu_tolerance=args.imu_tolerance,
        rotation_tolerance_deg=args.rotation_tolerance_deg,
        translation_tolerance_m=args.translation_tolerance_m,
        time_tolerance_s=args.time_tolerance_s,
    )
    output = write_abtest_report(report, args.output_dir)
    print(output)
    if report["verdict"] != "equivalent":
        raise SystemExit(2)


def _run_reference(args: argparse.Namespace) -> None:
    run_reference(
        ReferenceRunConfig(
            record_files=tuple(args.record_file),
            output_dir=args.output_dir,
            lidar_topic=args.lidar_topic,
            imu_topic=args.imu_topic,
            pose_topic=args.pose_topic,
            tf_parent=args.tf_parent,
            tf_child=args.tf_child,
            scan_lines=args.scan_lines,
            runs=args.runs,
            workspace=args.workspace,
            image=args.image,
            skip_submap=args.skip_submap,
        )
    )


def _run_native_batch(args: argparse.Namespace) -> None:
    result = run_native_batch(
        NativeBatchRunConfig(
            executable=args.executable,
            trace=args.trace,
            gril_config=args.config,
            output_dir=args.output_dir,
        )
    )
    print(result)


def _run_native_frontend_trace(args: argparse.Namespace) -> None:
    dataset_dir = args.output_dir / "dataset"
    adapter_config = AdapterConfig(
        inputs=tuple(args.input),
        lidar_topic=args.lidar_topic,
        imu_topic=args.imu_topic,
        scan_lines=args.scan_lines,
        start_ns=None,
        end_ns=None,
        core_record_ingress=args.core_record_ingress,
    )
    dataset = create_adapter(args.input_type, adapter_config).read()
    manifest = write_dataset(dataset, dataset_dir)
    write_input_contract(dataset, dataset_dir)
    result = run_native_frontend(
        NativeFrontendRunConfig(
            dataset=manifest,
            gril_config=args.config,
            frontend_event_executable=args.frontend_event_executable,
            ground_executable=args.ground_executable,
            output_dir=args.output_dir / "frontend",
            scan_count=args.scan_count,
        )
    )
    print(result)


def _run_native_full(args: argparse.Namespace) -> None:
    if args.input_type == "canonical":
        if len(args.input) != 1:
            raise ValueError("canonical input accepts exactly one --input")
        dataset_manifest = args.input[0]
    else:
        dataset_dir = args.output_dir / "dataset"
        adapter_config = AdapterConfig(
            inputs=tuple(args.input),
            lidar_topic=args.lidar_topic,
            imu_topic=args.imu_topic,
            scan_lines=args.scan_lines,
            start_ns=None,
            end_ns=None,
            core_record_ingress=args.core_record_ingress,
        )
        dataset = create_adapter(args.input_type, adapter_config).read()
        dataset_manifest = write_dataset(dataset, dataset_dir)
        write_input_contract(dataset, dataset_dir)

    result = run_full_native(
        NativeFullRunConfig(
            dataset=dataset_manifest,
            gril_config=args.config,
            executable=args.executable,
            output_dir=args.output_dir,
            batch_executable=args.batch_executable,
            start_scan=args.start_scan,
            scan_count=args.scan_count,
            gap_policy=args.gap_policy,
            forward_gap_s=args.forward_gap_s,
            configured_time_lag_s=args.configured_time_lag_s,
            ikd_rebuild=args.ikd_rebuild,
            cut_mode=args.cut_mode,
            min_cut_points=args.min_cut_points,
            cut_frame_num=args.cut_frame_num,
            odom_ground_mode=args.odom_ground_mode,
            min_effective_features=args.min_effective_features,
            ahrs_imu_hz=args.ahrs_imu_hz,
            ahrs_dt_mode=args.ahrs_dt_mode,
            motion_start_min_speed_mps=args.motion_start_min_speed_mps,
            motion_start_min_omega_rad_s=args.motion_start_min_omega_rad_s,
            min_accum_duration_s=args.min_accum_duration_s,
            max_accum_duration_s=args.max_accum_duration_s,
            eof_policy=args.eof_policy,
            cleanup_native_input=args.cleanup_native_input,
        )
    )
    print(result)


def _review_full(args: argparse.Namespace) -> None:
    report = build_full_ab_review(
        reference_trace_archive_path=args.reference_trace_archive,
        reference_result_path=args.reference_result,
        reference_config_path=args.reference_config,
        candidate_manifest_path=args.candidate_manifest,
        repeat_manifest_path=args.repeat_manifest,
        evidence_path=args.evidence,
    )
    review, summary = write_full_ab_review(report, args.output_dir)
    print(review)
    print(summary)


def _add_prepare(subparsers) -> None:
    parser = subparsers.add_parser(
        "prepare", help="Convert record or ROS1 bag input to the canonical dataset"
    )
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--input-type", choices=supported_input_types(), required=True)
    parser.add_argument("--core-record-ingress", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--lidar-topic",
        default="/apollo/sensor/vanjeelidar/up/PointCloud2",
    )
    parser.add_argument("--imu-topic", default="/apollo/sensor/gnss/imu")
    parser.add_argument("--scan-lines", type=int, default=16)
    parser.add_argument("--start-sec", type=float)
    parser.add_argument("--end-sec", type=float)
    parser.set_defaults(handler=_prepare)


def _add_prepare_segment(subparsers) -> None:
    parser = subparsers.add_parser(
        "prepare-segment", help="Extract a bounded canonical research segment"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-ns", type=int, required=True)
    parser.add_argument("--end-ns", type=int, required=True)
    parser.add_argument("--max-lidar-gap-ns", type=int, required=True)
    parser.add_argument("--max-imu-gap-ns", type=int, required=True)
    parser.set_defaults(handler=_prepare_segment)


def _add_dataset_comparison(subparsers) -> None:
    parser = subparsers.add_parser(
        "compare-datasets", help="Compare two canonical adapter outputs"
    )
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--point-tolerance", type=float, default=1e-6)
    parser.add_argument("--point-time-tolerance-s", type=float, default=1e-8)
    parser.add_argument("--imu-tolerance", type=float, default=1e-12)
    parser.set_defaults(handler=_compare_datasets)


def _add_result_comparison(subparsers) -> None:
    parser = subparsers.add_parser(
        "compare-results", help="Compare frozen and ROS-free GRIL result files"
    )
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rotation-tolerance-deg", type=float, default=0.2)
    parser.add_argument("--translation-tolerance-m", type=float, default=0.03)
    parser.add_argument("--time-tolerance-s", type=float, default=0.001)
    parser.set_defaults(handler=_compare_results)


def _add_abtest(subparsers) -> None:
    parser = subparsers.add_parser(
        "abtest", help="Build one frozen-reference versus native GRIL report"
    )
    parser.add_argument("--reference-dataset", type=Path, required=True)
    parser.add_argument("--candidate-dataset", type=Path, required=True)
    parser.add_argument("--reference-result", type=Path, required=True)
    parser.add_argument("--candidate-result", type=Path, required=True)
    parser.add_argument("--reference-config", type=Path, required=True)
    parser.add_argument("--candidate-config", type=Path, required=True)
    parser.add_argument("--reference-trace", type=Path, required=True)
    parser.add_argument("--candidate-trace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--point-tolerance", type=float, default=1e-6)
    parser.add_argument("--point-time-tolerance-s", type=float, default=1e-8)
    parser.add_argument("--imu-tolerance", type=float, default=1e-12)
    parser.add_argument("--rotation-tolerance-deg", type=float, default=0.2)
    parser.add_argument("--translation-tolerance-m", type=float, default=0.03)
    parser.add_argument("--time-tolerance-s", type=float, default=0.001)
    parser.set_defaults(handler=_abtest)


def _add_reference_run(subparsers) -> None:
    parser = subparsers.add_parser(
        "run-reference",
        help="Run the frozen ROS-GRIL container reference",
    )
    parser.add_argument("--record-file", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--lidar-topic",
        default="/apollo/sensor/vanjeelidar/up/PointCloud2",
    )
    parser.add_argument("--imu-topic", default="/apollo/sensor/gnss/imu")
    parser.add_argument("--pose-topic", default="/apollo/sensor/gnss/odometry")
    parser.add_argument("--tf-parent", default="imu")
    parser.add_argument("--tf-child", default="vanjeelidar_up")
    parser.add_argument("--scan-lines", type=int, default=16)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument(
        "--workspace", type=Path, default=Path(".cache/gril-validation")
    )
    parser.add_argument("--image", default="gril-calib-validation:2026-08")
    parser.add_argument("--skip-submap", action="store_true")
    parser.set_defaults(handler=_run_reference)


def _add_native_batch_run(subparsers) -> None:
    parser = subparsers.add_parser(
        "run-native-batch",
        help="Replay a reference batch trace through the ROS-free GRIL core",
    )
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.set_defaults(handler=_run_native_batch)


def _add_native_frontend_trace_run(subparsers) -> None:
    parser = subparsers.add_parser(
        "run-native-frontend-trace",
        help="Run only preprocessing/sync/Patchwork migration traces",
    )
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument(
        "--input-type", choices=supported_input_types(), default="record"
    )
    parser.add_argument("--core-record-ingress", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--frontend-event-executable", type=Path, required=True)
    parser.add_argument("--ground-executable", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scan-count", type=int, default=21)
    parser.add_argument(
        "--lidar-topic",
        default="/apollo/sensor/vanjeelidar/up/PointCloud2",
    )
    parser.add_argument("--imu-topic", default="/apollo/sensor/gnss/imu")
    parser.add_argument("--scan-lines", type=int, default=16)
    parser.set_defaults(handler=_run_native_frontend_trace)


def _add_native_full_run(subparsers) -> None:
    parser = subparsers.add_parser(
        "run-native-frontend",
        aliases=("run-native",),
        help="Run complete ROS-free GRIL from record, bag, or canonical input",
    )
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument(
        "--input-type",
        choices=(*supported_input_types(), "canonical"),
        default="record",
    )
    parser.add_argument("--core-record-ingress", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument(
        "--batch-executable",
        type=Path,
        help="Defaults to gril_native_batch beside --executable",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--start-scan",
        type=int,
        default=0,
        help="0-based scan index to start window extraction; default 0",
    )
    parser.add_argument(
        "--scan-count",
        type=int,
        help="Limit scans for deterministic debugging; default consumes all",
    )
    parser.add_argument(
        "--gap-policy",
        choices=("golden", "reset"),
        default="golden",
        help="golden preserves frozen semantics; reset is explicit production mode",
    )
    parser.add_argument(
        "--forward-gap-s",
        type=float,
        help="Required reset threshold when --gap-policy=reset",
    )
    parser.add_argument("--configured-time-lag-s", type=float, default=0.0)
    parser.add_argument(
        "--ikd-rebuild",
        choices=("async", "sync"),
        default="async",
    )
    parser.add_argument(
        "--cut-mode",
        choices=("equal_count", "equal_time"),
        default="equal_count",
    )
    parser.add_argument("--min-cut-points", type=int, default=0)
    parser.add_argument("--cut-frame-num", type=int)
    parser.add_argument(
        "--odom-ground-mode",
        choices=("golden", "disabled"),
        default="golden",
    )
    parser.add_argument("--min-effective-features", type=int, default=0)
    parser.add_argument("--ahrs-imu-hz", type=int, default=200)
    parser.add_argument(
        "--ahrs-dt-mode",
        choices=("package_reset", "continuous"),
        default="package_reset",
    )
    parser.add_argument("--motion-start-min-speed-mps", type=float, default=0.0)
    parser.add_argument("--motion-start-min-omega-rad-s", type=float, default=0.0)
    parser.add_argument("--min-accum-duration-s", type=float, default=0.0)
    parser.add_argument("--max-accum-duration-s", type=float, default=0.0)
    parser.add_argument(
        "--eof-policy",
        choices=("fail", "calibrate"),
        default="fail",
    )
    parser.add_argument(
        "--cleanup-native-input",
        action="store_true",
        help="Remove temporary native_dataset_v1.bin after recording its SHA-256",
    )
    parser.add_argument(
        "--lidar-topic",
        default="/apollo/sensor/vanjeelidar/up/PointCloud2",
    )
    parser.add_argument("--imu-topic", default="/apollo/sensor/gnss/imu")
    parser.add_argument("--scan-lines", type=int, default=16)
    parser.set_defaults(handler=_run_native_full)


def _add_full_review(subparsers) -> None:
    parser = subparsers.add_parser(
        "review-full",
        help="Read completed GRIL artifacts and write a migration-only review",
    )
    parser.add_argument("--reference-trace-archive", type=Path, required=True)
    parser.add_argument("--reference-result", type=Path, required=True)
    parser.add_argument("--reference-config", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--repeat-manifest", type=Path, required=True)
    parser.add_argument(
        "--evidence",
        type=Path,
        required=True,
        help="Read-only component and physical-validation evidence YAML",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.set_defaults(handler=_review_full)


def _evaluate_quality_gates(args: argparse.Namespace) -> None:
    report = evaluate_run_quality_gates(
        args.run_dir,
        repeat_run_dirs=args.repeat_run_dir,
        seed_run_dirs=args.seed_run_dir,
        window_run_dirs=args.window_run_dir,
        holdout_batch_trace=args.holdout_batch_trace,
    )
    if args.output is not None:
        print(write_quality_gate_report(report, args.output))
    else:
        _write_yaml(report, None)


def _add_quality_gates(subparsers) -> None:
    parser = subparsers.add_parser(
        "evaluate-quality-gates",
        help=(
            "Evaluate post-run data sufficiency, excitation, observability, "
            "repeatability, and holdout gates"
        ),
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--repeat-run-dir", type=Path, action="append")
    parser.add_argument("--seed-run-dir", type=Path, action="append")
    parser.add_argument("--window-run-dir", type=Path, action="append")
    parser.add_argument("--holdout-batch-trace", type=Path)
    parser.add_argument("--output", type=Path)
    parser.set_defaults(handler=_evaluate_quality_gates)


def _evaluate_dual_diagnostics(args: argparse.Namespace) -> None:
    evaluate_dual_lidar2imu_diagnostics(
        dataset_a=args.dataset_a,
        run_dir_a=args.run_dir_a,
        dataset_b=args.dataset_b,
        run_dir_b=args.run_dir_b,
        output_dir=args.output_dir,
        label_a=args.label_a,
        label_b=args.label_b,
        static_time_s=args.static_time_s,
        turn_time_s=args.turn_time_s,
        extrinsic_a_yaml=args.extrinsic_a_yaml,
        extrinsic_b_yaml=args.extrinsic_b_yaml,
    )
    print(args.output_dir / "dual_diagnostics.yaml")


def _add_dual_diagnostics(subparsers) -> None:
    parser = subparsers.add_parser(
        "evaluate-dual-diagnostics",
        help=(
            "Run 5-pillar dual-LiDAR-to-IMU visual and quantitative diagnostics "
            "(colored PCDs, 2D slices, turn IMU submap, L2L loop, gravity, dynamics)"
        ),
    )
    parser.add_argument("--dataset-a", type=Path, required=True)
    parser.add_argument("--run-dir-a", type=Path, required=True)
    parser.add_argument("--dataset-b", type=Path, required=True)
    parser.add_argument("--run-dir-b", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label-a", default="left_front")
    parser.add_argument("--label-b", default="right_back")
    parser.add_argument("--static-time-s", type=float)
    parser.add_argument("--turn-time-s", type=float)
    parser.add_argument("--extrinsic-a-yaml", type=Path)
    parser.add_argument("--extrinsic-b-yaml", type=Path)
    parser.set_defaults(handler=_evaluate_dual_diagnostics)


def _resolve_capture_input_groups(
    raw_inputs: list[Path], input_type: str
) -> tuple[list[tuple[Path, ...]], list[str]]:
    """Group multi-shard record paths by capture stem without merging distinct sessions."""
    import re

    groups: list[tuple[Path, ...]] = []
    labels: list[str] = []
    for raw in raw_inputs:
        raw_str = str(raw)
        if "," in raw_str:
            parts = tuple(Path(p.strip()) for p in raw_str.split(",") if p.strip())
            groups.append(parts)
            stem = re.sub(r"\.record\.\d+$", "", parts[0].name)
            labels.append(stem or parts[0].stem)
            continue
        if input_type == "record" and raw.is_dir():
            from lidar2lidar.record_utils import discover_record_files

            discovered = [Path(p) for p in discover_record_files(str(raw))]
            by_stem: dict[str, list[Path]] = {}
            for p in discovered:
                stem = re.sub(r"\.record\.\d+$", "", p.name)
                by_stem.setdefault(stem, []).append(p)
            for stem, files in sorted(by_stem.items()):
                groups.append(tuple(sorted(files)))
                labels.append(stem)
            continue
        if input_type == "record" and re.search(r"\.record\.\d+$", raw.name):
            stem = re.sub(r"\.record\.\d+$", "", raw.name)
            if groups and labels and labels[-1] == stem:
                groups[-1] = (*groups[-1], raw)
            else:
                groups.append((raw,))
                labels.append(stem)
            continue
        groups.append((raw,))
        if raw.name == "dataset.yaml":
            lbl = (
                raw.parent.parent.name
                if raw.parent.name == "dataset"
                else raw.parent.name
            )
        else:
            lbl = raw.stem
        labels.append(lbl)
    return groups, labels


def _prepare_segments(args: argparse.Namespace) -> None:
    screening = SegmentScreeningConfig(
        max_lidar_gap_s=args.max_lidar_gap_s,
        max_imu_gap_s=args.max_imu_gap_s,
        min_segment_scans=args.min_segment_scans,
        min_segment_duration_s=args.min_segment_duration_s,
        min_eligible_duration_s=args.min_eligible_duration_s,
    )
    input_groups, labels = _resolve_capture_input_groups(args.input, args.input_type)
    ledger = prepare_segmented_inputs(
        input_groups,
        input_type=args.input_type,
        lidar_topic=args.lidar_topic,
        imu_topic=args.imu_topic,
        scan_lines=args.scan_lines,
        output_dir=args.output_dir,
        core_record_ingress=args.core_record_ingress,
        config=screening,
        source_labels=labels,
    )
    ledger_path = args.output_dir / "segment_audit.yaml"
    _write_yaml(ledger, ledger_path)
    write_table_csv(
        args.output_dir / "dropped_scans.csv",
        ledger["data_accounting"]["dropped_scans"],
    )


def _add_prepare_segments(subparsers) -> None:
    parser = subparsers.add_parser(
        "prepare-segments",
        help="Automatically audit, split around gaps/anomalies, and screen continuous segments",
    )
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument(
        "--input-type",
        choices=(*supported_input_types(), "canonical"),
        default="record",
    )
    parser.add_argument("--core-record-ingress", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--lidar-topic",
        default="/apollo/sensor/hesai/main_front/PointCloud2",
    )
    parser.add_argument("--imu-topic", default="/apollo/sensor/gnss/imu")
    parser.add_argument("--scan-lines", type=int, default=40)
    parser.add_argument("--max-lidar-gap-s", type=float, default=0.25)
    parser.add_argument("--max-imu-gap-s", type=float, default=0.05)
    parser.add_argument("--min-segment-scans", type=int, default=100)
    parser.add_argument("--min-segment-duration-s", type=float, default=10.0)
    parser.add_argument("--min-eligible-duration-s", type=float, default=50.0)
    parser.set_defaults(handler=_prepare_segments)


def _calibrate_segmented(args: argparse.Namespace) -> None:
    executable = _resolve_gril_executable(args.executable)
    multi_batch_exec = (
        args.multi_batch_executable
        if args.multi_batch_executable is not None
        else executable.with_name("gril_native_multi_batch")
    )
    screening = SegmentScreeningConfig(
        max_lidar_gap_s=args.max_lidar_gap_s,
        max_imu_gap_s=args.max_imu_gap_s,
        min_segment_scans=args.min_segment_scans,
        min_segment_duration_s=args.min_segment_duration_s,
        min_eligible_duration_s=args.min_eligible_duration_s,
    )
    cfg = SegmentedCalibConfig(
        gril_config=args.config,
        full_frontend_executable=executable,
        multi_batch_executable=multi_batch_exec,
        batch_executable=args.batch_executable,
        core_record_ingress=args.core_record_ingress,
        input_type=args.input_type,
        lidar_topic=args.lidar_topic,
        imu_topic=args.imu_topic,
        scan_lines=args.scan_lines,
        screening=screening,
        ikd_rebuild=args.ikd_rebuild,
        cut_mode=args.cut_mode,
        min_cut_points=args.min_cut_points,
        cut_frame_num=args.cut_frame_num,
        odom_ground_mode=args.odom_ground_mode,
        min_effective_features=args.min_effective_features,
        ahrs_imu_hz=args.ahrs_imu_hz,
        ahrs_dt_mode=args.ahrs_dt_mode,
        eof_policy=args.eof_policy,
        cleanup_native_input=not args.keep_native_input,
        imu_sensor_height=args.imu_sensor_height,
        normalize_butterworth_gain=(True if args.normalize_butterworth_gain else None),
        world_frame_gravity_in_acc_cost=(
            True if args.world_frame_gravity_in_acc_cost else None
        ),
        ground_plane_imu_to_ground=(True if args.ground_plane_imu_to_ground else None),
        use_imu_angular_in_acc_cost=(
            True if args.use_imu_angular_in_acc_cost else None
        ),
        skip_secondary_acc_norm=(True if args.skip_secondary_acc_norm else None),
        acc_bias_bound_m_s2=args.acc_bias_bound_m_s2,
        max_xcorr_lag_s=args.max_xcorr_lag_s,
        max_time_lag_2_s=args.max_time_lag_2_s,
        share_time_offset=not args.per_segment_time_offset,
        solver_mode=args.solver_mode,
        reuse_frontend_runs_dir=args.reuse_frontend_runs,
    )
    train_groups, train_labels = _resolve_capture_input_groups(
        args.input, args.input_type
    )
    holdout_groups: list[tuple[Path, ...]] | None = None
    holdout_labels: list[str] | None = None
    if args.holdout_input:
        holdout_groups, holdout_labels = _resolve_capture_input_groups(
            args.holdout_input, args.input_type
        )
    res = run_segmented_calibration(
        train_inputs=train_groups,
        holdout_inputs=holdout_groups,
        train_labels=train_labels,
        holdout_labels=holdout_labels,
        output_dir=args.output_dir,
        cfg=cfg,
    )
    print(res["paradigm"]["metrics"])
    print(res["paradigm"]["acceptance_report"])


def _add_calibrate_segmented(subparsers) -> None:
    parser = subparsers.add_parser(
        "calibrate-segmented",
        help=(
            "Run unified single-LiDAR segmented audit, per-segment GRIL, "
            "multi-segment joint optimization, holdout, and shared-paradigm evaluation"
        ),
    )
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--holdout-input", type=Path, action="append")
    parser.add_argument(
        "--input-type",
        choices=(*supported_input_types(), "canonical"),
        default="record",
    )
    parser.add_argument("--core-record-ingress", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--executable",
        type=Path,
        help="Native GRIL executable (auto-detected from build path or GRIL_EXECUTABLE).",
    )
    parser.add_argument("--batch-executable", type=Path)
    parser.add_argument("--multi-batch-executable", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--lidar-topic",
        default="/apollo/sensor/hesai/main_front/PointCloud2",
    )
    parser.add_argument("--imu-topic", default="/apollo/sensor/gnss/imu")
    parser.add_argument("--scan-lines", type=int, default=40)
    parser.add_argument("--max-lidar-gap-s", type=float, default=0.25)
    parser.add_argument("--max-imu-gap-s", type=float, default=0.05)
    parser.add_argument("--min-segment-scans", type=int, default=100)
    parser.add_argument("--min-segment-duration-s", type=float, default=10.0)
    parser.add_argument("--min-eligible-duration-s", type=float, default=50.0)
    parser.add_argument("--ikd-rebuild", choices=("async", "sync"), default="sync")
    parser.add_argument(
        "--cut-mode", choices=("equal_count", "equal_time"), default="equal_count"
    )
    parser.add_argument("--min-cut-points", type=int, default=0)
    parser.add_argument("--cut-frame-num", type=int)
    parser.add_argument(
        "--odom-ground-mode", choices=("golden", "disabled"), default="golden"
    )
    parser.add_argument("--min-effective-features", type=int, default=0)
    parser.add_argument("--ahrs-imu-hz", type=int, default=200)
    parser.add_argument(
        "--ahrs-dt-mode",
        choices=("package_reset", "continuous"),
        default="package_reset",
    )
    parser.add_argument(
        "--eof-policy", choices=("fail", "calibrate"), default="calibrate"
    )
    parser.add_argument("--keep-native-input", action="store_true")
    parser.add_argument("--imu-sensor-height", type=float)
    parser.add_argument("--normalize-butterworth-gain", action="store_true")
    parser.add_argument("--world-frame-gravity-in-acc-cost", action="store_true")
    parser.add_argument("--ground-plane-imu-to-ground", action="store_true")
    parser.add_argument("--use-imu-angular-in-acc-cost", action="store_true")
    parser.add_argument("--skip-secondary-acc-norm", action="store_true")
    parser.add_argument("--acc-bias-bound-m-s2", type=float)
    parser.add_argument("--max-xcorr-lag-s", type=float)
    parser.add_argument("--max-time-lag-2-s", type=float)
    parser.add_argument("--per-segment-time-offset", action="store_true")
    parser.add_argument(
        "--solver-mode",
        choices=("preint", "gril"),
        default="preint",
        help="Backend estimator: preint (unified SE(3) IMU preintegration) or gril (baseline)",
    )
    parser.add_argument(
        "--reuse-frontend-runs",
        type=Path,
        help="Optional prior segmented output dir to reuse completed Stage-2 frontend batch traces",
    )
    parser.set_defaults(handler=_calibrate_segmented)


def _calibrate_dual_joint(args: argparse.Namespace) -> None:
    if args.per_segment_time_offset and args.shared_dual_tau:
        raise ValueError(
            "--per-segment-time-offset cannot be combined with --shared-dual-tau"
        )
    cfg = JointCalibrationConfig(
        z_cm_prior_m=args.z_cm_prior_m,
        imu_height_m=args.imu_height_m,
        shared_dual_tau=args.shared_dual_tau,
        dual_tau_diff_sigma_s=args.dual_tau_diff_sigma_s,
        external_l2l_yaml=args.external_l2l_yaml,
        external_l2l_rot_sigma_deg=args.external_l2l_rot_sigma_deg,
        external_l2l_trans_sigma_m=args.external_l2l_trans_sigma_m,
        max_static_windows=args.max_static_windows,
        max_turn_windows=args.max_turn_windows,
    )
    if args.segment:
        specs = []
        for idx, spec_str in enumerate(args.segment):
            parts = [p.strip() for p in spec_str.split(",")]
            if len(parts) != 4:
                raise ValueError(
                    "--segment expects DATASET_A,RUN_DIR_A,DATASET_B,RUN_DIR_B"
                )
            specs.append(
                DualSegmentSpec(
                    segment_id=f"seg_{idx:02d}",
                    dataset_a=Path(parts[0]),
                    run_dir_a=Path(parts[1]),
                    dataset_b=Path(parts[2]),
                    run_dir_b=Path(parts[3]),
                )
            )
        ho_spec = None
        if args.holdout_segment:
            hp = [p.strip() for p in args.holdout_segment.split(",")]
            if len(hp) != 4:
                raise ValueError(
                    "--holdout-segment expects DATASET_A,RUN_DIR_A,DATASET_B,RUN_DIR_B"
                )
            ho_spec = DualSegmentSpec(
                segment_id="holdout",
                dataset_a=Path(hp[0]),
                run_dir_a=Path(hp[1]),
                dataset_b=Path(hp[2]),
                run_dir_b=Path(hp[3]),
            )
        run_joint_dual_calibration_segmented(
            output_dir=args.output_dir,
            segments=specs,
            label_a=args.label_a,
            label_b=args.label_b,
            mode=args.mode,
            config=cfg,
            solver_mode=args.solver_mode,
            share_time_offset=not args.per_segment_time_offset,
            holdout_segment=ho_spec,
        )
    elif args.input or (args.input_a and args.input_b):
        if args.input and (args.input_a or args.input_b):
            raise ValueError("Do not combine --input with --input-a/--input-b")
        if args.holdout and (args.holdout_a or args.holdout_b):
            raise ValueError("Do not combine --holdout with --holdout-a/--holdout-b")
        inputs_a = args.input if args.input else args.input_a
        inputs_b = args.input if args.input else args.input_b
        holdouts_a = args.holdout if args.holdout else args.holdout_a
        holdouts_b = args.holdout if args.holdout else args.holdout_b
        if not args.gril_config_a or not args.gril_config_b:
            raise ValueError(
                "--input/--input-a/--input-b segmented mode requires "
                "--gril-config-a and --gril-config-b"
            )
        executable = _resolve_gril_executable(args.executable)
        groups_a, labels_a = _resolve_capture_input_groups(inputs_a, args.input_type)
        groups_b, _ = _resolve_capture_input_groups(inputs_b, args.input_type)
        gril_overrides = {
            k: v
            for k, v in {
                "imu_sensor_height": args.imu_sensor_height,
                "max_xcorr_lag_s": args.max_xcorr_lag_s,
                "max_time_lag_2_s": args.max_time_lag_2_s,
                "rot_init_max_iters": args.rot_init_max_iters,
                "use_imu_angular_in_acc_cost": (
                    True if args.use_imu_angular_in_acc_cost else None
                ),
                "skip_secondary_acc_norm": (
                    True if args.skip_secondary_acc_norm else None
                ),
            }.items()
            if v is not None
        }
        ho_groups_a = (
            _resolve_capture_input_groups(holdouts_a, args.input_type)[0]
            if holdouts_a
            else None
        )
        ho_groups_b = (
            _resolve_capture_input_groups(holdouts_b, args.input_type)[0]
            if holdouts_b
            else None
        )
        ho_spec = None
        if args.holdout_segment:
            hp = [p.strip() for p in args.holdout_segment.split(",")]
            if len(hp) != 4:
                raise ValueError(
                    "--holdout-segment expects DATASET_A,RUN_DIR_A,DATASET_B,RUN_DIR_B"
                )
            ho_spec = DualSegmentSpec(
                segment_id="holdout",
                dataset_a=Path(hp[0]),
                run_dir_a=Path(hp[1]),
                dataset_b=Path(hp[2]),
                run_dir_b=Path(hp[3]),
            )
        run_joint_dual_calibration_segmented(
            output_dir=args.output_dir,
            inputs_a=groups_a,
            inputs_b=groups_b,
            input_type=args.input_type,
            lidar_topic_a=args.lidar_topic_a,
            lidar_topic_b=args.lidar_topic_b,
            imu_topic=args.imu_topic,
            scan_lines_a=args.scan_lines_a,
            scan_lines_b=args.scan_lines_b,
            gril_config_a=args.gril_config_a,
            gril_config_b=args.gril_config_b,
            executable=executable,
            core_record_ingress=args.core_record_ingress,
            screening_cfg=SegmentScreeningConfig(
                min_eligible_duration_s=args.min_eligible_duration_s
            ),
            label_a=args.label_a,
            label_b=args.label_b,
            mode=args.mode,
            config=cfg,
            eof_policy=args.eof_policy,
            ahrs_imu_hz=args.ahrs_imu_hz,
            ahrs_dt_mode=args.ahrs_dt_mode,
            odom_ground_mode=args.odom_ground_mode,
            ikd_rebuild=args.ikd_rebuild,
            cut_mode=args.cut_mode,
            min_cut_points=args.min_cut_points,
            cut_frame_num=args.cut_frame_num,
            min_effective_features=args.min_effective_features,
            motion_start_min_speed_mps=args.motion_start_min_speed_mps,
            motion_start_min_omega_rad_s=args.motion_start_min_omega_rad_s,
            gril_overrides=gril_overrides or None,
            solver_mode=args.solver_mode,
            share_time_offset=not args.per_segment_time_offset,
            reuse_frontend_runs_dir=args.reuse_frontend_runs,
            holdout_segment=ho_spec,
            holdout_inputs_a=ho_groups_a,
            holdout_inputs_b=ho_groups_b,
        )
    else:
        if (
            args.dataset_a is None
            or args.run_dir_a is None
            or args.dataset_b is None
            or args.run_dir_b is None
        ):
            raise ValueError(
                "Provide either (--dataset-a --run-dir-a --dataset-b --run-dir-b), "
                "--segment, --input, or (--input-a --input-b)"
            )
        if args.solver_mode == "preint":
            ho_spec = None
            if args.holdout_segment:
                hp = [p.strip() for p in args.holdout_segment.split(",")]
                if len(hp) != 4:
                    raise ValueError(
                        "--holdout-segment expects "
                        "DATASET_A,RUN_DIR_A,DATASET_B,RUN_DIR_B"
                    )
                ho_spec = DualSegmentSpec(
                    segment_id="holdout",
                    dataset_a=Path(hp[0]),
                    run_dir_a=Path(hp[1]),
                    dataset_b=Path(hp[2]),
                    run_dir_b=Path(hp[3]),
                )
            run_joint_dual_calibration_segmented(
                output_dir=args.output_dir,
                segments=[
                    DualSegmentSpec(
                        segment_id="session_00",
                        dataset_a=args.dataset_a,
                        run_dir_a=args.run_dir_a,
                        dataset_b=args.dataset_b,
                        run_dir_b=args.run_dir_b,
                    )
                ],
                label_a=args.label_a,
                label_b=args.label_b,
                mode=args.mode,
                config=cfg,
                solver_mode="preint",
                share_time_offset=not args.per_segment_time_offset,
                holdout_segment=ho_spec,
            )
        else:
            run_joint_dual_calibration(
                dataset_a=args.dataset_a,
                run_dir_a=args.run_dir_a,
                dataset_b=args.dataset_b,
                run_dir_b=args.run_dir_b,
                output_dir=args.output_dir,
                label_a=args.label_a,
                label_b=args.label_b,
                mode=args.mode,
                config=cfg,
                save_l2l_feature_debug=args.save_l2l_feature_debug,
            )
    print(args.output_dir / "calibration_report.html")
    print(args.output_dir / "customer_summary.yaml")
    print(args.output_dir / "joint_calibration_result.yaml")
    print(args.output_dir / "metrics.yaml")
    if args.save_l2l_feature_debug:
        print(args.output_dir / "diagnostics" / "l2l_features" / "index.html")


def _add_calibrate_dual_joint(subparsers) -> None:
    parser = subparsers.add_parser(
        "calibrate-dual-joint",
        help=(
            "Run staged joint 2x L2I + upgraded L2L spatiotemporal calibration "
            "(single-session or segmented, emitting shared paradigm outputs)"
        ),
    )
    parser.add_argument("--dataset-a", type=Path)
    parser.add_argument("--run-dir-a", type=Path)
    parser.add_argument("--dataset-b", type=Path)
    parser.add_argument("--run-dir-b", type=Path)
    parser.add_argument(
        "--segment",
        action="append",
        help="Repeatable DATASET_A,RUN_DIR_A,DATASET_B,RUN_DIR_B for multi-segment dual calibration",
    )
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        help="Shared capture path for both LiDARs (shorthand for --input-a/--input-b).",
    )
    parser.add_argument(
        "--holdout",
        type=Path,
        action="append",
        help="Shared independent holdout path (shorthand for --holdout-a/--holdout-b).",
    )
    parser.add_argument("--input-a", type=Path, action="append")
    parser.add_argument("--input-b", type=Path, action="append")
    parser.add_argument("--holdout-a", type=Path, action="append")
    parser.add_argument("--holdout-b", type=Path, action="append")
    parser.add_argument(
        "--holdout-segment",
        help="Optional DATASET_A,RUN_DIR_A,DATASET_B,RUN_DIR_B for automatic 5-pillar holdout verification",
    )
    parser.add_argument(
        "--input-type",
        choices=(*supported_input_types(), "canonical"),
        default="record",
    )
    parser.add_argument(
        "--lidar-topic-a", default="/apollo/sensor/hesai/left_front/PointCloud2"
    )
    parser.add_argument(
        "--lidar-topic-b", default="/apollo/sensor/hesai/right_back/PointCloud2"
    )
    parser.add_argument("--imu-topic", default="/apollo/sensor/gnss/imu")
    parser.add_argument("--scan-lines-a", type=int, default=32)
    parser.add_argument("--scan-lines-b", type=int, default=32)
    parser.add_argument("--gril-config-a", type=Path)
    parser.add_argument("--gril-config-b", type=Path)
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--core-record-ingress", type=Path)
    parser.add_argument("--min-eligible-duration-s", type=float, default=12.0)
    parser.add_argument("--ikd-rebuild", choices=("async", "sync"), default="sync")
    parser.add_argument(
        "--cut-mode", choices=("equal_count", "equal_time"), default="equal_time"
    )
    parser.add_argument("--min-cut-points", type=int, default=80)
    parser.add_argument("--cut-frame-num", type=int)
    parser.add_argument("--min-effective-features", type=int, default=30)
    parser.add_argument("--motion-start-min-speed-mps", type=float, default=0.35)
    parser.add_argument("--motion-start-min-omega-rad-s", type=float, default=0.02)
    parser.add_argument("--imu-sensor-height", type=float)
    parser.add_argument("--max-xcorr-lag-s", type=float)
    parser.add_argument("--max-time-lag-2-s", type=float)
    parser.add_argument("--rot-init-max-iters", type=int)
    parser.add_argument("--use-imu-angular-in-acc-cost", action="store_true")
    parser.add_argument("--skip-secondary-acc-norm", action="store_true")
    parser.add_argument("--ahrs-imu-hz", type=int, default=100)
    parser.add_argument(
        "--ahrs-dt-mode",
        choices=("package_reset", "continuous"),
        default="continuous",
    )
    parser.add_argument(
        "--odom-ground-mode", choices=("golden", "disabled"), default="disabled"
    )
    parser.add_argument(
        "--eof-policy", choices=("fail", "calibrate"), default="calibrate"
    )
    parser.add_argument(
        "--solver-mode",
        choices=("preint", "gril"),
        default="gril",
        help=(
            "Segmented backend estimator: gril (default, v2 semantic L2L + "
            "anisotropic L2I graph) or preint (windowed SE(3) preintegration)"
        ),
    )
    parser.add_argument("--per-segment-time-offset", action="store_true")
    parser.add_argument("--reuse-frontend-runs", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label-a", default="left_front")
    parser.add_argument("--label-b", default="right_back")
    parser.add_argument(
        "--mode",
        choices=("v1", "v2", "v3", "all"),
        default="v2",
    )
    parser.add_argument("--z-cm-prior-m", type=float)
    parser.add_argument(
        "--imu-height-m",
        type=float,
        help="Measured vertical height of imu_link origin above flat ground (m)",
    )
    parser.add_argument(
        "--shared-dual-tau",
        action="store_true",
        help="Constrain tau_A = tau_B for hardware-synchronized dual LiDARs",
    )
    parser.add_argument("--dual-tau-diff-sigma-s", type=float, default=0.0002)
    parser.add_argument("--external-l2l-yaml", type=Path)
    parser.add_argument("--external-l2l-rot-sigma-deg", type=float, default=0.25)
    parser.add_argument("--external-l2l-trans-sigma-m", type=float, default=0.03)
    parser.add_argument("--max-static-windows", type=int, default=5)
    parser.add_argument("--max-turn-windows", type=int, default=4)
    parser.add_argument(
        "--save-l2l-feature-debug",
        action="store_true",
        help=(
            "Export detected primitives, actual stage correspondences and "
            "interactive/headless L2L galleries (requires v2/v3/all and matplotlib)"
        ),
    )
    parser.set_defaults(handler=_calibrate_dual_joint)


def _calibrate_multi_joint(args: argparse.Namespace) -> None:
    cfg = JointCalibrationConfig(
        z_cm_prior_m=args.z_cm_prior_m,
        max_static_windows=args.max_static_windows,
        max_turn_windows=args.max_turn_windows,
    )
    if args.segment:
        specs: list[MultiSegmentSpec] = []
        for idx, seg_str in enumerate(args.segment):
            # Format: LABEL1=DATASET1:RUN_DIR1,LABEL2=DATASET2:RUN_DIR2[,...]
            ds_map: dict[str, Path] = {}
            run_map: dict[str, Path] = {}
            for item in seg_str.split(","):
                item = item.strip()
                if not item or "=" not in item:
                    raise ValueError(
                        "--segment expects LABEL1=DATASET1:RUN_DIR1,LABEL2=DATASET2:RUN_DIR2"
                    )
                lbl, rest = item.split("=", 1)
                if ":" not in rest:
                    raise ValueError(
                        "--segment entry must have DATASET:RUN_DIR after LABEL="
                    )
                ds_s, run_s = rest.split(":", 1)
                ds_map[lbl.strip()] = Path(ds_s.strip())
                run_map[lbl.strip()] = Path(run_s.strip())
            specs.append(
                MultiSegmentSpec(
                    segment_id=f"seg_{idx:02d}",
                    sensor_datasets=ds_map,
                    sensor_run_dirs=run_map,
                )
            )
        run_joint_multi_calibration_segmented(
            output_dir=args.output_dir,
            segments=specs,
            config=cfg,
            mode=args.mode,
            solver_mode=args.solver_mode,
            share_time_offset=not args.per_segment_time_offset,
        )
    elif args.sensor:
        if not args.executable:
            raise ValueError("--sensor mode requires --executable")
        sensors_raw: list[dict[str, object]] = []
        for s_str in args.sensor:
            # Format: LABEL,TOPIC,SCAN_LINES,CONFIG,INPUT1[;INPUT2...]
            parts = [p.strip() for p in s_str.split(",", 4)]
            if len(parts) != 5:
                raise ValueError(
                    "--sensor expects LABEL,TOPIC,SCAN_LINES,CONFIG,INPUT1[;INPUT2...]"
                )
            lbl, topic, lines_s, cfg_s, in_s = parts
            raw_paths = [Path(p.strip()) for p in in_s.split(";") if p.strip()]
            groups, _ = _resolve_capture_input_groups(raw_paths, args.input_type)
            sensors_raw.append(
                {
                    "label": lbl,
                    "lidar_topic": topic,
                    "scan_lines": int(lines_s),
                    "gril_config": Path(cfg_s),
                    "inputs": groups,
                }
            )
        gril_overrides = {
            k: v
            for k, v in {
                "imu_sensor_height": args.imu_sensor_height,
                "max_xcorr_lag_s": args.max_xcorr_lag_s,
                "max_time_lag_2_s": args.max_time_lag_2_s,
                "rot_init_max_iters": args.rot_init_max_iters,
                "use_imu_angular_in_acc_cost": (
                    True if args.use_imu_angular_in_acc_cost else None
                ),
                "skip_secondary_acc_norm": (
                    True if args.skip_secondary_acc_norm else None
                ),
            }.items()
            if v is not None
        }
        run_joint_multi_calibration_segmented(
            output_dir=args.output_dir,
            sensors_raw=sensors_raw,
            input_type=args.input_type,
            imu_topic=args.imu_topic,
            executable=args.executable,
            core_record_ingress=args.core_record_ingress,
            screening_cfg=SegmentScreeningConfig(
                min_eligible_duration_s=args.min_eligible_duration_s
            ),
            config=cfg,
            mode=args.mode,
            solver_mode=args.solver_mode,
            share_time_offset=not args.per_segment_time_offset,
            eof_policy=args.eof_policy,
            ahrs_imu_hz=args.ahrs_imu_hz,
            ahrs_dt_mode=args.ahrs_dt_mode,
            odom_ground_mode=args.odom_ground_mode,
            ikd_rebuild=args.ikd_rebuild,
            cut_mode=args.cut_mode,
            min_cut_points=args.min_cut_points,
            cut_frame_num=args.cut_frame_num,
            min_effective_features=args.min_effective_features,
            motion_start_min_speed_mps=args.motion_start_min_speed_mps,
            motion_start_min_omega_rad_s=args.motion_start_min_omega_rad_s,
            gril_overrides=gril_overrides or None,
            reuse_frontend_runs_dir=args.reuse_frontend_runs,
        )
    else:
        raise ValueError(
            "Provide either --segment or --sensor for calibrate-multi-joint"
        )
    print(args.output_dir / "joint_calibration_result.yaml")
    print(args.output_dir / "metrics.yaml")


def _add_calibrate_multi_joint(subparsers) -> None:
    parser = subparsers.add_parser(
        "calibrate-multi-joint",
        help=(
            "Unified segmented 1..N LiDAR-to-IMU (+ pairwise L2L) calibration "
            "using windowed SE(3) preintegration and shared 5-pillar paradigm"
        ),
    )
    parser.add_argument(
        "--segment",
        action="append",
        help="Repeatable LABEL1=DATASET1:RUN_DIR1[,LABEL2=DATASET2:RUN_DIR2...]",
    )
    parser.add_argument(
        "--sensor",
        action="append",
        help="Repeatable LABEL,TOPIC,SCAN_LINES,CONFIG,INPUT1[;INPUT2...]",
    )
    parser.add_argument(
        "--input-type",
        choices=(*supported_input_types(), "canonical"),
        default="record",
    )
    parser.add_argument("--imu-topic", default="/apollo/sensor/gnss/imu")
    parser.add_argument("--executable", type=Path)
    parser.add_argument("--core-record-ingress", type=Path)
    parser.add_argument("--min-eligible-duration-s", type=float, default=12.0)
    parser.add_argument("--ikd-rebuild", choices=("async", "sync"), default="sync")
    parser.add_argument(
        "--cut-mode", choices=("equal_count", "equal_time"), default="equal_time"
    )
    parser.add_argument("--min-cut-points", type=int, default=80)
    parser.add_argument("--cut-frame-num", type=int)
    parser.add_argument("--min-effective-features", type=int, default=30)
    parser.add_argument("--motion-start-min-speed-mps", type=float, default=0.35)
    parser.add_argument("--motion-start-min-omega-rad-s", type=float, default=0.02)
    parser.add_argument("--imu-sensor-height", type=float)
    parser.add_argument("--max-xcorr-lag-s", type=float)
    parser.add_argument("--max-time-lag-2-s", type=float)
    parser.add_argument("--rot-init-max-iters", type=int)
    parser.add_argument("--use-imu-angular-in-acc-cost", action="store_true")
    parser.add_argument("--skip-secondary-acc-norm", action="store_true")
    parser.add_argument("--ahrs-imu-hz", type=int, default=100)
    parser.add_argument(
        "--ahrs-dt-mode",
        choices=("package_reset", "continuous"),
        default="continuous",
    )
    parser.add_argument(
        "--odom-ground-mode", choices=("golden", "disabled"), default="disabled"
    )
    parser.add_argument(
        "--eof-policy", choices=("fail", "calibrate"), default="calibrate"
    )
    parser.add_argument(
        "--solver-mode",
        choices=("preint", "gril"),
        default="preint",
    )
    parser.add_argument("--mode", choices=("v1", "v2"), default="v2")
    parser.add_argument("--per-segment-time-offset", action="store_true")
    parser.add_argument("--reuse-frontend-runs", type=Path)
    parser.add_argument("--z-cm-prior-m", type=float)
    parser.add_argument("--max-static-windows", type=int, default=5)
    parser.add_argument("--max-turn-windows", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.set_defaults(handler=_calibrate_multi_joint)


def _screen_segments(args: argparse.Namespace) -> None:
    initial_r = None
    if args.initial_extrinsic_yaml is not None:
        from lidar2lidar.extrinsic_io import load_extrinsics_file

        mat, _, _, _, _ = load_extrinsics_file(str(args.initial_extrinsic_yaml))
        initial_r = mat[:3, :3]
    cfg = DiagnosticSegmentScreeningConfig(
        lidar_topic=args.lidar_topic,
        secondary_lidar_topic=args.secondary_lidar_topic,
        imu_topic=args.imu_topic,
        pose_topic=args.pose_topic,
        max_imu_gap_s=args.max_imu_gap_s,
        max_lidar_gap_s=args.max_lidar_gap_s,
        min_static_anchor_s=args.min_static_anchor_s,
        safe_demo_speed_mps=args.safe_speed_mps,
        safe_demo_omega_rad_s=args.safe_omega_rad_s,
        initial_R_LI=initial_r,
    )
    screen_segments(
        list(args.input),
        args.output_dir,
        cfg,
        cache_dir=args.cache_dir,
    )
    print(args.output_dir / "segment_report.yaml")
    print(args.output_dir / "recommendations.yaml")
    print(args.output_dir / "segment_summary.md")


def _add_screen_segments(subparsers) -> None:
    parser = subparsers.add_parser(
        "screen-segments",
        help=(
            "Screen multi-segment records/zips/canonical datasets, accumulate "
            "per-block Fisher info, plot diagnostics, and emit recollection advice"
        ),
    )
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--lidar-topic")
    parser.add_argument("--secondary-lidar-topic")
    parser.add_argument("--imu-topic")
    parser.add_argument("--pose-topic", default="/apollo/localization/pose")
    parser.add_argument("--max-imu-gap-s", type=float, default=0.050)
    parser.add_argument("--max-lidar-gap-s", type=float, default=0.160)
    parser.add_argument("--min-static-anchor-s", type=float, default=3.0)
    parser.add_argument("--safe-speed-mps", type=float, default=5.0)
    parser.add_argument("--safe-omega-rad-s", type=float, default=0.35)
    parser.add_argument("--initial-extrinsic-yaml", type=Path)
    parser.set_defaults(handler=_screen_segments)


def _calibrate_segments(args: argparse.Namespace) -> None:
    trace_map: dict[str, Path] = {}
    for item in args.segment_batch_trace or []:
        if "=" not in item:
            raise ValueError(
                f"Expected SEGMENT_ID=PATH for --segment-batch-trace, got {item!r}"
            )
        sid, path_str = item.split("=", 1)
        trace_map[sid.strip()] = Path(path_str.strip())
    cfg = SegmentedCalibrationConfig(
        lidar_topic=args.lidar_topic,
        imu_topic=args.imu_topic,
        pose_topic=args.pose_topic,
        holdout_segment=args.holdout_segment,
        external_extrinsic_yaml=args.external_extrinsic_yaml,
        initial_extrinsic_yaml=args.initial_extrinsic_yaml,
        t_z_prior_m=args.t_z_prior_m,
        t_z_prior_sigma_m=args.t_z_prior_sigma_m,
        odom_voxel_m=args.odom_voxel_m,
        run_loso=not args.skip_loso,
        run_sensitivity=not args.skip_sensitivity,
        run_seed_repeatability=not args.skip_seed_repeatability,
        cache_dir=args.cache_dir,
    )
    calibrate_segments(
        list(args.input),
        args.output_dir,
        cfg,
        batch_traces=trace_map or None,
    )
    print(args.output_dir / "segmented_calibration_report.yaml")
    print(args.output_dir / "calibration_summary.md")
    print(args.output_dir / "diagnostics" / "calibration_review.html")


def _add_calibrate_segments(subparsers) -> None:
    parser = subparsers.add_parser(
        "calibrate-segments",
        help=(
            "Run multi-segment LiDAR-IMU calibration with static anchors, "
            "holdout, LOSO, sensitivity, and optional external reference validation"
        ),
    )
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--lidar-topic")
    parser.add_argument("--imu-topic")
    parser.add_argument("--pose-topic", default="/apollo/localization/pose")
    parser.add_argument("--holdout-segment")
    parser.add_argument("--external-extrinsic-yaml", type=Path)
    parser.add_argument("--initial-extrinsic-yaml", type=Path)
    parser.add_argument("--t-z-prior-m", type=float)
    parser.add_argument("--t-z-prior-sigma-m", type=float, default=0.04)
    parser.add_argument("--odom-voxel-m", type=float, default=0.35)
    parser.add_argument("--segment-batch-trace", action="append")
    parser.add_argument("--skip-loso", action="store_true")
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--skip-seed-repeatability", action="store_true")
    parser.set_defaults(handler=_calibrate_segments)


def _calibrate_dual_segments(args: argparse.Namespace) -> None:
    cfg = SegmentedDualCalibrationConfig(
        lidar_a_topic=args.lidar_a_topic,
        lidar_b_topic=args.lidar_b_topic,
        imu_topic=args.imu_topic,
        pose_topic=args.pose_topic,
        l2l_extrinsic_yaml=args.l2l_extrinsic_yaml,
        l2l_dir=args.l2l_dir,
        l2l_rot_sigma_deg=args.l2l_rot_sigma_deg,
        l2l_trans_sigma_m=args.l2l_trans_sigma_m,
        holdout_segment=args.holdout_segment,
        t_z_prior_a_m=args.t_z_prior_a_m,
        t_z_prior_b_m=args.t_z_prior_b_m,
        t_z_prior_sigma_m=args.t_z_prior_sigma_m,
        imu_height_m=args.imu_height_m,
        odom_voxel_m=args.odom_voxel_m,
        recover_gap_windows=not args.no_recover_gaps,
        deskew_refine=args.deskew_refine,
        run_loso=not args.skip_loso,
        cache_dir_a=args.cache_dir_a,
        cache_dir_b=args.cache_dir_b,
    )
    calibrate_dual_segments(list(args.input), args.output_dir, cfg)
    print(args.output_dir / "dual_segmented_calibration_report.yaml")
    print(args.output_dir / "dual_calibration_summary.md")
    print(args.output_dir / "diagnostics" / "dual_calibration_review.html")


def _add_calibrate_dual_segments(subparsers) -> None:
    parser = subparsers.add_parser(
        "calibrate-dual-segments",
        help=(
            "Run joint 2xL2I+L2L segmented dual-LiDAR calibration with "
            "gap recovery, IMU scan deskewing, PCDs, and visual diagnostics"
        ),
    )
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--lidar-a-topic",
        default="/apollo/sensor/vanjeelidar/left_front/PointCloud2",
    )
    parser.add_argument(
        "--lidar-b-topic",
        default="/apollo/sensor/vanjeelidar/right_back/PointCloud2",
    )
    parser.add_argument("--imu-topic")
    parser.add_argument("--pose-topic", default="/apollo/localization/pose")
    parser.add_argument("--l2l-extrinsic-yaml", type=Path)
    parser.add_argument("--l2l-dir", type=Path)
    parser.add_argument("--l2l-rot-sigma-deg", type=float, default=0.25)
    parser.add_argument("--l2l-trans-sigma-m", type=float, default=0.025)
    parser.add_argument("--holdout-segment")
    parser.add_argument("--t-z-prior-a-m", type=float)
    parser.add_argument("--t-z-prior-b-m", type=float)
    parser.add_argument("--t-z-prior-sigma-m", type=float, default=0.04)
    parser.add_argument(
        "--imu-height-m",
        type=float,
        help="Measured vertical height of imu_link origin above flat ground (m)",
    )
    parser.add_argument("--odom-voxel-m", type=float, default=0.35)
    parser.add_argument("--cache-dir-a", type=Path)
    parser.add_argument("--cache-dir-b", type=Path)
    parser.add_argument("--no-recover-gaps", action="store_true")
    parser.add_argument("--deskew-refine", action="store_true")
    parser.add_argument("--skip-loso", action="store_true")
    parser.set_defaults(handler=_calibrate_dual_segments)


def _calibrate_imu2base(args: argparse.Namespace) -> None:
    gn = tuple(args.ground_normal) if args.ground_normal is not None else None
    grav_n = tuple(args.gravity_normal) if args.gravity_normal is not None else None
    xy_ov = tuple(args.base_xy_m) if args.base_xy_m is not None else None
    tilt_pairs = None
    if args.gravity_tilt_pairs_yaml is not None:
        raw_pairs = yaml.safe_load(
            args.gravity_tilt_pairs_yaml.read_text(encoding="utf-8")
        )
        if not isinstance(raw_pairs, list):
            raise ValueError("--gravity-tilt-pairs-yaml must contain a YAML list")
        tilt_pairs = tuple(
            (item["ground_normal"], item["gravity_normal"]) for item in raw_pairs
        )
    cfg = Imu2BaseConfig(
        imu_height_m=args.imu_height_m,
        imu_frame=args.imu_frame,
        base_frame=args.base_frame,
        yaw_source=args.yaw_source,
        ground_normal_imu=gn,
        ground_offset_d=args.ground_offset_d,
        gravity_normal_imu=grav_n,
        leveling_source=args.leveling_source,
        l2l_rigid_chain=bool(args.l2l_rigid_chain),
        refine_gravity_tilt=bool(args.refine_gravity_tilt),
        gravity_tilt_pairs=tilt_pairs,
        static_pcd_path=args.static_pcd,
        l2l_dir=args.l2l_dir,
        l2c_yamls=tuple(args.l2c_extrinsic_yaml or ()),
        cache_dir_a=args.cache_dir_a,
        cache_dir_b=args.cache_dir_b,
        heading_cache_dir=args.heading_cache_dir,
        lidar_a_frame=args.lidar_a_frame,
        lidar_b_frame=args.lidar_b_frame,
        base_xy_override_m=xy_ov,
    )
    calibrate_imu2base(
        args.imu_lidar_a_yaml,
        args.output_dir,
        cfg,
        imu_lidar_b_yaml=args.imu_lidar_b_yaml,
        record_inputs=list(args.input) if args.input else None,
    )
    print(args.output_dir / "imu2base_report.yaml")
    print(args.output_dir / "imu2base_summary.md")
    print(args.output_dir / "diagnostics" / "imu2base_review.html")


def _add_calibrate_imu2base(subparsers) -> None:
    parser = subparsers.add_parser(
        "calibrate-imu2base",
        help=(
            "Run standalone imu2baselink calibration, GNSS heading / straight-motion "
            "validation, acceptance gates, and flat base_link TF export"
        ),
    )
    parser.add_argument("--imu-lidar-a-yaml", type=Path, required=True)
    parser.add_argument("--imu-lidar-b-yaml", type=Path)
    parser.add_argument("--l2l-dir", type=Path)
    parser.add_argument("--l2c-extrinsic-yaml", type=Path, action="append")
    parser.add_argument("--static-pcd", type=Path)
    parser.add_argument("--ground-normal", type=float, nargs=3)
    parser.add_argument("--ground-offset-d", type=float)
    parser.add_argument("--gravity-normal", type=float, nargs=3)
    parser.add_argument(
        "--leveling-source",
        choices=("ground", "gravity", "auto"),
        default="ground",
    )
    parser.add_argument("--l2l-rigid-chain", action="store_true")
    parser.add_argument("--refine-gravity-tilt", action="store_true")
    parser.add_argument("--gravity-tilt-pairs-yaml", type=Path)
    parser.add_argument("--imu-height-m", type=float, required=True)
    parser.add_argument("--base-xy-m", type=float, nargs=2)
    parser.add_argument("--imu-frame", default="imu")
    parser.add_argument("--base-frame", default="base_link")
    parser.add_argument("--lidar-a-frame", default="left_front")
    parser.add_argument("--lidar-b-frame", default="right_back")
    parser.add_argument(
        "--yaw-source",
        choices=("auto", "motion", "rectangle", "imu"),
        default="auto",
    )
    parser.add_argument("--cache-dir-a", type=Path)
    parser.add_argument("--cache-dir-b", type=Path)
    parser.add_argument("--heading-cache-dir", type=Path)
    parser.add_argument("--input", type=Path, action="append")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.set_defaults(handler=_calibrate_imu2base)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and compare ROS-independent GRIL migration inputs"
    )
    subparsers = parser.add_subparsers(required=True)
    _add_prepare(subparsers)
    _add_prepare_segment(subparsers)
    _add_prepare_segments(subparsers)
    _add_dataset_comparison(subparsers)
    _add_result_comparison(subparsers)
    _add_abtest(subparsers)
    _add_reference_run(subparsers)
    _add_native_batch_run(subparsers)
    _add_native_frontend_trace_run(subparsers)
    _add_native_full_run(subparsers)
    _add_calibrate_segmented(subparsers)
    _add_full_review(subparsers)
    _add_quality_gates(subparsers)
    _add_dual_diagnostics(subparsers)
    _add_calibrate_dual_joint(subparsers)
    _add_calibrate_multi_joint(subparsers)
    _add_screen_segments(subparsers)
    _add_calibrate_segments(subparsers)
    _add_calibrate_dual_segments(subparsers)
    _add_calibrate_imu2base(subparsers)
    reference = subparsers.add_parser(
        "reference-info", help="Print the frozen ROS-GRIL reference identity"
    )
    reference.add_argument("--output", type=Path)
    reference.set_defaults(handler=lambda args: _write_yaml(REFERENCE, args.output))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
