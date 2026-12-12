#!/usr/bin/env python3
"""Summarize transforms from multiple compare_registration runs."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from lidar2lidar.review import plot_overlays
from tools.lidar2lidar.compare_registration import _cloud, _delta, _evaluate


def summarize(paths, holdout=None):
    runs = [json.loads(Path(path).read_text()) for path in paths]
    methods = sorted({name for run in runs for name in run["methods"]})
    warnings = []
    initial = runs[0]["initial_transform"]
    frames = []
    for path, run in zip(paths, runs):
        metadata = run.get("metadata", {})
        pair = (metadata.get("source_frame"), metadata.get("target_frame"))
        if all(pair):
            frames.append(pair)
        else:
            warnings.append(f"{path}: source/target frames not recorded")
    if frames and any(pair != frames[0] for pair in frames[1:]):
        raise ValueError(
            "Cannot compare transforms with different source/target frames"
        )
    keys = ("voxel_size", "evaluation_voxel", "evaluation_distance")
    for path, run in zip(paths[1:], runs[1:]):
        other_initial = run["initial_transform"]
        if initial is None or other_initial is None:
            warnings.append(f"{path}: initial transform unavailable")
        elif not np.allclose(initial, other_initial, atol=1e-8, rtol=0):
            warnings.append(f"{path}: initial transform differs")
        if any(run["parameters"][k] != runs[0]["parameters"][k] for k in keys):
            warnings.append(f"{path}: voxel or evaluation settings differ")
    result = {
        "inputs": [str(path) for path in paths],
        "warnings": warnings,
        "limitations": [
            "Differences between estimates are not errors to ground truth.",
            "Repeated frames may share scene, timing, and systematic errors.",
            (
                "Holdout scores are fixed-transform nearest-neighbor diagnostics, "
                "not truth."
            ),
        ],
        "methods": {},
    }
    if holdout is not None:
        holdout_path = Path(holdout).resolve()
        if any(
            (
                run.get("pair_file")
                and (Path(path).parent / run["pair_file"]).resolve() == holdout_path
            )
            or (
                run.get("source")
                and run.get("source") == run.get("target")
                and Path(run["source"]).resolve() == holdout_path
            )
            for path, run in zip(paths, runs)
        ):
            warnings.append("holdout pair is also used as an input")
        with np.load(holdout, allow_pickle=False) as data:
            voxel = runs[0]["parameters"]["evaluation_voxel"]
            source = _cloud(data["source"]).voxel_down_sample(voxel)
            target = _cloud(data["target"]).voxel_down_sample(voxel)
        distance = runs[0]["parameters"]["evaluation_distance"]
        result["holdout"] = str(holdout)
        result["holdout_evaluation_voxel_m"] = voxel
        result["holdout_evaluation_distance_m"] = distance
    for method in methods:
        estimates = []
        failures = []
        for path, run in zip(paths, runs):
            record = run["methods"].get(method)
            if record is None or record["status"] != "success":
                failures.append(
                    {
                        "input": str(path),
                        "reason": record.get("reason") if record else "not_run",
                    }
                )
                continue
            transform = np.asarray(record["transform"])
            item = {"input": str(path), "transform": transform.tolist()}
            if holdout is not None:
                item["fixed_holdout_evaluation"] = _evaluate(
                    source, target, transform, distance
                )
            estimates.append(item)
        pairs = []
        for a, b in itertools.combinations(estimates, 2):
            pairs.append(
                {
                    "inputs": [a["input"], b["input"]],
                    **_delta(np.asarray(a["transform"]), np.asarray(b["transform"])),
                }
            )
        result["methods"][method] = {
            "successful_runs": len(estimates),
            "missing_or_failed_runs": failures,
            "estimates": estimates,
            "pairwise_differences": pairs,
            "max_translation_m": max((p["translation_m"] for p in pairs), default=None),
            "max_rotation_deg": max((p["rotation_deg"] for p in pairs), default=None),
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--comparisons", nargs="+", required=True, help="comparison.json paths"
    )
    parser.add_argument(
        "--holdout-pair-npz", help="Optional source/target pair for fixed scoring."
    )
    parser.add_argument("--output", required=True, help="New summary JSON path.")
    parser.add_argument(
        "--render-dir",
        help="Render saved transforms on the holdout or first saved pair.",
    )
    parser.add_argument(
        "--method",
        default="gicp_robust",
        help="Method to render (default: gicp_robust).",
    )
    parser.add_argument("--plot-xy-limit", type=float, default=None)
    args = parser.parse_args(argv)
    if len(args.comparisons) < 2:
        parser.error("Provide at least two comparison files.")
    result = summarize(args.comparisons, args.holdout_pair_npz)
    if args.render_dir:
        if args.plot_xy_limit is not None and (
            not np.isfinite(args.plot_xy_limit) or args.plot_xy_limit <= 0
        ):
            parser.error("--plot-xy-limit must be positive.")
        if args.method not in result["methods"]:
            parser.error(f"Method {args.method!r} is absent from the comparisons.")
        estimates = result["methods"][args.method]["estimates"]
        if not estimates:
            parser.error("No successful transforms are available for rendering.")
        pair_path = (
            Path(args.holdout_pair_npz)
            if args.holdout_pair_npz
            else Path(args.comparisons[0]).parent / "pair.npz"
        )
        with np.load(pair_path, allow_pickle=False) as data:
            voxel = json.loads(Path(args.comparisons[0]).read_text())["parameters"][
                "evaluation_voxel"
            ]
            source = _cloud(data["source"]).voxel_down_sample(voxel)
            target = _cloud(data["target"]).voxel_down_sample(voxel)
        render_dir = Path(args.render_dir)
        render_dir.mkdir(parents=True, exist_ok=False)
        transforms = {
            f"run_{i + 1}_{args.method}": np.asarray(item["transform"])
            for i, item in enumerate(estimates)
        }
        plot_overlays(
            source,
            target,
            transforms,
            render_dir / "comparison.png",
            args.plot_xy_limit,
        )
        result["rendering"] = {
            "pair": str(pair_path),
            "image": str(render_dir / "comparison.png"),
            "run_inputs": [item["input"] for item in estimates],
            "method": args.method,
        }
    with Path(args.output).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(f"Summary written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
