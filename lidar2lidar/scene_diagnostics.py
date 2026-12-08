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

"""Multi-scene consensus, algorithm comparison, and BEV diagnostic generation."""

from __future__ import annotations

import itertools
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import open3d as o3d
import yaml
from scipy.spatial.transform import Rotation as R

from lidar2lidar.bev_diagnostics import (
    render_methods_comparison_sheet,
    render_scene_rig_bev,
    render_scenes_comparison_grid,
)
from lidar2lidar.coarse_init import coarse_align_bev_multiscene, coarse_align_bev_pair
from lidar2lidar.loop_closure import compose_topic_transforms
from lidar2lidar.record_utils import (
    TransformEdge,
    build_transform_graph,
    find_synchronized_pairs,
    lookup_transform,
    merge_transform_edges,
    prefetch_pointcloud_cache,
    transform_delta_metrics,
)
from lidar2lidar.review import method_name


def detect_raw4_corner_topics(pointcloud_topics: list[str]) -> dict[str, str] | None:
    """Detect the 4 corner LiDAR topics when present (excluding fusion topics)."""
    corners = ("left_front", "right_front", "left_back", "right_back")
    found: dict[str, str] = {}
    for topic in pointcloud_topics:
        lowered = topic.lower()
        if "fusion" in lowered:
            continue
        for corner in corners:
            if corner in lowered and corner not in found:
                found[corner] = topic
    return found if len(found) == 4 else None


def build_auto_raw4_workflow_config(
    corner_topics: dict[str, str],
    *,
    min_overlap: float = 0.10,
    samples_per_scene: int = 2,
    enable_loop_closure: bool = True,
) -> dict:
    """Build a perimeter-loop workflow config for a 4-corner vehicle LiDAR rig."""
    lf = corner_topics["left_front"]
    rf = corner_topics["right_front"]
    lb = corner_topics["left_back"]
    rb = corner_topics["right_back"]
    return {
        "version": 1,
        "selection": {
            "target_topic": lf,
            "topics": [lf, rf, rb, lb],
        },
        "planner": {
            "mode": "explicit",
            "enable_global_optimization": bool(enable_loop_closure),
            "relations": [
                {
                    "relation_id": "rf_to_lf",
                    "source_topic": rf,
                    "target_topic": lf,
                    "role": "primary",
                },
                {
                    "relation_id": "rb_to_rf",
                    "source_topic": rb,
                    "target_topic": rf,
                    "role": "primary",
                },
                {
                    "relation_id": "lb_to_rb",
                    "source_topic": lb,
                    "target_topic": rb,
                    "role": "primary",
                },
                {
                    "relation_id": "lb_to_lf",
                    "source_topic": lb,
                    "target_topic": lf,
                    "role": "primary",
                },
                {
                    "relation_id": "rb_to_lf_check",
                    "source_topic": rb,
                    "target_topic": lf,
                    "role": "check",
                    "use_for_solution": False,
                    "use_for_optimization": False,
                },
            ],
        },
        "scene_sufficiency": {
            "max_windows_per_relation": max(5, samples_per_scene),
            "min_valid_windows_per_relation": 2,
            "min_overlap_ratio": float(min_overlap),
            "dynamic_distance_threshold_m": 0.40,
            "max_dynamic_unmatched_ratio": 0.70,
            "min_wall_plane_count": 1,
            "min_corner_pair_count": 1,
        },
        "repeatability": {
            "max_windows_per_edge": max(5, samples_per_scene),
            "pass_translation_p95_m": 0.25,
            "pass_rotation_p95_deg": 2.0,
        },
        "visualization": {
            "enabled": True,
            "save_merged_clouds": True,
        },
    }


def select_synchronized_pairs_across_scenes(
    source_metas: list,
    target_metas: list,
    sync_threshold_ns: int,
    *,
    max_pairs: int,
    record_to_scene: dict[str, str] | None = None,
    samples_per_scene: int = 1,
) -> list[tuple[object, object, int, str]]:
    """Select synchronized pairs distributed evenly across all discovered scenes."""
    if not record_to_scene or len(set(record_to_scene.values())) <= 1:
        scene_id = (
            next(iter(record_to_scene.values())) if record_to_scene else "scene_0"
        )
        pairs = find_synchronized_pairs(
            source_metas, target_metas, sync_threshold_ns, max_pairs=max_pairs
        )
        return [(s, t, dt, scene_id) for s, t, dt in pairs]

    src_by_scene: dict[str, list] = defaultdict(list)
    tgt_by_scene: dict[str, list] = defaultdict(list)
    for meta in source_metas:
        src_by_scene[record_to_scene.get(meta.record_path, "scene_0")].append(meta)
    for meta in target_metas:
        tgt_by_scene[record_to_scene.get(meta.record_path, "scene_0")].append(meta)

    selected: list[tuple[object, object, int, str]] = []
    for scene_id in sorted(set(src_by_scene) & set(tgt_by_scene)):
        scene_pairs = find_synchronized_pairs(
            src_by_scene[scene_id],
            tgt_by_scene[scene_id],
            sync_threshold_ns,
            max_pairs=0,
        )
        if not scene_pairs:
            continue
        k = max(1, int(samples_per_scene))
        if len(scene_pairs) > k:
            # Sample around middle of scene (avoid start/end edge artifacts)
            indices = np.linspace(
                len(scene_pairs) // 4,
                max(len(scene_pairs) // 4, (3 * len(scene_pairs)) // 4),
                num=k,
                dtype=int,
            )
            indices = sorted(set(int(i) for i in indices))
            scene_pairs = [scene_pairs[i] for i in indices]
        for s_meta, t_meta, dt in scene_pairs:
            selected.append((s_meta, t_meta, dt, scene_id))
    return selected


def auto_initialize_missing_edges(
    relations: list[dict],
    metadata_by_topic: dict,
    sync_threshold_ns: int,
    tf_edges: list[TransformEdge],
    tf_graph: dict,
    topic_infos: dict[str, dict],
    cloud_cache: dict,
    record_to_scene: dict[str, str] | None,
    *,
    force_recovery: bool = False,
) -> tuple[list[TransformEdge], dict, dict[str, str]]:
    """Estimate coarse 4-DoF BEV transforms for edges without TF or with weak priors."""
    init_sources: dict[str, str] = {}
    new_edges: list[TransformEdge] = []
    needed_metas = []
    edge_samples: dict[str, list[tuple]] = {}

    for relation in relations:
        if not bool(relation.get("use_for_solution", True)):
            continue
        src_topic = relation["source_topic"]
        tgt_topic = relation["target_topic"]
        src_frame = relation["source_frame"]
        tgt_frame = relation["target_frame"]
        existing = (
            lookup_transform(tf_graph, src_frame, tgt_frame) if tf_graph else None
        )
        if existing is not None and not force_recovery:
            init_sources[relation["relation_id"]] = "tf_graph"
            continue

        pairs = select_synchronized_pairs_across_scenes(
            metadata_by_topic.get(src_topic, []),
            metadata_by_topic.get(tgt_topic, []),
            sync_threshold_ns,
            max_pairs=6,
            record_to_scene=record_to_scene,
            samples_per_scene=1,
        )
        if not pairs:
            continue
        edge_samples[relation["relation_id"]] = pairs
        for s_meta, t_meta, _, _ in pairs:
            if (s_meta.topic, int(s_meta.timestamp_ns)) not in cloud_cache:
                needed_metas.append(s_meta)
            if (t_meta.topic, int(t_meta.timestamp_ns)) not in cloud_cache:
                needed_metas.append(t_meta)

    if needed_metas:
        prefetched = prefetch_pointcloud_cache(needed_metas)
        cloud_cache.update(prefetched)

    for relation in relations:
        rel_id = relation["relation_id"]
        if rel_id not in edge_samples:
            continue
        src_frame = relation["source_frame"]
        tgt_frame = relation["target_frame"]
        existing = (
            lookup_transform(tf_graph, src_frame, tgt_frame) if tf_graph else None
        )
        cloud_pairs = []
        for s_meta, t_meta, _, _ in edge_samples[rel_id]:
            sc = cloud_cache.get((s_meta.topic, int(s_meta.timestamp_ns)))
            tc = cloud_cache.get((t_meta.topic, int(t_meta.timestamp_ns)))
            if (
                sc is not None
                and tc is not None
                and len(sc.points) > 0
                and len(tc.points) > 0
            ):
                cloud_pairs.append((sc, tc))
        if not cloud_pairs:
            continue

        if existing is None:
            logging.info(
                "Auto-initializing %s -> %s via multi-scene 4-DoF BEV (%d scenes)...",
                src_frame,
                tgt_frame,
                len(cloud_pairs),
            )
            T_coarse = coarse_align_bev_multiscene(cloud_pairs)
            source_label = "auto_bev_multiscene"
        else:
            # Check if existing seed has low non-ground overlap; recover if needed
            from lidar2lidar.bev_diagnostics import split_ground_mask

            fits = []
            for sc, tc in cloud_pairs:
                sd = sc.voxel_down_sample(0.4)
                td = tc.voxel_down_sample(0.4)
                sp = np.asarray(sd.points)
                tp = np.asarray(td.points)
                gs = split_ground_mask(sp)
                gt = split_ground_mask(tp)
                if np.sum(~gs) >= 20 and np.sum(~gt) >= 20:
                    s_ng = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sp[~gs]))
                    t_ng = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(tp[~gt]))
                else:
                    s_ng, t_ng = sd, td
                fits.append(
                    o3d.pipelines.registration.evaluate_registration(
                        s_ng, t_ng, 0.7, existing
                    ).fitness
                )
            if float(np.median(fits)) >= 0.30:
                init_sources[rel_id] = "tf_graph"
                continue
            logging.info(
                "Existing TF %s -> %s weak 0.7m fit (%.3f); trying BEV recovery...",
                src_frame,
                tgt_frame,
                float(np.median(fits)),
            )
            T_coarse = coarse_align_bev_pair(
                cloud_pairs[0][0], cloud_pairs[0][1], existing
            )
            source_label = "auto_bev_recovered"

        if T_coarse is not None and np.isfinite(T_coarse).all():
            new_edges.append(
                TransformEdge(
                    parent_frame=tgt_frame,
                    child_frame=src_frame,
                    transform=T_coarse,
                    source_topic=source_label,
                    timestamp_ns=None,
                    is_static=True,
                )
            )
            init_sources[rel_id] = source_label

    if new_edges:
        merged = merge_transform_edges(tf_edges, new_edges)
        return merged, build_transform_graph(merged), init_sources
    return tf_edges, tf_graph, init_sources


def _compute_loop_closure_residuals(
    transforms_by_edge: dict[tuple[str, str], np.ndarray],
    target_topic: str,
) -> tuple[float, float] | None:
    """Return max cycle residual if perimeter closes back to target_topic."""
    if len(transforms_by_edge) < 3:
        return None
    # Construct dummy edge_results for compose_topic_transforms and check cycle
    edges = list(transforms_by_edge.items())
    # Look for a 4-cycle or any cycle by composing spanning tree + remaining edges
    adj: dict[str, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for (s, t), T in edges:
        adj[s].append((t, np.linalg.inv(T)))
        adj[t].append((s, T))
    if target_topic not in adj:
        return None
    # BFS spanning tree from target_topic
    tree_T = {target_topic: np.eye(4, dtype=float)}
    tree_edges: set[tuple[str, str]] = set()
    queue = [target_topic]
    while queue:
        cur = queue.pop(0)
        for nxt, step_T in adj[cur]:
            if nxt not in tree_T:
                tree_T[nxt] = tree_T[cur] @ step_T
                tree_edges.add((cur, nxt))
                tree_edges.add((nxt, cur))
                queue.append(nxt)
    loop_errs = []
    for (s, t), meas_T in edges:
        if (s, t) in tree_edges or s not in tree_T or t not in tree_T:
            continue
        pred_T = np.linalg.inv(tree_T[t]) @ tree_T[s]
        d = transform_delta_metrics(meas_T, pred_T)
        loop_errs.append((d["translation_norm_m"], d["rotation_deg"]))
    if not loop_errs:
        return None
    return (
        max(e[0] for e in loop_errs),
        max(e[1] for e in loop_errs),
    )


def build_scene_and_method_reports(
    *,
    edge_results: list[dict],
    all_edge_runs: list[dict],
    target_topic: str,
    normal_mode: str,
    scenes: list[dict],
    metadata_by_topic: dict,
    sync_threshold_ns: int,
    cloud_cache: dict,
    load_cloud,
    bev_dir: Path,
    primary_method: int = 2,
) -> dict:
    """Build scene comparison, 4-method comparison, and zoomed BEV visualizations."""
    bev_dir.mkdir(parents=True, exist_ok=True)
    scene_ids = [s["scene_id"] for s in scenes]
    primary_key = method_name(primary_method, normal_mode)

    # 1. Organize per-(scene, method, edge) runs
    # all_edge_runs entries come from edge_results (and skipped_edges if any)
    runs_by_scene_method_edge: dict[str, dict[str, dict[tuple[str, str], dict]]] = (
        defaultdict(lambda: defaultdict(dict))
    )
    runs_by_method_edge: dict[str, dict[tuple[str, str], list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    edge_keys_solution: list[tuple[str, str]] = []
    for er in all_edge_runs:
        ekey = (er["source_topic"], er["target_topic"])
        if bool(er.get("use_for_solution", True)) and ekey not in edge_keys_solution:
            edge_keys_solution.append(ekey)
        for m_summary in er.get("method_summaries", []):
            m_id = int(m_summary["method"])
            m_label = method_name(m_id, normal_mode)
            for run in m_summary.get("all_runs", []):
                s_id = run.get("scene_id", scene_ids[0] if scene_ids else "scene_0")
                runs_by_method_edge[m_label][ekey].append(run)
                # Keep one representative run per (scene, method, edge)
                if ekey not in runs_by_scene_method_edge[s_id][m_label]:
                    runs_by_scene_method_edge[s_id][m_label][ekey] = run

    # 2. Scene comparison rows + per-scene rig BEV rendering
    scene_rows: list[dict] = []
    scene_grid_entries: list[dict] = []
    all_method_labels = sorted(runs_by_method_edge)

    for s_id in scene_ids:
        primary_runs = runs_by_scene_method_edge.get(s_id, {}).get(primary_key, {})
        # Loop closure error per method on this scene
        loop_by_method: dict[str, dict] = {}
        for m_label in all_method_labels:
            m_runs = runs_by_scene_method_edge.get(s_id, {}).get(m_label, {})
            t_map = {
                ek: np.asarray(r["transformation"], dtype=float)
                for ek, r in m_runs.items()
                if ek in edge_keys_solution
            }
            loop_err = _compute_loop_closure_residuals(t_map, target_topic)
            if loop_err is not None:
                loop_by_method[m_label] = {
                    "translation_m": float(loop_err[0]),
                    "rotation_deg": float(loop_err[1]),
                }

        edge_obs_summary: dict[str, dict] = {}
        weak_edges: list[str] = []
        advice_list: list[str] = []
        min_ng = None
        for ek, r in primary_runs.items():
            obs = r.get("observability", {})
            short_edge = f"{ek[0].split('/')[-2]}->{ek[1].split('/')[-2]}"
            edge_obs_summary[short_edge] = obs
            if ek not in edge_keys_solution:
                continue
            ng = obs.get("non_ground_matched_count")
            if ng is not None:
                min_ng = ng if min_ng is None else min(min_ng, ng)
            if obs.get("feature_status") != "healthy":
                weak_edges.append(short_edge)
                advice_list.append(f"{short_edge}: {obs.get('recapture_advice', '')}")

        primary_loop = loop_by_method.get(primary_key)
        loop_tuple = (
            (primary_loop["translation_m"], primary_loop["rotation_deg"])
            if primary_loop is not None
            else None
        )
        scene_status = "healthy"
        if weak_edges:
            scene_status = "weak_features"
        elif primary_loop is not None and (
            primary_loop["translation_m"] > 0.25 or primary_loop["rotation_deg"] > 2.0
        ):
            scene_status = "loop_inconsistent"

        # Render per-scene merged rig BEV if synchronized clouds are available
        bev_info = None
        if primary_runs:
            # Build topic transforms in target_topic frame for this scene
            pseudo_edges = [
                {
                    "source_topic": ek[0],
                    "target_topic": ek[1],
                    "best_run": {"transformation": r["transformation"]},
                }
                for ek, r in primary_runs.items()
                if ek in edge_keys_solution
            ]
            composed = compose_topic_transforms(target_topic, pseudo_edges)
            topic_transforms = composed["topic_transforms"]
            ref_run = next(iter(primary_runs.values()))
            ref_ts = int(ref_run["target_timestamp_ns"])
            # Pick nearest synced cloud per topic in this scene
            sensor_clouds_np: dict[str, np.ndarray] = {}
            transforms_short: dict[str, np.ndarray] = {}
            for topic, T_t in topic_transforms.items():
                metas = metadata_by_topic.get(topic, [])
                if not metas:
                    continue
                nearest = min(metas, key=lambda m: abs(int(m.timestamp_ns) - ref_ts))
                if abs(int(nearest.timestamp_ns) - ref_ts) <= max(
                    sync_threshold_ns, int(50e6)
                ):
                    cld = load_cloud(nearest, cloud_cache)
                    short_name = topic.split("/")[-2] if "/" in topic else topic
                    sensor_clouds_np[short_name] = np.asarray(
                        cld.points, dtype=np.float64
                    )
                    transforms_short[short_name] = T_t
            if len(sensor_clouds_np) >= 2:
                target_short = (
                    target_topic.split("/")[-2] if "/" in target_topic else target_topic
                )
                bev_path = bev_dir / f"scene_{s_id}_rig_bev.png"
                bev_info = render_scene_rig_bev(
                    s_id,
                    sensor_clouds_np,
                    transforms_short,
                    target_short,
                    bev_path,
                    loop_error=loop_tuple,
                    edge_obs=edge_obs_summary,
                )
                scene_grid_entries.append(
                    {
                        "scene_id": s_id,
                        "sensor_clouds": sensor_clouds_np,
                        "transforms": transforms_short,
                        "status": scene_status,
                        "loop_error": loop_tuple,
                        "min_ng_matches": min_ng,
                    }
                )

        scene_rows.append(
            {
                "scene_id": s_id,
                "status": scene_status,
                "weak_edges": weak_edges,
                "min_non_ground_matches": min_ng,
                "primary_loop_translation_m": (
                    primary_loop["translation_m"] if primary_loop else None
                ),
                "primary_loop_rotation_deg": (
                    primary_loop["rotation_deg"] if primary_loop else None
                ),
                "loop_by_method": loop_by_method,
                "edges": edge_obs_summary,
                "recapture_advice": (
                    " | ".join(advice_list) if advice_list else "场景特征充足"
                ),
                "rig_bev_image": bev_info["file"] if bev_info else None,
                "rig_bev_rois": bev_info["rois"] if bev_info else [],
            }
        )

    scenes_grid_path = None
    if scene_grid_entries:
        scenes_grid_path = str(bev_dir / "scenes_comparison_bev.png")
        render_scenes_comparison_grid(scene_grid_entries, scenes_grid_path)

    # 3. Method comparison across all scenes & edges
    method_rows: list[dict] = []
    primary_consensus_by_edge: dict[tuple[str, str], np.ndarray] = {}
    for er in edge_results:
        ekey = (er["source_topic"], er["target_topic"])
        for ms in er.get("method_summaries", []):
            if int(ms["method"]) == primary_method:
                primary_consensus_by_edge[ekey] = np.asarray(
                    ms["best_run"]["transformation"], dtype=float
                )

    healthy_scene_set = {
        row["scene_id"] for row in scene_rows if row["status"] == "healthy"
    }
    for m_label in all_method_labels:
        edge_map = runs_by_method_edge[m_label]
        eval_fits, eval_rmses, ng_fits, ng_rmses, runtimes = [], [], [], [], []
        spreads_t, spreads_r = [], []
        healthy_spreads_t, healthy_spreads_r = [], []
        delta_vs_primary_t, delta_vs_primary_r = [], []

        for ekey, runs in edge_map.items():
            for r in runs:
                obs = r.get("observability", {})
                if obs.get("eval_fitness") is not None:
                    eval_fits.append(float(obs["eval_fitness"]))
                if obs.get("eval_rmse_m") is not None:
                    eval_rmses.append(float(obs["eval_rmse_m"]))
                if obs.get("non_ground_fitness") is not None:
                    ng_fits.append(float(obs["non_ground_fitness"]))
                if obs.get("non_ground_rmse_m") is not None:
                    ng_rmses.append(float(obs["non_ground_rmse_m"]))
                if r.get("runtime_s") is not None:
                    runtimes.append(float(r["runtime_s"]))

            # Compute cross-scene spread on healthy or all runs (primary/solution edges)
            Ts = [np.asarray(r["transformation"], dtype=float) for r in runs]
            if len(Ts) >= 2 and ekey in edge_keys_solution:
                pair_d = [
                    transform_delta_metrics(Ts[i], Ts[j])
                    for i, j in itertools.combinations(range(len(Ts)), 2)
                ]
                spreads_t.append(max(d["translation_norm_m"] for d in pair_d))
                spreads_r.append(max(d["rotation_deg"] for d in pair_d))

                h_Ts = [
                    np.asarray(r["transformation"], dtype=float)
                    for r in runs
                    if r.get("scene_id") in healthy_scene_set
                ]
                if len(h_Ts) >= 2:
                    h_d = [
                        transform_delta_metrics(h_Ts[i], h_Ts[j])
                        for i, j in itertools.combinations(range(len(h_Ts)), 2)
                    ]
                    healthy_spreads_t.append(max(d["translation_norm_m"] for d in h_d))
                    healthy_spreads_r.append(max(d["rotation_deg"] for d in h_d))

            if ekey in primary_consensus_by_edge and Ts:
                from lidar2lidar.record_utils import select_se3_medoid_index

                med_T = Ts[select_se3_medoid_index(Ts)]
                dp = transform_delta_metrics(primary_consensus_by_edge[ekey], med_T)
                delta_vs_primary_t.append(dp["translation_norm_m"])
                delta_vs_primary_r.append(dp["rotation_deg"])

        loop_ts = [
            row["loop_by_method"][m_label]["translation_m"]
            for row in scene_rows
            if m_label in row["loop_by_method"]
        ]
        loop_rs = [
            row["loop_by_method"][m_label]["rotation_deg"]
            for row in scene_rows
            if m_label in row["loop_by_method"]
        ]
        method_rows.append(
            {
                "method": m_label,
                "is_primary": m_label == primary_key,
                "successful_runs": sum(len(v) for v in edge_map.values()),
                "mean_eval_fitness": float(np.mean(eval_fits)) if eval_fits else None,
                "mean_eval_rmse_m": float(np.mean(eval_rmses)) if eval_rmses else None,
                "mean_non_ground_fitness": float(np.mean(ng_fits)) if ng_fits else None,
                "mean_non_ground_rmse_m": (
                    float(np.mean(ng_rmses)) if ng_rmses else None
                ),
                "healthy_scene_translation_spread_m": (
                    float(max(healthy_spreads_t)) if healthy_spreads_t else None
                ),
                "healthy_scene_rotation_spread_deg": (
                    float(max(healthy_spreads_r)) if healthy_spreads_r else None
                ),
                "max_scene_translation_spread_m": (
                    float(max(spreads_t)) if spreads_t else None
                ),
                "max_scene_rotation_spread_deg": (
                    float(max(spreads_r)) if spreads_r else None
                ),
                "median_loop_translation_m": (
                    float(np.median(loop_ts)) if loop_ts else None
                ),
                "max_loop_translation_m": float(max(loop_ts)) if loop_ts else None,
                "median_loop_rotation_deg": (
                    float(np.median(loop_rs)) if loop_rs else None
                ),
                "max_loop_rotation_deg": float(max(loop_rs)) if loop_rs else None,
                "max_delta_to_primary_m": (
                    float(max(delta_vs_primary_t)) if delta_vs_primary_t else None
                ),
                "max_delta_to_primary_deg": (
                    float(max(delta_vs_primary_r)) if delta_vs_primary_r else None
                ),
                "mean_runtime_s": float(np.mean(runtimes)) if runtimes else None,
            }
        )

    methods_sheet_path = None
    if len(method_rows) > 1 and edge_results:
        # Pick representative healthy edge & scene to render zoomed method comparison
        rep_edge = edge_results[0]
        rep_ekey = (rep_edge["source_topic"], rep_edge["target_topic"])
        rep_best = rep_edge["best_run"]
        rep_scene = rep_best.get("scene_id", scene_ids[0] if scene_ids else "scene_0")
        m_transforms = {
            "initial": np.asarray(rep_edge["initial_transform"], dtype=float)
        }
        for m_label in all_method_labels:
            run = (
                runs_by_scene_method_edge.get(rep_scene, {})
                .get(m_label, {})
                .get(rep_ekey)
            )
            if run is not None:
                m_transforms[m_label] = np.asarray(run["transformation"], dtype=float)
        src_metas = metadata_by_topic.get(rep_edge["source_topic"], [])
        tgt_metas = metadata_by_topic.get(rep_edge["registration_target_topic"], [])
        s_meta = min(
            src_metas,
            key=lambda m: abs(
                int(m.timestamp_ns) - int(rep_best["source_timestamp_ns"])
            ),
        )
        t_meta = min(
            tgt_metas,
            key=lambda m: abs(
                int(m.timestamp_ns) - int(rep_best["target_timestamp_ns"])
            ),
        )
        s_cld = load_cloud(s_meta, cloud_cache)
        t_cld = load_cloud(t_meta, cloud_cache)
        methods_sheet_path = str(bev_dir / "methods_comparison.png")
        edge_lbl = (
            f"{rep_scene} | "
            f"{rep_ekey[0].split('/')[-2]}->{rep_ekey[1].split('/')[-2]}"
        )
        render_methods_comparison_sheet(
            np.asarray(s_cld.points),
            np.asarray(t_cld.points),
            m_transforms,
            {r["method"]: r for r in method_rows},
            methods_sheet_path,
            edge_label=edge_lbl,
        )

    return {
        "scene_comparison": {
            "scene_count": len(scene_rows),
            "healthy_scene_count": sum(
                1 for r in scene_rows if r["status"] == "healthy"
            ),
            "scenes": scene_rows,
            "scenes_comparison_bev": scenes_grid_path,
        },
        "method_comparison": {
            "primary_method": primary_key,
            "methods": method_rows,
            "methods_comparison_image": methods_sheet_path,
        },
    }


def write_customer_summary_and_markdown(
    *,
    output_dir: Path,
    target_topic: str,
    target_frame: str,
    topic_infos: dict[str, dict],
    final_topic_transforms: dict[str, np.ndarray],
    metrics_output: dict,
    scene_comparison: dict,
    method_comparison: dict,
    loop_closure_report: dict | None,
    final_bev_image: str | None = None,
) -> tuple[Path, Path]:
    """Write concise customer_summary.yaml and human-readable summary.md."""
    summary_stats = metrics_output.get("summary", {})
    coarse = metrics_output.get("coarse_metrics", {})
    acceptance = metrics_output.get("final_acceptance", {})
    acc_status = acceptance.get("status", "warning")
    healthy_scenes = int(scene_comparison.get("healthy_scene_count", 0))
    total_scenes = int(scene_comparison.get("scene_count", 0))
    rep_t = coarse.get("edge_repeatability_translation_p95_m")
    rep_r = coarse.get("edge_repeatability_rotation_p95_deg")

    opt_cons = (
        loop_closure_report.get("optimized_consistency")
        if loop_closure_report
        else None
    )
    loop_max_t = opt_cons["translation_residual_m"]["max"] if opt_cons else None
    loop_max_r = opt_cons["rotation_residual_deg"]["max"] if opt_cons else None

    if acc_status == "fail" or healthy_scenes == 0:
        verdict = "recollect_recommended"
        status_zh = "未通过：有效场景不足或标定失败，请按建议补采"
        next_action = (
            "检查 visuals/ 与 scene_diagnostics 后补采含正交墙角/立柱的静止场景"
        )
    elif acc_status == "pass" and healthy_scenes >= 2:
        verdict = "accepted"
        status_zh = "标定成功：多场景重复性与闭环一致性良好（请目视确认 BEV 图后使用）"
        next_action = "查看 visuals/ 确认墙面无重影后，部署 calibrated_tf.yaml"
    else:
        verdict = "review_required"
        status_zh = "建议人工复核：外参已收敛，部分质量门限提示需目视确认"
        next_action = (
            "查看 visuals/ 中的局部放大 ROI 与 scene_diagnostics 后决定是否使用或补采"
        )

    extrinsics_summary = []
    for topic in sorted(final_topic_transforms):
        if topic == target_topic:
            continue
        T = np.asarray(final_topic_transforms[topic], dtype=float)
        frame_id = topic_infos[topic]["frame_id"]
        rot = R.from_matrix(T[:3, :3])
        quat_xyzw = rot.as_quat().tolist()
        ypr_deg = rot.as_euler("zyx", degrees=True).tolist()
        extrinsics_summary.append(
            {
                "child_frame": frame_id,
                "parent_frame": target_frame,
                "translation_xyz_m": [round(float(v), 5) for v in T[:3, 3]],
                "yaw_pitch_roll_deg": [round(float(v), 3) for v in ypr_deg],
                "quaternion_xyzw": [round(float(v), 6) for v in quat_xyzw],
                "file": f"calibrated/{target_frame}_{frame_id}_extrinsics.yaml",
            }
        )

    scene_items = []
    for row in scene_comparison.get("scenes", []):
        lt = row.get("primary_loop_translation_m")
        lr = row.get("primary_loop_rotation_deg")
        scene_items.append(
            {
                "scene_id": row["scene_id"],
                "status": row["status"],
                "loop_residual_cm": round(lt * 100.0, 2) if lt is not None else None,
                "loop_rotation_deg": round(lr, 3) if lr is not None else None,
                "min_non_ground_matches": row.get("min_non_ground_matches"),
                "advice": row.get("recapture_advice"),
                "rig_bev_image": row.get("rig_bev_image"),
            }
        )

    visuals_payload = {
        "final_rig_bev": final_bev_image,
        "scenes_comparison_bev": scene_comparison.get("scenes_comparison_bev"),
        "methods_comparison": method_comparison.get("methods_comparison_image"),
        "per_scene_rig_bevs": [
            row["rig_bev_image"]
            for row in scene_comparison.get("scenes", [])
            if row.get("rig_bev_image")
        ],
    }

    customer_payload = {
        "schema_version": 1,
        "module": "lidar2lidar",
        "verdict": verdict,
        "release_ready": bool(acceptance.get("release_ready", False)),
        "calibration_status_zh": status_zh,
        "final_extrinsics_file": "calibrated_tf.yaml",
        "target_frame": target_frame,
        "extrinsics": extrinsics_summary,
        "key_metrics": {
            "total_scenes": total_scenes,
            "healthy_scenes": healthy_scenes,
            "calibrated_edges": int(summary_stats.get("calibrated_edges", 0)),
            "repeatability_translation_p95_m": (
                round(float(rep_t), 4) if rep_t is not None else None
            ),
            "repeatability_rotation_p95_deg": (
                round(float(rep_r), 4) if rep_r is not None else None
            ),
            "loop_residual_max_m": (
                round(float(loop_max_t), 4) if loop_max_t is not None else None
            ),
            "loop_residual_max_deg": (
                round(float(loop_max_r), 4) if loop_max_r is not None else None
            ),
            "average_fitness": (
                round(float(summary_stats["average_fitness"]), 4)
                if summary_stats.get("average_fitness") is not None
                else None
            ),
            "average_inlier_rmse_m": (
                round(float(summary_stats["average_inlier_rmse"]), 4)
                if summary_stats.get("average_inlier_rmse") is not None
                else None
            ),
        },
        "scene_diagnostics": scene_items,
        "visuals": visuals_payload,
        "next_action": next_action,
        "developer_diagnostics": "diagnostics/",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    customer_yaml = output_dir / "customer_summary.yaml"
    customer_yaml.write_text(
        yaml.safe_dump(customer_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    lines = [
        "# LiDAR-to-LiDAR 标定结果报告",
        "",
        f"- **最终结论**：`{verdict}` — {status_zh}",
        f"- **基准坐标系**：`{target_frame}` (`{target_topic}`)",
        f"- **有效静止场景**：`{healthy_scenes} / {total_scenes}`",
        (
            f"- **多场景重复性 (P95)**：`{rep_t * 100:.2f} cm / {rep_r:.3f}°`"
            if rep_t is not None and rep_r is not None
            else "- **多场景重复性 (P95)**：暂无"
        ),
        (
            f"- **闭环残差 (Max)**：`{loop_max_t * 100:.2f} cm / {loop_max_r:.3f}°`"
            if loop_max_t is not None and loop_max_r is not None
            else "- **闭环残差**：无闭环拓扑"
        ),
        f"- **下一步建议**：{next_action}",
        "",
        "## 1. 最终推荐外参（`calibrated_tf.yaml`）",
        "",
        "| 子雷达 (`child_frame`) | 平移 `[x, y, z]` (m) | "
        "旋转 `[yaw, pitch, roll]` (°) | 单边文件 |",
        "|---|---|---|---|",
    ]
    for item in extrinsics_summary:
        t_str = ", ".join(f"{v:.4f}" for v in item["translation_xyz_m"])
        r_str = ", ".join(f"{v:.2f}" for v in item["yaw_pitch_roll_deg"])
        lines.append(
            f"| `{item['child_frame']}` | `[{t_str}]` | "
            f"`[{r_str}]` | `{item['file']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. 逐场景特征与采集检查",
            "",
            "| 场景 ID | 状态 | 闭环误差 | 最少非地面重叠点 | 建议 / 说明 |",
            "|---|---|---:|---:|---|",
        ]
    )
    for sc in scene_items:
        l_txt = (
            f"{sc['loop_residual_cm']:.1f} cm / {sc['loop_rotation_deg']:.2f}°"
            if sc["loop_residual_cm"] is not None
            else "-"
        )
        ng_txt = str(sc["min_non_ground_matches"] or "-")
        lines.append(
            f"| `{sc['scene_id']}` | `{sc['status']}` | "
            f"{l_txt} | {ng_txt} | {sc['advice']} |"
        )

    methods = method_comparison.get("methods", [])
    if len(methods) > 1:
        lines.extend(
            [
                "",
                "## 3. 四方法对比（同输入同初值统一评价）",
                "",
                "| 方法 | 主用 | 健康场景最大差异 | 闭环中位误差 | 非地面 RMSE | 单对耗时 |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for m in methods:
            sp_t = m.get("healthy_scene_translation_spread_m")
            sp_r = m.get("healthy_scene_rotation_spread_deg")
            sp_txt = (
                f"{sp_t * 100:.1f} cm / {sp_r:.2f}°"
                if sp_t is not None and sp_r is not None
                else "-"
            )
            lp_t = m.get("median_loop_translation_m")
            lp_r = m.get("median_loop_rotation_deg")
            lp_txt = (
                f"{lp_t * 100:.1f} cm / {lp_r:.2f}°"
                if lp_t is not None and lp_r is not None
                else "-"
            )
            rmse = m.get("mean_non_ground_rmse_m")
            rmse_txt = f"{rmse * 100:.1f} cm" if rmse is not None else "-"
            rt = m.get("mean_runtime_s")
            rt_txt = f"{rt:.2f} s" if rt is not None else "-"
            use_flag = "是" if m["is_primary"] else "否"
            lines.append(
                f"| `{m['method']}` | {use_flag} | {sp_txt} | "
                f"{lp_txt} | {rmse_txt} | {rt_txt} |"
            )

    lines.extend(
        [
            "",
            "## 4. 直观 BEV 可视化结果",
            "",
            f"- 最终外参融合 BEV（含局部 9 m 墙角放大）：`{final_bev_image or '-'}`",
            f"- 多场景并排对比图：`{visuals_payload['scenes_comparison_bev'] or '-'}`",
        ]
    )
    if visuals_payload["methods_comparison"]:
        lines.append(f"- 算法细节对比图：`{visuals_payload['methods_comparison']}`")
    lines.append("- 开发者完整中间产物均已归档至 `diagnostics/`。")

    summary_md = output_dir / "summary.md"
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return customer_yaml, summary_md
