---
audience: user
stability: stable
---

# Calibration run, review, and visualization guide

This guide explains how to do a minimal validation run, how to read the output
artifacts, how to judge the metrics, and which visualization files matter for
each calibration module.

## 0. Three-tier diagnostic and visualization principle

All calibration modules separate outputs into **three explicit layers** so a
reviewer can judge result quality in seconds without wading through raw solver
dumps (following industry review conventions from Kalibr, Open3D, Autoware,
and Apollo):

| Tier | Audience & purpose | Allowed artifacts | Layout rule |
| --- | --- | --- | --- |
| **Tier 1 — Deliverable & 10-second visual verdict** | Users, integration, release sign-off | `calibration_report.html`, `customer_summary.yaml`, `calibrated_tf.yaml`, `extrinsics/`, `review_figures/*.png` | **Clean, zero-clutter.** `review_figures/` contains **PNGs only** (no YAML/CSV/JSON). HTML leads with verdict banner, headline KPIs, embedded PNG gallery, and plain-language actions. |
| **Tier 2 — On-demand 3D visual check** | Manual spot-check before promotion or when a gate warns | `pointclouds/*.pcd` / `*.ply` | Colored point clouds in a **single common frame** (`base_link` or `imu`), collapsed behind `<details>` in HTML and opened only on demand. |
| **Tier 3 — Engineering debug & deep metrics** | Algorithm developers, root-cause analysis, CI | `metrics.yaml`, `diagnostics/*.yaml`, `diagnostics/*.csv`, `analysis_details.yaml`, `l2l_edges.yaml`, `window_screening.yaml`, `runs/`, `train_segments/`, `holdout_segments/`, intermediate stage extrinsics | Strictly quarantined from `review_figures/` and collapsed under `<details>` in user-facing HTML. Never mix raw solver traces into customer summaries. |

### How to judge quality fast (10-second visual checklist)

1. **`base_link -> imu` / 4-corner rig (`imu2base_review.png`, 2×3 board)** — must show **real fused static point clouds (all 4 corners when available)**, **vehicle chassis outline**, **`base_link` RFU axes**, **`imu_link` axes**, and **all 4 corner LiDAR coordinate axes** across:
   - **A. BEV (X-Y)**: walls are crisp single lines (no double-wall ghosting); chassis outline matches vehicle silhouette; `imu_link` offset matches physical tape measure; gold box highlights ROI (D).
   - **B. Side elevation (Y-Z)**: ground lies flat on **`Z = 0`**; front vs back LiDAR markers sit at consistent mounting heights.
   - **C. Rear elevation (X-Z)**: ground lies flat on **`Z = 0`**; left vs right heights and IMU lateral offset match physical reality.
   - **D. Wall/Structure ROI Zoom**: centimeter-scale crop of the densest vertical structure (`Z = 0.35–2.6 m`) to catch subtle multi-sensor double walls.
   - **E. Ground Z Distribution**: per-sensor ground height histogram with `p50 / |p95| / σ` around `Z = 0`.
   - **F. Cross-Checks / Physical Summary**: GNSS/motion/rectangle angle bars when `≥ 2` checks exist, otherwise physical summary + checklist.
2. **Same-scale Before / After + Residual CDF (`imu2base_before_after_cdf.png`)** — compare initial/raw frame vs aligned/leveled frame on identical axes with `p50 / p95` CDF curves.
3. **Precision-first HTML KPIs & Provenance** — Tier 1 HTML reports (`write_lidar2imu_paradigm_outputs`) lead with 4 precision KPIs (**Holdout alignment error**, **Cross-segment repeatability σ**, **Observability / healthy edges**, **Physical prior deviation**) plus a compact footer recording `git_sha`, `git_dirty`, timestamp, and `config_hash`. `review_figures/` is hard-linked single-source (zero duplicate drift) and `debug/debug_index.yaml` indexes Tier 3 artifacts natively. (*Parity note:* `imu2base_calib.py` currently uses `diagnostics/imu2base_review.html`, hard-linked `review_figures/`, `debug/debug_index.yaml`, and `provenance` in `imu2base_report.yaml`; migrating it to top-level `calibration_report.html` is tracked for a follow-up.)
4. **Dual-LiDAR L2I (`review_figures/`)** — inspect static wall slices (≤ 2–5 cm gap), turn pure-IMU submap sharpness (calibrated tighter than zero-lever and common-mode controls), multi-heading ground-vs-gravity alignment, and holdout 3-curve dynamics.
5. **Never promote on solver convergence alone** — require visual overlay sharpness + independent holdout + physical sanity checks together.

### P2 roadmap (planned production upgrades)

- **Browser-native Tier 2 3D viewer**: emit lightweight interactive 3D bundles (e.g., Rerun `.rrd`, Foxglove layout, or standalone WebGL HTML) allowing one-click sensor toggling, Z-slicing, and wall-gap measurement without installing CloudCompare.
- **Cross-vehicle / cross-version regression dashboard**: append one structured Tier 3 summary record (JSON/Parquet) per run to decouple single-vehicle delivery sign-off from longitudinal algorithm benchmarking.

## 1. Shared review order

When `customer_summary.yaml` is present (`camera`, `lidar2lidar`, and native GRIL), open it (or `summary.md` for `lidar2lidar`) first for the concise verdict, extrinsics, and next action. Other modules may not produce this file; use their module-specific artifacts below.

For detailed developer review (`camera2camera`, `lidar2camera`, and `lidar2lidar`), use this review order:

1. `diagnostics/standardized_data.yaml`
2. `diagnostics/data_quality.yaml`
3. `metrics.yaml`
4. `diagnostics/acceptance_report.yaml`
5. `diagnostics/visualization_index.yaml`

Why this order matters:

- `standardized_data.yaml` tells you what the run actually consumed
- `data_quality.yaml` tells you whether the bag was good enough to trust
- `metrics.yaml` tells you the numeric conclusion
- `acceptance_report.yaml` tells you which gates passed or failed
- `visualization_index.yaml` tells you which images / CSV / PLY files to open

Camera intrinsic uses a similar diagnostics layout under
`calibration_*_diagnostics/`, but does not emit `metrics.yaml`; its review
order is listed separately below. Native GRIL also uses a separate output
contract.

## 2. Minimal validation commands by module

| Module | Minimal validation command | What it proves quickly |
| --- | --- | --- |
| `camera` | `camera-intrinsic-calibrate --config tmp_config.yaml --images-dir /path/to/images --pattern-size 4,3` | confirms the checkerboard dataset and intrinsic pipeline are usable |
| `camera2camera` | `python tools/run_camera2camera_smoke.py --pairs 8` | confirms the stereo bundle-adjustment baseline can recover a synthetic camera↔camera extrinsic |
| `lidar2camera` | `PYTHONPATH=. python3 tools/run_lidar2camera_smoke.py --poses 5` | confirms the runtime and optimizer behave on a synthetic reference case |
| `lidar2lidar` | `lidar2lidar-auto --record-path /path/to/record --conf-dir lidar2lidar/conf --output-dir outputs/lidar2lidar/run` | confirms the record can be parsed and a baseline automatic run can finish |
| `gril` / LiDAR-to-IMU | `lidar2imu run-native --input /path/to/record --input-type record --core-record-ingress tools/gril_record_core_reader/bazel-bin/record_ingress --config CONFIG --executable gril_native_full_frontend --output-dir outputs/gril/run01` | confirms C++ record ingress and native GRIL execution can finish; it does not prove physical extrinsic accuracy |

These are not release procedures. They are the shortest meaningful end-to-end
checks.

## 3. How to read the outputs

### Camera intrinsic

Read in this order:

1. `outputs/camera_intrinsic/captures/<session>/capture_session.yaml` when the dataset came from a live collection pass
2. `outputs/camera_intrinsic/runs/<session>/calibration_diagnostics/data_quality.yaml`
3. `outputs/camera_intrinsic/runs/<session>/calibration_diagnostics/acceptance_report.yaml`
4. `outputs/camera_intrinsic/runs/<session>/calibration_diagnostics/per_view_reprojection.csv`
5. `outputs/camera_intrinsic/runs/<session>/calibration_diagnostics/image_coverage_heatmap.png`
6. `outputs/camera_intrinsic/runs/<session>/comparison_view.png`
7. `outputs/camera_intrinsic/runs/<session>/calibration.yaml`

Primary signals:

- capture resolution vs preview rendering mapping
- `sample_sufficiency`: 36 views, grid redundancy, and outer-corner coverage
- `capture_mode`: one native, unmodified image mode
- `reprojection_fit`: global RMS and per-view tail
- `reprojection_consistency`: solver RMS agrees with direct residuals
- `projection_validity`: radial distortion is monotonic

For the live-capture manifest, inspect these fields first:

- `capture_runtime.actual_capture_resolution`
- `capture_runtime.display_rendering.aspect_ratio_preserved`
- `capture_runtime.display_rendering.render_width`
- `capture_runtime.display_rendering.render_height`
- `capture_runtime.display_rendering.pad_x`
- `capture_runtime.display_rendering.pad_y`

For `comparison_view.png`, the left half must be a real captured frame rather than a blank canvas. The image is only reviewable when the distorted and undistorted views are both present.

### Camera-to-camera

Read in this order:

1. `diagnostics/standardized_data.yaml`
2. `diagnostics/data_quality.yaml`
3. `metrics.yaml`
4. `diagnostics/acceptance_report.yaml`
5. `diagnostics/per_pair_reprojection.csv`
6. `diagnostics/leave_one_out_trials.csv`
7. `diagnostics/parent_image_coverage_heatmap.png`
8. `diagnostics/child_image_coverage_heatmap.png`
9. `diagnostics/epipolar_previews/`

Primary signals:

- final RMS and per-pair RMS tail
- holdout repeatability
- epipolar consistency
- parent/child image coverage
- pose depth / tilt diversity

### LiDAR↔Camera

Read in this order:

1. `diagnostics/standardized_data.yaml`
2. `diagnostics/extraction.yaml`
3. `diagnostics/geometry_resolution.csv`
4. `metrics.yaml`
5. `diagnostics/acceptance_report.yaml`
6. `diagnostics/image_coverage_heatmap.png`
7. `diagnostics/pose_diversity_plot.png`

Primary signals:

- accepted pair ratio
- final RMS and per-pose RMS
- holdout repeatability
- image coverage
- depth / tilt diversity
- board geometry resolution success

### LiDAR-to-LiDAR

Read in this order:

1. `customer_summary.yaml` and `summary.md` for the concise verdict, extrinsics, per-scene recapture advice, and visual paths
2. `visuals/final_calibrated_rig_bev.png` and `visuals/scenes_comparison_bev.png` for zoomed wall/corner BEV verification
3. `metrics.yaml` and `diagnostics/acceptance_report.yaml`
4. `diagnostics/scene_comparison.yaml` and `diagnostics/loop_closure.yaml`
5. `diagnostics/pair_reviews/` and colored merged clouds when `--save-debug` or `--compare-methods` was enabled

Primary signals:

- relation connectivity
- scene sufficiency
- repeatability
- fitness / RMSE / conditioning
- wall and corner sharpness in the merged overlays

### LiDAR-to-IMU

Read in this order:

1. `customer_summary.yaml` for the current verdict and developer-diagnostic paths
2. `manifest.yaml` for input identity, executable identity, stages, and artifact paths
3. `GRIL_Calib_result.txt` for the native solver result
4. `GRIL_full_frontend_trace_v1.txt` and `GRIL_batch_trace_v1.txt` for frontend and batch evidence
5. Post-run reports explicitly requested from evaluation commands, such as `quality_gates.yaml`

Primary signals:

- dataset and timing provenance in the canonical input contract / manifest
- frontend stability and batch-trace integrity
- excitation and parameter observability in post-run evaluation reports
- repeatability, seed sensitivity, non-overlapping windows, and independent holdout
- whether solver behavior and physical evidence support the reported degrees of freedom

`run-native` does not emit the shared `metrics.yaml` or
`diagnostics/standardized_data.yaml` artifact set. Do not apply that review
order to GRIL runs.

## 4. Practical acceptance baselines

| Module | Good first-pass baseline |
| --- | --- |
| `camera` | global reprojection RMS < `1.0 px`; per-view reprojection p95 < `1.5 px`; every grid cell meets its sample count and target corners cover all four outer quadrants; solver/recomputed RMS agree; radial distortion is monotonic |
| `camera2camera` | `final_rms_px <= 1.0`; per-pair p95 <= `1.5 px`; holdout p95 <= `1.5 px`; epipolar p95 <= `1.0 px`; accepted pair ratio healthy; both image coverage and pose diversity pass |
| `lidar2camera` | `final_rms_px <= 1.0`; per-pose p95 <= `1.5 px`; holdout p95 <= `1.5 px`; accepted pair ratio healthy; image coverage / pose diversity / board geometry pass |
| `lidar2lidar` | `release_ready: true`; required relations connected; scene sufficiency and repeatability pass; overlays do not show ghosting / double edges |
| `lidar2imu` | post-run `quality_gates.yaml` reports `verdict: accepted`, `release_ready: true`, no hard failures or unobservable/missing gates; independent physical evidence is still required for accuracy claims |

These are review baselines, not a substitute for project-specific release gates.

## 5. Visualization files that actually matter

| Module | Files to open | What you are checking visually |
| --- | --- | --- |
| `camera` | `runs/<session>/comparison_view.png`, `runs/<session>/calibration_diagnostics/image_coverage_heatmap.png` | undistortion sanity and board coverage |
| `camera2camera` | `runs/<session>/diagnostics/parent_image_coverage_heatmap.png`, `runs/<session>/diagnostics/child_image_coverage_heatmap.png`, `runs/<session>/diagnostics/pose_diversity_plot.png`, `runs/<session>/diagnostics/epipolar_previews/` | both cameras saw enough board motion and correspondences remain close to predicted epipolar lines |
| `lidar2camera` | `image_coverage_heatmap.png`, `pose_diversity_plot.png`, any overlay artifact listed in diagnostics | target coverage and whether the optimized extrinsic makes geometric sense |
| `lidar2lidar` | `merged_cloud_baseline_colored.ply`, `merged_cloud_loop_closure_colored.ply`, `visual_evaluation.yaml` | wall thickness, corner spread, ghosting, sensor misalignment after loop closure |
| `lidar2imu` | `review_report.html`, `ground_residuals_plot.svg`, `ground_height_residuals_plot.svg`, `motion_rotation_residuals_plot.svg`, `motion_residuals_plot.svg`, `motion_registration_fitness_plot.svg`, `trajectory_overlay.svg`, `trajectory_position_gap_plot.svg`, `imu_trajectory_cloud.ply`, `lidar_trajectory_cloud.ply`, `trajectory_overlay_cloud.ply`, `holdout_motion_residuals_plot.svg`, `yaw_cost_scan.svg`, plus the residual CSV/YAML files | browser-friendly visual triage for ground support, motion quality, IMU-vs-LiDAR trajectory consistency, stitched-keyframe geometry, holdout behavior, and yaw support |

Recommended tools:

- PLY / PCD: CloudCompare or Open3D
- CSV: spreadsheet, pandas, or Jupyter
- YAML: plain text viewer or your editor
- PNG: any image viewer
- HTML / SVG: any browser

## 6. Quick commands to surface the conclusion

### LiDAR-to-LiDAR

```bash
python - <<'PY'
import yaml
d = yaml.safe_load(open("outputs/lidar2lidar/run/metrics.yaml"))
print(d["summary"]["final_acceptance_status"])
print(d["summary"]["release_ready"])
print(d["final_acceptance"]["recommendation"])
PY
```

### LiDAR-to-IMU

```bash
python - <<'PY'
import yaml
d = yaml.safe_load(open("outputs/gril/run01/customer_summary.yaml"))
print(d["verdict"])
print(d["release_ready"])
print(d["next_action"])
PY
```

The native `run-native` customer summary is always `review_required` today
and is not a physical-accuracy acceptance. Segmented and dual-LiDAR runs
(`calibrate-dual-joint`, `calibrate-segmented`) emit `metrics.yaml`,
`review_figures/*.png`, and `debug/debug_index.yaml`; consolidated review
bundles may place `metrics.yaml`, `acceptance_report.yaml`, and
`imu2base_report.yaml` under `debug/`. Use the
[regression and agent validation guide](regression_ci_and_agent_validation.md)
for automated baseline comparison and logic-consistency auditing.

### LiDAR↔Camera

```bash
python - <<'PY'
import yaml
d = yaml.safe_load(open("outputs/lidar2camera/run01/metrics.yaml"))
print(d["summary"]["final_acceptance_status"])
print(d["summary"]["release_ready"])
print(d["final_acceptance"]["recommendation"])
PY
```

## 7. How to interpret common warning patterns

### Metrics look good but visuals look bad

Do not release. Trust the visual contradiction and inspect the extraction layer.

### Visuals look okay but `data_quality.yaml` warns

Treat the run as review-only. The bag is likely under-excited or under-covered.

### `lidar2imu` froze `x/y/yaw`

The run may still be useful for `z/roll/pitch`, but it is not a full-6DoF
release result.

### `lidar2camera` converged but geometry resolution failed

Do not trust the result. This usually means the board interpretation is still
ambiguous or the sample set lacks pose diversity.

### `lidar2lidar` has good fitness but bad scene sufficiency

Treat it as review-only. Scene support is often the limiting factor for
production confidence, not ICP fitness alone.

## 8. What to read next

- Bag preparation: [docs/apollo_data_collection.md](apollo_data_collection.md)
- Module entry points: [docs/quickstart_index.md](quickstart_index.md)
- Method rationale and SOTA context:
  [docs/calibration_methodology.md](calibration_methodology.md)
