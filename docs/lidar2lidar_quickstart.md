---
audience: user
stability: stable
---

# LiDAR-to-LiDAR quick start

This workflow estimates a rigid transform from stationary, overlapping
LiDAR scenes. Use captures with stable sensor poses and enough shared
structure; moving objects and mostly featureless scenes weaken the result.

## 1. Install and inspect

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[lidar2lidar]"
lidar2lidar-auto --help
```

Inspect the record topics before choosing the point-cloud inputs:

```bash
lidar2lidar-topics /path/to/one-record
```

Prefer several stationary viewpoints with shared walls, corners, or poles.
Check that the captures are synchronized and that each sensor sees useful
overlap.

## 2. Run the automatic workflow

Pass one record or a directory containing the intended static-scene records:

```bash
lidar2lidar-auto \
  --record-path /path/to/static-scenes \
  --output-dir outputs/lidar2lidar/example
```

The default workflow uses GICP. It reads available transform priors from
recorded TF and configured extrinsics; if no usable prior exists, use
`--auto-init` to request coarse initialization. A prior is only an
initialization, not ground truth.

Useful optional flags:

| Flag | Purpose |
| --- | --- |
| `--auto-init` | Enable coarse initialization when the available prior is inadequate. |
| `--compare-methods` | Compare registration methods on the same input; this does not select a replacement for the main result. |
| `--save-debug` | Save per-window point-cloud and correspondence diagnostics. |

For one synchronized PCD pair, use `lidar2lidar-calibrate --help` to select
the initial-transform and output options.

## 3. Review before using the transform

Start with `customer_summary.yaml` or `summary.md`, then inspect the reported
transform, scene-level results, and `visuals/` overlays. Use
`diagnostics/` for acceptance details and failure reasons.

Check connectivity and loop consistency when the rig topology provides a
loop. Without a loop, require agreement across independent windows, seed
sensitivity checks, adequate scene overlap, and visual geometry review.
Fitness and a clean-looking single overlay are not accuracy evidence.

See the [calibration review guide](calibration_review_guide.md) for shared
acceptance principles and the
[LiDAR-to-LiDAR design](lidar2lidar_design.md) for feature diagnostics and
transform conventions.
