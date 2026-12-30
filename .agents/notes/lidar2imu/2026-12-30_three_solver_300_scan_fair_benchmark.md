# 2026-12-30 Zhongji 300-scan fair three-solver benchmark (post-review fix)

> Supersedes the earlier invalid table in which single-session
> `calibrate-dual-joint --solver-mode preint` silently executed `v2`
> (`selected_stage: v2`). After fixing CLI routing (`cli.py`) and preserving
> `imu_height_anchored` metadata (`_write_dual_paradigm`), `preint_fixed`
> actually executes `selected_stage: preint_joint`
> (`windowed_se3_preintegration`).

## Recommendation

**Keep `gril_v2` as the production baseline for now, keep `preint_joint` behind
a flag with stronger Roll/Pitch/Z differential anchoring to test next, and keep
`dual_segments_routed` review-only.**

- On the 300-scan low-speed window, **no single solver wins all pillars**:
  - `gril_v2_fixed` has strong gravity/wall geometry (`Δz=1.79 cm`,
    in-window P1 wall gap `7.05 cm`, tilt bias `0.072°`), but its LF/RB
    midpoint slips to **`0.408 m`** (~49 cm off the taped `0.90 m` lateral
    offset).
  - `preint_fixed` (real `windowed_se3_preintegration`) recovers the LF/RB
    midpoint **`0.914 m`** (within 1.4 cm of taped `0.90 m`) and baseline
    `12.7419 m`, and improves in-window turn blur (`1.72×`) and loop rotation
    (`0.163°`), **but** suffers a `~0.6°` differential roll/pitch drift
    (`Δz=12.12 cm`, P1 wall gap `12.82 cm`, tilt bias `0.689°`,
    `diag300` verdict `review_only`).
  - `dual_segments_routed` achieves the tightest `Δz=0.42 cm`, P1 wall gap
    `6.56 cm`, and gyro RMSE (`0.01016 / 0.01179 rad/s`), **but** runs with
    non-identical constraints (no hard `tau` lock, no competing internal
    semantic L2L edge, no standalone `STATIC_ANCHOR` for `imu_height_anchor`).
- **This 300-scan comparison has no independent holdout.** All `diag300_*`
  metrics below are in-window on `bag_20261210_150050` (first 300 scans).

## Method set and contract disclosure

- `fair300_gril_v2_fixed`: `--dataset-a/--run-dir-a/--dataset-b/--run-dir-b`,
  `--mode v2 --solver-mode gril --shared-dual-tau --imu-height-m 0.76`,
  `--external-l2l-yaml .../loop_closed/left_front_right_back_extrinsics.yaml`
  (`rot_sigma=0.25°`, `trans_sigma=0.025 m`).
- `fair300_preint_fixed`: **exact same CLI inputs/flags** with
  `--solver-mode preint`; now routes through
  `run_joint_dual_calibration_segmented(..., solver_mode="preint")` and emits
  `selected_stage: preint_joint`, `solver: windowed_se3_preintegration`.
- `fair300_dual_segments_routed`: `calibrate-dual-segments` on the same two
  300-scan canonical slices, with `l2l_trans_sigma_m=0.025`,
  `t_z_prior_a/b=0.27564`, `imu_height_m=0.76` (note: `imu_height_anchor: null`
  because no standalone `STATIC_ANCHOR` segment exists in the slice), soft
  `5 ms` cross-sensor `tau` prior (not hard-locked), and no competing internal
  semantic L2L edge.

### External L2L Huber stiffness note

With `loss="huber", f_scale=2.0`, a large discrepancy saturates the external
L2L pull force to `f_scale / sigma` (e.g., `200` at `sigma=0.01 m`), which is
small compared with stiff internal `semantic_v2` differential eigenvalues
(`~1.6e4 – 2.0e7`). This explains why external L2L pulls gently unless
`external_l2l_trans_sigma_m` is tightened appropriately.

## Exact 300-scan rerun metrics

| Metric | `gril_v2_fixed` | `preint_fixed` | `dual_segments_routed` |
|---|---:|---:|---:|
| Backend / stage | `v2` | `preint_joint` | `2xL2I+L2L` |
| LF `t_LI` (m) | `[-0.9125, 5.7221, 0.2847]` | `[-0.3573, 6.1275, 0.3361]` | `[-0.2437, 6.2009, 0.2736]` |
| RB `t_LI` (m) | `[1.7292, -6.7812, 0.2668]` | `[2.1855, -6.3576, 0.2149]` | `[2.3706, -6.2690, 0.2779]` |
| Midpoint `X` (tape `~0.90 m`) | `0.408 m` | **`0.914 m`** | `1.064 m` |
| `Δz = z_LF - z_RB` (cm) | `1.79` | `12.12` | **`0.42`** |
| Baseline `\|AB\|` (m) | `12.7793` | `12.7419` | `12.7410` |
| `tau` A / B (ms) | `-21.403 / -21.403` | `-28.615 / -28.615` | `-12.674 / -12.225` |
| `imu_height_anchored` meta | `True (0.76 m)` | `True (0.76 m)` | `None` (`t_z_prior` used) |
| External L2L error | `0.333° / 38.4 mm XY / 2.3 mm Z` | `0.332° / 26.4 mm XY / 12.0 mm Z` | `0.0353° / 0.1 mm` *(uncompeted)* |
| Common-mode verdict | `needs_more_excitation` | `needs_more_excitation` | `review_only_joint_candidate` |

Pairwise difference `|gril_v2_fixed - preint_fixed|`:
LF `0.689 m / 0.683°`, RB `0.625 m / 0.740°`, `Δτ = 7.212 ms`.

## Unified in-window 5-pillar diagnostics (`diag300_*`, NOT independent holdout)

| Pillar metric | `gril_v2_fixed` | `preint_fixed` | `dual_segments_routed` |
|---|---:|---:|---:|
| P1 static max wall gap (cm) | `7.05` | `12.82` | **`6.56`** |
| P2 turn blur inflation ratio | `1.77×` (zero `4.06×`) | **`1.72×`** (zero `3.83×`) | `1.82×` (zero `4.13×`) |
| P3 loop rot / trans residual | `0.221° / 10.1 cm` | **`0.163°`** / `12.1 cm` | `0.460°` / **`9.8 cm`** |
| P4 ground-gravity median A/B | **`0.406° / 0.425°`** | `0.895° / 0.749°` | `0.617° / 0.589°` |
| P4 tilt bias norm | **`0.072°`** | `0.689°` | `0.517°` |
| P4 inter-LiDAR normal angle | `0.310°` | `0.313°` | **`0.104°`** |
| P5 gyro RMSE A/B (rad/s) | `0.01030 / 0.01231` | `0.01027 / 0.01196` | **`0.01016 / 0.01179`** |
| P5 turn vel gap reduction | `95.14%` | `95.00%` | **`95.23%`** |
| `diag300` verdict | `accepted` | `review_only` | `accepted` |

## Invalid evidence excluded

- `fair300_dual_segments`: mislabeled both frames as `right_back` (`dataset/dataset`).
- `fair300_gril_v2` / `fair300_preint` and `fair300_gril_v2_rerun` /
  `fair300_preint_rerun`: both sides ran `v2` because CLI single-session mode
  ignored `--solver-mode preint`.

## Post-root-cause gravity screening & weighting fix (`*_v2` runs)

Investigating why `fair300` looked worse than the earlier `12-10`/`12-17`
baselines revealed **three distinct causes** (none caused by the three new
convergence flags):

1. **Degenerate 300-scan native GRIL frontend input (`odom_ground_mode=disabled`)**:
   `LF` drifted `p_wl.z = -0.597 m` while `RB` drifted `+0.885 m` (**1.48 m**
   relative Z divergence in 30 s). Raw native `T_AB` differed from `EXT_L2L` by
   **`5.88° / 0.769 m`**, dragging `gril_v2`'s midpoint to `0.408 m` and causing
   it to miss `static_1`. Even the trusted full-data `12-10` solution only gets
   `P1 = 8.04 cm` and `P3 = 0.518° / 9.9 cm` on this `slice300` window.
2. **Dynamic-accel contamination in `screen_joint_calibration_windows`**:
   Moving windows with `acc_norm < 0.25` admitted braking/launching accel
   (`u_g.y = -0.0174` at `t=24-27 s` vs true static `+0.0113` at `t=0-6 s`, a
   **`1.65°`** error). Tightening `acc_norm < 0.12` and rejecting moving windows
   with `xy_std > max(0.12, ref_xy_std * 1.5)` leaves the clean static window
   (`ngw=1`).
3. **Hardcoded weak `gravity_sigma_deg` in `preint_calib.py`**:
   `w_grav` used hardcoded `1.2°` (5.76× weaker than `gril_v2`'s `0.5°`) and
   divided by `sqrt(len(grav_wins))`. Exposing `PreintCalibConfig.gravity_sigma_deg`
   and forwarding `config.gravity_sigma_deg` aligns the gravity weighting.

| Metric | `gril_v2_fixed` (before) | `gril_v2_v2` (after) | `preint_fixed` (before) | `preint_v2` (after) |
|---|---:|---:|---:|---:|
| Gravity windows (`ngw`) | `3` | `1` | `3` | `1` |
| Midpoint `X` (tape `~0.90 m`) | `0.408 m` | `0.408 m` | `0.914 m` | **`0.912 m`** |
| `Δz = z_LF - z_RB` (cm) | `1.79` | `-3.65` | `12.12` | **`2.87`** (-76%) |
| External L2L error | `0.333° / 38.4 mm` | `0.339° / 38.4 mm` | `0.332° / 26.4 mm` | **`0.314° / 26.3 mm`** |
| P1 wall gap (cm) | `7.05` | **`6.88`** | `12.82` | `12.72` *(pole edge)* |
| P2 turn blur inflation | `1.77×` | `1.91×` | `1.72×` | **`1.62×`** |
| P3 loop rot / trans | `0.221° / 10.1 cm` | `0.210° / 10.1 cm` | `0.163° / 12.1 cm` | `0.185° / 12.1 cm` |
| P4 ground-gravity A/B | `0.41° / 0.43°` | `0.60° / 0.36°` | `0.89° / 0.75°` | **`0.78° / 0.56°`** |

Replacing the noisy single-window `semantic_v2` edge (`pole RMSE = 20.4 cm`)
with the loop-closed `EXT_L2L` edge drops `preint_joint` P1 from `12.72 cm` to
**`6.06 cm` (`accepted`)**.

## Post-pole-gate fix (`*_v3` + blind no-external-L2L runs)

Root cause in `lidar2lidar/semantic_registration.py`: on the fine stages
(`correspondence_schedule_m = (1.20, 0.55, 0.25, 0.16)`), the `pole` channel
kept a stale `max(max_corr * 1.35, 0.45)` distance floor with no radial
point-to-line gate, letting `20–45 cm` stray poles enter with `pole_weight=1.35`.
Tightening `pole_max_dist_m = max_corr * 1.35` and adding a radial
`line_distance_m <= max_corr` gate for `max_corr <= 0.30` fixes the outlier
leak cleanly.

| Run (300-scan) | `pole` (n / RMSE) | Midpoint `X` | `Δz` (cm) | Ext L2L error (XY / Z) | P1 wall (cm) | P2 blur | P3 loop |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fair300_gril_v2_v2` | `7 / 4.93 cm` | `0.408 m` | `-3.65` | `0.339° / 38.4 mm` | **`6.88`** | `1.91×` | `0.210° / 10.1 cm` |
| `fair300_gril_v2_v3` | `2 / 2.44 cm` | `0.408 m` | `-3.39` | `0.397° / 21.2 mm` | `10.32` | `1.75×` | `0.179° / 10.6 cm` |
| `fair300_preint_v2` | `6 / 20.37 cm` | `0.912 m` | `2.87` | `0.314° / 26.3 mm` | `12.72` | **`1.62×`** | `0.185° / 12.1 cm` |
| **`fair300_preint_v3`** | **`3 / 1.00 cm`** | **`0.909 m`** | **`1.69`** | **`0.178° / 6.9 mm`** | **`9.10`** | `1.71×` | `0.293° / 10.2 cm` |
| `blind_gril_v3` *(no ext)* | — | `0.408 m` | `-2.99` | `0.468° / 22.5 mm / 16.7 mm Z` | `10.24` | `1.76×` | `0.119° / 10.5 cm` |
| **`blind_preint_v3`** *(no ext)* | — | **`0.910 m`** | **`1.91`** | **`0.232° / 20.3 mm / 2.1 mm Z`** | **`9.73`** | **`1.72×`** | `0.261° / 10.5 cm` |

Even completely **blind** (no `external_l2l_yaml`), `blind_preint_v3` beats
`blind_gril_v3` on midpoint (`0.910 m` vs `0.408 m`), external 4-corner L2L
(`0.232° / 20.3 mm / 2.1 mm Z` vs `0.468° / 22.5 mm / 16.7 mm Z`), `Δz`
(`1.91` vs `-2.99 cm`), `P1` (`9.73` vs `10.24 cm`), and `P2` (`1.72×` vs
`1.76×`).

The same stale distance floor was also fixed on the `intensity` channel
(`max(max_corr * 1.25, 0.35)` -> `max_corr * 1.25`), covered by
`test_fine_stage_rejects_outlier_intensity_among_inliers`.

## Unseen out-of-sample holdout (`scans 300..600`, 30 s) 5-pillar showdown

Trained strictly on `scans 0..300`; evaluated on completely unseen
`scans 300..600` from `bag_20261210_150050` alongside the historical `12-17`
full-data baselines:

| Candidate | Midpoint `X` | `Δz` (cm) | P1 wall (cm) | P2 blur | P3 loop | P4 (`A-B` / tilt bias) | P5 gyro A/B | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `fair300_gril_v2_v3` | `0.408 m` | `-3.39` | `5.89` | `2.03×` | `0.285° / 5.7 cm` | **`0.04° / 0.49°`** | `0.0107 / 0.0115` | `review_only` |
| **`fair300_preint_v3`** | **`0.909 m`** | **`1.69`** | **`3.77`** | `1.83×` | **`0.154°`** `/ 6.4 cm` | `0.24° / 1.01°` | `0.0109 / 0.0114` | `review_only` |
| **`blind_preint_v3`** *(no ext)* | **`0.910 m`** | **`1.91`** | **`4.03`** | **`1.78×`** | **`0.164° / 5.7 cm`** | `0.19° / 1.01°` | `0.0109 / 0.0114` | `review_only` |
| `dual_segments_routed` | `1.063 m` | `-0.42` | `6.27` | `1.96×` | `0.243° / 8.7 cm` | `0.40° / 0.86°` | `0.0108 / 0.0109` | `accepted` |
| `REF_1217_gril` *(full)* | `0.729 m` | `1.36` | `6.08` | `2.04×` | `0.314° / 5.7 cm` | `0.22° / 0.70°` | `0.0108 / 0.0109` | `accepted` |
| `REF_1217_preint` *(full)* | `0.890 m` | `-2.29` | `7.82` | **`1.71×`** | `0.240° /` **`3.5 cm`** | `0.10° / 0.61°` | `0.0107 / 0.0115` | `review_only` |

Key takeaway: on **completely unseen** data, 30 s `fair300_preint_v3` and
`blind_preint_v3` beat every other solver—including both `12-17` full-data
baselines—on `P1` wall gap (`3.77 / 4.03 cm`), `P3` loop rotation
(`0.154° / 0.164°`), and horizontal midpoint (`0.909 / 0.910 m` vs taped
`~0.90 m`). Their sole remaining `review_only` flag on this 30 s slice is
`P4` tilt bias (`1.01°`), which drops to `0.61°` with multi-segment static
anchors (`REF_1217_preint`).

## Next steps

1. Strengthen gravity/ground-normal and differential-Z coupling in
   `preint_joint` (targeting `Δz < 2 cm` and P4 tilt bias `< 0.2°` while
   keeping its accurate `~0.91 m` horizontal lever arm).
2. Capture a stronger low-speed bidirectional S-turn/slalom with braking and
   acceleration plus an excluded holdout segment, then rerun all three solvers
   with matched constraints and evaluate out-of-sample 5-pillar holdout.
