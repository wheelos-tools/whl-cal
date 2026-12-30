# 2026-12-30 `preint_joint` 修复清单与中集 `L2L / L2I / base_link2imu` 专家诊断

> 关联证据：
> - [300-scan 三算法公平对比与根因实验](2026-12-30_three_solver_300_scan_fair_benchmark.md)
> - [2026-12-29 中集 TDD、`15.7 ms` 伪影与收敛参数](2026-12-29_zhongji_tdd_tau_height_l2l_convergence.md)
> - [2026-12-29 本地 GRIL 原生前端修复](2026-12-29_local_gril_native_full_frontend_fix.md)
> - 维护文档：[`docs/lidar2imu_quickstart.md`](../../../docs/lidar2imu_quickstart.md)

---

## 一、`preint_joint` 及关联链路修复清单（全部 TDD 验证）

| 编号 | 模块 | 问题 / 根因 | 修复内容 | 验证方式 |
|---|---|---|---|---|
| 1 | `lidar2imu/cli.py` | 单段 `calibrate-dual-joint --dataset-a/--run-dir-a/--dataset-b/--run-dir-b --solver-mode preint` 静默忽略 `--solver-mode`，实际执行 `v2` | 路由到单元素 `DualSegmentSpec` 的 `run_joint_dual_calibration_segmented(..., solver_mode="preint")`，并拦截 `--per-segment-time-offset --shared-dual-tau` 冲突 | CLI 单测断言 `selected_stage == "preint_joint"` 与 `solver == "windowed_se3_preintegration"` |
| 2 | `lidar2imu/algorithms/joint_dual_calib.py` | `_write_dual_paradigm()` 覆盖最终 `extrinsics/imu_*.yaml` 时丢弃 `imu_height_anchored` / `imu_height_m`，导致 `calibrate-imu2base` 二次平移 Z | 新增 `extra_extrinsic_metadata` 透传，单段与分段最终外参 YAML 均保留 `imu_height_anchored: true` 与 `imu_height_m` | 断言主外参 payload `metadata`，实测 `calibrate-imu2base` 输出 `ground_depth_shift_m: 0.0` |
| 3 | `lidar2imu/algorithms/joint_dual_calib.py` | `--external-l2l-yaml` 缺失时静默跳过、忽略 `parent_frame`/`child_frame` 方向；`preint_joint` 未回填 `external_l2l_error` 和 `z_cm_prior_m`；`v3` 未接入外部 L2L 且 `shared_dual_tau` 为软约束 | 新增 `_load_aligned_external_l2l()`（缺失抛 `FileNotFoundError`、反向自动求逆、不匹配抛 `ValueError`），统一接入 `v1`/`v2`/`v3`/`preint_joint`/窗口删除敏感性；`sol_pre` 回填两个字段；`v3` 硬同步 `tau_a == tau_b` | 扰动/反向/缺失/帧名错误单测 + `v3` 与 `preint_joint` 报告字段断言 |
| 4 | `lidar2imu/algorithms/preint_calib.py` | `share_cross_sensor_tau=True` 与 `share_time_offset=False` 组合静默失效；`w_grav` 硬编码 `1.2°`（比 `gril_v2` 的 `0.5°` 弱 **5.76 倍**）且随窗口数抵消 | 参数冲突显式抛 `ValueError`；`PreintCalibConfig` 新增 `gravity_sigma_deg` 并由 `joint_dual_calib.py` 透传 `config.gravity_sigma_deg` | `test_preint_respects_gravity_sigma_deg`；实测 `preint` `Δz` 从 `12.12 cm → 2.87 cm` |
| 5 | `lidar2imu/algorithms/joint_dual_calib.py` | `screen_joint_calibration_windows` 放行 `acc_norm < 0.25` 的运动窗（实测 `t=24–27 s` 动态加减速引入 **`1.65°`** 重力误差） | 收紧 `acc_norm < 0.12`，增加 `xy_std <= max(0.12, ref_xy_std * 1.5)` 过滤，同时保留恒速/静止坡道窗口 | `test_gravity_window_rejects_dynamic_acceleration_contamination` |
| 6 | `lidar2lidar/semantic_registration.py` | 细阶段（`0.25 / 0.16 m`）残留过期固定门控 floor（`pole: 0.45 m`、`intensity: 0.35 m`）且 `pole` 无径向点到线门控，实测 `20.37 cm` 杂杆以最高权重 `1.35` 拉偏 `T_AB` | `pole` 改为 `max_corr * 1.35` + 细阶段（`max_corr <= 0.30`）径向 `line_distance_m <= max_corr`；`intensity` 改为 `max_corr * 1.25` | 红→绿双通道单测；实测 `pole RMSE` 从 `20.37 cm → 1.00 cm` |
| 7 | `lidar2imu/evaluation/segment_diagnostics.py`、`lidar2imu/algorithms/segmented_dual_calib.py` | 多段同名 canonical 目录（如 `seg01/left_front`、`seg02/left_front`）键冲突静默覆盖 | 新增 `_canonical_segment_ids()` 逐级拼接父目录消歧；仅按唯一段 ID 建索引，禁止重复路径与 `frame_id` 回退 | `test_dual_canonical_partition_handles_multi_segment_same_leaf_name` |

回归验证：`pytest` 覆盖 `lidar2lidar` + `lidar2imu` 共 **41 passed**；`black`/`isort`/`flake8` 与 `git diff --check` 通过。

---

## 二、当前中集数据三层诊断（`L2L` / `L2I` / `base_link2imu`）

### 1. L2L 层（4 角 Vanjee32 静态闭环）

- **主产物**：`outputs/lidar2lidar/zhongji_1206_auto_compare/loop_closed/`（`bag_20261205_104829..105108`，6 个静态场景）
- **拓扑与闭环**：4 雷达全连通（3 条树边 + 1 条有效闭环边 `LB -> LF`）：
  - `LF -> LB`：`t=[-9.1771, +8.5409, +0.0787] m`，`|t|=12.5368 m`，`rpy=[0.000, -1.194, +92.368]°`
  - `LF -> RF`：`t=[-1.5674, -1.7042, -0.0095] m`，`|t|=2.3154 m`，`rpy=[-0.868, -0.284, -89.001]°`
  - `LF -> RB`：`t=[-10.7539, +6.8324, +0.0784] m`，`|t|=12.7411 m`，`rpy=[-0.950, -1.346, +178.862]°`
- **质量门禁（`acceptance_report.yaml`）**：`status: warning`，`release_ready: false`，**0 fail / 2 required warning**：
  - PASS：覆盖度（5 边）、重叠度（`min_overlap=0.260`）、fitness（均值 `0.342`）、条件数（最大 `3905.8`）、退化检查、连通性、重复性（平移 p95 `3.05 cm`、旋转 p95 `0.517°`）、闭环（advisory）。
  - **WARNING 1 (`scene_sufficiency`)**：场景结构/切片充分性待补强。
  - **WARNING 2 (`visual_geometry`)**：`wall_thickness_p95 = 12.26 cm`、`min_slice_sharpness = 0.0287`、`corner_spread_radius = None`（角点/墙厚偏粗，需重点核查远端或重叠区配准）。
- **关键物理线索**：`LF -> LB`（`+7.87 cm`）与 `LF -> RB`（`+7.84 cm`）一致存在约 **`7.8 cm` 前后高差**（`LF/RF` 比 `LB/RB` 相对高 `~7 cm`），而 `LF -> RF` 仅 `-0.95 cm`。

### 2. L2I 层（`0..300` 训练 → 未见 `300..600` 样本外 Holdout）

- **物理实测参考**：IMU 原点位于车身几何中心线左侧 **`0.90 m`**，离地高度 **`0.76 m`**。
- **30 s 训练输入退化事实**：`full_run1_300`（`odom_ground_mode=disabled`）的原生 `GRIL` 里程计在 30 s 内发生 `LF z=-0.597 m`、`RB z=+0.885 m`（**相对 Z 发散 `1.48 m`**），原始 `T_AB` 偏离闭环 `EXT L2L` **`5.88° / 0.769 m`**。
- **样本外 Holdout（`scans 300..600`）5 支柱结果**：

| 候选 | 中点 `X` (`~0.90 m`) | `Δz` (cm) | **P1** 墙隙 (cm) | **P2** 模糊 | **P3** 闭环 | **P4** (`A-B` / bias) | 判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| **`fair300_preint_v3`** | **`0.909 m`** | **`1.69`** | **`3.77`** | `1.83×` | **`0.154°`** `/ 6.4 cm` | `0.24° / 1.01°` | `review_only` |
| **`blind_preint_v3`** *(无外部L2L)* | **`0.910 m`** | **`1.91`** | **`4.03`** | **`1.78×`** | **`0.164° / 5.7 cm`** | `0.19° / 1.01°` | `review_only` |
| `fair300_gril_v2_v3` | `0.408 m` | `-3.39` | `5.89` | `2.03×` | `0.285° / 5.7 cm` | **`0.04° / 0.49°`** | `review_only` |
| `dual_segments_routed` | `1.063 m` | `-0.42` | `6.27` | `1.96×` | `0.243° / 8.7 cm` | `0.40° / 0.86°` | `accepted` |
| `REF_1217_gril` *(全量)* | `0.729 m` | `1.36` | `6.08` | `2.04×` | `0.314° / 5.7 cm` | `0.22° / 0.70°` | `accepted` |
| `REF_1217_preint` *(全量)* | `0.890 m` | `-2.29` | `7.82` | **`1.71×`** | `0.240° /` **`3.5 cm`** | `0.10° / 0.61°` | `review_only` |

- **诊断结论**：
  - `preint_v3`（含完全不传外部 L2L 的 `blind_preint_v3`）在**水平杆臂（`0.909 m` vs `0.90 m`，误差 `9 mm`）**、**未见静态墙隙（`3.77 cm`）**、**闭环旋转（`0.154°`）**三项上均最佳，且 `pole RMSE` 从 `20.37 cm` 收敛至 **`1.00 cm`**，外部 4 角 L2L 误差 **`0.178° / 6.9 mm`**。
  - **唯一短板**：30 s 单段仅有 1 个静止重力窗，`P4 tilt bias = 1.01°`（多段静止锚点下的 `REF_1217_preint` 为 `0.61°`）。

### 3. `base_link -> imu` 层（`calibrate-imu2base`，`yaw_source=rectangle`，`h_imu=0.76 m`）

| 方案 | 输入 `imu_height_anchored` | `ground_depth_shift_m` | `base→imu` `(X, Y, Z)` m | `base→imu` RPY (°) | 距 `-0.90 m` 误差 | 四角雷达 `Z` (m) | `Z` 极差 |
|---|---|---:|---|---:|---:|---|---:|
| **`fair300_preint_v3`** | `True` | **`0.0` (无二次偏移)** | **`[-0.9111, +0.1260, 0.760]`** | `[+0.043, +1.319, -1.057]` | **`11 mm`** | `LF 1.057 / RF 1.032 / LB 0.986 / RB 0.972` | `8.49 cm` (WARN) |
| **`blind_preint_v3`** | `True` | **`0.0` (无二次偏移)** | **`[-0.9128, +0.1218, 0.760]`** | `[+0.030, +1.340, -1.041]` | **`13 mm`** | `LF 1.057 / RF 1.031 / LB 0.986 / RB 0.972` | `8.52 cm` (WARN) |
| `fair300_gril_v2_v3` | `True` | `0.0` | `[-0.3993, +0.5355, 0.760]` | `[+0.411, +0.860, -1.377]` | **`501 mm` ⚠️** | `LF 1.073 / RF 1.048 / LB 1.001 / RB 0.978` | `9.50 cm` (WARN) |
| `dual_segments_routed` | `None` | `-0.0006` | `[-1.0652, +0.0590, 0.760]` | `[+0.187, +1.124, -1.343]` | `165 mm` | `LF 1.058 / RF 1.033 / LB 0.987 / RB 0.970` | `8.79 cm` (WARN) |

- **关键发现**：
  - `imu_height_anchored: true` 已全链路贯通，`ground_depth_shift_m` 严格为 **`0.0`**。
  - 四种算法在 `base_link` 下**一致出现 `8.5–9.5 cm` 四角 Z 极差**，且全部呈现 **前排高于后排 ~`6.5–7.5 cm`**——这与 `L2L` 本身 `LF→LB (+7.87 cm)`、`LF→RB (+7.84 cm)` 的前后高差同源，叠加单帧地面法向 `~0.3°` pitch 不确定度所致（本轮未传入直行运动与 GNSS 航向数据，因此 `rect_vs_motion` 与 `gnss_heading_vs_cog` 为 `SKIPPED`）。

### 4. `/mnt/synology/中集/lidar标定/1206` 实测复核（证实“前后基本水平”！）

1. **原始 8 个静态场景自身地面高度（不经 `L2L`）**：
   - `1206/lidar2lidar`（6 场景中位）：`LF=1.0562 m`、`LB=1.0439 m`（前后仅差 **`1.2 cm`**）；`RF=1.0233 m`、`RB=1.0171 m`（前后仅差 **`0.6 cm`**）；左右两侧稳定差 `~3 cm`。
   - `loop_closed L2L` 与自身地面高度差仅 `0.8–2.1 cm`（倾角 `0.09°–0.27°`）。
   - `1205_153648`：`LF=1.0063 m / RB=0.9982 m`（差 **`0.81 cm`**）；`1205_153832`：`LF=1.0026 m / RB=0.9930 m`（差 **`0.96 cm`**）；`1210_150246`：`LF=1.0377 m / RB=1.0131 m`（差 **`2.46 cm`**）。
2. **改用 `1206/lidar2lidar` 6 场景中位地面法向（`n_LF=[+0.01097, -0.00127, +0.99994]`，`h_LF=1.0562 m`）重跑 `calibrate-imu2base`**：
   - `fair300_preint_v3`：**`Z_spread` 从 `8.49 cm (WARN)` 腰斩至 `4.63 cm (REVIEW)`**，`base→imu=[-0.9110, +0.1252, 0.760]`（`shift=0.0`），四角为 `LF 1.038 / RF 1.014 / LB 1.005 / RB 0.992 m`。
   - `blind_preint_v3`：**`Z_spread = 4.64 cm (REVIEW)`**，`base→imu=[-0.9127, +0.1211, 0.760]`。
   - 对比：`REF_1217_gril = 4.99 cm (REVIEW)`、`fair300_gril_v2_v3 = 5.54 cm (WARN)`、`REF_1217_preint = 6.43 cm (WARN)`。
   - **结论**：此前 `8.49 cm` 极差主要是 **`slice300` 单帧 `scan 34` 地面法向 `~0.3°` 误差被 `12.54 m` 车长放大**；剩余 `~4.6 cm` 中约 `~3 cm` 来自 6 场景一致的左右微倾/高度差。
3. **跨天独立静态场景验证（`1205_153648`、`1210_150246`、`1205_153832`）**：

| 方案 | `1205_153648` 墙隙 / `gnd_AB` / `dZ_gnd` | `1210_150246` 墙隙 / `gnd_AB` / `dZ_gnd` | `1205_153832` 墙隙 / `gnd_AB` / `dZ_gnd` |
|---|---|---|---|
| **`fair300_preint_v3`** *(30s)* | `3.03 cm` / **`0.012°`** / **`-0.82 cm`** | `4.98 cm` / `0.350°` / **`+0.65 cm`** | `3.38 cm` / `0.573°` / **`+0.55 cm`** |
| **`blind_preint_v3`** *(30s,无L2L)* | `3.01 cm` / **`0.050°`** / **`-0.98 cm`** | `5.76 cm` / `0.316°` / **`+0.50 cm`** | `3.09 cm` / `0.533°` / **`+0.40 cm`** |
| `fair300_gril_v2_v3` *(30s)* | `3.46 cm` / `0.211°` / `-2.33 cm` | `6.83 cm` / **`0.197°`** / `-0.54 cm` | `4.46 cm` / **`0.379°`** / `-0.38 cm` |
| `dual_segments_routed` *(30s)* | `2.90 cm` / `0.166°` / `-1.04 cm` | `5.97 cm` / `0.507°` / `+0.33 cm` | `3.97 cm` / `0.737°` / `+0.15 cm` |
| `REF_1217_gril` *(5段全量)* | **`0.28 cm`** / `0.207°` / `-3.23 cm` | **`3.00 cm`** / `0.400°` / `-1.68 cm` | **`0.87 cm`** / `0.566°` / `-1.72 cm` |
| `REF_1217_preint` *(5段全量)* | `1.22 cm` / `0.149°` / `-3.21 cm` | `4.16 cm` / `0.265°` / `-1.73 cm` | **`0.43 cm`** / `0.457°` / `-1.86 cm` |
| `REF_1210_dual` *(9段全量)* | `3.24 cm` / `0.339°` / `+1.74 cm` | `5.60 cm` / `0.584°` / `+3.21 cm` | `3.64 cm` / `0.824°` / `+3.06 cm` |

   - `fair300_preint_v3` 在 3 个跨天场景的平均 **`|dZ_gnd| = 0.67 cm`**（**比 `REF_1217` 的 `2.2 cm` 准确 3 倍**），`1205_153648` 上 `gnd_AB = 0.012°`。
   - `REF_1217_*` 在墙隙（`0.28–1.22 cm` vs `3.0–3.4 cm`）上的优势来自 **5 个完整转弯/S 弯段**；单 30 s 训练的 `preint_v3` 已超越同条件 `gril_v2_v3`、`dual_segments_routed` 及 9 段全量 `REF_1210_dual`。

---

## 三、专家角度建议（按优先级）

1. **算法路线决策：将 `preint_joint`（含本轮 7 项修复）列为双雷达下一代默认后端候选，暂不直接替代生产基线直至多段盲测通过**
   - 原因：30 s 弱激励 + 无外部 L2L 盲测下，`preint_v3` 已证明在 `X` 杆臂（`9–13 mm` vs 实测）、`P1` 墙隙（`3.77–4.03 cm`）、`P3` 闭环旋转（`0.154°–0.164°`）全面胜出；仅因单段 1 个静止重力窗导致 `P4 tilt bias = 1.01°`。
   - 准入门槛：用多段（含静止锚点 + 双向蛇形，留出 `153832`）重跑 `preint_joint`、`gril_v2`、`dual_segments`，要求 `P1 ≤ 4.0 cm`、`P3 ≤ 0.25° / 4.0 cm`、`P4 tilt bias ≤ 0.50°`、四角 `Z` 极差 `≤ 3.0 cm`（或物理确认前后高差）。
2. **立刻做 1 次 60 秒物理卷尺复核（消除最大不确定项）**
   - 实测 **4 颗雷达各自离地高度**（裁决 `LF/RF` 比 `LB/RB` 高 `6.5–7.8 cm` 是空载姿态/支架真实高度差，还是 `L2L` `12.5 m` 纵向 `~0.3°` pitch 误差）。
   - 同时确认此前发现的 **`rect_vs_motion ≈ -0.9° ~ -1.0°`**（纯 L2L+Odom，零 IMU/GNSS）是否为四雷达支架整体偏斜或转向零位蟹行。
3. **优先补强 L2L 静态质量（当前 `wall_thickness_p95 = 12.26 cm`）**
   - `L2L` 是 `2×L2I + L2L` 与 `imu2base` 的刚体地基；`12.26 cm` 墙厚 p95 和 `0.0287` 切片锐度偏弱。建议补采包含**多方位近距离竖直立面 + 柱/角点 + 清晰反光标识**的高重叠静态窗口，用当前修复后的 `pole`/`intensity` 细阶段门控重跑 `L2L`，把墙厚 p95 压至 `≤ 5 cm`。
4. **采集规范固化（零代码成本、最高收益）**
   - 每段数据起/止保留 **`5–10 s` 真正静止锚点**（关闭大油门/刹车瞬态，直接消除 `P4` 重力污染）；
   - 加入更高角加速度的**低速蛇形 + 入弯点刹/出弯加速**（在封闭场地安全限速下进行），把共模 `Yaw 1σ` 压至 `< 0.2°`、`XY 1σ` 压至 `< 3 cm`；
   - 独立保留 ≥ 1 段不参与求解的完整弯直混合 Holdout 段。
5. **工程收口建议**
   - 当前 `preint_joint` 推荐命令行组合：`--solver-mode preint --shared-dual-tau --imu-height-m 0.76`，若 `L2L` 复跑墙厚收紧至 `≤ 5 cm` 后再配软 `--external-l2l-yaml`（注意 Huber `f_scale=2.0` 下大偏差拉力受 `f_scale/sigma` 限制，勿硬锁导致内生墙隙反弹）。
   - 禁止继续用单段 30 s + `odom_ground_mode=disabled` 的原生 `GRIL` 输出作为 `gril_v2` 的唯一种子或发布依据。
