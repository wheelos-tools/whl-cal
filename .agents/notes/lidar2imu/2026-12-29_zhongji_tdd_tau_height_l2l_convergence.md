# 2026-12-29 中集 `1206+1210` 三求解器 TDD 对比、`15.7 ms` 伪影根因与架构收敛

> **2026-12-30 勘误**：本文第 2 节关于 `~15.7 ms` 仅为“求解器侧伪影”的判断已被后续 5 段全量拆解修正。硬件同步仍为 `37 μs`，但 `GRIL_batch_trace_v1.txt` 在 `cut_frame_num=3`（`dt=33.3 ms`）下存在跨 5/5 分段稳定复现的 **`tau_LF - tau_RB = +16.44 ± 0.69 ms`**（`gyro` 与 `pos_vel` 同步偏移 `~12–18 ms`）。取消 `--shared-dual-tau` 强锁后，`base→imu X` 由 `-1.044 m` 精确收敛至 **`-0.9004 m`**（盲测 **`-0.9000 m`**），`153832` Holdout 转为 **`accepted`**。最新结论见 [2026-12-30 中集 `1206` 全量最终标定结果](2026-12-30_zhongji_1206_final_results.md)。

> 数据范围：`/mnt/synology/中集/lidar标定/1206/lidar2imu`（`12-05` 11 段 + `12-10` 3 段含蛇形 `150050`/`150317`，共 14 段，留出 `153832`）。
> 对比基线：`zhongji_anchors_gril` (`12-17`, `gril_v2`)、`zhongji_anchors_preint` (`12-17`, `preint`)、`zhongji_1210_dual_joint` (`12-10`, `dual_segments`)。

## 1. 物理实测裁决

- **IMU 离地高度**：`h_imu_ground = 0.76 m`。
- **IMU 原点到车身几何中心线横向距离**：**`0.90 m`（偏左）**。
  - `dual_segments`：`base→imu X = -0.918 m`（误差 `18 mm`）
  - `preint`：`base→imu X = -0.892 m`（误差 `8 mm`）
  - `gril_v2`：`base→imu X = -0.728 m`（**偏差约 `17 cm`**）

## 2. `15.7 ms` 双雷达时间偏移伪影排查

在 `bag_20261205_153832` 与 `bag_20261210_150317` 上直接检查原始硬件时间戳与有效特征点（`r ∈ [1.5, 80] m`）时间质心：

| 检查项 | `153832` (`12-05`) | `150317` (`12-10` S弯) |
| :--- | :--- | :--- |
| `measurement_time` (`LF - RB`) | **`+0.036 ± 0.198 ms`** (`n=381`) | 缓存首帧 `+0.11 ms` |
| `min(point.timestamp)` (`LF - RB`) | **`+0.037 ± 0.198 ms`** | 扫幅均 `99.984 ms` |
| `med(t - scan_end)` (`LF` / `RB`) | `-36.199` / `-35.534 ms` (**差 `-0.665 ms`**) | `-35.960` / `-34.358 ms` (**差 `-1.602 ms`**) |
| `mean(t - scan_end)` (`LF` / `RB`) | `-50.061` / `-48.475 ms` (**差 `-1.586 ms`**) | `-49.970` / `-47.864 ms` (**差 `-2.107 ms`**) |

真实 300-scan canonical 数据附加审计（LiDAR 有效点相对
`measurement_timestamps_ns`）：LF 中位 `-33.735 ms`、RB 中位
`-34.425 ms`（LF-RB 中位差 `+0.690 ms`）；LF 均值 `-47.325 ms`、
RB 均值 `-48.456 ms`（LF-RB 均值差 `+1.131 ms`）。这进一步证明
有效特征点入口没有约 `15.7 ms` 的 LF/RB 中位差，保留共享 `τ`
强约束是合理的。

**结论**：两颗 Vanjee32 硬件同步达 **`37 μs`**，盲区造成的有效点时间质心差仅 **`0.7–2.1 ms`**。因此 `gril_v2` (`-12.1 / -27.8 ms`) 与 `preint` (`-30.2 / -46.0 ms`) 报出的 **`~15.7 ms` 差是求解器侧伪影**（此前 `joint_dual_calib.py` 中 `v1/v2` 未约束 `τ_A = τ_B`，`v3` 又将 `dtau` 锚定到单段 L2I 的 `tau_a_l2i - tau_b_l2i`，`preint` 亦未施加跨传感器 `τ` 一致性约束）。

## 3. 三套求解器公平盲测对比（统一最优共同 `τ = +6 ms`）

| 指标 | `dual_segments` (`12-10`) | `gril_v2` (`12-17`) | `preint` (`12-17`) |
| :--- | :--- | :--- | :--- |
| `153832` LF `gyro / dv` | `0.0261` / `0.1106` | `0.0261` / **`0.1054`** | `0.0261` / `0.1142` |
| `153832` RB `gyro / dv` | `0.0264` / `0.0891` | `0.0264` / **`0.0884`** | `0.0265` / `0.0896` |
| `150317` LF `gyro / dv` | `0.0265` / **`0.0889`** | `0.0265` / `0.0929` | `0.0265` / `0.0931` |
| `150317` RB `gyro / dv` | `0.0265` / **`0.0926`** | `0.0265` / `0.0983` | `0.0265` / `0.0949` |
| 同帧 `153832` 墙隙 / 墙厚 | `4.70` / `2.81 cm` | **`1.34` / `1.64 cm`** | `1.67` / `1.83 cm` |
| 同帧 `153832` 地面角 / 地面-重力 | `0.574°` / `0.761°` | `0.149°` / **`0.666°`** | **`0.098°`** / `0.824°` |
| 外部 4 角 `L2L` 闭环误差 | **`0.233° / 0.41 cm`** | `0.333° / 4.02 cm` | `0.336° / 2.96 cm` |
| `imu2base` `base→imu X` (实测 `-0.90 m`) | **`-0.918 m`** | `-0.728 m` | **`-0.892 m`** |
| `imu2base` 四雷达 `Z` 极差 | **`1.03 cm` (PASS)** | `4.96 cm` (REVIEW) | `5.04 cm` (WARN) |
| 纯 `L2L+Odom` `motion - rect` | **`-0.904°`** | **`-0.986°`** | **`-0.967°`** |
| `gnss/heading - COG` (RTK p56) | FWD `+0.057°` / REV `-0.014°` | 同左 | 同左 |

- 运动学 `gyro RMSE` 三者完全一致（`0.0261–0.0265 rad/s`），`dv` 差异 `< 0.009 m/s`；分歧集中在共模弱可观方向（`Yaw` 跨度 `0.96°`、`t_LI.x` 跨度 `27 cm`）。
- 三套求解器均复现 **`rect_vs_motion ≈ -0.90° ~ -0.99°`**（纯 `L2L+Odom`，零 IMU/GNSS 参与），确认为真实物理夹角（四雷达支架整体偏斜或转向零位蟹行）。
- 数据覆盖已核实：`12-05` 11 段 + `12-10` 3 段（含蛇形 `150050`/`150317`）全部测试过；`gril_v2`/`preint` 仅纳入 5 个转弯/蛇形段（跳过 4 个直道段），且蛇形段峰值角速度仍温和（`0.25–0.27 rad/s`、`α_z` 能量 `1.50 rad²/s³ < 2.0`）。

## 4. 外部 4 角 `L2L` 软耦合 Pareto 扫参与 `Z` 锚定

在 `153832` 同帧 `209/208` 上将 `gril_v2` 锚定至 `h_imu_ground = 0.76 m`（`z_A/z_B: 0.566/0.552 → 0.304/0.290 m`，`dz = -0.262 m`），并扫描外部闭环 `L2L` 混合权重：

| `weight_ext` | 外部 `L2L` 误差 | 同帧墙隙 `cm` | 墙厚 `σ cm` | 地面角 `°` | 相对 IMU `Z` 差 `cm` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0.00` | `0.333° / 4.02 cm` | **`1.34`** | `1.64` | `0.149°` | `1.36` |
| **`0.20`（推荐）** | **`0.267° / 3.22 cm`** | **`2.02`** | `1.81` | `0.182°` | `1.34` |
| `0.50` | `0.167° / 2.01 cm` | `3.02` | `2.14` | `0.249°` | `1.31` |
| `1.00`（硬锁） | `0.000° / 0.00 cm` | `4.54` | `2.80` | `0.389°` | `1.26` |

## 5. 已落地的代码修复（全部默认关闭，保持黄金基线）

1. **`lidar2imu/algorithms/joint_dual_calib.py` + `lidar2imu/cli.py`**：
   - `--shared-dual-tau`（默认 `--dual-tau-diff-sigma-s 0.0002`）：`v1/v2` 合并 `τ_A = τ_B`；`v3` 将 `tau_a - tau_b` 先验目标改为 `0.0`；`preint` 路径透传 `share_cross_sensor_tau=True`（单一共享参数，不受 Huber 饱和影响）。
   - `--imu-height-m`：`gravity_windows` 记录 `h_lidar_ground_m = d / n_z`，自动计算 `z_cm_prior = median(h_lidar_ground_m) - h_imu_ground`（`gril` 与 `preint` 双路径生效），导出 YAML 写入 `imu_height_anchored: true` 防止 `calibrate-imu2base` 二次平移。
   - `--external-l2l-yaml`（Huber 鲁棒核软接入，`--external-l2l-rot-sigma-deg 0.25`、`--external-l2l-trans-sigma-m 0.03`）：`gril` 与 `preint` 双路径均生效，并报告 `external_l2l_error`。
2. **`lidar2imu/algorithms/preint_calib.py`**：
   - `PreintCalibConfig` 新增 `share_cross_sensor_tau: bool = False`：在 `share_time_offset=True` 时合并为单一共享变量 `tau_shared`（`n_tau_total=1`），避免 Huber 损失饱和导致软先验失效，确保 `τ_A == τ_B` 达机器精度。

## 6. 最终建议

1. **算法主线**：保留 **`calibrate-dual-joint` (`gril_v2`)** 为双雷达长期主线（内生对齐最优），并在构建有 `gril_native_full_frontend` 的机器上开启三项收敛参数复跑：
   ```bash
   python3 -m lidar2imu.cli calibrate-dual-joint \
     --input-a ... --input-b ... --holdout-a ... --holdout-b ... \
     --shared-dual-tau --imu-height-m 0.76 \
     --external-l2l-yaml outputs/lidar2lidar/zhongji_1206_auto_compare/loop_closed/left_front_right_back_extrinsics.yaml \
     --external-l2l-rot-sigma-deg 0.35 --external-l2l-trans-sigma-m 0.06 \
     --output-dir <out_dir>
   ```
   *(建议软权重对应约 `0.15–0.20`，使同帧墙隙保持 `≤ 2.0 cm`；硬锁会把墙隙拉高至 `4.54 cm`。)*
2. **当前 `1206+1210` 暂用值**：在复跑新的 `gril_v2` 之前，**优先采用与实测 `0.90 m` 吻合且 `Z` 共面极差仅 `1.03 cm` 的 `dual_segments` 或 `preint` 共模平移**（避免直接上线 `gril_v2` 偏右 `17 cm` 的 `-0.728 m` 和 `15.7 ms` `τ` 分叉）。
3. **补采与验收**：若需将共模 `Yaw 1σ` 压至 `< 0.2°`、`XY 1σ` 压至 `< 3 cm`，补采更高角加速度的**低速蛇形 + 入弯刹车/出弯加速**；同时实车核查四雷达支架是否存在约 `0.9°` 整体偏斜或转向零位蟹行。

## 7. 真实 `300 + 300` 扫描 `gril_v2` 验证补充

使用本地修复后的 `gril_native_full_frontend` 对同一 Zhongji
canonical 窗口重新运行两次后，完成带共享 `τ`、实测高度和软外部
`L2L` 的真实 `v2` joint 验证：

- shared `τ_A=τ_B=-21.403 ms`
- `LF`：`T_LI=[-0.91395,5.72372,0.28530] m`
- `RB`：`T_LI=[1.73072,-6.78286,0.26625] m`
- `LF/RB` 有效特征点相对 `scan_end`（来自
  `measurement_timestamps_ns`）：LF 均值 `-49.723 ms` / 中位
  `-36.572 ms`；RB 均值 `-46.062 ms` / 中位 `-32.514 ms`
- LF 与 RB 低速窗口有效点中位差约 `4.058 ms`
- 外部闭环 `L2L` 误差：`v1` 为旋转 `0.1681°`、平面平移 `4.7 mm`（Z 差
  `14.0 mm`）；`v2`（上述外参所在阶段）为旋转 `0.3474°`、平面平移
  `42.2 mm`（Z 差 `4.6 mm`）
- 共模门禁仍为 `needs_more_excitation`：左转 `79.6°` / 右转
  `67.2°`，未见独立 holdout，因此最终结论仍是 `review_required`

该结果复核了前述判断：共享 `τ` 消除了 `15.7 ms` 的伪影分叉，
而当前 300 扫描低速窗口仍不足以独立验证水平杆臂共模；应保留
实测 `0.90 m` 作为初始物理裁决，并补采更强双向转弯和独立 holdout。
