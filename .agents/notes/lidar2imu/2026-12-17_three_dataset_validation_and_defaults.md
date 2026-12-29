# 2026-12-17 LiDAR-to-IMU 三数据集全量验证、根因定位、算法对比与默认策略

> 验证范围：中策（双 Vanjee32 乘用车）、中集（双 Vanjee32 12.7m 半挂车）、红旗（单 Hesai40 乘用车）。
> 持久化输出与可视化报告：`/mnt/synology/tmp/whl-cal-repro-20261216/final_validation/`。

## 1. 现有 `lidar2imu` 标定方法全貌与默认策略

| CLI 入口 | 适用场景 | 当前默认求解器 | 备选/说明 |
|---|---|---|---|
| `calibrate-segmented` | 单雷达多段/长时/有断流数据 | **`preint`**（窗口 SE(3) IMU 预积分） | `--solver-mode gril` 作基线对比 |
| `calibrate-dual-joint` | 双角雷达 + 共用 IMU（推荐主线） | **`gril`**（`v1 GICP -> v2 4通道语义L2L + 各向异性L2I图` + 静态锚点） | `--solver-mode preint` 作全段 SE(3) 预积分联合对比；支持 `--holdout-a/--holdout-b/--holdout-segment` |
| `calibrate-multi-joint` | 通用 1..N 雷达联合 | `solve_preint_multi_lidar_joint`（`--solver-mode preint`） | 3+ 雷达共用统一 SE(3)+L2L 后端 |
| `calibrate-dual-segments` | 历史分治双雷达路线（12-10 基线） | Python 里程计 + 外部 L2L + 预积分 | 需 `odom_max_points_per_scan >= 12000` 与外部先验目录 |
| `run-native-frontend` | 单段冻结等价性基准前端 | C++ GRIL 前端 + Batch | 仅单段调试/研究对照，默认保持黄金行为不变 |

---

## 2. 合并后“此前准确、现在变差”的 6 个代码根因与修复

1. **双雷达 CLI 丢失 `11-20` 前端稳定化参数与特征点上限下降**：
   - `calibrate-dual-joint` 未透传 `cut_mode="equal_time"`、`min_cut_points=80`、`min_effective_features=30`、静止启动门限与 batch 时延限制，导致中策 `win3` 仅跑 `46.5s` 提前中止且零偏饱和。已在 `joint_dual_calib.py` 与 `cli.py` 完整接通。
   - `SegmentedDualCalibrationConfig.odom_max_points_per_scan` 从 `12000` 降为 `4500`，使中集 `L2L` 闭环从 `3.7 mm` 退化到 `4.60 m`；同时 `segmented_calib.py` 存在 `::step` 对 `32` 线整除造成的环状混叠，已改为 `np.linspace` 均匀抽样与 `12000` 点默认。
2. **微秒级硬件发包抖动触发误切分/丢帧（中集 `153832` 等）**：
   - `segmentation.py` 原把 `<=0.33 ms` 相邻扫描首尾重叠直接判定为 `inter_scan_overlap`。已新增 `max_scan_overlap_s=0.002`，`<=2 ms` 抖动单调推进并记入审计，`>2 ms` 才切分。
3. **短转向段被 `50s` 门限过滤 & 短静态段丢失**：
   - `calibrate-dual-joint` 默认 `--min-eligible-duration-s` 从 `50.0` 降至 `12.0`（保留中集 `14–48s` 转弯段），并从 `3–10s` 纯静态片段（`153648`、`150246`）单独提取 `static_anchors` 用于 L2L 与重力对齐。
   - 为 `prepare_dual_segmented_inputs` / `prepare_multi_segmented_inputs` 增加大点云（`>20M` 点）临时磁盘缓冲，避免双边同时在内存引发 OOM。
4. **L2L 边界、滑移与语义门限问题**：
   - `preint_calib.py` 平移边界由 `[-6, +6] m` 扩至 `[-15, +15] m`（适配 `12.7m` 重卡 `6.3m` 杆臂）。
   - `v1` 与 `v2` 统一复用 `_apply_l2l_multiwindow_consensus`（MAD 自适应 Cauchy 权重 + 2 边显式相对跳变保护），并将 `v2` 对单段 GRIL 初值倾角门限从 `1.2°` 放宽至 `3.0°`（加回退保护）。
5. **统一 `preint` 求解器的 5 个数值/建模缺陷**：
   - `win0` 等长段（`680s`）里程计姿态漂移 `7.32°`，原单一常量 `g_w` 无法拟合 $\rightarrow$ 新增 `35s` 分块平滑 `g_W` + 静止实测重力 `g_est`；
   - `np.interp` + `1.49e-8` 差分导致 $\tau$ 卡死 $\rightarrow$ 改为 `CubicSpline` + `abs_step[tau]=1e-5`；
   - 传 `jac_sparsity` 导致 SciPy `least_squares` 退化为 `lsmr` 在 $cond(J)\sim 10^4$ 病态谷停滞 + `x_scale=1.0` 压制米级杆臂步长 $\rightarrow$ 改用 `approx_derivative(..., sparsity=S_jac).toarray()` + 稠密 `tr_solver='exact'` + 物理尺度 `x_scale` + `gyro_stride_s=0.12`；
   - 双雷达耦合时 `8x/6x`（`64x/36x` 权重）过重削弱共模偏航刚度 $\rightarrow$ 收敛为 `2.5x/2.0x`；且高激励段先联合求单雷达共模初值避免短段 `T_AB_init` 塌缩；
   - 删除 `_build_eval_fn`/`_run_least_squares` 230 行重复代码，修正 `H_xy` 至 IMU 垂直系，并将 `evaluate_preint_holdout` 同步至三次样条与分块重力。
6. **评估短轨迹与对外门禁割裂**：
   - `dual_sensor_diagnostics.py` / `visual_diagnostics.py` / `segmented_dual_calib.py` 中 `_integrate_short_imu_trajectory` 受末端速度滞后影响虚高墙厚（如红旗 `10.5cm -> 6.79cm`），已改为带 `pv_consistent` 保护的 `[1, τ, 0.5τ²]` 最小二乘轨迹拟合；
   - `joint_dual_calib.py` 统一重卡转向峰值门限 `gate_min_max_abs_wz_rad_s: 0.32 -> 0.20 rad/s`，`cross_segment_consistency` 仅统计高激励段且存在健康 L2L 时单段离散记为 `warning`；并原生集成 `--holdout-*` 五支柱验证与 `calibration_report.html` + UTF-8 `customer_summary.yaml`。

---

## 3. 三组实测验证结果对比（全部在未见留出集上验证）

### A. 中策（双 Vanjee32 乘用车，`win0` 训练 $\rightarrow$ 未见 `win3_clean` 留出集）

| 指标 | `gril` (`v2`, 默认) | `preint` (修复后) | `preint` 修复前（退化参考） |
|---|---|---|---|
| 运行耗时 | `42.6 s` | `54.6 s` | `135.4 s` |
| `A_t` / `B_t` (m) | `[-0.357, 2.445, 0.356]` / `[1.818, -4.253, 0.318]` | `[-0.377, 2.366, 0.338]` / `[1.900, -4.295, 0.347]` | `[-0.279, -0.819, ...]`（L2L 滑移塌缩） |
| 基线距离 `|AB|` / `tau` | `7.0422 m` / `(-22.12, -22.76) ms` | `7.0395 m` / `(-24.38, -24.72) ms` | `~1.77 m` |
| 留出 P1 静态墙隙 / 地面角 | `3.09 cm` / `0.300°` | `3.80 cm` / `0.316°` | `166.80 cm` / `0.428°` |
| 留出 P2 转弯墙厚 | `2.64 cm` | `2.92 cm` | `4.65 cm` |
| 留出 P3 L2L 闭环误差 | `0.359°` / `5.20 cm` | `0.442°` / `5.18 cm` | `9.011°` / `350.01 cm` |
| 留出 P4 消坡度重力偏角 | `0.301°` | `0.665°` | `0.288°` |
| 留出 P5 动力学 gap 下降 | `79.9%` / `88.2%` | `80.2%` / `88.2%` | `-20.6%` / `-18.1%` |
| 留出集 / 客户门禁 | **`accepted`** / `review_required`（0 fail） | **`accepted`** / `review_required`（0 fail） | `rejected` |

### B. 中集（双 Vanjee32 12.7m 半挂车，`13` 原始 `.record` 含 `153648/150246` 静态锚点 $\rightarrow$ 未见 `15-38-32`）

| 指标 | `gril` (`v2`, 默认) | `preint` (修复后) | `calibrate-dual-segments` (`12k` 基线) |
|---|---|---|---|
| `A_t` / `B_t` (m) | `[-0.559, 6.266, 0.566]` / `[2.017, -6.240, 0.552]` | `[-0.289, 6.335, 0.551]` / `[2.069, -6.205, 0.573]` | `[-0.304, 6.332, -0.019]` / `[2.146, -6.155, 0.027]` |
| 基线距离 `|AB|` / `tau` | `12.768 m` / `(-12.13, -27.78) ms` | `12.7596 m` / `(-30.21, -45.96) ms` | `~12.725 m`（四角共线度 `2.34 mm`） |
| 留出 P1 静态墙隙 / 地面角 | **`1.03 cm`** / `0.137°` | `5.43 cm` / `0.058°` | `2.38–6.67 cm`（静态叠合） |
| 留出 P2 转弯墙厚 | **`3.66 cm`** | `3.93 cm` | `3.70 cm` / `1.94 cm`（单侧） |
| 留出 P3 L2L 闭环误差 | **`0.121°` / `1.02 cm`** | `0.232°` / `1.95 cm` | `0.161°` / `0.37 cm`（外接 L2L） |
| 留出 P4 消坡度重力偏角 | `0.503°` | `0.555°` | — |
| 留出 P5 动力学 gap 下降 | `86.2%` / `95.5%` | `88.8%` / `95.7%` | `40.4%` / `37.9%`（中位速度改善） |
| 留出集 / 客户门禁 | **`accepted`** / `review_required`（0 fail） | `review_only` / `review_required`（0 fail） | `accepted`（依赖外部 L2L 目录） |

### C. 红旗（单 Hesai40 乘用车，`4` 训练段 + `2` 独立留出段）

| 指标 | `preint`（默认, 修复后） | `gril`（基线） |
|---|---|---|
| 求解耗时 | `44.4 s` | `593.9 s` |
| `rpy` / `t_LI` | `[-0.376, -0.312, 89.169]°` / `[-0.111, 1.170, 1.265] m` | `[-0.732, -0.875, 88.480]°` / `[0.118, 1.120, 1.099] m` |
| 跨段离散度（旋转 / XY） | **`0.990°` / `0.116 m`** | `5.863°` / `1.063 m` |
| 零偏饱和段数 | **0 / 4 段** | 4 / 4 段饱和 |
| 转弯子图墙厚（修复前 `10.5cm`） | **`6.792 cm` (`pass`)** | `6.092 cm` (`pass`) |
| 留出集 / 总结论 | `pass` (`pos_v_rms=0.0183 m/s`) / `review_required`（因段间真实 44.9ms 时钟差异提示检查 PPS/PTP） | `fail`（跨段离散与零偏饱和失败） |

---

## 4. 参数分类与调整边界

- **物理/硬件契约参数（非超参）**：`max_scan_overlap_s=0.002`、`odom_max_points_per_scan=12000`、`p_il` 边界 `[-15, +15] m`、`cut_mode="equal_time"`/`min_cut_points=80`/`min_effective_features=30`、`imu_sensor_height`/`z_cm_prior_m`（平路唯一需实测的物理先验）。
- **固定数值求解策略参数（无需调）**：`x_scale` 物理量纲向量（`0.02, 2.0, 0.02, 0.005, 0.02, 0.2`）、`abs_step[tau]=1e-5`、`gyro_stride_s=0.12`、`gravity_chunk_s=35.0`、`gravity_continuity_sigma_m_s2=0.12`。
- **模型/门限参数**：双雷达 `preint` 相关性缩放 `2.5x / 2.0x`；`v2` 倾角容限 `3.0°`；双雷达最小合格段时长 `12.0s`（单雷达 `50.0s`）；转弯峰值角速度下限 `gate_min_max_abs_wz_rad_s=0.20 rad/s`；`cross_segment_consistency` 仅计高激励段且联合有健康 L2L 时降级为 `warning`。

---

## 5. 如何确认 `lidar2imu` 结果好坏与快速复现命令

- **三大验收陷阱**：不可仅看 `cost` 收敛；不可只看静态双雷达 `.pcd` 叠合（共模偏差 $T_{\text{err}}$ 在 $T_{AB}=T_{IA}^{-1}T_{IB}$ 中完全抵消）；不可仅看单雷达 EKF 加速度 RMSE（杆臂缩水仍可过）。
- **标准验收顺序**：
  1. 先看根目录 `calibration_report.html`（含 `PASS/REVIEW/REJECTED` 横幅、外参、门禁、失败/告警原因、继续采集建议与全部诊断图）与 `customer_summary.yaml`；
  2. 双雷达核查 `--holdout-a / --holdout-b` 或 `evaluate-dual-diagnostics` 的 **5 大支柱**：P1 墙隙 `<5 cm`/地面角 `<1°`、P2 纯 IMU 转弯子图墙厚 `<8 cm`（且共模扰动显著变糊 `>=1.15x`）、P3 `2×L2I` vs `L2L` 闭环 `<0.8°/<15 cm`、P4 消坡度重力倾角 `<1.0°`、P5 急转弯加速度/速度差异大幅收敛；
  3. 单雷达核查跨段离散 `<=2.5°/0.35m`、无零偏饱和、转弯墙厚 `<8 cm` 及留出集优于零杆臂基线；
  4. 平路采集必须结合卷尺实测核对 $T_{LI}.z$，并用 CloudCompare 目视检查 `diagnostics/**/pointclouds/*.pcd` 墙面锐度。

**典型复现命令**：
```bash
# 双雷达默认主线（v2 语义图 + 自动静态锚点 + 原生留出集五支柱验证）
python3 -m lidar2imu.cli calibrate-dual-joint \
  --input-a <cap_dir_or_record>... --input-b <cap_dir_or_record>... \
  --holdout-a <holdout_cap> --holdout-b <holdout_cap> \
  --input-type record --lidar-topic-a ... --lidar-topic-b ... --imu-topic ... \
  --gril-config-a <cfg.yaml> --gril-config-b <cfg.yaml> \
  --executable third_party/gril_native/build/gril_native_full_frontend \
  --output-dir <out_dir>

# 单雷达默认主线（SE(3) 预积分 + 独立留出验证）
python3 -m lidar2imu.cli calibrate-segmented \
  --input <seg_or_record>... --holdout-input <holdout>... \
  --config <cfg.yaml> --executable third_party/gril_native/build/gril_native_full_frontend \
  --per-segment-time-offset --output-dir <out_dir>
```
