# 2026-12-30 中集 `1206` 全量最终标定结果（`L2L / L2I / base_link2imu`）

> 数据源：`/mnt/synology/中集/lidar标定/1206/`（`lidar2lidar` 6 个静态场景 + `lidar2imu` 14 段，其中 5 个高激励训练段 `153006 / 153416 / 153707 / 150050 / 150317`，独立留出 **`2026-12-05_15-38-32`**）。
> 物理实测：IMU 原点在车身几何中心线左侧 **`0.90 m`**，离地高度 **`0.76 m`**，**前后雷达物理基本水平**。
> 回归测试：本轮 TDD 新增 `_is_semantic_l2l_weak_support()` 修复与单测；`pytest` 覆盖 L2L/L2I 相关套件 **35 passed**（全套 41+ 含本轮新增）。

---

## 一、本轮全量测试发现并解决的 2 个关键问题

1. **Bug：细阶段门控收紧后 `_evaluate_l2l_edges_semantic` 误伤全部 15 条语义边**
   - `pole`/`intensity` 收紧后，`facade < 20 and pole < 12` 忽略了 `intensity` 与 6D 条件数，导致 4 条黄金边（`cond = 1053–3303`，`vs_EXT = 1.8–9.8 cm`）全部被降权 50×（`info_scale = 0.02`）。
   - **修复**：抽离 `_is_semantic_l2l_weak_support(matches, condition_number_6d)`，当 `facade + pole + intensity >= 35` 且（`facade >= 20` 或 `pole >= 12` 或 `intensity >= 20 and cond <= 5000`）时保持满权重（`4/15` 健康边），其余低支持/高条件数边仍降权；已补红→绿单测。
2. **核心物理发现：`~16 ms` 双雷达 `τ` 差是前端 `cut_frame_num=3` 子帧有效时刻偏移，而非硬件不同步**
   - 5/5 个独立分段（跨 `12-05` 与 `12-10`）均稳定复现 **`tau_LF - tau_RB = +16.44 ± 0.69 ms`**（恰为 `33.32 ms / 2` = `0.5 × cut_dt`）：`dual_00: +16.84`、`dual_01: +16.71`、`dual_02: +17.19`、`dual_07: +15.69`、`dual_08: +15.75 ms`。
   - 拆解 `gyro` 与 `pos_vel` 最优滞后均一致偏移 `~12–18 ms`（因 `LF` 与 `RB` 安装角差 `181°`、在 `equal_time` 子帧内有效特征质心相位不同）。
   - **实测对比（`153832` 独立 Holdout）**：
     - 强锁 `--shared-dual-tau`（`preint_ext`）：`base→imu X = -1.044 m`（偏 `144 mm`）、`P2 = 0.99×`、`HO = review_only`。
     - **取消强锁（`preint_freetau_ext` / `preint_freetau_blind`）**：**`base→imu X = -0.9004 m` / `-0.9000 m`（距实测误差 `0.0–0.4 mm`！）**、`P2 = 1.28×`、**`HO = accepted`**！

---

## 二、最终推荐外参结果（主交付：`preint_freetau_ext`）

### 1. L2L 层（`outputs/lidar2lidar/zhongji_1206_auto_compare/loop_closed/`）

| 关系 (`parent -> child`) | 平移 `(X, Y, Z)` m | 距离 (m) | RPY XYZ (°) | 6 场景 `semantic_v2` 复核 |
|---|---|---:|---|---|
| `left_front -> right_front` | `[-1.5674, -1.7042, -0.0095]` | `2.3154` | `[-0.868, -0.284, -89.001]` | `6/6` 健康，`0.181° / 5.74 cm / dz 1.13 cm` |
| `left_front -> left_back` | `[-9.1771, +8.5409, +0.0787]` | `12.5368` | `[+0.000, -1.194, +92.368]` | `5/6` 健康，`0.384° / 10.89 cm / dz 2.22 cm` |
| `left_front -> right_back` | `[-10.7539, +6.8324, +0.0784]` | `12.7411` | `[-0.950, -1.346, +178.862]` | `RB←LB` `6/6` 健康 `0.136° / 2.67 cm`；`RF←RB` `4/6` `0.197° / 3.42 cm` |

- 门禁：`warning`（0 fail / 2 required warning：`scene_sufficiency`、`visual_geometry: wall_thickness_p95=12.26 cm`）。
- 6 场景自身地面高度（不经 `L2L`）：`LF=1.0562 / LB=1.0439 / RF=1.0233 / RB=1.0171 m`（前后仅差 `0.6–1.2 cm`，左右稳定差 `~3 cm`）。

### 2. L2I 层（`outputs/gril/zhongji_1206_final_v4/preint_freetau_ext/extrinsics/`）

- **`left_front -> imu`**：
  - `RPY XYZ (deg)`: `[-0.6929, +0.5450, +132.9675]`
  - `T_LI (m)`: `[-0.27666, +6.33417, +0.24209]`
  - `time_offset_s`: `-0.029488`（前端子帧有效时间偏置）
- **`right_back -> imu`**：
  - `RPY XYZ (deg)`: `[-0.4765, -1.7243, -48.0868]`
  - `T_LI (m)`: `[+2.08716, -6.18447, +0.30978]`
  - `time_offset_s`: `-0.045112`（前端子帧有效时间偏置；真实硬件同步仍为 `37 μs`）
- 外部 4 角 L2L 一致性：`0.2915° / 34.6 mm XY / 30.9 mm Z`；`z_cm_prior_m = 0.27247 m`；`imu_height_anchored: true`。
- **独立 `153832` Holdout 5 支柱（`accepted`）**：
  - **P1** 静态最大墙隙：**`4.99 cm`**
  - **P2** 转弯去畸变模糊膨胀比：**`1.28×`**（零杆臂 `3.33×`）
  - **P3** 闭环残差：**`0.331° / 3.85 cm`**
  - **P4** 地面法向 `A-B` / tilt bias：**`0.26° / 0.60°`**
  - **P5** Gyro RMSE A/B：`0.0130 / 0.0127 rad/s`，转弯速度差下降 **`95.29%`**

### 3. `base_link -> imu` 与四角 `base_link -> lidar`（`outputs/gril/zhongji_1206_final_v4/imu2base_preint_freetau_ext/`）

- Ground plane 输入：`1206/lidar2lidar` 6 场景中位 `LF` 地面法向（`h=1.0562 m`），`ground_depth_shift_m = 0.0`（无二次平移 Z）。
- **`base_link -> imu`**：`t = [-0.9004, -0.0700, +0.7600] m`（距实测 `-0.90 m` 仅 **`0.4 mm`**），`rpy = [+0.436, +1.254, -0.118]°`。
- **`imu -> base_link`**：`t = [+0.9167, +0.0662, -0.7406] m`，`rpy = [-0.439, -1.253, +0.127]°`。
- **四角 `base_link -> lidar`**：

| 雷达 | 平移 `(X, Y, Z)` m | RPY XYZ (°) | 相对 `1206` 自身地面高度 |
|---|---|---|---:|
| `left_front` | `[-1.1576, +6.2627, 1.0563]` | `[-0.073, -0.629, +132.844]` | `+0.1 mm` |
| `right_front` | `[+1.1576, +6.2724, 1.0317]` | `[-0.241, -0.367, +43.839]` | `+8.4 mm` |
| `left_back` | `[-1.1793, -6.2741, 1.0235]` | `[-0.625, -1.095, -134.775]` | `-20.4 mm` |
| `right_back` | `[+1.1793, -6.2610, 0.9770]` | `[-1.118, -0.562, -48.197]` | `-40.1 mm` |

---

## 三、全量 5 段四组对照总表（统一 `153832` 独立 Holdout）

| 方案 | `base→imu X` (实测 `-0.90`) | `tau` (ms) | `dz` (cm) | P1 (cm) | P2 | P3 | P4 (`A-B` / bias) | `Z_spread` | Holdout |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`preint_freetau_ext`** | **`-0.9004 m`** | `-29.49 / -45.11` | `-6.77` | `4.99` | `1.28×` | `0.331° / 3.85 cm` | **`0.26°`** `/ 0.60°` | `7.93 cm` | **`accepted`** |
| **`preint_freetau_blind`** | **`-0.9000 m`** | `-29.49 / -45.11` | `-6.76` | `5.03` | `1.28×` | `0.336° / 3.92 cm` | **`0.26°`** `/ 0.59°` | `8.01 cm` | **`accepted`** |
| `preint_ext` *(强锁τ)* | `-1.0439 m` | `-29.79 / -29.79` | `-6.91` | `3.39` | **`0.99×`** | `0.310° / 3.84 cm` | `0.25° / 0.59°` | `7.93 cm` | `review_only` |
| `gril_freetau_ext` | `-0.7494 m` | `-0.34 / -9.34` | `-3.36` | **`3.23`** | `1.40×` | `0.696° / 3.49 cm` | `0.54° / 0.48°` | `8.07 cm` | **`accepted`** |
| `gril_blind` *(强锁τ)* | `-0.7499 m` | `-4.84 / -4.84` | `-3.47` | **`2.25`** | `1.38×` | `0.754° /` **`2.85 cm`** | `0.60° / 0.48°` | `8.35 cm` | **`accepted`** |

---

- **最终 `v5`（加入逐雷达实测地面高 `sensor_z_priors_m` 锚定）**：
  - `outputs/gril/zhongji_1206_final_v5/preint_v5_ext/`：`base→imu = [-0.9004, -0.0716, 0.760] m`（距实测 `-0.90 m` 仅 **`0.4 mm`**），`dz = -6.56 cm`，`ext = (0.289°, 34.6 mm XY, 31.2 mm Z)`，`153832` Holdout **`accepted`**（`P1 = 5.12 cm`, `P2 = 1.33×`, `P3 = 0.326° / 3.87 cm`, `P4 = 0.26° / 0.60°`, `P5_vel = 95.29%`）。
  - `outputs/gril/zhongji_1206_final_v5/preint_v5_blind/`：`base→imu = [-0.8999, -0.0713, 0.760] m`（距实测 **`0.1 mm`**），`153832` Holdout **`accepted`**（`P1 = 5.16 cm`, `P2 = 1.31×`, `P3 = 0.331° / 3.94 cm`）。
  - **`calibrate-imu2base` 诊断真相**：`RF`（`-2.46 cm`）与 `LB`（`-3.28 cm`）精确匹配 `L2L` 相对 `LF` 地面的高度（`n_lf @ t_LF_k`）；`RB` 显示 **`-7.97 cm`** 是因为 `imu2base` 使用独立的 `T_I_B`（诚实暴露了 `T_I_B` 与 `T_I_A @ T_LF_RB` 之间 `3.14 cm` 的 `Z` 差，而非静默隐藏）；四角理论 `L2L` 极差为 **`4.83 cm`（`REVIEW`）**。
- **标准诊断与可视化产物清单**（遵循 `common/evaluation` 范式）：
  - `outputs/gril/zhongji_1206_final_v5/preint_v5_ext/calibration_report.html`、`customer_summary.yaml`、`calibrated_tf.yaml`
  - `outputs/gril/zhongji_1206_final_v5/preint_v5_ext/diagnostics/segment_overview.png`、`cross_segment_consistency.png`
  - `outputs/gril/zhongji_1206_final_v5/preint_v5_ext/diagnostics/holdout_validation/diagnostics/fig1_static_dual_pcd_and_slices.png`、`fig2_turn_imu_submap_sharpness.png`、`fig3_dynamics_gravity_loop_closure.png`
  - `outputs/gril/zhongji_1206_final_v5/preint_v5_ext/diagnostics/holdout_validation/pointclouds/`（4 个着色 `.pcd`）
  - `outputs/gril/zhongji_1206_final_v5/imu2base_preint_v5_ext/diagnostics/imu2base_review.html`、`imu2base_review.png`、`extrinsics/base_link_*.yaml`
- **`cut_frame_num=1` vs `3` 消融补记**：在 `slice300` 上将 `cut_frame_num` 从 `3` 改为 `1`，`GRIL` 的 `tau_LF - tau_RB` 从 `+15.51 ms`（`-13.65 / -29.16 ms`）收敛到 **`+3.04 ms`（`-46.06 / -49.10 ms`）**，而 `preint` 在 `cut_frame_num=1` 上仍见 `+17.52 ms`（`-44.19 / -61.71 ms`），说明问题涉及子帧与 `pos_vel` 耦合，生产驱动须保持真实硬件同步 **`37 μs`**。

## 四、专家建议（发布与后续改进）

1. **当前 `1206` 生产暂用定版推荐 `preint_freetau_ext`**：`base→imu X = -0.9004 m`（实测吻合至 **`0.4 mm`**）、盲测 `preint_freetau_blind` 同样 **`-0.9000 m`**（非先验硬拉！）、`153832` 独立 Holdout **`accepted`**，且 `P3` 旋转与 `P4 A-B` 均显著优于 `gril_v2`；运行态时间偏移按真实硬件同步 **`37 μs`** 理解，**不要**把前端 `cut_frame_num=3` 引入的 `~16 ms` 子帧有效时间差直接写进硬同步生产驱动。
2. **修复前端 `cut_frame_num=3` 时间戳锚点（根本解）**：在 `FullFrontend.cpp` 中核查 `equal_time` 子帧 pose 时间戳是否统一锚定到子帧有效点质心（消除 `LF` 与 `RB` 稳定 `+16.4 ms` 偏置）；修完之后再开启 `--shared-dual-tau` 才能真正发挥共模约束威力。
3. **压平 `RB` 约 `4 cm` 残余 `Z` 偏低（使 `Z_spread` 从 `7.9 cm` 压到 `≤ 3.5 cm`）**：在 `preint_joint` 与 `calibrate-dual-joint` 阶段接入 `1206` 的 6 场景多方位静止地面法向 / `dz ≈ 0` 弱先验（本次 `preint_freetau_ext` 的 `dz = -6.77 cm` 是 `Z_spread = 7.93 cm` 的主因）。
4. **补强 `L2L` 静态质量**：当前 `LB←LF`（`12.54 m` 长边）重叠 `0.457`、复核误差 `0.384° / 10.89 cm`、`wall_thickness_p95 = 12.26 cm`；补采高重叠多方位墙面+角点后可一并把 `P1` 墙隙压至 `≤ 2 cm`。

## 五、P0/P1 诊断升级与三轮 `/review` 闭环记录（2026-12-30）

- **原则与结构**：已将三层隔离（Tier 1 交付 + 硬链纯 PNG `review_figures/`、Tier 2 按需 3D PCD、Tier 3 `debug/debug_index.yaml`）与 P2 路线图写入 `docs/calibration_review_guide.md` 与 `.agents/knowledge/conventions.md`。
- **Review Round 1 修复（12/12）**：
  - `imu2base_calib.py`：`imu2base_before_after_cdf.png` 改为先写 `diagnostics/` 再硬链至 `review_figures/`，`imu2base_review.html` 使用 `os.path.relpath` 消除断图；移除 537 行死重复渲染代码，保留薄委托桩。
  - `paradigm.py`：`render_before_after_bev_and_cdf` 支持显式 `ground_mask` 并由调平后的 `after_xyz` 选取地面点、由双云联合决定 `z_lim`（`1206` 实测 `35,257` 个同点地面 `|Z|`：`p50 75.9→2.7 cm`, `p95 101.6→7.4 cm`）；新增 `config_summary` 哈希与 `review_figures/` 旧编号 PNG 清理；移除死变量 `pass_cnt`。
  - `joint_dual_calib.py`：地面高度改用 IMU/重力系 `n_z >= 0.7` 投影（移除 `1e-6` clamp）；静态锚点补写 `h_a_lidar_ground_m` / `h_b_lidar_ground_m`；`sol_pre` 在启用 `sensor_z_priors_m` 时如实将未生效 `z_cm_prior_m` 置 `None`；`_solve_turn_imu_ba_v3` 在 `shared_dual_tau=True` 时改为单变量雅可比折叠；`_write_dual_paradigm` 补齐 `total_l2l_edges` / `holdout_wall_gap_cm` / `holdout_p3_*`。
  - `segmented_dual_calib.py`：`_partition_canonical_dual_inputs` 仅读 `dataset.yaml` 清单，未匹配 topic 显式抛 `ValueError`。
  - `rig_review.py`：Panel E 直方图范围对齐 `±25 cm` 并增加回退色板。
- **Review Round 2 修复（4/4）**：
  - `joint_dual_calib.py`：静态锚点延迟至 `T_IA_mean/T_IB_mean` 就绪后在 IMU 系拟合地面高度；在 `run_joint_dual_calibration` 与 `run_joint_dual_calibration_segmented` 中写入 sanitized `report["config"]` 使 `config_hash` 反映真实配置。
  - `paradigm.py`：`_build_precision_kpis` 支持 `sensor_a_*/sensor_b_*` 及 `max_rotation_spread_deg/max_translation_spread_m` 并用 `is not None` 保留 `0.0`。
  - `rig_review.py`：Panels A/B/C 标记色统一复用 `per_sensor`/`_sensor_color`（修复 `c_idx` 变量遮蔽）。
- **Review Round 3**：`code-review` 返回 **`No actionable issues found.`**。
- **最终验证**：
  - `pytest tests/test_joint_dual_calib.py tests/test_lidar2imu_segmented_workflow.py tests/test_lidar2lidar_semantic_registration.py -q`：**`26 passed`**。
  - `flake8` / `black --check` / `isort --check-only`（`rig_review.py`、`imu2base_calib.py`、测试文件）与 `git diff --check` 全绿。
  - `outputs/gril/zhongji_1206_review/` 视觉与链接检查：`imu2base_review.html` 3/3 图片有效（`broken: []`），`review_figures/01_*.png` 与 `02_*.png` 硬链 inode 一致；`01` Panel D 显示 `LF`/`RF` 锐利单墙，Panel E 暴露 `LB (+3.6 cm)` vs `LF (-2.3 cm)` 高度差。

