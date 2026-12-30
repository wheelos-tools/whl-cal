---
audience: dev, user
stability: draft
---

# 车辆坐标系范式与外参分层标定规范（RFU / 中心 IMU / 四轮反向转向）

[返回工作流索引](quickstart_index.md)

本文记录多角雷达 + 中心偏置 IMU + 双天线 GNSS 四轮反向转向车辆的坐标系定义、分层标定顺序、角度偏置解耦验证方法，以及 `1206+1210` 实车数据下的当前标定结果与改进建议。

## 1. 坐标系范式与约定

### 1.1 TF 树结构

```text
map
 └── (Dynamic: Global Alignment)
     odom
      └── (Dynamic: Local Odometry)
          base_link                 # 车辆几何中心在地面上的投影 (Z=0), RFU
           ├── imu_link             # Static: T_base_imu
           ├── lidar_left_front     # Static: T_base_lidar = T_base_imu @ T_imu_lidar
           ├── lidar_right_front    # Static: T_base_lidar = T_base_imu @ T_imu_lidar
           ├── lidar_left_back      # Static: T_base_lidar = T_base_imu @ T_imu_lidar
           ├── lidar_right_back     # Static: T_base_lidar = T_base_imu @ T_imu_lidar
           ├── gnss_link            # Static: 明确天线相位中心/输出参考点
           └── camera_link          # Static
```

### 1.2 核心约定

1. **统一 RFU 右手系**：`base_link` 与 `imu_link` 均采用 `+X 右 / +Y 前 / +Z 上`（Apollo 约定；若对接 ROS REP-105 的 FLU `+X 前 / +Y 左 / +Z 上`，需在接口层显式旋转 `-90°` yaw）。
2. **`base_link` 置于车辆几何中心地面投影**：前后轮反向转向时，后轴中心存在显著横向速度，而车辆几何中心才是瞬时转动与包络对称中心。
3. **链式推导，单一真相源（Single Source of Truth）**：
   - 运行时通过 **`T_base_lidar = T_base_imu @ T_imu_lidar`** 由 `base_link -> imu_link` 和 `imu_link -> lidar_link` 反推所有雷达外参，**不依赖逐个雷达的外部测量**。
   - GNSS 从后轴中心切换至 IMU 后，组合导航内部与 TF 树**只允许在一处**补偿安装偏角与杆臂：推荐组合导航直接输出 `imu_link` 位姿与航向，`imu_link -> base_link` 统一由 TF `T_base_imu` 管理。

> 注：`odom -> base_link` 为运行时消费外参后的状态估计结果，离线标定阶段**禁止**反向依赖 `base_link` 已准确，而应按下述分层顺序求解。

## 2. 分层标定流程（无循环依赖）

### 第 1 层：`lidar_i <-> lidar_j`（纯刚体几何）

- 通过多场景静态点云 + 闭环 `L2L`（GICP / 语义特征 + 位姿图闭环）锁死四雷达刚体骨架。
- 与 `base_link`、`imu_link`、`gnss` 定义完全无关，切换 `base_link` 或 GNSS 输出点后**无需重标**。

### 第 2 层：`imu_link <-> lidar_link`（联合动力学 + 静态锚点）

- 使用 `lidar2imu calibrate-dual-segments`（`2×L2I + L2L` 联合优化，可传入 `--imu-height-m 0.76` 自动沿地面法向锚定高度）：
  - `L2L` 锁定差模（双雷达间相对位姿），防止长杆臂尺度收缩；
  - 双向转弯/S 弯 + 加减速 + 静态锚点求解共模（整车相对中心 IMU 的 `Roll/Pitch/Yaw/X/Y/τ`）；
  - 同样独立于 `base_link` 与 `gnss` 定义。
- **高度 `Z` 提示**：平地动力学对 `t_z` 弱可观；静态地面拟合可直接给出 `z_lidar_ground`（各雷达到地面高），只需一次物理量测 `h_imu_ground`（IMU 离地高，本车实测 **`0.76 m`**）即可闭合：
  $$z_{\text{base\_imu}} = h_{\text{imu\_ground}}, \qquad z_{\text{imu\_lidar}} = z_{\text{lidar\_ground}} - h_{\text{imu\_ground}}$$
  注意各雷达在 `base_link` 下的高度 `z_base_lidar = z_lidar_ground` **不受** `h_imu_ground` 占位值影响。

### 第 3 层：`base_link <-> imu_link`（语义基准定义与双路核验）

| 自由度 | 主确定方法 | 独立校验方法 | 说明 |
| :--- | :--- | :--- | :--- |
| `Roll / Pitch` | 静止水平硬地上的融合点云地面法向 $n_g$ | 静止段加速度计重力方向 $\hat{f}$ | 二者夹角应 `< 0.5°` |
| `X, Y` | 车身/四雷达对称中心在 IMU 系下坐标（反号） | 实测确认 IMU 偏离中心 **`0.90 m`（偏左）** | 禁止默认 `IMU` 位于 `(0,0)` |
| `Z` | 实测 `h_imu_ground`（本车 `0.76 m`） | 静态地面核验四雷达 `z_base_lidar` 一致性 | 标定前记录空/满载悬架状态 |
| `Yaw` | `calibrate-imu2base --yaw-source {auto,motion,rectangle,imu}` | 双雷达中心平均直行方向 vs 四雷达矩形纵轴 vs `gnss/heading - COG` | 若矩形与直行稳定差 `>0.3°`，需分辨支架偏角 vs 转向零位蟹行 |

### 第 4 层：`imu2baselink` 独立标定与扁平无环 TF 编译

离线保存物理测量边（`L2L`、`L2I`、`L2C`），通过独立标定项 `calibrate-imu2base` 一次性编译输出严格无环的扁平 `/tf_static`（`base_link -> imu`、`base_link -> lidar_*` 及可选 `base_link -> camera_*`）：

$$T_{\text{base\_lidar}_i} = T_{\text{base\_imu}} \cdot T_{\text{imu\_lidar}_i}, \qquad T_{\text{base\_cam}_j} = T_{\text{base\_lidar}_i} \cdot T_{\text{lidar}_i\text{\_cam}_j}$$

```bash
python3 -m lidar2imu.cli calibrate-imu2base \
  --imu-lidar-a-yaml outputs/gril/zhongji_1210_dual_joint/extrinsics/imu_left_front_extrinsics.yaml \
  --imu-lidar-b-yaml outputs/gril/zhongji_1210_dual_joint/extrinsics/imu_right_back_extrinsics.yaml \
  --l2l-dir outputs/lidar2lidar/zhongji_1206_auto_compare/loop_closed \
  --static-pcd outputs/gril/zhongji_1210_dual_joint/pointclouds/static_dual_joint_imu.pcd \
  --imu-height-m 0.76 \
  --cache-dir-a outputs/gril/zhongji_1210_cache_lf \
  --cache-dir-b outputs/gril/zhongji_1210_cache_rb \
  --heading-cache-dir outputs/gril/zhongji_1210_heading_cache \
  --input /mnt/synology/中集/lidar标定/1206/lidar2imu \
  --output-dir outputs/gril/zhongji_1210_imu2base
```

### 第 5 层：`GNSS heading` 与 `IMU` 两个安装角的解耦校验

1. **`GNSS heading` vs `base_link`**：
   - `calibrate-imu2base` 直接从 `.record` 内嵌 `FileDescriptorProto` 解码 `/apollo/sensor/gnss/heading`（`apollo.drivers.gnss.Heading`）与 `/apollo/sensor/gnss/odometry`（可经 `--heading-cache-dir` 缓存免重扫），按 `header.timestamp_sec` 对齐（注意 `heading.measurement_time` 为 GPS 秒，不可直接与 Unix 时间混用）。
   - 在 RTK 固定解（`position_type == 56`、`heading_std_dev < 0.3°`）、零转向直道（$|\omega_z| < 0.010$ rad/s、$v > 1.3$ m/s）下**严格拆分前进/倒车**统计 `wrap((90 - az) - ψ_COG)`；直线时杆臂不影响速度方向，完全绕开 `IMU`。
2. **`IMU` vs `base_link`**：
   - **纯 `L2L+Odom`（零 IMU）直行核验**：将双角雷达直行速度按 `L2L` 转换到同一参考系后取中心平均 $\frac{1}{2}(v_{\text{LF}} + v_{\text{RB}})$，抵消长轴距（`12.54 m`）残留角速度引起的 $\pm \frac{L}{2}\omega_z$ 横向速度，直接得出**不依赖 IMU 与 GNSS**的“直行方向 - 矩形纵轴”夹角。
   - **加减速差分粗检**：在加减差 `0.9 m/s²` 下，`0.5°` 偏角仅对应 `0.008 m/s²` 横向差，极易受路面横坡与俯仰影响，**仅作粗检/符号校验（约 `0.5°–1°`）**。
   - **单一真相源与 `odom` 叠图闭环**：感知在 `odom` 系工作时，单帧障碍物偏车身只取决于 `T_base_lidar`；多帧叠图重影/静态目标漂移（如 `20 m × sin(0.7°) ≈ 24 cm`）才反映 `T_odom_base` heading 与 `T_base_imu` 重复/漏补偿或 `τ` 未补偿。

## 3. `1206+1210` 实车数据标定与核验结果（RFU，`h_imu_ground = 0.76 m`）

数据来源：`outputs/gril/zhongji_1210_dual_joint/`（`12-05` + `12-10` 共 9 个动态训练段 + 2 个静态锚点 + 闭环 `L2L` 矩形 `12.537 m × 2.319 m`），经独立标定项 `calibrate-imu2base` 统一标定导出至 `outputs/gril/zhongji_1210_imu2base/`。

### 3.1 多源航向与运动方向核验结论

| 核验项 | 实测结果 | 物理结论 |
| :--- | :--- | :--- |
| `/apollo/sensor/gnss/heading` vs `gps_odom` / `pose.heading` | **`0.000°` (`IQR = 0.000°`, `n=12,442`)** | 定位与里程计直接使用 RTK 固定解（`position_type=56`）双天线航向，无额外旋转 |
| `gnss/heading (90-az) - COG`（RTK 固定解，严格拆分进退） | **FWD `+0.057°` (`n=9,163`) / REV `-0.014°` (`n=5,109`)** | 已标定的双天线 `heading` 与真实直行方向对齐在 **`< 0.1°`** 内 |
| **纯 `L2L + Odom`（零 IMU/GNSS）直行方向 - 矩形纵轴** | **全 9 段 `-0.903°` (`IQR = 0.463°`, `n=1,485`)** | 12-05/12-10 与前进/倒车完全一致，确认是**真实物理夹角**（非 L2I 噪声） |
| 静态地面法向 (`153648`) vs 全部静帧重力 | 夹角 **`0.076°`** | `Roll/Pitch` 高度自洽 |
| 四雷达在 `base_link` 下共面性 | `z = 0.998 ~ 1.008 m`（极差 `1.03 cm`） | 四雷达比 `0.76 m` 的 IMU 高约 `24 cm` |

### 3.2 `base_link -> imu_link` 与链式 `T_base_lidar`（RFU，`--yaw-source motion`）

| 变换 | `xyz (m)` | `rpy xyz (°)` |
| :--- | :--- | :--- |
| `base_link -> imu` | `[-0.9179, -0.0919, +0.7600]` | `[+0.144, +0.608, +0.229]` |
| `base_link -> left_front` | `[-1.2567, +6.2429, +1.0081]` | `[-0.236, -0.286, +133.833]` |
| `base_link -> right_front` | `[+1.0582, +6.2925, +0.9978]` | `[-0.586, -0.525, +44.829]` |
| `base_link -> left_back` | `[-1.0622, -6.2924, +1.0058]` | `[-0.276, -0.946, -133.794]` |
| `base_link -> right_back` | `[+1.2606, -6.2429, +1.0044]` | `[-0.550, -0.904, -47.265]` |

> 完整输出与验收门限见 `outputs/gril/zhongji_1210_imu2base/imu2base_summary.md`、`imu2base_report.yaml` 及可视化诊断图 `diagnostics/imu2base_review.png`。按 `--yaw-source motion` 时，由于矩形纵轴相对直行方向偏 `+0.903°`，前后角雷达 `X` 差约 `19.8 cm`（`12.54 m × sin(0.903°)`）；若改用 `--yaw-source rectangle` 则 `base->imu` 为 `xyz=[-0.9192, -0.0774, +0.7600] m`, `rpy=[+0.144, +0.608, -0.679]°`。

## 4. 分析建议与迁移 Checklist

1. **确认物理量测**：核对四颗角雷达光心离地是否确实约 **`1.00 m`**（即比 `0.76 m` IMU 高约 `24 cm`），以及四雷达相对车身是否存在整体约 `0.9°` 支架偏角或车辆转向零位蟹行。
2. **明确 `calibrate-imu2base` 的 `yaw-source`**：由于 `gnss/heading` 与直行方向对齐到 `~0.1°`、而矩形纵轴相对直行偏 **`+0.903°`**，默认推荐使用 `--yaw-source motion`（防止 `odom` 系下直行 `20 m` 出现 `~31 cm` 墙体横向飘移）；在实车 `odom` 系下用“直行 `30 m` + 低速反向转向”叠图最终拍板。
3. **补采降低 L2I 共模不确定度**：按 `segment_summary.md` 补采低速蛇形 + 入弯刹车/出弯加速把共模 Yaw `1σ` 从 `0.41°` 压到 `< 0.2°`，再重跑 `calibrate-imu2base` 刷新扁平 TF。
4. **单一真相源发布**：`T_lidar_lidar`、`T_imu_lidar`、`T_lidar_camera` 分层独立保存；运行时只由 `calibrate-imu2base` 唯一编译并发布无环扁平 `/tf_static`（`base_link -> {imu, lidar_*, camera_*}`），确保组合导航与 `T_base_imu` 不双倍补偿也不漏补偿。
