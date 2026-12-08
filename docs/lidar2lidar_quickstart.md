---
audience: user
stability: stable
P26-06-16
---

# LiDAR-to-LiDAR 快速开始

## 1. 安装与环境验证

在仓库根目录创建隔离环境；以下命令均从仓库根目录运行：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[lidar2lidar]"
lidar2lidar-auto --help
```

> 若系统已安装 `pycyber` 而非 `cyber_record`，可设置 `WHL_CAL_RECORD_BACKEND=pycyber`。
> 若使用虚拟环境外单独安装的 `cyber_record`/`flatbuffers`，请保证其位于 `PYTHONPATH` 中。
> 采集前可用 `lidar2lidar-topics /path/to/single_record` 查看包内 PointCloud2 话题；
> 推荐采集 **4–6 个不同朝向的静止场景**（每段 5–15 s），周围包含正交墙角、集装箱或立柱，
> 让各侧向共视边均能观测到非平行竖直结构，避免全空旷单侧场景和运动车辆干扰。

## 2. 一键生产标定：GICP（含多场景共识与诊断 BEV）

```bash
lidar2lidar-auto \
  --record-path /path/to/static_scenes_dir \
  --output-dir outputs/lidar2lidar/run1
```

默认只运行调优后的鲁棒 **GICP**（`voxel_size=0.16 m`、三级金字塔 `[0.16, 0.08, 0.04]` m、
保留地面、`--min-overlap 0.10`）：
- **多场景自动分组**：目录内多个 `.record` 自动按场景拆分并逐场景抽样，利用健康场景的
  SE(3) medoid 作为共识外参。
- **拓扑与闭环**：检测到四角雷达（`left_front/right_front/left_back/right_back`）时，
  默认自动规划四边周长闭环与对角检查，并用各向异性 6×6 Fisher 信息完成闭环图优化。
- **初值来源**：优先读取包内 `/tf_static`；若缺失则读取 `--conf-dir` 中的 `*_extrinsics.yaml`；
  若包内与配置均无可用 TF（或显式启用 `--auto-init`），自动使用多场景 4-DoF 朝向 BEV FFT
  完成粗配准恢复。

### 核心常用参数（完整列表见 `lidar2lidar-auto --help`）

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--record-path` | 必填 | 单个 `.record` 文件或包含多个静止场景 `.record` 的目录 |
| `--output-dir` | `outputs/lidar2lidar/auto_calib` | 结果输出目录 |
| `--conf-dir` | `lidar2lidar/conf` | 可选先验外参目录（`*_extrinsics.yaml`） |
| `--voxel-size` | `0.16` | 基础体素（室外 16/32 线稀疏推荐 `0.12–0.20` m） |
| `--compare-methods` | 关闭 | 同输入/初值下同时跑四方法对比（主输出仍为 GICP） |
| `--auto-init` | 关闭 | 当先验轴距/朝向偏差较大时启用有界 BEV 粗配准恢复 |
| `--save-debug` | 关闭 | 额外导出每窗口 `pair_reviews/`（PLY/NPZ）及融合点云 |

进阶流程参数（如 `--workflow-yaml`、`--prefer-conf-tf`、`--rig-topology`、
`--sync-threshold-ms`、`--min-overlap`、`--samples-per-scene`）归入 `--help`
末尾高级分组，常规使用无需修改。

### 初值：TF 或手工指定

`auto` 从 record 的 TF 图求 source 到 target 的路径；默认 record 同向边优先，
`--conf-dir`（默认 `lidar2lidar/conf`）中的 `*_extrinsics.yaml` 补充缺失边。
要优先使用配置中的同向边，指定 `--conf-dir /path/to/initial_tf --prefer-conf-tf`。
例如 `/path/to/initial_tf/source_extrinsics.yaml`：

```yaml
header:
  frame_id: target_frame
child_frame_id: source_frame
transform:
  translation: {x: 0.0, y: 0.0, z: 0.0}
  rotation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}
```

改为真实初值：`p_target = T_target_source @ p_source`，旋转是单位四元数 xyzw。
文件名须以 `_extrinsics.yaml` 结尾，frame 必须匹配 record。此优先级只覆盖相同
**有向边**；存在反向边或其他路径时，图搜索仍可能选择其他路径。检查 TF 树和
提取报告；没有可用路径的边会跳过。配置外参只是初值，不是真值。

单对已同步、静止的 PCD 可直接传初值（JSON `extrinsic_matrix` 或标准 YAML）：

```bash
lidar2lidar-calibrate --source-pcd /path/to/source.pcd \
  --target-pcd /path/to/target.pcd --initial-transform /path/to/source_to_target.yaml \
  --output-dir outputs/lidar2lidar/pair1
```

PCD 不提供初值时默认运行 4-DoF 朝向 BEV FFT 粗配准（可用 `--coarse-mode fpfh`
切回 FPFH + RANSAC）；若已知初值误差较大，可加 `--auto-coarse-fallback`。
`auto` 优先读取 TF，无 TF 时可通过 `--auto-init`（或全无 TF 时自动触发）完成粗配准。

### 四方法对照（按需，不是自动选赢家）

以上任一标定命令追加 `--compare-methods`：同一对点云、初值和预处理上运行
GICP、点到点、点到面和 Semantic XYZ；输出主结果仍为 GICP，GICP 失败时不以
其他方法替代。Semantic XYZ 入口只有 XYZ，无 intensity/ring；其几何 fitness
不是语义匹配。点到面使用至少 0.5 m 法向邻域，可能跨越物体边缘。可用
`--method 3`（PCD）或 `--methods 3`（auto）单独测试点到点；多方法运行时若包含
GICP（`method=2`），主输出固定为 GICP，同时输出统一尺度下的对比结果。

`scan2map` 是依赖局部地图、运动和同步假设的高级实验，不是第五种 ICP，
不作为默认或未经验证删除；`lidar2lidar-scan2map --help` 查看入口。时序和
joint 为不同问题，见相应文档。默认不去地面：先比较保留地面的结果，只有
同输入、同初值的消融和独立验证支持时才使用 `--remove-ground`。

## 3. 查看标定结果、建议与 BEV 可视化

每次运行会在 `<output-dir>/` 生成极简客户交付层（开发者详细中间文件隔离在 `diagnostics/`）：

1. **`customer_summary.yaml` / `summary.md`（首看）**：
   给出总体结论（`accepted` / `review_required` / `recollect_recommended`）、最终外参表、
   多场景重复性与闭环残差、逐场景特征检查及**明确补采建议**。
2. **`calibrated_tf.yaml` 与 `calibrated/*.yaml`（部署）**：
   最终推荐部署外参（四边闭环成功时即为闭环优化后外参；无闭环时为多场景共识外参）。
3. **`visuals/`（直观 BEV 复核）**：
   - `final_calibrated_rig_bev.png`：最终外参在健康场景的多雷达融合 BEV + 3 处 `9 m × 9 m` 局部放大 ROI（淡化地面、突出墙角/立柱重合度与误差 p50/p95）。
   - `scenes_comparison_bev.png`：全部静止场景并排 BEV + 最优放大 ROI 对比，方便一眼定位特征不足场景。
   - `scene_<id>_rig_bev.png`：逐场景多雷达融合 BEV 与放大 ROI。
   - `methods_comparison.png`（仅 `--compare-methods` 时生成）：四方法局部墙角放大细节 + 重复性与闭环柱状图对比。
4. **`diagnostics/`（开发排障）**：
   存放 `metrics.yaml`、`acceptance_report.yaml`、`scene_comparison.yaml/.csv`、
   `method_comparison.yaml/.csv`、`loop_closure.yaml` 等详细指标；
   仅在追加 `--save-debug` 或 `--compare-methods` 时额外生成 `pair_reviews/`（`pair.npz`、`comparison.json`、`comparison.png`、`*.ply`）和融合点云。

对于通过 `lidar2lidar-calibrate` 或 `--save-debug` 保存的 `comparison.json`，
可跨运行汇总并在同一对点云上离线复绘，无需重跑标定：

```bash
python -m tools.lidar2lidar.summarize_registration \
  --comparisons /path/to/run1/comparison.json /path/to/run2/comparison.json \
  --output outputs/lidar2lidar/summary.json \
  --render-dir outputs/lidar2lidar/summary_images
```

可加 `--method point_to_point` 等选择所绘方法；`--plot-xy-limit 30` 限制绘图
范围。加 `--holdout-pair-npz /path/to/independent_pair.npz` 时，以该对点云
评价并绘制所有冻结解；holdout 应提前选取且与求解数据不同，程序会警告
明显重用。已知 frame 不一致会拒绝对比；PCD 输入无 frame 元信息时由用户
确认方向。离线对同一 `pair.npz` 重新求解四方法时可用：

```bash
python -m tools.lidar2lidar.compare_registration \
  --pair-npz /path/to/pair.npz --initial-transform /path/to/source_to_target.yaml \
  --output-dir outputs/lidar2lidar/comparison
```

此离线工具默认体素 0.12 m（与常规入口 0.16 m 不同），比较时须显式统一参数。
`success`、fitness、初值差异及漂亮叠图都不代表绝对精度。应联合检查同步、
重叠、多个窗口的外参差、初值扰动、可观测性、失败图和 holdout，并用独立
测量或共同地标验证。中策单包修复 GICP 的六窗口最大差 5.84 cm / 0.386°，
点到点为 8.19 cm / 0.664°：这是重复性而非真实误差；仍属待复核，不是发布认证。

## 4. 面元、柱/棱线与实际匹配调试

双雷达联合标定的语义 L2L 路径支持可选
`--save-l2l-feature-debug`（`--mode v2/v3/all`）。安装绘图依赖：

```bash
pip install -e ".[lidar2lidar,lidar2imu,diagnostics]"
```

复用已经提取的规范化数据和 L2I 运行结果，不需要重新运行 GRIL：

```bash
lidar2imu calibrate-dual-joint \
  --dataset-a /path/to/left_front/dataset/dataset.yaml \
  --run-dir-a /path/to/left_front/window_full_0_680s \
  --dataset-b /path/to/right_back/dataset/dataset.yaml \
  --run-dir-b /path/to/right_back/window_full_0_680s \
  --output-dir outputs/lidar2lidar/joint_feature_debug \
  --mode v2 --save-l2l-feature-debug
```

用浏览器直接打开
`diagnostics/l2l_features/index.html`，点击窗口进入离线交互页面。
选择 XY/XZ/YZ、特征通道和匹配阶段；点击源或目标特征查看 ID、
原始支撑点、匹配对象、门限、淘汰原因及 Huber 分量权重。
不需要服务器、显示器或外部网络。

每个窗口输出：

| 文件 | 内容 |
| --- | --- |
| `features.png` / `features_facade_pole.png` | 全部特征 / 仅立面和竖直线候选，标注部分 ID、法向、轴向 |
| `matches_initial.png` / `matches_stage_*.png` | 第一个匹配阶段 / 各阶段的真实对应关系 |
| `matches_final.png` / `matches_final_facade.png` / `matches_final_pole.png` | 最后实际完成求解阶段的冻结匹配，全通道 / 立面 / 柱棱线 |
| `overlay_before_after.png` / `overlay_3d.png` | 同坐标系、尺度和采样的标定前后叠加 |
| `residuals.png` | 各阶段匹配数量、优化后几何残差、软权重 |
| `features.npz` | 特征、支撑点索引、点云与扫描来源、逐阶段变换和匹配数组 |
| `correspondences.csv` | 所有源特征的候选目标、淘汰原因和是否实际参与求解 |
| `objects.yaml` / `object_matches.csv` | 诊断面片/线段聚合，以及底层匹配汇总出的关联覆盖率 |
| `metadata.yaml` | 同步差、提取前后数量、配置、残差、可观测性、联合图降权状态 |

`source` 为 sensor B，`target` 为 sensor A；
变换约定是 `p_target = R_target_source @ p_source + t_target_source`。
PNG 连线按空间与残差抽样，图上标注展示数/总数，CSV/NPZ 保留全部关系。
`matches_initial` 是粗初始化后的 stage 0，并不虚构粗初始化之前尚未建立的语义匹配；
输入初值及粗初始化后的变换分别记录在 `T_initial` 和 `T_coarse`。

当前检测的是局部面元和竖直线状特征，**不是完整圆柱识别**。
`Plane_*`、`PoleCandidate_*` 是仅供人读图的聚合，不改变求解器；
圆柱确认字段始终为 false。特征数量不等于实体面/柱数量。
门控 `-1` 表示未执行；Huber 是软降权，不能当作二值内点标签。
未完成优化阶段的候选匹配不算“参与了求解”。

失败求解窗口仍输出图集；筛选拒绝且已读取点云的窗口输出检测图但不运行配准；
因同步问题未读取的候选只列出原因，不伪造特征图。
总索引保留失败、弱支持、重力降权和多窗口共识异常状态，以及窗口间外参差异。
图集默认 `review-only`：还需独立窗口、初值敏感性和几何检查才能接受标定结果。

开发回归烟测：

```bash
python -m tools.run_lidar2lidar_feature_smoke
```
