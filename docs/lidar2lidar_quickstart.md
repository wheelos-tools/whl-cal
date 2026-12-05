---
audience: user
stability: stable
P26-06-16
---

# LiDAR-to-LiDAR quick start

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[lidar2lidar]"
```

## 1. 采集

Recommended bag contents:

- all LiDAR raw `PointCloud2` topics to be calibrated. For raw4 rigs:
  - `/apollo/sensor/vanjeelidar/left_back/PointCloud2`
  - `/apollo/sensor/vanjeelidar/left_front/PointCloud2`
  - `/apollo/sensor/vanjeelidar/right_front/PointCloud2`
  - `/apollo/sensor/vanjeelidar/right_back/PointCloud2`
- `/tf_static`
- optional `/tf`

Scene guidance:

- prefer walls, corners, poles, facades, and curb geometry
- avoid long feature-poor segments
- avoid bags dominated by moving traffic

Before calibration, inspect available topics:

```bash
lidar2lidar-topics /path/to/record_or_record_dir
```

## 2. 运行

### 当前算法与入口

| 类别 | 当前实现 | 入口与边界 |
| --- | --- | --- |
| 点到面 ICP | `method=1`，多尺度局部配准 | `lidar2lidar-calibrate --method 1` / `lidar2lidar-auto --methods 1` |
| GICP | `method=2`，局部协方差配准；scan2scan 默认 | `lidar2lidar-calibrate` / `lidar2lidar-auto` 默认选 `2` |
| 点到点 ICP | `method=3`，欧氏距离局部配准 | 同上，选 `3` |
| Semantic L2L | `method=4`，地面/立面点到面、柱棱线点到线 | 同上，选 `4`；旧 PCD/auto 入口只有 XYZ，没有 intensity/ring |
| 运动手眼标定 | LiDAR 里程计相对运动 `AX=XB`；旋转 SVD、平移最小二乘及非线性精化 | `lidar2lidar-temporal`；需要充分的旋转/平移激励，不是另一种 ICP |
| 条件性 scan2map | 将上述配准用于局部地图、多窗口共识与 holdout | `lidar2lidar-scan2map`；不是独立配准算法，也不默认替代 scan2scan |
| Joint v1/v2/v3 | v1: GICP + 双路 L2I 各向异性图；v2: 用 v1 图结果初始化语义边再融合；v3: 追加转弯 IMU 预积分 BA | `lidar2imu calibrate-dual-joint --mode ...` |

FPFH + RANSAC 是未提供初值时的**粗初始化**，语义路径的 BEV FFT 是弱支持时的
粗初始化回退；loop closure 是多边融合，不应与精配准方法重复计数。
本仓没有可直接切换的 NDT、TEASER++ 或 MLCC 实现。
`--methods 4` 的普通 Open3D fitness/对应集是解后的统一几何评估，
**不是语义求解器的真实匹配**。需要完整四通道及特征调试时使用下述 joint v2 入口；
反射率通道还取决于输入是否实际提供有效 intensity。
Joint v1/v2 仅优化两个空间外参（`12` 维），时间偏置沿用已有 L2I；
不是在 v2 中重新联合估计时延。

`lidar2lidar-calibrate`、`lidar2lidar-auto` 和直接配准 API 默认使用
`method=2`、`normal_mode=robust`：GICP 清除预处理法向和协方差，
由 Open3D 内部构造局部协方差。点到面使用 robust 时目标法向半径至少为
0.5 m；较大邻域可能跨越物体边缘。指定 `--normal-mode legacy` 可复现
旧精配准行为；点到点、Semantic 和 FPFH 粗初始化不受此选项影响。
时序、scan2map 和 shared-FOV 消融工作流仍显式使用 legacy，不随该默认切换。
复现旧版默认可用 `lidar2lidar-calibrate --method 1 --normal-mode legacy`
或 `lidar2lidar-auto --methods 2 3 --normal-mode legacy`，并保持旧参数和输入。
常规标定入口的默认体素仍为 0.04 m；下面诊断工具默认 0.12 m 仅为对比设置。

默认是**便于使用的候选，不是精度或发布认证**。在中策低重叠数据中，
旧点到面和 GICP 出现米级偏移；修复后的 GICP 在邻帧、跨窗口和合成
已知变换控制中表现较稳，但同包数据和合成点云不能证明真实外参精度。
点到面在较大初值扰动下仍有跳解，建议保留点到点（`--methods 3`）对照，
不因单次 fitness 选择最终外参；目前不建议默认去地面。

### 单对点云诊断与可视化

先准备**已确认同步和静止**的一对点云及从 source 到 target 的初始外参。
可用 `lidar2lidar-topics` 查 topic、`lidar2lidar-extract --help` 提取 PCD；
提取工具不会替用户验证两帧同步或运动。也可复用缓存的 NPZ
（包含 `source`、`target` 两个 N×3 数组），无需重新读取 record。
安装绘图依赖 `pip install -e ".[lidar2lidar,diagnostics]"` 后：

```bash
python -m tools.lidar2lidar.compare_registration \
  --source-pcd /path/to/source.pcd --target-pcd /path/to/target.pcd \
  --initial-transform /path/to/source_to_target.yaml \
  --output-dir outputs/lidar2lidar/pair_debug --plot-xy-limit 30
```

使用缓存时将两个 PCD 参数替换成 `--pair-npz /path/to/pair.npz`。
默认比较旧/新点到面、旧/新 GICP 和点到点，使用共同初值、不去地面、
0.12 m 基础体素；可通过 `--methods gicp_robust point_to_point` 缩小范围，
`--voxel-size 0.04` 检查常规 CLI 体素尺寸。初值文件可用标准外参 YAML
或包含 `extrinsic_matrix` 的 JSON；方向必须满足 `p_target = T @ p_source`。
`--plot-xy-limit 30` 将 X/Y 显示范围限制到 ±30 m，可能裁掉远处点；
不指定时显示所有点，PLY 始终不裁剪，但使用评价体素降采样。
若有独立测量且方向一致的参考外参，可追加
`--reference-transform /path/to/surveyed.yaml`，输出相对参考的平移和旋转误差；
工具不会验证参考值的真实性，不要把历史标定初值当作真值。

| 输出 | 用途 |
| --- | --- |
| `comparison.json` | 参数、初值、输入及代码 SHA256、各方法外参和失败原因；统一评价的点数、匹配数、fitness、RMSE |
| `comparison.json` 的 `stages` | 每级体素、对应距离、变换、匹配数；求解前匹配目标点在旧半径和 0.5 m 半径内的邻域不足比例 |
| `comparison.png` | 初值及各成功方法在相同坐标范围的 XY/XZ 叠图；蓝色 target，橙色 source |
| `initial.ply`、`<方法>.ply` | 同色点云，可用 Open3D、CloudCompare 等交互检查三维几何 |

邻域统计包含查询点自身，且只是给定当前对应关系的诊断，不是 GICP
内部协方差；计时包含诊断、缓存预处理，不能作为公平性能比较。
没有对应点的阶段将 RMSE 标为 null；失败方法保留原因，不画伪造结果。
`success` 仅表示返回有限变换且末级有对应点，不是质量验收。
输出目录已有 `comparison.json` 时需换目录，防止覆盖。
单向最近邻 fitness、对初值的偏移和叠图均不是绝对精度。
应对多个独立静止窗口分别运行，检查变换差异、弱水平约束和失败案例，
再用独立实测外参或共同地标验证；默认不去地面，需另做受控消融。

多个窗口各自生成 `comparison.json` 后，可汇总解之间的最大平移/旋转差，
并可选在另一个点云对上只评价这些**冻结变换**，不重新求解：

```bash
python -m tools.lidar2lidar.summarize_registration \
  --comparisons outputs/lidar2lidar/window1/comparison.json \
                outputs/lidar2lidar/window2/comparison.json \
  --holdout-pair-npz /path/to/holdout_pair.npz \
  --output outputs/lidar2lidar/window_summary.json
```

输出包含每个方法所有两两差异、失败/未运行项、固定变换的 holdout 匹配数与
fitness/RMSE；若初值或评价参数不同会给出警告。holdout 应提前选取、
与训练不同且满足同步/静止条件；若来自同一数据包则不算独立验证。
可对不同初值分别运行单对工具再汇总检查敏感性，汇总中的初值不同警告
在该实验中是预期行为。不要把相互差异或 holdout fitness 当成真值误差。

本次中策单包的复用基线（0.12 m、保留地面、六窗口）中，修复 GICP 的
最大跨窗口差异为 5.84 cm / 0.386°，点到点为 8.19 cm / 0.664°；
该差异不是绝对误差。用同一目标帧拆分得到的合成已知变换仅用于算法
控制，不能模拟真实双雷达遮挡和系统误差。以上结果仅支持优先复核
修复 GICP，不支持删除其他方法或承诺真实精度。

For four-LiDAR perimeter-only topology (rectangle 4 edges, no diagonals in
solution), run with `workflow_raw4_perimeter_loop.yaml`. The initial
transforms are taken from `tf_static` (and fallback TF graph), and loop-closure
stage is enabled by `--loop-closure`.

```bash
lidar2lidar-auto \
  --record-path /path/to/record_or_record_dir \
  --workflow-yaml lidar2lidar/conf/workflow_raw4_perimeter_loop.yaml \
  --conf-dir lidar2lidar/conf \
  --output-dir outputs/lidar2lidar/raw4_loop_run \
  --sync-threshold-ms 40 \
  --min-overlap 0.15 \
  --methods 2 \
  --loop-closure \
  --save-merged-pcd
```

Reference run on this repository data:

```bash
lidar2lidar-auto \
  --record-path /mnt/synology/中集/2026-06-16 \
  --workflow-yaml lidar2lidar/conf/workflow_raw4_perimeter_loop.yaml \
  --conf-dir lidar2lidar/conf \
  --output-dir outputs/lidar2lidar/2026-06-16_raw4_perimeter_loop_sync40 \
  --sync-threshold-ms 40 \
  --min-overlap 0.15 \
  --methods 2 \
  --loop-closure \
  --save-merged-pcd
```

## 3. 评价

Start from the conclusion layer:

```bash
python - <<'PY'
import yaml
d = yaml.safe_load(open("outputs/lidar2lidar/raw4_loop_run/metrics.yaml"))
print(d["summary"]["final_acceptance_status"])
print(d["summary"]["release_ready"])
print(d["final_acceptance"]["recommendation"])
PY
```

Then inspect the data-quality layer:

```bash
cat outputs/lidar2lidar/raw4_loop_run/diagnostics/data_quality.yaml
cat outputs/lidar2lidar/raw4_loop_run/diagnostics/status_summary.csv
```

Finally inspect visual evidence:

```bash
cat outputs/lidar2lidar/raw4_loop_run/diagnostics/visualization_index.yaml
```

Key output files:

- `calibrated_tf.yaml`
- `metrics.yaml`
- `diagnostics/acceptance_report.yaml`
- `diagnostics/status_summary.csv`
- `diagnostics/edge_metrics.csv`
- `diagnostics/skipped_edges.csv`
- `diagnostics/loop_closure.yaml`
- `diagnostics/merged_cloud_solution_colored.ply`
- `diagnostics/visualization_index.yaml`

If visual geometry is missing or `warning`, keep the run review-only even if the
optimizer converged.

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
