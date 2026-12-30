# whl-cal

Apollo record、点云与相机离线标定工具集。推荐按以下 **3 步闭环**完成整车雷达—惯导—车身外参标定：

```text
1. L2L (LiDAR ↔ LiDAR)  ──▶  2. L2I (Dual-LiDAR ↔ IMU)  ──▶  3. base_link → imu
   多视角静止点云              多段动态 + 静止 + 独立留出集        地平面调平 + 车头方向 + 物理高程
```

更多模块说明与完整参数见 [docs/quickstart_index.md](docs/quickstart_index.md)。

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[all]"
```

按需最小安装可选 extras：`camera`、`camera2camera`、`lidar2camera`、`lidar2lidar`、`lidar2imu`、`diagnostics`。
`lidar2lidar` 默认包含 Open3D、`cyber_record` 与 `flatbuffers`（如使用外部 `pycyber` 运行时，设置 `WHL_CAL_RECORD_BACKEND=pycyber`）。

> **`lidar2imu` 原生依赖**：`pip install -e ".[lidar2imu]"` 仅安装 Python 依赖；还需单独编译 `gril_native` 与 `record_ingress`，详见 [docs/lidar2imu_quickstart.md](docs/lidar2imu_quickstart.md)。若虚拟环境未把脚本加入 `PATH`，以下 `lidar2imu ...` 命令均可替换为 `python3 -m lidar2imu.cli ...`。

## 1. L2L：LiDAR-to-LiDAR

**多雷达静止场景（推荐，自动闭环）：**

```bash
lidar2lidar-auto \
  --record-path <static_records_dir_or_file> \
  --auto-init --compare-methods --loop-closure \
  --rig-topology perimeter_loop \
  --output-dir outputs/l2l_run
```

常用输出：
- 交付与评审：`outputs/l2l_run/customer_summary.yaml`、`summary.md`、`calibrated_tf.yaml`、`visuals/`
- 闭环外参目录（供 L2I / `base_link → imu` 复用）：`outputs/l2l_run/loop_closed/*_extrinsics.yaml`

**单对 PCD 配准：**

```bash
lidar2lidar-calibrate \
  --source-pcd source.pcd \
  --target-pcd target.pcd \
  --auto-coarse-fallback --compare-methods \
  --output-dir outputs/l2l_pair
```

## 2. L2I：Dual-LiDAR-to-IMU

使用**多段动态数据（含左右转弯与加减速）+ 独立留出段**进行双雷达联合标定；推荐先跑 L2L 并通过 `--external-l2l-yaml` 引入外部静态几何先验：

```bash
lidar2imu calibrate-dual-joint \
  --segment <ds_a_0,run_a_0,ds_b_0,run_b_0> \
  --segment <ds_a_1,run_a_1,ds_b_1,run_b_1> \
  --holdout-segment <ds_a_ho,run_a_ho,ds_b_ho,run_b_ho> \
  --solver-mode preint \
  --imu-height-m <measured_imu_height_m> \
  --external-l2l-yaml outputs/l2l_run/loop_closed/left_front_right_back_extrinsics.yaml \
  --output-dir outputs/l2i_run
```

关键说明：
- `--solver-mode`：`preint`（窗口 SE(3) 预积分联合图）或 `gril`（`v1/v2/v3` 原生联合图）。
- `--imu-height-m`：卷尺实测 IMU 原点离地高度（米），用于消除垂直高度漂移。
- `--shared-dual-tau`：**仅在已确认子帧时间锚点一致时开启**；若前端存在跨雷达子帧有效时间差（如 `cut_frame_num=3`），请勿强锁。
- 也可直接传 `--input-a` / `--input-b`（原始 `.record` / `.bag` / `canonical`），完整说明见 [docs/lidar2imu_quickstart.md](docs/lidar2imu_quickstart.md)。

主要输出：`outputs/l2i_run/calibration_report.html`、`customer_summary.yaml`、`calibrated_tf.yaml`、`extrinsics/imu_*_extrinsics.yaml`、`review_figures/`。

## 3. `base_link → imu`：车身坐标系标定 (RFU)

基于 L2I 外参、L2L 四角外参、实测 IMU 离地高与静态点云（可选叠加 GNSS/运动直行核验），导出 `base_link → imu` 及四角 `base_link → <lidar>`：

```bash
lidar2imu calibrate-imu2base \
  --imu-lidar-a-yaml outputs/l2i_run/extrinsics/imu_left_front_extrinsics.yaml \
  --imu-lidar-b-yaml outputs/l2i_run/extrinsics/imu_right_back_extrinsics.yaml \
  --l2l-dir outputs/l2l_run/loop_closed \
  --imu-height-m <measured_imu_height_m> \
  --yaw-source auto \
  --static-pcd outputs/l2i_run/diagnostics/holdout_validation/pointclouds/static_dual_calibrated_imu.pcd \
  --input <straight_drive.record> \
  --output-dir outputs/imu2base_run
```

- `--static-pcd`：在 `review_figures/imu2base_review.png` 中叠加真实点云、车身轮廓、坐标轴、墙面 ROI 放大与地面 Z 分布，并生成同尺 `imu2base_before_after_cdf.png`。
- `--input`：启用 GNSS heading-COG 与直行运动方向交叉校验（面板 F 角度柱状图）。
- 如需在 2×3 图中同时叠加**四角全部原始点云**，可在 Python API 中传入 `Imu2BaseConfig(sensor_pcds={...})`（参考 `lidar2imu/algorithms/imu2base_calib.py`）。

主要输出：`outputs/imu2base_run/extrinsics/base_link_*.yaml`、`review_figures/imu2base_review.png`、`review_figures/imu2base_before_after_cdf.png`、`diagnostics/imu2base_review.html`、`imu2base_report.yaml`。

## 4. 如何 10 秒验收结果（三层隔离原则）

| 层级 | 目录/文件 | 用途 |
| --- | --- | --- |
| **Tier 1：交付与快速验收** | `calibration_report.html`、`customer_summary.yaml`、`calibrated_tf.yaml`、`extrinsics/`、`review_figures/*.png`（硬链纯 PNG） | 10 秒看懂结论、4 项精度 KPI、核心叠加图与建议 |
| **Tier 2：按需 3D 复核** | `pointclouds/*.pcd` | 仅在告警或发布前用 CloudCompare 抽查 |
| **Tier 3：工程调试与深指标** | `debug/debug_index.yaml`、`metrics.yaml`、`diagnostics/*.yaml\|csv` | 研发定位与 CI 溯源（HTML 默认折叠） |

> 仅求解器收敛或静态单帧重合**不足以**放行结果；请结合留出集、跨段一致性、物理量尺（卷尺）和视觉叠图综合验收，详见 [docs/calibration_review_guide.md](docs/calibration_review_guide.md)。

## Documentation & repository guidance

- [Documentation quickstart index](docs/quickstart_index.md)
- [L2L quick start](docs/lidar2lidar_quickstart.md) · [L2I quick start](docs/lidar2imu_quickstart.md) · [Review & diagnostic guide](docs/calibration_review_guide.md)
- [Agent entry point](AGENTS.md) · [Agent knowledge](.agents/knowledge/README.md) · [Agent notes](.agents/notes/README.md) · [Documentation ownership](docs/documentation_organization.md)
