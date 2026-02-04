# OpenPI Inference Analyzer

一个用于分析和验证 OpenPI 模型推理结果的综合工具包。该工具可以帮助您比较真实推理 Session 与数据集真值之间的差异，识别性能瓶颈，并可视化不同输入因素（状态 vs 图像）对模型预测的影响。

本工具从 [LeRobot Inference Analyzer](https://github.com/zz0320/lerobot-inference-analyzer) 移植并适配 OpenPI 框架。

## 功能特点

- **推理日志分析**：分析推理 Session 日志，包括延迟、平滑度和跟踪性能
- **Session-数据集对比**：比较真实推理结果与数据集真值
- **四组实验设计**：系统化分析状态和图像输入的影响
  - E1：数据集状态 + 数据集图像（基线）
  - E2：Session状态 + Session图像（实际推理）
  - E3：数据集状态 + Session图像（图像影响）
  - E4：Session状态 + 数据集图像（状态影响）
- **丰富的可视化**：为每个关节维度、每一帧生成详细的对比图
- **详细统计**：每维度的 MSE、RMSE、跟踪误差、抖动分析

## 环境设计

本工具**复用 OpenPI 的 uv 环境**，不独立管理依赖，避免重复安装 PyTorch 等大型包：

```
/root/
├── openpi/                      # OpenPI 代码库（提供 uv 环境和依赖）
└── openpi-inference-analyzer/   # 本工具（独立代码，共享环境）
```

**设计原则**：
- 不维护独立的 `uv.lock` 或虚拟环境
- 通过 `PYTHONPATH` 注入源码，使用 openpi 的 Python 环境运行
- `pyproject.toml` 中 `dependencies = []`，所有依赖由 openpi 提供

## 快速开始

### 方式一：使用 run.sh 脚本（推荐）

```bash
# 查看帮助
/root/openpi-inference-analyzer/run.sh

# 分析推理日志
/root/openpi-inference-analyzer/run.sh inference \
    --log_path /path/to/session_xxx \
    --output_dir ./validation_results

# Session-数据集对比（四组实验）
/root/openpi-inference-analyzer/run.sh compare \
    --session_path /path/to/session_xxx \
    --dataset_path /path/to/dataset \
    --checkpoint_dir /path/to/checkpoint

# 运行自定义脚本
/root/openpi-inference-analyzer/run.sh python examples/analyze_session.py
```

### 方式二：手动指定 PYTHONPATH

```bash
cd /root/openpi
PYTHONPATH=/root/openpi-inference-analyzer/src:$PYTHONPATH \
uv run python -m openpi_analyzer.cli inference --log_path /path/to/session

# 或直接运行模块
PYTHONPATH=/root/openpi-inference-analyzer/src:$PYTHONPATH \
uv run python -m openpi_analyzer.compare_session_dataset \
    --session_path /path/to/session \
    --dataset_path /path/to/dataset \
    --checkpoint_dir /path/to/checkpoint
```

## 实际运行示例

```bash
/root/openpi-inference-analyzer/run.sh compare \
    --session_path /root/astribot_raw_datasets/session_2026-02-04_03-03-11 \
    --dataset_path /root/astribot_raw_datasets/astribot_lerobot_v2.1 \
    --checkpoint_dir /root/astribot_raw_datasets/checkpoints/pi05_astribot_lora/astribot_lora_exp1/6000
```

**输出示例**：

```
======================================================================
Experiment Results Summary
======================================================================

Frames analyzed: 5
Chunk size: 50
Action dimension: 25

MSE per Experiment (vs Ground Truth):
  E1 Baseline (DS_State + DS_Img): 43.032976
  E2 Session  (Se_State + Se_Img): 111.549509
  E3 Image    (DS_State + Se_Img): 144.399934
  E4 State    (Se_State + DS_Img): 44.955392

Effect Analysis:
  Image Effect (E3 - E1): 101.366959
  State Effect (E4 - E1): 1.922417
  Dominant Factor: IMAGE
======================================================================
```

**结果解读**：
- 图像影响 (101.37) >> 状态影响 (1.92)
- 推理误差主要来自图像差异（场景/视角/光照），状态差异影响很小

## 项目结构

```
openpi-inference-analyzer/
├── run.sh                          # 便捷运行脚本
├── pyproject.toml                  # 项目元数据（无依赖声明）
├── README.md
├── src/
│   └── openpi_analyzer/
│       ├── __init__.py             # 包入口，导出公共 API
│       ├── cli.py                  # 命令行接口
│       ├── inference_validation.py # 推理日志分析器
│       ├── compare_session_dataset.py  # Session-数据集对比
│       ├── constants.py            # 机器人维度常量配置
│       └── utils/
│           ├── __init__.py
│           ├── visualization.py    # 绘图工具
│           └── statistics.py       # 统计分析工具
├── tests/
│   └── test_analyzer.py            # 单元测试
├── examples/
│   ├── analyze_session.py          # 推理分析示例
│   └── compare_experiments.py      # 对比实验示例
└── docs/
    └── usage.md                    # 详细使用指南
```

## Python API

### 推理日志分析

```python
from openpi_analyzer import InferenceLogAnalyzer

analyzer = InferenceLogAnalyzer(
    log_path="/path/to/session",
    output_dir="./results"
)

# 运行所有分析
results = analyzer.analyze_all()

# 生成可视化图表
analyzer.plot_all()

# 保存结果
analyzer.save_results()
```

### Session-数据集对比

```python
from openpi_analyzer import SessionDatasetComparator

comparator = SessionDatasetComparator(
    session_path="/path/to/session",
    dataset_path="/path/to/dataset",
    checkpoint_dir="/path/to/checkpoint",
    config_name="pi05_astribot_lora",
    device="cuda",
    output_dir="./results",
    num_frames=5
)

# 运行对比
stats = comparator.compare_and_plot()

# 查看结果
print(f"图像影响 MSE: {stats['effect_analysis']['image_effect_mse']}")
print(f"状态影响 MSE: {stats['effect_analysis']['state_effect_mse']}")
print(f"主导因素: {stats['effect_analysis']['dominant_factor']}")
```

## 四组实验设计

四组对比实验帮助系统化识别预测误差的来源：

```
                    数据集图像              Session图像
                ┌──────────────────┬──────────────────┐
 数据集状态     │  E1（基线）       │  E3（图像影响）   │
                ├──────────────────┼──────────────────┤
 Session状态    │  E4（状态影响）   │  E2（实际推理）   │
                └──────────────────┴──────────────────┘
```

**效果计算**：
- **图像影响** = E3 - E1（相同状态，不同图像 → 图像差异导致的误差）
- **状态影响** = E4 - E1（相同图像，不同状态 → 状态差异导致的误差）

**典型结果解读**：
| 场景 | 图像影响 | 状态影响 | 说明 |
|------|----------|----------|------|
| 图像主导 | 高 | 低 | 推理误差主要来自场景/视角/光照差异 |
| 状态主导 | 低 | 高 | 推理误差主要来自机器人状态差异 |
| 均衡 | 中 | 中 | 两者都有影响，需要同时优化 |

## 输出文件

### 推理日志分析输出

```
validation_results/
├── overview.png                # 所有关节时序总览
├── latency_analysis.png        # 推理延迟分布和统计
├── smoothness_analysis.png     # 动作抖动分析
├── tracking_analysis.png       # 状态-动作跟踪误差
├── analysis_summary.png        # 分析总结报告
├── group_*.png                 # 每组关节分析（arm_left, arm_right 等）
├── dimensions/
│   └── dim_*.png               # 每维度详细图表
├── sample_images.png           # 输入图像示例
├── analysis_results.json       # JSON 格式数值结果
└── raw_data.npz                # 原始 numpy 数据
```

### Session-数据集对比输出

```
comparison_results/
├── input_images_comparison.png     # Session vs 数据集输入图像对比
├── all_joints_overview_frame_*.png # 每帧的四组实验总览图
├── mse_comparison.png              # MSE 对比条形图
├── effect_analysis.png             # 图像 vs 状态影响分析
├── first_step_comparison.png       # 首步动作对比
├── input_images/
│   ├── session/                    # Session 输入图像
│   └── dataset/                    # 数据集输入图像
├── joint_trajectories/
│   └── frame_*/
│       └── joint_*.png             # 每帧每关节的详细轨迹对比
├── comparison_results.json         # 详细统计数据
└── raw_results.npz                 # 原始预测数组
```

## 命令行参数

### inference 命令

```bash
/root/openpi-inference-analyzer/run.sh inference [OPTIONS]
```

| 参数 | 描述 | 默认值 |
|------|------|--------|
| `--log_path` | Session 日志目录路径 | **必需** |
| `--output_dir` | 输出目录 | `./validation_results` |
| `--skip_images` | 跳过图像可视化 | `False` |

### compare 命令

```bash
/root/openpi-inference-analyzer/run.sh compare [OPTIONS]
```

| 参数 | 描述 | 默认值 |
|------|------|--------|
| `--session_path` | Session 日志目录路径 | **必需** |
| `--dataset_path` | 数据集路径（LeRobot 格式） | **必需** |
| `--checkpoint_dir` | OpenPI 模型 checkpoint 目录 | **必需** |
| `--config_name` | OpenPI 配置名称 | `pi05_astribot_lora` |
| `--device` | 推理设备 | `cuda`（自动检测） |
| `--output_dir` | 输出目录 | `./comparison_results` |
| `--num_frames` | 分析的帧数 | `5` |
| `--dataset_episode` | 数据集 episode ID | `0` |

**`--num_frames` 说明**：
- 从 Session 的推理帧中均匀采样 N 帧进行分析
- 推理帧是指 `is_inference_frame=True` 的帧（模型实际运行推理的帧）
- 更多帧 → 结果更准确，但分析更慢、生成更多图表

## 机器人配置

### Astribot S1 维度定义

默认支持 Astribot S1 机器人（25 维状态，22 维动作）：

| 组 | 关节数 | 索引 | 描述 |
|------|------|------|------|
| arm_left | 7 | 0-6 | 左臂 7 自由度 |
| arm_right | 7 | 7-13 | 右臂 7 自由度 |
| gripper | 2 | 14, 15 | 左右夹爪 |
| head | 2 | 16, 17 | 头部云台 |
| torso | 4 | 18-21 | 躯干 |
| chassis | 3 | 22-24 | 底盘（仅状态，action 不包含） |

### 相机配置

| 相机 | 分辨率 | 说明 |
|------|--------|------|
| head | 720×1280 | 头部相机 |
| torso | 720×1280 | 躯干相机 |
| wrist_left | 360×640 | 左腕相机 |
| wrist_right | 360×640 | 右腕相机 |

### 自定义维度

编辑 `src/openpi_analyzer/constants.py` 修改维度名称和分组：

```python
STATE_NAMES = [...]      # 状态维度名称
ACTION_NAMES_22 = [...]  # 动作维度名称
DIM_GROUPS = {...}       # 关节分组
CAMERA_NAMES = [...]     # 相机名称
```

## 依赖说明

本工具不独立管理依赖，所有依赖由 openpi 环境提供：

| 依赖 | 用途 |
|------|------|
| PyTorch | 张量操作、模型推理 |
| NumPy | 数值计算 |
| Matplotlib | 绑图可视化 |
| SciPy | 统计分析 |
| Pillow | 图像处理 |
| PyArrow | Parquet 数据读取 |
| OpenCV | 图像处理 |
| JAX/Flax | OpenPI 模型运行 |

## 运行测试

```bash
/root/openpi-inference-analyzer/run.sh python -m pytest \
    /root/openpi-inference-analyzer/tests/ -v
```

或手动：

```bash
cd /root/openpi
PYTHONPATH=/root/openpi-inference-analyzer/src:$PYTHONPATH \
uv run pytest /root/openpi-inference-analyzer/tests/ -v
```

## 常见问题

### Q: 为什么不独立管理依赖？

A: OpenPI 的依赖（PyTorch、JAX、CUDA 等）非常庞大，独立安装会：
- 浪费 10+ GB 磁盘空间
- 可能导致版本冲突
- 增加环境维护负担

复用 openpi 环境是最简洁的方案。

### Q: 如何在其他机器上使用？

A: 确保目标机器上有 openpi 环境，然后：
1. 克隆本仓库到任意位置
2. 修改 `run.sh` 中的 `OPENPI_DIR` 路径
3. 使用 `run.sh` 运行

### Q: Session 日志格式是什么？

A: Session 目录应包含：
- `metadata.json`: 会话元信息
- `inference_log.jsonl`: 每帧推理记录
- `images/`: 输入图像

### Q: 如何只分析部分关节？

A: 修改 `constants.py` 中的 `DIM_GROUPS`，或在分析后查看特定组的输出文件（如 `group_arm_left.png`）。

## 贡献

欢迎贡献！请随时提交 Pull Request。

## 许可证

MIT License

## 致谢

- [OpenPI](https://github.com/Physical-Intelligence/openpi) - Physical Intelligence 开源机器人学习框架
- [LeRobot](https://github.com/huggingface/lerobot) - HuggingFace 机器人学习框架
- [LeRobot Inference Analyzer](https://github.com/zz0320/lerobot-inference-analyzer) - 原始分析工具
- Astribot - 机器人硬件平台
