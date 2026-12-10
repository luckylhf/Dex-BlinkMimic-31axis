# Dex-BlinkMimic-31axis

Dex 31 轴全身动作跟踪，支持导入机器人参考动作、训练策略、导出 ONNX 和 MuJoCo / ROS2 仿真回放。

## V2.0.0 Loong

**Loong 是新训练的默认 31 轴配置。** 本版统一训练、标称评估和导出的关节控制参数，并为 Dex 加入分阶段动力学随机化。训练核心基于 BlinkMimic `d264658`，使用 SuperMimic 的可微世界模型与想象轨迹反传。

| 主要变化 | V2.0.0 的行为 |
|---|---|
| 机器配置 | `v_fulltuning_Loong` 集中配置 Kp/Kd、动作零点、armature、被动摩擦和接触。逐轴动作尺度为 `0.5 × 模型力矩上限 / 标称 Kp`。 |
| 动作执行 | 训练、想象轨迹和 ONNX 按同一目标角限位规则执行。世界模型和动作历史使用裁后目标反算的动作，平滑惩罚使用延迟前的裁后目标角变化。 |
| 双轴头部跟踪 | 偏航和俯仰位于第 16、17 轴，各用 Kp/Kd **25 / 1**、armature **0.002 kg·m²**。14 个主跟踪刚体各权重 **1**，两个头部刚体各 **0.25**。 |
| 接触与随机化 | 每脚 **7 根胶囊**。训练课程逐步放宽 PD、关节被动力、质量与惯量、脚底接触时间常数、推扰和目标延迟。世界模型与 critic 的 **130 维**课程输入按物理区间直接缩放。 |
| 导出与基线兼容 | 部署包包含动态参考 ONNX、标称 MuJoCo 模型和控制合同。续训、评测和导出按 checkpoint 解析机器配置，无 case 的 Dex 断点使用 `v_baseline_54k`。 |

标准配方保留原版 BlinkMimic 的 Muon、参考残差、EMA、结构化世界模型和 **50 Hz** 策略。Loong 的部署条件探测每次同步评估最多 **2048** 个参考区段，按区段轮转。逐项参数与生效条件见[工程设计](DESIGN.md)，逐轴数据见[三方差异表](docs/2026-12-05-dex31-loong-comparison.md)。

训练、ONNX 和仿真使用[模型清单](assets/dex_evt/model.json)的关节顺序。原生 31 轴参考包含头部轨迹，兼容 29 轴参考使用头部零位。 [模型说明](assets/dex_evt/CHANGES.md)

人体 BVH / SMPL-X 先在 [Dex-Retarget](https://github.com/luckylhf/Dex-Retarget) 转换并验收，本项目读取其机器人动作导出。

## 文档导航

| 要做什么 | 文档 |
|---|---|
| 导入新动作、构建训练特征 | [数据导入](data/README.md) |
| 核对训练算法、机器参数及生效条件 | [工程设计](DESIGN.md) |
| 对照国创 50K、基线54K 和 Loong 的逐轴参数 | [三方差异表](docs/2026-12-05-dex31-loong-comparison.md) |
| 导出、回放及评测 | [部署说明](deployment/README.md) |

## 安装与训练

训练使用 Linux / NVIDIA GPU 环境。以下命令在 Git 检出的项目根目录执行。

```bash
uv sync --locked --extra train
uv run dex-mimic check
```

运行路径默认取当前目录。从其他目录调用时，可用 `DEX_MIMIC_ROOT` 指向项目目录，用 `DEX_ASSETS` 指向模型资产。wheel 自带 31 轴模型和网格。`dex-mimic check` 检查模型载入、网格和关节顺序，模型检查失败时返回非零退出码。它同时列出训练和 ROS 依赖的安装状态。

在仓库根目录用 `uv run --locked --group test pytest` 运行测试。Linux 训练环境可加 `--extra train` 覆盖依赖训练栈的用例。pytest 会统计当前环境跳过的用例。

| 配置 | 用途 | 主要设置 |
|---|---|---|
| [`dex_blink_recipe.json`](configs/dex_blink_recipe.json) | 固定参考缓存 | 4096 环境，Muon（WM、actor），镜像比例 0.5，接触奖励系数 0.25，CUDA 图，EMA 部署条件探测 |
| [`dex_blink_safe.json`](configs/dex_blink_safe.json) | 固定缓存或分片 | 8192 环境，Adam，根部位置反馈和额外根部奖励。镜像、接触奖励、CUDA 图及部署条件探测关闭 |

两份短配方默认训练 **3500 轮**。此时 Loong 的 armature、足地摩擦、编码器零偏和质心随机化生效，脚底接触时间常数为标称 **10 ms**。PD、关节摩擦、质量与惯量、脚底接触时间常数的范围在 **6000–14000** 轮放宽，推扰和目标延迟在 **12000–20000** 轮放宽。脚底时间常数满幅为 **10–15 ms**，双脚共用每个环境的样本。训练上限由 `--iterations` 指定。

逐轴参数与随机化区间见 [robot_cases.json](src/blinkmimic/dex/robot_cases.json)。串联踝仿真关节的驱动力矩上限为 **55 N·m/轴**。

可用 `--robot-case v_baseline_54k` 或训练配置键 `"robot-case"` 选用基线54K。续训、评测和导出按 checkpoint 选 case，并核对其中的参数指纹。未记录 case 的 Dex checkpoint 使用基线54K。

先准备[评测留出清单](data/README.md#评测留出清单)，再从通过验收的 31 轴动作构建 `compact.pt` 并启动训练。每轮训练使用独立输出目录。续训要求 checkpoint 的模型哈希、关节顺序、参考模式和参考身份匹配。当前 Loong 的世界模型和 critic 使用 196 维仿真上下文，旧 195 维 Loong checkpoint 无法直接续训。

训练产物保存在本地 `runs/`。目录名可记录起训日期、主题与归档轮次。整轮归档填写末次保存的轮次，单个策略包归档填写源断点轮次。

```bash
uv run dex-mimic train \
  --config configs/dex_blink_recipe.json \
  --compact-reference /path/to/dex31/compact.pt \
  --log_dir runs/dex31_full \
  --stop-file runs/dex31_full/STOP
```

分片模式的配置与命令见[数据导入](data/README.md#3-导入和使用)。31 轴评测数据、训练动作、训练缓存和 checkpoint 在本地准备。29 轴动作可通过[探索兼容入口](data/README.md#5-dex-29-轴参考导入)生成头部零位参考。

请求保存并停止时，创建本轮 `--stop-file` 指定的文件。续训的 `--max_hours` 是含 checkpoint 已有时间的累计上限，示例见[部署说明](deployment/README.md#停止与续训时限)。

## 导出与评测

导出 EMA 策略（导出 Live 策略时加 `--actor live`）：

```bash
uv run dex-mimic bundle export \
  --checkpoint /path/to/last.pt --out runs/new_bundle
```

策略输入为 `obs_history` 和 `goal`。Loong ONNX 输出按目标角限位后反算的归一化动作。导出目录包含 ONNX、标称工况的 MuJoCo 模型、控制合同和资产许可。普通回放参考用 `dex-mimic bundle motion` 准备。

31 轴评测默认读取本地 `data/evaluation/dex31_v1/suite.json`。首次构建套件时提供一条或多条已转换的机器人动作。构建器接受 Dex-Retarget 的 `motion.npz` 和 `training.npz`，评测参考和套件保存在本地。

```bash
uv run dex-mimic bundle eval-motion \
  --motion gbtc /path/to/gbtc.npz \
  --motion dance_boy /path/to/dance_boy.npz \
  --motion dance_girl /path/to/dance_girl.npz \
  --out data/evaluation/dex31_v1
```

已有默认套件时可直接评测。使用其他套件时加 `--suite /path/to/suite.json`。构建套件和运行评测的 `--out` 都须指向尚不存在的目录。

```bash
uv run dex-mimic evaluate --checkpoint /path/to/dex31/last.pt \
  --out evaluations/dex31_three_tests --history evaluations/dex31_history
```

`motions/` 保存按 31 轴模型关节顺序整理的 50 Hz 动作。`references/` 保存从它生成的评测输入，包括刚体状态及策略 `goal`。套件保留原始 50 Hz 帧序列，随附清单记录源文件哈希。构建新训练数据时，按专用留出清单排除这些评测动作。历史 Data3 的 GBTC、Dance Boy 和 Dance Girl 用于训练内回归，已训练 checkpoint 的训练成员身份以当轮数据清单为准。 [留出清单配置](data/README.md#评测留出清单)

31 轴跟踪验收要求头部 yaw、pitch 各自满足角度 RMSE ≤ 0.20 rad（约 11.5°）和角速度 RMSE ≤ 2.0 rad/s，并满足既有身体跟踪条件。报告单独记录是否播放到结尾。最佳策略优先比较播放完成状态，未完成时优先比较明显的存活时长差，其次比较整体验收、头部验收、头部最差归一化误差及身体和根部误差。

评测历史按参考身份、物理模型、控制参数、终止协议和传输方式区分。

ROS Humble 运行环境支持 Python 3.10。已有 ROS 环境按基础依赖安装，训练依赖单独管理，并保留该环境已验证的 MuJoCo 版本。

## 来源与许可

见 [第三方来源与许可](THIRD_PARTY_NOTICES.md) 和 [LICENSE](LICENSE)。

历史 29 轴实验的训练使用了 BONES-SEED。采用该数据训练的模型沿用以下署名。

Training data includes Motion Data by Bones Studio. Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement. [Bones Studio](https://bones.studio/) · [BONES-SEED license](https://bones.studio/info/seed-license)

LAFAN1 由 Ubisoft La Forge 提供，使用和分发遵循其 [CC BY-NC-ND 4.0 许可](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/license.txt)。

机器人资产的版本见[模型清单](assets/dex_evt/model.json)。已归档的源码快照见 [source_hashes.json](source_hashes.json) 和 [source_hashes_current_20261107.json](source_hashes_current_20261107.json)。
