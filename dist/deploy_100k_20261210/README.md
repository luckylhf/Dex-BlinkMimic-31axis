# Dex-BlinkMimic 31 轴 · 100K 部署包

2026-12-06 收敛的 31 轴策略，100,000 轮 EMA 导出，含三个留出评测动作，拿到即可回放与评测。

## 快速开始（拿到即可执行）

### 0. 前提

| 项目 | 要求 |
|---|---|
| 代码仓库 | `https://github.com/luckylhf/Dex-BlinkMimic-31axis`（PUBLIC） |
| 大文件 | `bundle/model.mjb`（271M）以 **Git LFS** 存储，**clone 前先安装 git-lfs** 并执行 `git lfs install`，否则该文件只是指针 |
| Python | 3.10 – 3.12，已安装 [uv](https://docs.astral.sh/uv/) |
| 硬件 | **回放与评测只需 CPU**；训练需 Linux + NVIDIA GPU（本包不含训练数据与训练依赖） |
| 系统 | Linux / macOS；无显示器时见文末「无头环境」 |

### 1. 获取代码与基础依赖

```bash
git clone https://github.com/luckylhf/Dex-BlinkMimic-31axis.git
cd Dex-BlinkMimic-31axis
uv sync --locked            # 基础依赖：numpy / mujoco / onnxruntime
uv run dex-mimic check      # 自检模型、网格、关节顺序，正常时退出码为 0
```

### 2. 放置本交付包并校验

把整个 `deploy_100k_20261210/` 目录放到仓库根下的 `dist/`（`dist/` 已被 .gitignore 忽略，不会污染 Git）：

```bash
mkdir -p dist
mv deploy_100k_20261210 dist/
cd dist/deploy_100k_20261210
shasum -a 256 -c SHA256SUMS      # macOS
sha256sum -c SHA256SUMS          # Linux
cd ../..
```

15 个文件全部 `OK` 才继续。

### 3. 回放（CPU）

```bash
uv run dex-mimic play \
  --bundle dist/deploy_100k_20261210/bundle \
  --reference dist/deploy_100k_20261210/evaluation/references/gbtc.npz \
  --out runs/deploy_check/gbtc.json
```

输出 JSON 含完成时长、终止原因与跟踪指标；终端会打印过程状态。

### 4. 换动作

只替换 `--reference` 的文件名即可，三个参考特征随包提供：

| 动作 | 参考文件 | 帧数 | 时长 |
|---|---|---|---:|
| gbtc | `evaluation/references/gbtc.npz` | 699 | 14.0 s |
| dance_boy | `evaluation/references/dance_boy.npz` | 3,741 | 74.8 s |
| dance_girl | `evaluation/references/dance_girl.npz` | 12,079 | 241.6 s |

### 5. 三动作评测

```bash
uv run dex-mimic evaluate \
  --checkpoint dist/deploy_100k_20261210/checkpoints/ckpt_100000.pt \
  --suite dist/deploy_100k_20261210/evaluation/suite.json \
  --out runs/deploy_check/eval \
  --history runs/deploy_check/history \
  --actor ema
```

`--out` 与 `--history` 必须指向**尚不存在**的目录。结果按 `jump_tracking_v2` 协议分别记录播放完成与跟踪质量。

### 6. ROS 2 回放（可选）

仓库根目录执行，命令见 `deployment/README.md`；ROS 环境使用独立 Python（Humble 为 3.10），不安装训练依赖。

## 来源

| 项目 | 内容 |
|---|---|
| 训练归档 | `runs/loong-data3-0-100k-flat-20261206/final_100000` |
| 迭代 | 100,000 |
| 策略 | EMA（`actor: ema`） |
| MuJoCo | 3.11.0 |
| 训练工程 | dex-blinkmimic-v1，观测契约 `dex-refine-proprio-v1` |
| 特征契约 | `dex-instanttrack-goal-v1-50hz-wxyz-row6d` |

关键哈希（与 `bundle/contract.json` 一致）：

| 对象 | SHA-256 |
|---|---|
| checkpoint `ckpt_100000.pt` | `4c675cb756c40ea0d7a0213cc37113a424d14b5608fb505c4455e0918655b8d9` |
| 策略 `policy.onnx` | `bffebc5b9054d9c9006f678abdaa60e7eb86f745053dbd8e0f0ea55a73edc2e4` |
| 编译模型 `model.mjb` | `34851f9aea4149ec4c3cd362278e8492107a83d8f9e1f902d5af276114b3ddfb` |

## 文件清单

| 文件 | 大小 | 用途 |
|---|---:|---|
| `bundle/policy.onnx` | 36M | 部署策略（ONNX，含动态参考输入） |
| `bundle/model.mjb` | 271M | 配套 MuJoCo 编译模型 |
| `bundle/contract.json` | 7.9K | 控制合同：观测布局、31 轴关节顺序、控制参数、哈希 |
| `bundle/export_check.json` | 341B | 导出时的一致性自检结果 |
| `bundle/robot_assets/` | 25K | 机器人资产变更说明与许可证 |
| `checkpoints/ckpt_100000.pt` | 81M | 策略权重（复导出/复核用，非部署必需） |
| `evaluation/` | 26M | 3 个留出评测动作：motions、references、suite.json、manifest.json |
| `SHA256SUMS` | — | 全部文件的校验清单 |

未包含：`full_100000.pt`（完整训练状态，仅续训用）、训练/评测数据与过程记录。

## 无头环境

无显示器（服务器、容器）时，MuJoCo 需要离屏渲染：

```bash
export MUJOCO_GL=egl          # Linux，需驱动支持 EGL
# 或 export MUJOCO_GL=osmesa  # 使用软件渲染
```

回放本身不渲染画面时通常无需设置；若报 GL 相关错误再启用。

## 许可与限制

- 机器人资产许可见 `bundle/robot_assets/LICENSE`；策略与模型的使用范围见仓库 `THIRD_PARTY_NOTICES.md`、`LICENSE`
- 该策略使用 BONES-SEED / LAFAN1 数据训练；底层数据集的商用范围以各自许可为准，需自行向发布方确认
- 评测动作为视频转换得到的自有动作，不含上述数据集片段
- 结果为 MuJoCo 仿真验证；真机部署前需按实机标定核对关节限位、Kp/Kd 与接触参数
