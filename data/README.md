# 动作导入与训练特征

人体动作在 Dex-Retarget 的独立环境中使用 `dex-frax` 转换。本项目导入机器人动作，并构建 Blink 训练特征。正式导入和全量探索各有独立入口。 [Dex-Retarget](https://github.com/luckylhf/Dex-Retarget)

31 轴导入和评测接受模型清单中登记的来源，校验来源模型哈希与关节顺序。 [模型清单](../assets/dex_evt/model.json#L247)

## 1. 选择转换结果

从单动作 `selection.json` 的 `selected_output`，或批次 `accepted.json` 的 `motions[].output`，定位实际求解阶段目录；相对路径以转换输出根目录为基准。

该阶段必须已完成、质量为 `accepted` 且无 flags，并包含：

```text
training.npz  motion.npz  run.json  identity.json  motion.json  quality.json
```

正式导入只接收上述已验收结果。已完成的 `review` 和 `accepted_with_notes` 可通过下文的全量探索入口导入。

## 2. 编写导入清单

新建 `data/import_sources.jsonl`，每行一个 JSON 对象：

```json
{"id":"walk_01","source":"/path/to/accepted_stage","actor":"subject1","sampling_group":"locomotion","dataset":"lafan1"}
```

| 字段 | 要求 |
|---|---|
| `id` | 唯一动作名，使用字母、数字、下划线或连字符 |
| `source` | 求解阶段目录；相对路径按清单所在目录解释 |
| `actor` | 非空来源人物标识 |
| `sampling_group` | `dance`、`locomotion`、`stationary_upper` 或 `dynamic` |
| `dataset` | 可选，来源数据集名称 |
| `anchor` | 可选布尔值，默认 `false`，用于分片中的锚点动作 |
| `evaluation_only` | 可选布尔值，默认 `false`；评测动作单独列清单，导入时将标记写进 NPZ，训练读取和建库都会拒绝此类记录 |

## 3. 导入和使用

在项目根目录执行，输出目录须尚不存在：

```bash
uv run dex-mimic data import \
  --manifest data/import_sources.jsonl --out data/imported/walk_v1
```

导入器核对验收回执、转换指纹、文件哈希、模型、31 关节顺序、50 Hz、四元数约定及帧数，并逐元素比较两份 NPZ 的根位置、关节和旋转。训练用途且已匹配本包模型及顺序的 `training.npz` 原样复制。使用上游 Dex-Retarget 31 轴导出时，按关节名重排并记录原始 NPZ、源模型和输出文件的哈希。保留帧数、采样率、根部轨迹和各轴数值。

| 输出 | 内容 |
|---|---|
| `motions/<id>.npz` | 按本包关节顺序规范化的动作。直接训练目录中的每条记录都必须有训练资格 |
| `evidence/<id>/` | 四份 JSON 回执 |
| `records/`、`catalog.json` | 来源、文件哈希、质量标签和清单元数据 |

导入失败时目录保持 `status=importing`，不能建库；修正来源后换新目录重试。在导入输出路径使用副本和回执即可建库，转换机上的原目录可以独立归档。

构建器在训练前读取已导入的动作，生成缓存和哈希回执。以全库固定参考方式训练时，先构建 `compact.pt`。

```bash
uv run dex-mimic data compact \
  --records data/imported/walk_v1/records --out data/dex31/training --device cpu
```

固定缓存在整个库内按时间区间均匀采样。有界分片按动作分组、演员和锚点分配采样权重。分片训练使用关闭 CUDA 图和探测的配置。

```bash
uv run dex-mimic data build \
  --records data/imported/walk_v1/records --out data/releases/walk_v1 --device cpu

uv run dex-mimic train \
  --config configs/dex_blink_safe.json --data-release data/releases/walk_v1 \
  --num_envs 4096 --log_dir runs/walk_v1 --stop-file runs/walk_v1/STOP
```

构建前会再次核对导入副本与回执。固定全库缓存通过 `--compact-reference` 载入。GPU 训练默认把 `q`、`qd` 两表放在显存中（`--reference-storage cuda`）。显存紧张时可加 `--reference-storage host`，以 FP32 锁页主机内存供 CUDA 只读索引。两种存储方式共享同一缓存身份和完整训练断点。`data compact` 和 `data build` 各自使用独立输出目录。

转换端负责运动学验收；导入后通过策略评测检查动态跟踪与平衡。

### 评测留出清单

导入训练动作、构建缓存和训练读取时会按已知来源哈希排除留出动作。默认读取本地 `data/evaluation/dex31_v1/manifest.json`。使用自定义评测集或在另一台机器建库时，可用 `DEX_EVALUATION_MANIFEST=/path/to/manifest.json` 指定 `bundle eval-motion` 生成的清单。默认清单和指定清单同时存在时，两份都生效。

缺少清单时训练数据入口报错。仅跑训练内回归或明确没有留出集的实验时，可在无清单的环境显式设置 `DEX_ALLOW_NO_EVALUATION_MANIFEST=1`。此设置保留 `evaluation_only` 标记的检查。留出同一源动作的其他重定向版本时，应在数据清单中按共同来源排除，哈希检查覆盖留出清单实际记录的身份。

## 4. 31 轴全量探索

入口按 JSONL 清单逐条导入。清单排除评测动作的全部重定向版本。每条 `source` 指向完整的求解阶段目录，包含 `motion.npz` 和四份回执 `run.json`、`identity.json`、`motion.json`、`quality.json`。支持 `accepted`、`accepted_with_notes` 和 `review`。缺失文件、未完成输出、模型或哈希不匹配会报告错误。

```bash
uv run dex-mimic data import-exploratory \
  --manifest data/exploratory_sources.jsonl --out data/dex31/exploratory/imported
uv run dex-mimic data compact \
  --records data/dex31/exploratory/imported/records --out data/dex31/exploratory/compact --device cpu
```

有回执声明的 `training.npz` 时，先核对它和 `motion.npz` 的轨迹，再采用已有导出。回执只声明 `motion.npz` 时，本包归档原始哈希，将骨盆四元数从 XYZW 换成 WXYZ，并按关节名映射到本包 31 列，生成可训练副本。保留 50 Hz 原始帧和轨迹，不重新求解或修改原数据。

探索目录的清单记录 `training_policy=exploratory`，保留每条动作的原始质量标签、flags 和来源。使用 `data compact` 或 `data build` 构建缓存，训练时分别通过 `--compact-reference` 或 `--data-release` 载入。训练构建器拒绝评测专用动作。动作跟踪效果由训练和评测验证。

## 5. Dex 29 轴参考导入

探索清单可通过 `"source_kind": "legacy29"` 接收 Dex 29 轴训练 NPZ。NPZ 的同级目录须包含 `manifest.json`，`evidence/<动作名>/` 须包含原始回执。

```json
{"id":"walk1_subject5","source":"/path/to/selected_31axis/walk1_subject5/frax","actor":"subject5","sampling_group":"locomotion","dataset":"lafan1"}
{"id":"fight1_subject5","source":"/path/to/motions_all77_exploratory/fight1_subject5.npz","source_kind":"legacy29","actor":"subject5","sampling_group":"dynamic","dataset":"lafan1"}
```

```bash
uv run dex-mimic data import-exploratory --allow-legacy29 \
  --manifest data/lafan77_mixed.jsonl --out data/dex31/lafan77_mixed/imported

uv run dex-mimic data compact \
  --records data/dex31/lafan77_mixed/imported/records \
  --out data/dex31/lafan77_mixed/compact --device cpu
```

每个原始动作选一份结果，优先选原生 31 轴结果。混合入口按原始输入哈希拒绝重复。导入校验回执、文件哈希、模型、关节顺序、50 Hz 和根部 WXYZ 四元数。转换保留原始质量标签、骨盆轨迹和 29 轴数据，按关节名插入头部 yaw、pitch 的 `0 rad` 参考。训练特征和仿真接触使用 31 轴模型。

`catalog.json`、固定缓存回执和分片清单报告两类来源的条数及帧数。分片使用第 3 节的 `data build`。补零参考提供头部零位跟踪目标，原生 31 轴参考可提供主动转头和抬头目标。仿真回放用于核对脚底胶囊的触地表现。
