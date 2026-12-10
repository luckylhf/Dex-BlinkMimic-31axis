# 跳跃评测

默认三动作评测和独立 MuJoCo 回放均使用 `jump_tracking_v2`。自定义评测套件可通过 `evaluation_profile` 选择规则。

| 指标 | `jump_tracking_v2` 判据 |
|---|---|
| 骨盆高度 | 回放与参考的高度差绝对值超过 `0.25 m` 时，记录跟踪超差并继续回放 |
| 骨盆倾斜 | 回放与参考的旋转矩阵 `Rzz` 分量差绝对值超过 `0.8` 时，记录跟踪超差并终止回放 |
| 头部跟踪 | 31 轴评测要求 yaw、pitch 各自的角度 RMSE ≤ `0.20 rad` 且角速度 RMSE ≤ `2.0 rad/s` |

回放从参考首帧初始化，全程无外部支撑或中途重置。物理状态出现无穷大或 NaN 时，回放报错。

- `completed` 记录是否播放到参考末尾。`tracking_criteria_passed` 要求全程无身体跟踪超差，同时通过适用的头部跟踪验收。
- `outcome` 区分完成、完成但跟踪超差、倾斜终止及步数上限。选择 `strict_v1` 时，骨盆高度超差也会终止并单独分类。
- `failed` 记录是否触发协议终止。`physical_fall_detected` 为 `null`，表示评测仅检查跟踪指标。
- JSON 报告记录高度超差帧数、累计时间、最大高度误差和终止原因。视频叠加骨盆高度偏差。

评测判据、回放和训练终止入口分别见 [criteria.py](../src/dex_mimic/evaluation/criteria.py)、[native_mujoco.py](../src/dex_mimic/deployment/native_mujoco.py) 和 [mdp.py](../src/blinkmimic/mdp.py)。评测命令见 [导出与评测](../README.md#导出与评测)。

在项目根目录运行评测规则回归检查。

```bash
uv run python -m unittest discover -s tests -p test_evaluation_criteria.py -v
```
