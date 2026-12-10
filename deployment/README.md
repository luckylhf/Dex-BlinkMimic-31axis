# 31 轴部署与运行

以下命令在本项目根目录执行，使用 `.venv` 环境。路径按实际部署目录调整。

| 内容 | 入口 |
|---|---|
| 导入机器人动作 | [数据导入](../data/README.md) |
| 31 轴三动作参考与评测命令 | [导出与评测](../README.md#导出与评测) |
| 回放终止条件和跟踪指标 | [跳跃评测](JUMP_EVALUATION.md) |
| Loong 控制参数、训练扰动和标称工况 | [工程设计](../DESIGN.md#loong-仿真参数与随机化) |

## 控制合同

部署包包含 `policy.onnx`、`model.mjb` 和 `contract.json`。Loong ONNX 接收观测历史与动态参考目标，输出裁后目标角对应的归一化动作。原生 MuJoCo 和隔离 ROS2 仿真回放共用目标角计算，按合同顺序发送关节位置目标。标称回放采用 checkpoint 所属配置的 Kp/Kd、armature、被动关节参数和接触设置。

## ROS 电机编号

隔离 ROS 回放使用 `bodyctrl_msgs` 的电机编号。头部偏航 `head_yaw_joint` 为 `MOTOR_HEAD_1`（ID 1），俯仰 `head_pitch_joint` 为 `MOTOR_HEAD_2`（ID 2）。两轴在参考 NPZ 的关节列和 ONNX 动作输出中分别排第 16、17 位，收发按关节名映射。闭环回放在独立的 ROS 域内由本地进程执行。

ROS 回放报告和评测历史以 `ros_motor_ids` 记录电机映射。评测历史目录只接收合同、参考动作和评测条件匹配的结果。

## 运行目录与状态

训练启动时由 `--log_dir` 指定运行目录。参数写入 `args.json`，训练指标写入 `train_log.csv`。

```bash
run_dir=/path/to/run
tail -f "$run_dir/train_log.csv"
```

### 停止与续训时限

训练启动时传入 `--stop-file "$run_dir/STOP"`。创建该文件后，训练在迭代边界保存并退出。

```bash
touch "$run_dir/STOP"
```

使用 `--resume` 时，`--max_hours` 以 checkpoint 的 `wall_time` 加本次训练用时计算累计上限，单位为小时。已训练 42 分钟且要续训 30 分钟时，传 `--max_hours 1.2`。`--iterations` 也是累计目标。从 54,000 轮断点再训 1,000 轮时传 `--iterations 55000`。目标轮次小于或等于断点轮次时，训练入口会在初始化仿真和写入运行目录前报错。

31 轴的显存和耗时以实际短测记录为准。

## 31 轴辅助工具

| 脚本 | 用途 |
|---|---|
| `check_recipe_environment.py` | GPU 环境、镜像和脚底碰撞检查。只传 `--report` 检查模型，另传 `--dataset` 指向 `data compact` 的输出目录可检查训练缓存与环境。 |
| `run_recipe_smoke.py` | 使用已构建的 31 轴 `compact.pt` 启动 GPU 短训练并试读保存的 checkpoint。 |
| `monitor_training_resources.py` | 在 Linux/NVIDIA 环境记录指定训练进程的内存和显卡用量。 |
| `render_reference_policy_pair.py` | 用评测轨迹渲染参考与策略双栏视频。 |
