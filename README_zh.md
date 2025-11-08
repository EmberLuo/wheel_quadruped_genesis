# wheel_quadruped_genesis

[English Documentation](README.md)

## 概述

本仓库包含一个轮式四足机器人运动仿真器和强化学习框架，基于 [wheel_legged_genesis](https://github.com/Albusgive/wheel_legged_genesis) 项目开发。它扩展了原始工作以支持 Unitree 轮式四足机器人（B2W 和 GO2W），使用 [Genesis 仿真器](https://github.com/Genesis-Embodied-AI/Genesis)和自定义强化学习工具包。该项目的目标是在仿真环境中训练和评估轮式四足机器人的运动策略，并提供在真实机器人上部署或导出训练策略到 ONNX 格式进行推理所需的资源和脚本。

> ⚠️ **注意**：本项目仅供个人学习用途。代码可能不够严谨，谨慎使用。

## 功能特性

- **仿真环境**：基于 Genesis 物理引擎构建的自定义 [WheelLeggedEnv](./locomotion/wheel_legged_env.py#L12-L784) 环境（在 [locomotion/wheel_legged_env.py](./locomotion/wheel_legged_env.py) 中），定义了机器人动力学、接触处理、观测和奖励函数以及 RL 算法接口
  - **三层奖励系统**：实现了任务(task)、风格(style)、安全(safety)和能耗(energy)四层奖励结构
  - **越障门控机制**：通过门控g∈[0,1]平滑切换"滚行 vs 踏步"子项，适应不同地形需求
  - **课程学习联动**：奖励权重随学习进度动态调整，确保训练效果
- **机器人模型**：位于 `assets/b2w_description` 和 `assets/go2w_description` 目录下的 Unitree B2W 和 GO2W 轮式四足机器人 URDF/Xacro 描述文件
- **强化学习**：使用 [rsl_rl](https://github.com/leggedrobotics/rsl_rl) 库实现的 PPO/在线策略训练流水线，在 [locomotion/wheel_legged_train.py](./locomotion/wheel_legged_train.py) 中具有可调节的超参数，并支持多个并行环境以实现快速训练
- **评估与部署**：
  - 策略评估脚本 ([locomotion/wheel_legged_eval.py](./locomotion/wheel_legged_eval.py))
  - 环境测试 ([model_test.py](./locomotion/model_test.py))
  - ONNX 导出功能 ([onnx/pt2onnx.py](./onnx/pt2onnx.py)) 用于部署
- **可视化与调试**：
  - 在 `logs/` 中记录 TensorBoard 日志以监控训练进度
  - 通过 [utils/gamepad.py](./utils/gamepad.py) 支持游戏手柄/键盘控制
- **调试支持**：在 `调试寄路/` 目录中的调试日志和调优笔记（中文），记录了修改 URDF 和环境时的常见问题和解决方案（例如，处理固定关节折叠和观测维度不匹配）
- **游戏手柄遥控**：游戏手柄远程控制支持 (`rsl_rl/utils/gamepad.py`)
- **训练模型**：预训练模型和训练日志可在 `logs/` 中获取
- **ONNX 导出**：将训练策略转换为 ONNX 格式的脚本 ([onnx/pt2onnx.py](./onnx/pt2onnx.py))

## 目录结构

```text
wheel_quadruped_genesis/
├── assets/                 # B2W & GO2W 的 URDF, xacro 和网格资源
├── locomotion/             # 训练和仿真脚本
├── onnx/                   # 将 JIT 模型转换为 ONNX 的脚本
├── rsl_rl/                 # rsl_rl RL 框架的本地副本
├── 调试寄路/               # 调试日志和故障排除笔记（中文）
├── logs/                   # 训练运行的 TensorBoard 日志
```

## 环境设置

有关详细的安装说明，请参阅 [INSTALL.md](INSTALL.md)。该文档包含：

- 环境配置步骤
- 依赖项安装指南
- 常见问题解答

## 训练

入口脚本 [`locomotion/wheel_legged_train.py`](locomotion/wheel_legged_train.py) 现已委托给
[`locomotion/training/`](locomotion/training) 目录下的分层训练架构，将命令行解析、配置处理、环境构建
和学习器编排分离到独立模块中，便于脚本化或复用。

使用默认配置启动一次训练：

```bash
python locomotion/wheel_legged_train.py --config locomotion/config/wheel_legged.yaml --no-viewer
```

常用参数：

- `--exp_name`：实验名称，用于创建 `logs/<exp_name>/`
- `--log_dir`：自定义日志与模型的输出目录
- `--config-override`：使用点分键值覆盖配置（例：`--config-override train.runner.max_iterations=2000`）
- `--keep-existing-logs`：保留已存在的日志目录，不在运行前清空
- `--num_envs`、`--device`、`--num_view`、`--[no-]viewer`：控制并行环境数与可视化选项

训练过程中会在日志目录保存配置快照 `cfgs.pkl`，便于评估或部署阶段复现环境。覆盖参数按 YAML
语法解析，因而可以从命令行注入列表、字典、布尔值或数字等复杂结构。

### 分层训练流水线

- [`training/cli.py`](locomotion/training/cli.py)：封装默认参数的命令行解析器
- [`training/configuration.py`](locomotion/training/configuration.py)：加载 YAML、应用覆盖并
  打包为 `ConfigBundle`
- [`training/env_factory.py`](locomotion/training/env_factory.py)：根据配置包生成 `WheelLeggedEnv`
- [`training/workflow.py`](locomotion/training/workflow.py)：负责日志目录准备、训练器创建、训练执行与关闭

仍可使用 TensorBoard 监控训练：

```bash
tensorboard --logdir logs/
```

## 评估

使用 [`locomotion/wheel_legged_eval.py`](locomotion/wheel_legged_eval.py) 读取保存的配置快照并回放策略：

```bash
python locomotion/wheel_legged_eval.py --exp_name wheel-quadruped-walking --ckpt 8300
```

该脚本通过新的工厂类实例化环境、恢复 PPO 训练器，并导出 TorchScript 策略 (`policy.pt`) 以供部署测试。`locomotion/model_test.py` 仍可用于不加载策略的快速验证。

## 游戏手柄控制

您可以使用键盘/游戏手柄在仿真中控制机器人：

```bash
python rsl_rl/utils/gamepad_test.py
```

## 导出到 ONNX

将训练策略（JIT 格式）导出到 ONNX：

```bash
python onnx/pt2onnx.py
```

这将生成可用于实时推理引擎的 `policy.onnx`。

## 已知问题

- Genesis 中的 URDF/Xacro 解析可能导致关节折叠或自由度不匹配；参见 `调试寄路/记录1.md`
- 一些 `.pyc`、`build/` 和 `CMakeFiles/` 文件夹应在生产环境中清理

## 致谢

本仓库改编自：

- [wheel_legged_genesis](https://github.com/Albusgive/wheel_legged_genesis)
- [Genesis](https://github.com/eric-he98/genesis)
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl)

URDF 模型基于：

- Unitree B2/GO2 规格（B2W & GO2W）

## 许可证

MIT 许可证（如上游项目未另行规定）
