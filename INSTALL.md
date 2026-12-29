# Go2W 安装与复现

在项目根目录运行。当前安装配置使用 Python 3.12、Genesis 1.7.0、Quadrants 1.6.0、MuJoCo 4.2.0、PyTorch 2.8.0 和 CUDA 12.8。GPU 训练需要兼容的 NVIDIA 驱动。已有环境直接激活，另建环境可用 bash scripts/setup.sh go2w_new。安装脚本使用 environment.yml 和项目内的 RSL-RL 1.0.2，避免同时安装同名模块 rsl-rl-lib。

~~~bash
conda activate wheel_quadruped_genesis
python -m pip check
python locomotion/model_test.py
~~~

## 更新已有环境

在仓库根目录激活 Python 3.12 环境后，执行以下命令刷新两个本地包。项目使用仓库内修改过的 RSL-RL，安装时请同时指定两个目录。

~~~bash
python -m pip install -e ./rsl_rl -e .
python -m pip check
python -m locomotion.wheel_legged_train --help
~~~

依赖版本由 requirements.txt 提供。安装后可从其他目录使用 python -m locomotion.wheel_legged_eval，原有文件路径启动方式也可继续使用。可编辑安装默认将日志写入仓库的 logs，普通 wheel 安装默认使用当前目录的 logs。

新训练先读取 locomotion/config/wheel_legged.yaml 或 --config 指定的文件，再应用 --config-override，最后应用显式传入的 --exp_name 和 --max_iterations。覆盖值按 YAML 类型解析。完整续训沿用原快照。

## 从头训练

默认 go2w_main 参考 [DreamWaQ Go2W 社区实现](https://github.com/ShengqianChen/DreamWaQ_Go2W)。一个 Actor 根据五帧历史、当前本体观测和三轴运动指令控制 12 个腿关节与 4 个轮子。训练时使用真实速度、接触力和地形扫描辅助学习。新网络请从头训练。

~~~bash
export OMP_NUM_THREADS=4
python locomotion/wheel_legged_train.py --no-viewer -B 1024 --max_iterations 20000 --log_dir logs/go2w_main
tensorboard --logdir logs/go2w_main
~~~

已有非空目录会自动加时间戳。评估和续训请使用实际输出目录和检查点编号。可在另一终端启动 TensorBoard，观察 Dream 下的速度、重建、KL 损失和 Curriculum/stair_level。课程从 3 cm 开始，每级增加 3 cm，上限 18 cm。

### Rough 混合地形

默认 4 行 × 6 列，每块 8 m × 8 m。terrain.stairs.weights 按粗糙起伏、平地、回形山梯、回形坑梯分配并行环境，默认各 25%。地形类型固定，每回合从中心附近随机朝向出发。山梯由高到低，坑梯由低到高。中心平台边长 3 m，5 级，踏面 0.31 m。楼梯给前进指令，平地和起伏区包含横移、转向和停车。沿任一坐标轴距中心达到 3.34 m 即截断，避免进入相邻地块。楼梯通过升一级，失败或完整超时降一级。起伏区失败降级，转向或停车超时不降级。观察 Curriculum 下的 mountain_pass_rate 和 pit_pass_rate，区分上下楼表现。直线楼梯和 PNG 地图用于独立评估。

## 原配置断点续训

~~~bash
python locomotion/wheel_legged_train.py -B 1024 --max_iterations 50 --resume logs/go2w_main/model_500.pt --log_dir logs/continued
~~~

保留模型同目录的 cfgs.pkl。完整续训使用保存的配置与场景，保持相同并行数和仿真版本，不接受配置覆盖。旧模型没有场景状态时会提示并以 warm start 方式加载。1024 环境 CPU 实测完整断点约 345 MiB，默认每 500 轮保存一次，两万轮约需 13.5 GiB，实际用量取决于后端。可用 --config-override train.runner.save_interval=250 调整频率。

## 双引擎评估

以下命令使用上面混合地形训练生成的模型。请根据实际运行目录和检查点编号调整参数。

~~~bash
python locomotion/wheel_legged_eval.py --log_dir logs/go2w_main --ckpt 500 --backend both --seconds 8 --strict
python locomotion/wheel_legged_eval.py --log_dir logs/go2w_main --ckpt 500 --backend both --seconds 8 --terrain --strict --reuse-policy
~~~

第一条命令导出 TorchScript 策略并在平地评估。第二条命令复用该策略，在高度场上评估。结果保存在运行目录的 evaluation 子目录中。启用 --strict 时，任一验收条件未满足都会返回非零退出码。

仅用 CPU 自动回放时选 `--backend mujoco`，加 `--show-viewer` 可观察机器人。配置快照使用 pickle，只加载可信来源。

## 在 MuJoCo 中手动测试策略

~~~bash
python locomotion/wheel_legged_eval.py --log_dir logs/go2w_main --ckpt 500 --backend mujoco --keyboard
~~~

点击窗口后按住方向键或下表中的按键，可同时前进和转向。键盘和手柄只设置策略的目标速度，腿部和轮子的动作由策略输出。窗口左上角对比目标值和实际值，右上角显示机身倾角和零指令期间的水平净位移。

| 操作 | 按键 |
| --- | --- |
| 前进、后退 | W、S |
| 左转、右转 | Q、E 或 ←、→ |
| 向左、向右横移 | A、D |
| 切换到快档 | 按住 Shift |
| 发送零速度指令 | 松开方向键或按住空格 |
| 切换原版 Go2W 外观和简化碰撞体 | V |
| 暂停或继续、复位、退出 | P、R、Esc |
| 旋转视角、缩放 | 鼠标左键拖动、滚轮 |

手动控制和自动回放都默认显示 URDF 中的 Go2W 网格。按 V 仅改变显示，训练时的碰撞几何和动力学保持不变。手动控制时可按 P 暂停后切换对比，跌倒后按 R 复位。

加 `--terrain` 测试起伏地形。将 `--keyboard` 换成 `--gamepad` 可使用 GLFW 识别的手柄，左摇杆控制前后和侧移，右摇杆左右转向，按住 B 发送零速度指令。无手柄时仍可使用键盘。

Genesis 手柄控制使用 `--backend genesis --gamepad`。手柄轴 0/1/2 控制横移、前后和转向，按钮 0 复位，按钮 2 停车。未连接手柄时，点击单独的键盘窗口，方向键位与上表中的 W/S、A/D、Q/E 一致。空格停车，C/V 降低或抬高腿部目标值，按住 1/2 选择左侧或右侧。R 复位，Esc 退出。

交互模式不能与 `--strict` 同用。两种仿真器的手动测试都在内存中加载策略，退出时不会覆盖训练目录中的模型或评估结果。

## 单策略 MuJoCo 楼梯评估

~~~bash
python locomotion/wheel_legged_eval.py --log_dir logs/go2w_main --backend mujoco --course stairs --rise 0.03 --tread 0.31 --speed 0.5 --strict
python locomotion/wheel_legged_eval.py --log_dir logs/go2w_main --backend mujoco --keyboard --course stairs --rise 0.03 --tread 0.31
~~~

从最低一级开始逐级提高 --rise。键盘只控制行进指令，按 W 前进，按 R 复位。训练中的升级只检查是否在通道内到达终点，严格评估还检查终点停车稳定性。
