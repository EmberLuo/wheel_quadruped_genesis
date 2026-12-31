# Go2W 安装与复现

在项目根目录运行。当前安装配置使用 Python 3.12、Genesis 1.7.0、Quadrants 1.6.0、MuJoCo 4.2.0、PyTorch 2.8.0 和 CUDA 12.8。GPU 训练需要兼容的 NVIDIA 驱动。已有环境直接激活，另建环境可用 bash scripts/setup.sh go2w_new。安装脚本使用 environment.yml 和项目内的 RSL-RL 1.0.2，避免同时安装同名模块 rsl-rl-lib。

~~~bash
conda activate wheel_quadruped_genesis
python -m pip check
python -m unittest locomotion.model_test locomotion.amp.test_physical locomotion.wheel_legged_env.test_geometry locomotion.wheel_legged_env.test_commands locomotion.wheel_legged_env.test_curriculum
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

默认 go2w_main 参考 [DreamWaQ 论文](https://arxiv.org/abs/2301.10602) 和 [Go2W 社区实现](https://github.com/ShengqianChen/DreamWaQ_Go2W)。一个 Actor 根据五帧历史、当前本体观测和三轴运动指令控制 12 个腿关节与 4 个轮子。默认开启下一帧预测和 AdaBoot。旧检查点仍可配合同目录的 cfgs.pkl 评估。旧的 365 维编码器与当前 438 维编码器结构不同，从旧结构切换时需要重新训练。已使用相同结构的模型可按下文热启动。

~~~bash
export OMP_NUM_THREADS=4
python locomotion/wheel_legged_train.py --no-viewer -B 1024 --max_iterations 20000 --log_dir logs/go2w_main
tensorboard --logdir logs/go2w_main
~~~

已有非空目录会自动加时间戳。评估和续训请使用实际输出目录和检查点编号。可在另一终端启动 TensorBoard，观察 Dream 下的速度、重建、KL 损失和 p_boot。横移时对照 Tracking 下的左右速度误差和 Gait 下的离地比例。详见[训练约定](locomotion/wheel_legged_env/wheel_legged_env.md)。

### 配对训练与物理示范

`go2w_amp` 继承 `go2w_main` 的配置，只覆盖 AMP 开关和实验名。要比较 AMP 的影响，给两次训练使用相同的种子、并行数、迭代数和评估路线。两者都能从头训练，只有 AMP 训练需要本地示范。推理和手动控制都只使用一个 Actor。

在可编辑安装的项目根目录下，先准备可信的 Go2W 策略目录。每个目录需包含 `cfgs.pkl` 和同一轮次的 `model_N.pt`。下面以两个第 2400 轮的策略为例，请换成实际目录与轮次。录制只读取旧权重，输出文件已由 Git 忽略。已有示范时跳过录制，重新录制时另选文件名。

~~~bash
python -m locomotion.amp.record_mujoco --run logs/teacher_main --run logs/teacher_amp --ckpt 2400 --out assets/amp/go2w_physical_50hz.npz
python -m locomotion.wheel_legged_train --no-viewer -B 1024 --max_iterations 20000 --log_dir logs/go2w_main
python -m locomotion.wheel_legged_train --no-viewer -B 1024 --max_iterations 20000 -c locomotion/config/wheel_legged_amp.yaml --log_dir logs/go2w_amp
~~~

检查录制输出的 `Accepted directions` 和 `Accepted clips`。缺少整类动作时需补充策略。示范文件缺失或格式不兼容会中止 AMP 训练。使用其他数据集时通过 `--config-override train.amp.dataset_path=/absolute/path/to/file.npz` 指定。默认相对路径从安装包根目录解析。

可选的足式迁移工具读取 `amp_go2` 格式的 50 Hz、61 维 JSON 动作，经腿长适配和 Go2W 电机控制器在 MuJoCo 中重放。前进、后退和弧线转向可加 `--wheel-feedforward` 按前向速度给定轮速。仅合并通过同一套物理筛选的片段。如全部拒绝，原数据集保持不变且不会生成新文件。

~~~bash
python -m locomotion.amp.retarget_go2 go2_turn_left.txt --regime spin --merge assets/amp/go2w_physical_50hz.npz --out assets/amp/merged.npz
~~~

### Rough 混合地形

默认给 40% 的并行环境分配定向路线，分别练单级台阶、上楼、下楼和连续上下楼。其余环境分配到起伏、平地、回形山梯和坑梯、斜坡及不对称方块。各类的比例和指令分布由 `terrain.stairs.weights` 和 `terrain.stairs.command_mix` 控制。台阶有 12 档高度，初始只开放 2～4 cm。定向任务要求穿过全程、保持在路线内、无非轮部接触并在终点停稳。训练中分别查看 `Curriculum/up_pass_rate`、`Curriculum/down_pass_rate` 和 `Curriculum/stairs_pass_rate`，结合等级及结束局数判断进展。具体规则见[训练约定](locomotion/wheel_legged_env/wheel_legged_env.md)。

## 原配置断点续训

~~~bash
python locomotion/wheel_legged_train.py -B 1024 --max_iterations 50 --resume logs/go2w_main/model_500.pt --log_dir logs/continued
~~~

保留模型同目录的 `cfgs.pkl`。完整续训使用保存的配置、物理场景、观测历史和课程进度，保持相同并行数和仿真版本，不接受配置覆盖。默认每 500 轮保存一次，断点大小取决于地形和并行数。可用 `--config-override train.runner.save_interval=250` 调整新训练的保存频率。

旧四类地图和增加楼梯变体前的地图都无法在新场景中完整恢复。若网络结构和优化器一致，用 `--warm-start` 替代 `--resume` 可保留模型、优化器和轮次，从新场景的初始课程开始。两种模式的 `--max_iterations` 都是追加轮数。旧架构的权重仍可配合原配置单独评估。

旧 58 维 AMP 判别器与当前 60 维布局不兼容。要沿用旧 Actor，指定新配置热启动，判别器会重新初始化。新 AMP 完整续训时保留同一份示范文件，判别器、归一化和随机流会恢复，回放缓冲区从新采样重新填充。

~~~bash
python -m locomotion.wheel_legged_train --no-viewer -B 1024 -c locomotion/config/wheel_legged_amp.yaml --warm-start logs/teacher_amp/model_2400.pt --log_dir logs/amp_transfer
~~~

## 双引擎评估

以下命令使用上面混合地形训练生成的模型。请根据实际运行目录和检查点编号调整参数。

~~~bash
python locomotion/wheel_legged_eval.py --log_dir logs/go2w_main --ckpt 500 --backend both --seconds 8 --strict
python locomotion/wheel_legged_eval.py --log_dir logs/go2w_main --ckpt 500 --backend both --seconds 8 --terrain --strict --reuse-policy
~~~

第一条命令导出 TorchScript 策略并在平地评估。第二条命令复用该策略，在高度场上评估。结果保存在运行目录的 evaluation 子目录中。启用 --strict 时，任一验收条件未满足都会返回非零退出码。

在 CPU 上比较两个引擎时使用 `--device cpu --backend both`。仅用 MuJoCo 时选 `--backend mujoco`，加 `--show-viewer` 可观察机器人。配置快照使用 pickle，只加载可信来源。

### 连续楼梯和起伏路段

以下示例在同一个检查点上自动跑完两条路线。楼梯先上五级再下五级，每级高 6 cm，踏面深 31 cm。起伏地图全图峰谷差为 40 cm，修改 `--seed` 可更换地形。两条路线都要求全程在界内、没有非轮部接触，且到达终点后能在 1.5 秒零指令内停稳。

~~~bash
python locomotion/wheel_legged_eval.py --log_dir logs/go2w_main --ckpt 500 --device cpu --backend both --course stairs --steps 5 --rise 0.06 --tread 0.31 --speed 0.50 --strict
python locomotion/wheel_legged_eval.py --log_dir logs/go2w_main --ckpt 500 --device cpu --backend both --course rough --relief 0.40 --seed 42 --speed 0.35 --reuse-policy --strict
~~~

比较不同模型时固定踏面、速度和地图种子。检查速度适应能力时，保持楼梯不变，分别将 `--speed` 设为 0.35、0.50、0.60。每个结果目录下的 JSON 给出是否到达、越界、接触和停稳，CSV 记录逐步轨迹。

使用 `--backend both --course` 时，JSON 分别给出两个引擎的首要失败原因 `failure_reason` 和相对起点的最远前进距离 `progress_m`。`course_backend_gap` 汇总通过结果和失败原因是否一致，以及距离、姿态、用时和接触步数的绝对差。差异仅供诊断，不额外影响 `--strict` 的通过条件。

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

Genesis 手柄控制使用 `--backend genesis --gamepad`。手柄轴 0/1/2 控制横移、前后和转向，按钮 0 复位，按钮 2 停车。未连接手柄时，点击单独的键盘窗口，使用 W/S、A/D、Q/E。按住 Shift 切换快档。默认 A/D 横移速度为 0.24 m/s，快档为 0.48 m/s。空格停车，R 复位，Esc 退出。

交互模式不能与 `--strict` 同用。两种仿真器的手动测试都在内存中加载策略，退出时不会覆盖训练目录中的模型或评估结果。

## 单策略 MuJoCo 楼梯评估

~~~bash
python locomotion/wheel_legged_eval.py --log_dir logs/go2w_main --backend mujoco --course stairs --rise 0.02 --tread 0.31 --speed 0.5 --strict
python locomotion/wheel_legged_eval.py --log_dir logs/go2w_main --backend mujoco --keyboard --course stairs --rise 0.02 --tread 0.31
~~~

从最低一级开始逐级提高 --rise。键盘只控制行进指令，按 W 前进，按 R 复位。直线楼梯严格评估还检查路线边界、非轮部碰撞和终点停车稳定性。
