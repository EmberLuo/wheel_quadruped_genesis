# Go2W 安装与复现

在项目根目录运行。已验证的本机环境使用 Python 3.12、Genesis 1.7.0、Quadrants 1.6.0、MuJoCo 4.2.0、PyTorch 2.8.0 和 CUDA 12.8。GPU 训练需要兼容的 NVIDIA 驱动。已有环境直接激活，另建环境可用 bash scripts/setup.sh go2w_new。安装脚本使用 environment.yml 和项目内的 RSL-RL 1.0.2，避免同时安装同名模块 rsl-rl-lib。

~~~bash
conda activate wheel_quadruped_genesis
python -m pip check
python locomotion/model_test.py
~~~

## 从头训练

以下示例使用两个新目录。已有非空目录会自动加时间戳，后续命令请使用控制台打印的 Run directory。续训加载网络和优化器，使用当前 YAML 重新创建仿真，迭代数表示追加轮数。

~~~bash
export OMP_NUM_THREADS=4
python locomotion/wheel_legged_train.py --no-viewer -B 1024 --max_iterations 350 --log_dir logs/new_flat --config-override terrain.terrain=false --config-override reward.weights.rolling=0.34 --config-override reward.weights.tracking_leg_length=0.0
python locomotion/wheel_legged_train.py --no-viewer -B 1024 --max_iterations 100 --resume logs/new_flat/model_350.pt --log_dir logs/new_mixed
~~~

## 复测本机第 450 轮

~~~bash
python locomotion/wheel_legged_eval.py --log_dir logs/go2w_mixed_450 --ckpt 450 --backend both --seconds 8 --strict
~~~

新训练的运行目录使用 logs/new_mixed。仅用 CPU 回放时选 --backend mujoco，可加 --show-viewer。交互控制使用 --backend genesis --gamepad，去掉 --strict。每次评估会重新导出同轮次的策略并更新对应的 CSV 和 JSON。配置快照使用 pickle，只加载可信来源。详见 [验收记录](SIM2SIM.md)。
