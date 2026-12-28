# Go2W 安装与复现

在项目根目录运行。推荐使用 Python 3.12、Genesis 1.7.0、Quadrants 1.6.0、MuJoCo 4.2.0、PyTorch 2.8.0 和 CUDA 12.8。GPU 训练需要兼容的 NVIDIA 驱动。已有环境直接激活，另建环境可用 bash scripts/setup.sh go2w_new。安装脚本使用 environment.yml 和项目内的 RSL-RL 1.0.2，避免同时安装同名模块 rsl-rl-lib。

~~~bash
conda activate wheel_quadruped_genesis
python -m pip check
python locomotion/model_test.py
~~~

## 从头训练

以下示例使用两个新目录。已有非空目录会自动加时间戳，后续命令请使用控制台打印的 Run directory。切换地形时用 --warm-start 加载网络和优化器，按当前 YAML 重建场景、课程和随机流。迭代数表示追加轮数。

~~~bash
export OMP_NUM_THREADS=4
python locomotion/wheel_legged_train.py --no-viewer -B 1024 --max_iterations 350 --log_dir logs/new_flat --config-override terrain.terrain=false
python locomotion/wheel_legged_train.py --no-viewer -B 1024 --max_iterations 100 --warm-start logs/new_flat/model_350.pt --log_dir logs/new_mixed
~~~

## 原配置断点续训

~~~bash
python locomotion/wheel_legged_train.py -B 1024 --max_iterations 50 --resume logs/new_mixed/model_450.pt --log_dir logs/continued
~~~

保留模型同目录的 cfgs.pkl。完整续训使用保存的配置与场景，保持相同并行数和仿真版本，不接受配置覆盖。旧模型没有场景状态时会提示并以 warm start 方式加载。1024 环境的混合地形完整断点约 106 MB，默认每 50 轮保存一次，一万轮约需 21 GB。可在新训练时用 --config-override train.runner.save_interval=200 调整频率。

## 双引擎评估

以下命令使用上面混合地形训练生成的模型。请根据实际运行目录和检查点编号调整参数。

~~~bash
python locomotion/wheel_legged_eval.py --log_dir logs/new_mixed --ckpt 450 --backend both --seconds 8 --strict
python locomotion/wheel_legged_eval.py --log_dir logs/new_mixed --ckpt 450 --backend both --seconds 8 --terrain --strict --reuse-policy
~~~

第一条命令导出 TorchScript 策略并在平地评估。第二条命令复用该策略，在高度场上评估。结果保存在运行目录的 evaluation 子目录中。启用 --strict 时，任一验收条件未满足都会返回非零退出码。

仅用 CPU 回放时选 --backend mujoco，可加 --show-viewer。交互控制使用 --backend genesis --gamepad，去掉 --strict。配置快照使用 pickle，只加载可信来源。
