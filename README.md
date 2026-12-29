# wheel_quadruped_genesis

[中文文档](README_zh.md)

## Go2W locomotion

Train with Genesis and the bundled RSL-RL PPO, then run one exported actor in Genesis and MuJoCo. The training loop follows the Genesis Go2 example. Wheel control, history, rewards and transfer are specific to this project. Validation covers simulation only.

Run from the repository root in the environment described in [INSTALL.md](INSTALL.md).

~~~bash
python locomotion/model_test.py
python locomotion/wheel_legged_train.py -B 1024 --max_iterations 350 --log_dir logs/go2w_main
python locomotion/wheel_legged_eval.py --log_dir logs/go2w_main --ckpt 350 --backend both --seconds 8 --strict
~~~

Use the printed run directory. Add --terrain for the shared evaluation map. Evaluation results are saved under the run directory. Use --resume for full checkpoints and --warm-start when changing the scene or configuration.

## Credits

This repository is adapted from:

- [wheel_legged_genesis](https://github.com/Albusgive/wheel_legged_genesis)
- [Genesis simulator](https://github.com/eric-he98/genesis)
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl)

URDF models based on:

- Unitree B2/GO2 specifications (B2W & GO2W)

## License

MIT License (if not specified otherwise by upstream projects)
