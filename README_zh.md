# wheel_quadruped_genesis

[English Documentation](README.md)

## Go2W 训练和迁移

本项目基于 wheel_legged_genesis，训练时序参考 Genesis 1.7 的官方 Go2 示例。轮腿控制、历史观测、奖励和 MuJoCo 迁移为本项目实现。验证范围为仿真。

- [安装与训练命令](INSTALL.md) 包括从头训练、切换地形、断点恢复和推理。
- [训练时序](locomotion/wheel_legged_env/wheel_legged_env.md) 说明历史、奖励和超时处理。
- [配置文件](locomotion/config/wheel_legged.yaml) 集中设置控制、课程、随机化和地形。
- [双引擎评估](locomotion/wheel_legged_eval.py) 支持平地和高度场，结果保存在运行目录中。

## 致谢

本仓库改编自：

- [wheel_legged_genesis](https://github.com/Albusgive/wheel_legged_genesis)
- [Genesis](https://github.com/eric-he98/genesis)
- [rsl_rl](https://github.com/leggedrobotics/rsl_rl)

URDF 模型基于：

- Unitree B2/GO2 规格（B2W & GO2W）

## 许可证

MIT 许可证（如上游项目未另行规定）
