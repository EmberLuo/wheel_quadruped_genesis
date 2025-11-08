# 详细安装指南

## 前提条件

1. CUDA 环境（如果要使用 GPU）
2. Git

## 1. 安装 Conda

1. 下载并安装 Miniconda：

   ```bash
   wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
   bash Miniconda3-latest-Linux-x86_64.sh
   ```

2. 初始化 conda：

   ```bash
   source ~/.bashrc  # 或重新打开终端
   ```

## 2. conda 环境与 PyTorch

建议的顺序是：先安装 Conda，然后在 Conda 中创建并激活虚拟环境，接着在该环境中安装 PyTorch（确保与本机 CUDA 版本匹配）。示例：

1. 创建并激活 conda 环境：

```bash
conda create -n genesis python=3.11  # 或选择与你系统/Genesis 兼容的 Python 版本
conda activate genesis
```

2. 在激活的 conda 环境中安装 PyTorch（根据 CUDA 版本选择）：

```bash
# 对于 CUDA 11.8
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia
```

```bash
# 或者对于 CUDA 12.1
conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia
```

> 说明：必须在你希望运行训练/评估的 Conda 环境中安装 PyTorch，以保证 CUDA 与 PyTorch 的兼容性。

## 3. 安装 Genesis

克隆并在同一 conda 环境中安装 Genesis：

```bash
git clone https://github.com/Genesis-Embodied-AI/Genesis.git
cd Genesis
pip install -r requirements.txt
pip install -e .
cd ..
```

## 4. 克隆本项目

在你准备好的目录下克隆本仓库并进入：

```bash
git clone https://github.com/EmberLuo/wheel_quadruped_genesis.git
cd wheel_quadruped_genesis
```

## 5. 安装本仓库依赖

可选择使用仓库内提供的安装脚本或手动安装。

5.1 使用脚本

```bash
# 在仓库根目录运行；推荐使用 source 以便脚本在当前 shell 中激活环境
source scripts/setup.sh
```

5.2 手动安装（推荐）

5.2.1 安装 `rsl_rl`：请进入 `rsl_rl` 目录再安装，避免在根目录直接使用 `pip install -e rsl_rl`（此做法可能误导并在某些环境下失败）：

```bash
cd rsl_rl
```

```bash
pip install -e .
```

```bash
cd ..
```

5.2.2 安装仓库其他依赖：

```bash
pip install -r requirements.txt
```

手动安装方式适合需要修改 `rsl_rl` 源码并在本地进行调试的情况；但如果你想快速将环境搭好并运行示例，推荐使用 `scripts/setup.sh`。

## 5. 验证安装

```bash
# 1. 验证 Genesis
python -c "import genesis as gs; print(gs.__version__)"

# 2. 验证 rsl_rl
python -c "import rsl_rl; print('rsl_rl available')"

# 3. 测试环境（不启动 viewer）
python locomotion/model_test.py --no-viewer
```

## 6. 常见问题

1. `rsl_rl` 导入错误
   - 确保在项目根目录下执行 `pip install -e rsl_rl`
   - 检查 Python 路径: `python -c "import sys; print(sys.path)"`

2. CUDA 相关错误
   - 检查 CUDA 版本: `nvcc --version`
   - 确保 PyTorch 版本与 CUDA 版本匹配

3. Genesis 相关问题
   - 确保 Genesis 正确安装并且版本兼容
   - 检查 CUDA 工具链是否正确配置

## 7. 推荐的开发工具配置

### VS Code 设置

```jsonc
{
    "python.defaultInterpreterPath": "${env:CONDA_PREFIX}/bin/python",
    "python.analysis.extraPaths": [
        "${workspaceFolder}/rsl_rl",
        "${workspaceFolder}"
    ]
}
```

## 8. 提示与建议

1. 开发时使用

   ```bash
   pip install -e .  # 在项目根目录
   ```

   这样修改源码后不需要重新安装。

2. 如果遇到 import 问题，可以临时添加 PYTHONPATH：

   ```bash
   export PYTHONPATH=/path/to/wheel_quadruped_genesis:$PYTHONPATH
   ```

3. 建议使用版本控制跟踪你的环境：

   ```bash
   pip freeze > requirements_dev.txt
   ```

## 9. 卸载与清理

```bash
# 移除本地安装的包
pip uninstall rsl_rl || true
pip uninstall genesis || true

# 删除编译缓存
find . -type d -name "__pycache__" -exec rm -r {} + || true
find . -type f -name "*.pyc" -delete || true

# 移除环境（如果需要）
conda deactivate || true
conda env remove -n genesis || true
```
