#!/usr/bin/env bash
set -euo pipefail

# setup.sh
# NOTE: Run this script from the repository root (i.e. after cloning the repo and
# cd into `wheel_quadruped_genesis`).
# Usage:
#   source scripts/setup.sh    # recommended, activates env in current shell
#   bash scripts/setup.sh      # runs in a subshell; env activation won't persist

ENV_NAME=genesis
PYTHON_VERSION=3.11
PYTORCH_CUDA=11.8  # change to 12.1 if you prefer

# Check conda
if ! command -v conda >/dev/null 2>&1; then
  echo "Conda not found. Please install Miniconda/Anaconda first: https://docs.conda.io/en/latest/miniconda.html"
  exit 1
fi

echo "Creating or re-using conda environment: $ENV_NAME (python=$PYTHON_VERSION)"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Conda environment '$ENV_NAME' already exists. Skipping creation."
else
  conda create -n "$ENV_NAME" python=$PYTHON_VERSION -y
fi

# Ensure conda activate works in script
# This uses conda's profile script to enable `conda activate` in non-interactive shells
CONDA_BASE=$(conda info --base)
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

echo "Installing PyTorch (CUDA-enabled) via conda. Adjust \\`PYTORCH_CUDA\\` in this script if needed."
# Try to install a common pytorch build; if it fails, user can install manually following https://pytorch.org
set +e
conda install -y pytorch torchvision pytorch-cuda=$PYTORCH_CUDA -c pytorch -c nvidia
if [ $? -ne 0 ]; then
  echo "Conda PyTorch install failed; you can install PyTorch manually per https://pytorch.org"
fi
set -e

# Install Genesis (local editable)
if [ ! -d "Genesis" ]; then
  echo "Cloning Genesis repository..."
  git clone https://github.com/Genesis-Embodied-AI/Genesis.git
fi
pushd Genesis >/dev/null
pip install -r requirements.txt || true
pip install -e . || true
popd >/dev/null

# Install local rsl_rl
if [ -d "rsl_rl" ]; then
  pushd rsl_rl >/dev/null
  pip install -e . || true
  popd >/dev/null
else
  echo "Warning: local folder 'rsl_rl' not found. If you want the bundled rsl_rl, ensure it's present in the repo root."
fi

# Install repository requirements
if [ -f "requirements.txt" ]; then
  pip install -r requirements.txt || true
fi

echo "\n=== Done ==="
echo "To use the environment in your shell (if you sourced the script it's already active)."
echo "If you ran with 'bash scripts/setup.sh', activate it now with:"
echo "  conda activate $ENV_NAME"

echo "Recommended next steps:"
echo "  - Run: python locomotion/model_test.py --no-viewer"
echo "  - For development: pip install -e . in repo root if needed"
