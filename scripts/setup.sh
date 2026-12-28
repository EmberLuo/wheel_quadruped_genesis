#!/usr/bin/env bash
# Create a fresh environment only. Existing installations are left untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
name="${1:-wheel_quadruped_genesis}"
conda env create --name "$name" --file environment.yml
conda run -n "$name" python -m pip check
printf 'conda activate %s\n' "$name"
