"""Entry point for training the wheel-legged quadruped policy."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rsl_rl"))

from locomotion.training import parse_args, run_training


if __name__ == "__main__":
    run_training(parse_args())
