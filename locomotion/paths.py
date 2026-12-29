"""Package resources and default output locations."""
from pathlib import Path

import wheel_quadruped_genesis

ROOT = Path(wheel_quadruped_genesis.__file__).resolve().parent
DEFAULT_CONFIG = Path(__file__).with_name('config') / 'wheel_legged.yaml'
LOGS = (ROOT if (ROOT / 'locomotion').is_dir() else Path.cwd()) / 'logs'
