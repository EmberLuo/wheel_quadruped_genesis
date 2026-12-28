"""Utility helpers for experiment logging management."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional


def setup_logging(exp_name: str, log_dir: Optional[str] = None, *, clean: bool = True) -> str:
    """Prepare the logging directory for a new training run."""

    base_dir = Path(log_dir) if log_dir is not None else Path(__file__).resolve().parents[2] / "logs" / exp_name
    if base_dir.exists() and any(base_dir.iterdir()):
        base_dir = base_dir / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    base_dir.mkdir(parents=True, exist_ok=True)
    return str(base_dir.resolve())


__all__ = ["setup_logging"]
