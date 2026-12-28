"""Command-line interface helpers for the training pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the wheel-legged quadruped locomotion policy.",
    )
    parser.add_argument(
        "-e",
        "--exp_name",
        type=str,
        default="wheel-quadruped-walking",
        help="Experiment name used for logging and checkpoints.",
    )
    parser.add_argument(
        "-B",
        "--num_envs",
        type=int,
        default=1024,
        help="Number of vectorised environments to run in parallel.",
    )
    parser.add_argument(
        "--max_iterations",
        type=int,
        default=None,
        help="Maximum number of learner iterations.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default=None,
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default=None,
        help="Optional override for the logging directory.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Torch device to use for the learner and environment.",
    )
    parser.add_argument(
        "--num_view",
        type=int,
        default=10,
        help="Number of environments rendered when the viewer is enabled.",
    )
    viewer_group = parser.add_mutually_exclusive_group()
    viewer_group.add_argument(
        "--show-viewer",
        dest="show_viewer",
        action="store_true",
        help="Force-enable the interactive viewer.",
    )
    viewer_group.add_argument(
        "--no-viewer",
        dest="show_viewer",
        action="store_false",
        help="Disable the interactive viewer.",
    )
    parser.set_defaults(show_viewer=False)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--warm-start", type=Path, help="Load policy and optimizer with fresh episodes.")
    start.add_argument("--resume", type=Path, help="PPO checkpoint to continue for max_iterations additional updates.")
    parser.add_argument(
        "--config-override",
        dest="config_overrides",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help=(
            "Override configuration entries using dotted keys, e.g. "
            "--config-override train.runner.max_iterations=200. "
            "Values are parsed using YAML semantics."
        ),
    )
    parser.add_argument(
        "--keep-existing-logs",
        action="store_true",
        help="Compatibility option. Non-empty runs are always preserved.",
    )
    return parser


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for the training entrypoint."""

    parser = _build_parser()
    return parser.parse_args(list(argv) if argv is not None else None)


__all__ = ["parse_args"]
