"""End-to-end orchestration for the training process."""

from __future__ import annotations

from typing import Tuple

from rsl_rl.runners import OnPolicyRunner

from .cli import parse_args
from .configuration import ConfigBundle, dump_config_bundle, load_config_bundle
from .env_factory import EnvFactory
from .logging_utils import setup_logging


def run_training(args=None) -> Tuple[OnPolicyRunner, ConfigBundle, str]:
    """Execute the training workflow based on CLI or provided arguments."""

    if args is None:
        args = parse_args()

    bundle = load_config_bundle(
        args.config,
        overrides=args.config_overrides,
        experiment_name=args.exp_name,
        max_iterations=args.max_iterations,
    )

    log_dir = setup_logging(
        args.exp_name,
        args.log_dir,
        clean=not getattr(args, "keep_existing_logs", False),
    )

    env_factory = EnvFactory(bundle)
    env = env_factory.create_env(
        num_envs=args.num_envs,
        device=args.device,
        train_mode=True,
        show_viewer=args.show_viewer,
        num_view=args.num_view,
    )

    runner = OnPolicyRunner(env, bundle.train, log_dir, device=args.device)

    dump_config_bundle(log_dir, bundle)

    close_env = getattr(env, "close", None)
    try:
        runner.learn(
            num_learning_iterations=args.max_iterations,
            init_at_random_ep_len=True,
        )
    finally:
        if callable(close_env):
            close_env()

    return runner, bundle, log_dir


__all__ = ["run_training"]
