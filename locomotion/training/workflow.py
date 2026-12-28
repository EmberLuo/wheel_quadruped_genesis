"""End-to-end orchestration for the training process."""

from __future__ import annotations

from typing import Tuple
import genesis as gs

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

    iterations = bundle.train["runner"]["max_iterations"]
    if args.num_envs < 1 or iterations < 1:
        raise ValueError("num_envs and max_iterations must be positive")
    if not gs._initialized:
        gs.init(logging_level="warning", backend=gs.cpu if args.device == "cpu" else gs.gpu,
                seed=bundle.train["seed"])
    log_dir = setup_logging(args.exp_name, args.log_dir)
    print("Run directory:", log_dir, flush=True)

    env_factory = EnvFactory(bundle)
    env = env_factory.create_env(
        num_envs=args.num_envs,
        device=args.device,
        train_mode=True,
        show_viewer=args.show_viewer,
        num_view=args.num_view,
    )

    try:
        runner = OnPolicyRunner(env, bundle.train, log_dir, device=args.device)
        if getattr(args, "resume", None) is not None:
            runner.load(args.resume)
            bundle.train["runner"]["resume_path"] = str(args.resume.resolve())
        dump_config_bundle(log_dir, bundle)
        runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=True)
    finally:
        env.close()

    return runner, bundle, log_dir


__all__ = ["run_training"]
