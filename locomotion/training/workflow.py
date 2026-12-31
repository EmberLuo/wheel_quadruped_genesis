"""End-to-end orchestration for the training process."""

from __future__ import annotations

from typing import Tuple
import genesis as gs
import torch

from rsl_rl.runners import OnPolicyRunner

from ..paths import DEFAULT_CONFIG
from .cli import parse_args
from .configuration import ConfigBundle, dump_config_bundle, load_config_bundle, load_serialized_bundle
from .env_factory import EnvFactory
from .logging_utils import setup_logging


def run_training(args=None) -> Tuple[OnPolicyRunner, ConfigBundle, str]:
    """Execute the training workflow based on CLI or provided arguments."""

    if args is None:
        args = parse_args()

    saved_scene = None
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=True, mmap=True)
        saved_scene = saved.get('environment', {}).get('description')
        del saved
    if saved_scene is not None:
        if args.config or args.config_overrides:
            raise ValueError('Full resume uses the original configuration. Use --warm-start to change it.')
        bundle = load_serialized_bundle(args.resume.with_name('cfgs.pkl'))
        if bundle.terrain.get('stairs') and 'command_mix' not in bundle.terrain['stairs']:
            raise ValueError('Old training grid. Use --warm-start to transfer the model to the new courses.')
        if bundle.train.get('amp', {}).get('enabled') and 'dataset_path' not in bundle.train['amp']:
            raise ValueError('Legacy AMP cannot be resumed. Use --warm-start with wheel_legged_amp.yaml.')
        bundle.validate()
        if args.max_iterations is not None:
            bundle.train['runner']['max_iterations'] = args.max_iterations
    else:
        bundle = load_config_bundle(
            args.config or DEFAULT_CONFIG,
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
    log_dir = setup_logging(args.exp_name or bundle.train["runner"]["experiment_name"], args.log_dir)
    print("Run directory:", log_dir, flush=True)

    env_factory = EnvFactory(bundle)
    env = env_factory.create_env(
        num_envs=args.num_envs,
        device=args.device,
        train_mode=True,
        show_viewer=args.show_viewer,
        num_view=args.num_view,
        extra_env_kwargs={'saved_scene': saved_scene},
    )

    try:
        runner = OnPolicyRunner(env, bundle.train, log_dir, device=args.device)
        source = args.resume or args.warm_start
        if source:
            runner.load(source, warm_start=bool(args.warm_start))
            bundle.train["runner"]["resume_path"] = str(source.resolve())
        dump_config_bundle(log_dir, bundle)
        runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=True)
    finally:
        env.close()

    return runner, bundle, log_dir


__all__ = ["run_training"]
