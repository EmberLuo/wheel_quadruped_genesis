"""Evaluate a trained wheel-legged quadruped policy."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import torch
import genesis as gs

import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from utils import gamepad
import copy

from rsl_rl.runners import OnPolicyRunner
from locomotion.training.configuration import load_serialized_bundle
from locomotion.training.env_factory import EnvFactory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="wheel-quadruped-walking")
    parser.add_argument("--ckpt", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    gs.init(backend=gs.gpu, logging_level="warning")
    log_dir = Path("logs") / args.exp_name

    cfg_path = log_dir / "cfgs.pkl"
    bundle = load_serialized_bundle(cfg_path)

    terrain_cfg = bundle.terrain
    terrain_cfg["terrain"] = True
    terrain_cfg["eval"] = "agent_eval_gym"  # agent_eval_gym/agent_train_gym/circular

    env_factory = EnvFactory(bundle)
    env = env_factory.create_env(
        num_envs=1,
        device=args.device,
        train_mode=False,
        show_viewer=True,
        num_view=1,
    )

    runner = OnPolicyRunner(env, bundle.train, str(log_dir), device=args.device)
    resume_path = log_dir / f"model_{args.ckpt}.pt"
    runner.load(str(resume_path))

    model = copy.deepcopy(runner.alg.actor_critic.actor).to("cpu")
    policy_path = log_dir / "policy.pt"
    torch.jit.script(model).save(str(policy_path))

    print("\n--- 模型加载测试 ---")
    try:
        loaded_policy = torch.jit.load(str(policy_path))
        loaded_policy.eval()
        loaded_policy.to(args.device)
        print("模型加载成功!")
    except Exception as e:
        print(f"模型加载失败: {e}")
        return

    obs, _ = env.reset()
    pad = gamepad.control_gamepad(bundle.commands, [1.2, 0.3, 6.0, 0.03, 0.03, 1.0])
    with torch.no_grad():
        while True:
            actions = loaded_policy(obs)
            obs, _, rews, dones, infos = env.step(actions)
            comands, reset_flag = pad.get_commands()
            print(f"comands: {comands}")
            env.set_commands(0, comands)
            if reset_flag:
                env.reset()


if __name__ == "__main__":
    main()
