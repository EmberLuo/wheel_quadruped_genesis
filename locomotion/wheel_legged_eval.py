"""Export one trained actor and run it unchanged in Genesis and/or MuJoCo."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rsl_rl"))
from rsl_rl.modules import ActorCritic
from locomotion.training.configuration import load_serialized_bundle
from locomotion.mujoco_env import MuJoCoEnv

# Use a continuous test, with no resets when the command changes.
PROFILE = [
    ("stand", 0., 0.), ("forward", .4, 0.), ("reverse", -.35, 0.),
    ("left", .25, .5), ("right", .25, -.5),
    ("spin_left", 0., .5), ("spin_right", 0., -.5), ("stop", 0., 0.),
]


def export(run, ckpt, cfg, reuse=False):
    path = run / f"model_{ckpt}.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    n = cfg.observations["num_obs"]
    net = ActorCritic(n, n, cfg.environment["num_actions"], **cfg.train["policy"])
    net.load_state_dict(saved["model_state_dict"])
    actor = net.actor.eval()
    target = run / f"policy_{ckpt}.pt"
    if not reuse:
        torch.jit.script(actor).save(str(target))
    exported = torch.jit.load(str(target), map_location='cpu').eval()
    torch.testing.assert_close(exported.state_dict(), actor.state_dict(), atol=0, rtol=0)
    check = torch.randn(16, n)
    torch.testing.assert_close(exported(check), actor(check))
    return target


def make_env(backend, cfg, device, viewer, terrain):
    if backend == "mujoco":
        return MuJoCoEnv(cfg, terrain=terrain)
    import genesis as gs
    from locomotion.training.env_factory import EnvFactory
    gs.init(backend=gs.cpu if device == "cpu" else gs.gpu, logging_level="warning", seed=cfg.train["seed"])
    return EnvFactory(cfg).create_env(num_envs=1, device=device, train_mode=False, show_viewer=viewer,
                                      num_view=1, extra_env_kwargs={"terrain_cfg": dict(cfg.terrain, terrain=terrain)})


def measure(rows, profile, seconds):
    report = {}
    for name, vx, yaw in profile:
        # Let the motor loop settle; still include every step in the fall checks below.
        stable = [r for r in rows if r["segment"] == name and r["relative_time"] >= min(.8, .4 * seconds)]
        v, w = np.array([(r["vx"], r["yaw_rate"]) for r in stable]).T
        report[name] = dict(vx=float(v.mean()), yaw_rate=float(w.mean()),
                            vx_mae=float(np.abs(v-vx).mean()), yaw_mae=float(np.abs(w-yaw).mean()))
    min_z = min(r["z"] for r in rows)
    max_tilt = max(r["tilt_deg"] for r in rows)
    ok = min_z > .26 and max_tilt < 30 and not any(r["failure"] for r in rows)
    for name, v, w in profile:
        seg = report[name]
        ok &= seg["vx_mae"] < (.12 if v else .08) and seg["yaw_mae"] < (.25 if w else .15)
    return dict(steps=len(rows), min_z=min_z, max_tilt_deg=max_tilt, passed=bool(ok), segments=report)


@torch.inference_mode()
def rollout(env, policy, device, profile, seconds, viewer=None):
    rows = []
    steps = round(seconds/env.dt)
    env.reset()
    for name, v, w in profile:
        env.set_commands(0, [v, 0., w, .7, .7, .7, .7])
        for i in range(steps):
            action = policy(env.obs_buf)
            env.step(action)
            state = torch.cat((env.base_pos, env.base_lin_vel, env.base_ang_vel, env.projected_gravity), 1)
            if not torch.isfinite(state).all() or not torch.isfinite(action).all():
                raise FloatingPointError(f"Invalid policy or state at step {len(rows)}")
            x, y, z, vx, vy, vz, wx, wy, yaw, gx, gy, gz = state[0].tolist()
            tilt = float(np.rad2deg(np.arccos(np.clip(-gz, -1., 1.))))
            failure = bool(env.termination_manager.failure_mask[0]) if hasattr(env, "termination_manager") else env.failure
            rows.append(dict(t=(len(rows)+1)*env.dt, segment=name, relative_time=(i+1)*env.dt,
                             cmd_vx=v, cmd_yaw=w, x=x, y=y, z=z, vx=vx, vy=vy, yaw_rate=yaw,
                             tilt_deg=tilt, failure=failure, peak_action=action.abs().max().item()))
            if viewer is not None:
                viewer.sync()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-e", "--exp_name", default="wheel-quadruped-walking")
    parser.add_argument("--log_dir", type=Path)
    parser.add_argument("--ckpt", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=["genesis", "mujoco", "both", "export"], default="both")
    parser.add_argument("--seconds", type=float, default=4., help="Duration of each test command")
    parser.add_argument("--show-viewer", action="store_true")
    parser.add_argument("--gamepad", action="store_true", help="Interactive Genesis control until interrupted")
    parser.add_argument("--reuse-policy", action="store_true", help="Verify and reuse an existing TorchScript file")
    parser.add_argument("--terrain", action="store_true", help="Use the shared evaluation height field")
    parser.add_argument("--strict", action="store_true", help="Fail if stability or tracking thresholds are missed")
    args = parser.parse_args()
    if args.gamepad and (args.backend != "genesis" or args.strict):
        parser.error("Use --gamepad with --backend genesis and without --strict")
    if args.gamepad:
        args.show_viewer = True
    if args.seconds < 1:
        parser.error("--seconds must be >= 1")
    torch.set_num_threads(1)
    run = args.log_dir or ROOT / "logs" / args.exp_name
    cfg = load_serialized_bundle(run / "cfgs.pkl")
    ckpt = args.ckpt
    if ckpt is None:
        ckpt = max(int(f.stem.split("_")[1]) for f in run.glob("model_*.pt"))
    path = export(run, ckpt, cfg, args.reuse_policy)
    result = {"checkpoint": ckpt, "actor_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    print(path, result)
    if args.backend == "export":
        return
    surface = cfg.terrain['eval'] if args.terrain else 'flat'
    result.update(surface=surface, seconds_per_command=args.seconds)
    out = run / 'evaluation' / f'{ckpt}_{args.backend}_{surface}_{args.seconds:g}s'
    out.mkdir(exist_ok=True, parents=True)
    passed = True
    for backend in (["mujoco", "genesis"] if args.backend == "both" else [args.backend]):
        device = args.device if backend == "genesis" else "cpu"
        actor = torch.jit.load(str(path), map_location=device).eval()
        env = make_env(backend, cfg, device, args.show_viewer, args.terrain)
        viewer = None
        try:
            if args.show_viewer and backend == "mujoco":
                import mujoco.viewer
                viewer = mujoco.viewer.launch_passive(env.model, env.data)
            if args.gamepad:
                from utils.gamepad import control_gamepad
                pad = control_gamepad(cfg.commands, [1.2, .3, 6., .03, .03, 1.])
                with torch.inference_mode():
                    while True:
                        command, reset = pad.get_commands()
                        if reset:
                            env.reset()
                        # The gamepad has two thigh presets. Mirror front to rear (FL, FR, RL, RR).
                        env.set_commands(0, np.r_[command[:5], command[3:5]])
                        env.step(actor(env.obs_buf))
            rows = rollout(env, actor, device, PROFILE, args.seconds, viewer)
        finally:
            if viewer is not None:
                viewer.close()
            env.close()
        with (out / f"{backend}_{ckpt}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        result[backend] = measure(rows, PROFILE, args.seconds)
        passed &= result[backend]["passed"]
        print(backend, result[backend])
    if args.backend == "both":
        gap = {}
        for key, limit in (("vx", .08), ("yaw_rate", .15)):
            gap[key] = max(abs(result["genesis"]["segments"][name][key] -
                               result["mujoco"]["segments"][name][key]) for name, _, _ in PROFILE)
            passed &= gap[key] < limit
        result["max_segment_mean_gap"] = gap
    result["passed"] = passed
    (out / f"evaluation_{ckpt}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.strict and not passed:
        raise SystemExit("Tracking or stability check failed")


if __name__ == "__main__":
    main()
