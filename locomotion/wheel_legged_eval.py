"""Export one trained actor and run it unchanged in Genesis and/or MuJoCo."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from locomotion.paths import LOGS
from locomotion.training.configuration import load_serialized_bundle
from locomotion.mujoco_env import MuJoCoEnv
from locomotion.courses import Course
from locomotion.policy_export import load_actor, export

# Use a continuous test, with no resets when the command changes.
PROFILE = [
    ("stand", 0., 0., 0.), ("forward", .4, 0., 0.), ("reverse", -.35, 0., 0.),
    ("left", .25, 0., .5), ("right", .25, 0., -.5),
    ("spin_left", 0., 0., .5), ("spin_right", 0., 0., -.5), ("stop", 0., 0., 0.),
]
SIDE_PROFILE = [("strafe_left", 0., .2, 0.), ("strafe_right", 0., -.2, 0.), ("brake", 0., 0., 0.)]


def make_env(backend, cfg, device, viewer, terrain, course=None):
    if backend == "mujoco":
        return MuJoCoEnv(cfg, terrain=terrain, course=course)
    import genesis as gs
    from locomotion.training.env_factory import EnvFactory
    gs.init(backend=gs.cpu if device == "cpu" else gs.gpu, logging_level="warning", seed=cfg.train["seed"])
    return EnvFactory(cfg).create_env(num_envs=1, device=device, train_mode=False, show_viewer=viewer,
                                      num_view=1, extra_env_kwargs={"terrain_cfg": dict(cfg.terrain, terrain=terrain), "course": course})


def measure(rows, profile, seconds):
    report = {}
    for name, vx, vy, yaw in profile:
        # Let the motor loop settle. Include every step in the fall checks below.
        stable = [r for r in rows if r["segment"] == name and r["relative_time"] >= min(.8, .4 * seconds)]
        v, lateral, w = np.array([(r["vx"], r["vy"], r["yaw_rate"]) for r in stable]).T
        report[name] = dict(vx=float(v.mean()), vy=float(lateral.mean()), yaw_rate=float(w.mean()),
                            vx_mae=float(np.abs(v-vx).mean()), vy_mae=float(np.abs(lateral-vy).mean()),
                            yaw_mae=float(np.abs(w-yaw).mean()))
    min_z = min(r["z"] for r in rows)
    max_tilt = max(r["tilt_deg"] for r in rows)
    ok = min_z > .26 and max_tilt < 30 and not any(r["failure"] for r in rows)
    for name, vx, vy, w in profile:
        seg = report[name]
        if vy:
            # Side steps oscillate within each stride. Check net body-frame travel and rotation.
            ok &= abs(seg["vy"] - vy) < .07 and abs(seg["vx"]) < .08 and abs(seg["yaw_rate"]) < .15
        else:
            ok &= seg["vx_mae"] < (.12 if vx else .08) and seg["yaw_mae"] < (.25 if w else .15)
    return dict(steps=len(rows), min_z=min_z, max_tilt_deg=max_tilt, passed=bool(ok), segments=report)


def _step(env, policy, viewer):
    action = policy(env.obs_buf)
    if not torch.isfinite(action).all():
        raise FloatingPointError('Invalid policy output')
    env.step(action)
    state = torch.cat((env.base_pos, env.base_lin_vel, env.base_ang_vel, env.projected_gravity), 1)
    if not torch.isfinite(state).all():
        raise FloatingPointError('Invalid simulator state')
    x, y, z, vx, vy, vz, wx, wy, yaw, gx, gy, gz = state[0].tolist()
    tilt = float(np.rad2deg(np.arccos(np.clip(-gz, -1., 1.))))
    if isinstance(env, MuJoCoEnv):
        height = float(env.data.qpos[2])
        qw, qx, qy, qz = env.data.qpos[3:7]
        heading = float(np.arctan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz)))
        failure, contact = env.failure, env.body_contact
    else:
        height = env.robot.get_pos()[0, 2].item()
        heading = torch.atan2(env.forward_world[0, 1], env.forward_world[0, 0]).item()
        failure = bool(env.termination_manager.failure_mask[0])
        contact = bool(env.termination_manager.body_contact[0])
    if viewer is not None:
        viewer.sync()
    return dict(x=x, y=y, z=z, world_z=height, heading=heading, vx=vx, vy=vy, yaw_rate=yaw,
                tilt_deg=tilt, failure=failure, body_contact=contact, peak_action=action.abs().max().item())


@torch.inference_mode()
def rollout(env, policy, profile, seconds, viewer=None, course=None, speed=.4):
    rows = []
    env.reset()
    if hasattr(policy, 'reset'):
        policy.reset()
    if course:
        # Start from rest. Allow time for retreat at the first riser and braking at the finish.
        seconds = 8 + 2 * (course.finish - course.start) / speed
        profile = [('stand', 0., 0., 0.), ('cross', speed, 0., 0.), ('stop', 0., 0., 0.)]
    for name, vx, vy, yaw in profile:
        duration = {'stand': .6, 'stop': 1.5}.get(name, seconds) if course else seconds
        env.set_commands(0, [vx, vy, yaw])
        for i in range(round(duration/env.dt)):
            row = _step(env, policy, viewer)
            rows.append(dict(t=(len(rows)+1)*env.dt, segment=name, relative_time=(i+1)*env.dt,
                             cmd_vx=vx, cmd_vy=vy, cmd_yaw=yaw, **row))
            if course:
                if row['failure'] or not .35 < row['y'] < course.width - .35:
                    return rows
                if name == 'cross' and row['x'] >= course.finish:
                    break
    return rows


def measure_course(rows, course):
    # Only the scorer sees the map and world pose. Require the full route, including the landing.
    crossed = [r for r in rows if r['segment'] == 'cross']
    stop = [r for r in rows if r['segment'] == 'stop']
    reached = bool(crossed and crossed[-1]['x'] >= course.finish)
    lateral = max(abs(r['y'] - course.width / 2) for r in rows)
    in_bounds = lateral < course.width / 2 - .35
    peak = max(r['world_z'] for r in rows)
    climbed = course.kind not in ('stairs', 'up') or peak >= course.rise * course.count + .30
    contacts = sum(r['body_contact'] for r in rows)
    tilt = max(r['tilt_deg'] for r in rows)
    failure = any(r['failure'] for r in rows)
    stable = (bool(stop) and stop[-1]['relative_time'] >= 1.49 and stop[-1]['tilt_deg'] < 10
              and stop[-1]['z'] > .30 and stop[-1]['x'] > course.last_edge + .3
              and np.hypot(stop[-1]['vx'], stop[-1]['vy']) < .1)
    timed_out = not reached and in_bounds and not failure
    brake_failed = reached and in_bounds and not failure and not stable
    causes = (('fall', failure), ('out_of_bounds', not in_bounds), ('timeout', timed_out),
              ('not_climbed', not climbed), ('brake_failed', brake_failed), ('body_contact', contacts))
    reason = next((name for name, occurred in causes if occurred), 'none')
    return dict(passed=reason == 'none', reached=reached, in_bounds=in_bounds, stopped=bool(stable),
                climbed=bool(climbed), timed_out=bool(timed_out), brake_failed=bool(brake_failed),
                failure_reason=reason, progress_m=float(max(r['x'] for r in rows) - course.start),
                failure=failure, non_wheel_contact_steps=contacts, steps=len(rows), x=rows[-1]['x'],
                peak_z=peak, max_tilt_deg=tilt, max_lateral_m=lateral,
                max_heading_deg=float(np.rad2deg(max(abs(r['heading']) for r in rows))),
                peak_vx=max(r['vx'] for r in rows), elapsed_s=rows[-1]['t'])


def compare_course_backends(genesis_report, mujoco_report):
    """Absolute differences for diagnostics only. Each engine keeps its own pass criteria."""
    def gap(key):
        return abs(genesis_report[key] - mujoco_report[key])

    return dict(passed_match=genesis_report['passed'] == mujoco_report['passed'],
                failure_reason_match=genesis_report['failure_reason'] == mujoco_report['failure_reason'],
                x_diff_m=gap('x'), progress_diff_m=gap('progress_m'), peak_z_diff_m=gap('peak_z'),
                max_tilt_diff_deg=gap('max_tilt_deg'), max_lateral_diff_m=gap('max_lateral_m'),
                max_heading_diff_deg=gap('max_heading_deg'), elapsed_diff_s=gap('elapsed_s'),
                contact_steps_diff=gap('non_wheel_contact_steps'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-e", "--exp_name", default="go2w_main")
    parser.add_argument("--log_dir", type=Path)
    parser.add_argument("--ckpt", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=["genesis", "mujoco", "both", "export"], default="both")
    parser.add_argument("--seconds", type=float, default=4., help="Duration of each test command")
    parser.add_argument("--show-viewer", action="store_true")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--keyboard", action="store_true", help="Drive the policy in a MuJoCo window")
    controls.add_argument("--gamepad", action="store_true", help="Interactive Genesis or MuJoCo control")
    parser.add_argument("--reuse-policy", action="store_true", help="Verify and reuse an existing TorchScript file")
    surface = parser.add_mutually_exclusive_group()
    surface.add_argument('--course', choices=['stairs', 'up', 'down', 'rough'], help='Travel along +X')
    parser.add_argument('--rise', type=float, default=Course.rise, help='Step height (m)')
    parser.add_argument('--tread', type=float, default=Course.tread, help='Step depth (m)')
    parser.add_argument('--steps', type=int, default=Course.count, help='Risers per flight')
    parser.add_argument('--relief', type=float, default=Course.relief, help='Peak to valley of the entire rough map (m)')
    parser.add_argument('--seed', type=int, default=Course.seed, help='Rough map seed')
    parser.add_argument('--speed', type=float, default=.4, help='Straight-line command in automatic courses (m/s)')
    surface.add_argument("--terrain", action="store_true", help="Use the shared evaluation height field")
    parser.add_argument("--strict", action="store_true", help="Fail if stability or tracking thresholds are missed")
    args = parser.parse_args()
    if args.keyboard and args.backend != "mujoco":
        parser.error("Use --keyboard with --backend mujoco")
    if args.keyboard or args.gamepad:
        if args.backend not in ("mujoco", "genesis") or args.strict:
            parser.error("Interactive control requires one simulator and cannot use --strict")
        args.show_viewer = True
    if args.seconds < 1:
        parser.error("--seconds must be >= 1")
    if args.course and not .15 <= args.speed <= .6:
        parser.error('Automatic course speed must be in [0.15, 0.6] m/s')
    course = None
    if args.course:
        try:
            course = Course(args.course, args.rise, args.tread, args.steps, args.relief, args.seed)
        except ValueError as exc:
            parser.error(str(exc))
    torch.set_num_threads(1)
    run = args.log_dir or LOGS / args.exp_name
    cfg = load_serialized_bundle(run / "cfgs.pkl")
    ckpt = args.ckpt
    if ckpt is None:
        ckpt = max(int(f.stem.split("_")[1]) for f in run.glob("model_*.pt"))
    if args.keyboard or args.gamepad:
        device = 'cpu' if args.backend == 'mujoco' else args.device
        if args.reuse_policy:
            path = export(run, ckpt, cfg, reuse=True)
            actor = torch.jit.load(str(path), map_location=device).eval()
        else:
            actor = torch.jit.script(load_actor(run, ckpt, cfg)).to(device)
        print(f"{args.backend} live control | {run} | model_{ckpt}.pt", flush=True)
        env = make_env(args.backend, cfg, device, True, args.terrain, course)
        try:
            if args.backend == 'mujoco':
                from locomotion.mujoco_teleop import play
                play(env, actor, cfg.commands, ckpt, gamepad=args.gamepad)
            else:
                from locomotion.genesis_teleop import play
                play(env, actor, cfg.commands)
        finally:
            env.close()
        return
    path = export(run, ckpt, cfg, args.reuse_policy)
    result = {"checkpoint": ckpt, "actor_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    print(path, result)
    if args.backend == "export":
        return
    profile = PROFILE
    if course:
        surface = course.label
        test = f'{surface}_{args.speed:g}mps'
        result.update(surface=surface, speed=args.speed)
    else:
        surface = cfg.terrain['eval'] if args.terrain else 'flat'
        test = f'{surface}_{args.seconds:g}s'
        result.update(surface=surface, seconds_per_command=args.seconds)
        if not args.terrain:
            profile = PROFILE + SIDE_PROFILE
    out = run / 'evaluation' / f'{ckpt}_{args.backend}_{test}'
    out.mkdir(exist_ok=True, parents=True)
    passed = True
    for backend in (["mujoco", "genesis"] if args.backend == "both" else [args.backend]):
        device = args.device if backend == "genesis" else "cpu"
        actor = torch.jit.load(str(path), map_location=device).eval()
        env = make_env(backend, cfg, device, args.show_viewer, args.terrain, course)
        viewer = None
        try:
            if args.show_viewer and backend == "mujoco":
                from locomotion.mujoco_teleop import ReplayViewer
                viewer = ReplayViewer(env)
            rows = rollout(env, actor, profile, args.seconds, viewer, course, args.speed)
        finally:
            if viewer is not None:
                viewer.close()
            env.close()
        with (out / f"{backend}_{ckpt}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        result[backend] = measure_course(rows, course) if course else measure(rows, profile, args.seconds)
        passed &= result[backend]["passed"]
        print(backend, result[backend])
    if args.backend == "both" and not course:
        gap = {}
        limits = [("vx", .08), ("yaw_rate", .15)]
        if profile != PROFILE:
            limits.append(("vy", .08))
        for key, limit in limits:
            gap[key] = max(abs(result["genesis"]["segments"][name][key] -
                               result["mujoco"]["segments"][name][key]) for name, _, _, _ in profile)
            passed &= gap[key] < limit
        result["max_segment_mean_gap"] = gap
    elif args.backend == "both" and course:
        result["course_backend_gap"] = compare_course_backends(result["genesis"], result["mujoco"])
        print('course_backend_gap', result['course_backend_gap'])
    result["passed"] = passed
    (out / f"evaluation_{ckpt}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.strict and not passed:
        raise SystemExit("Tracking or stability check failed")


if __name__ == "__main__":
    main()
