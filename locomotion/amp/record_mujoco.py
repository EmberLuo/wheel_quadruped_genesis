"""Record screened 50 Hz trajectories from one or more trusted Go2W runs."""
import argparse
from collections import Counter
import hashlib
from itertools import product
from pathlib import Path

import torch

from locomotion.mujoco_env import MuJoCoEnv
from locomotion.policy_export import load_actor
from locomotion.training.configuration import load_serialized_bundle
from rsl_rl.modules.symmetry import CANONICAL_JOINTS
from .dataset import DT, save_clips
from .quality_filter import capture, filter_clip

ZERO = (0., 0., 0.)


def cases():
    yield 'stand', ZERO, ZERO
    for v in (.35, .6, .9, -.35, -.6):
        yield 'forward' if v > 0 else 'reverse', ZERO, (v, 0., 0.)
        yield 'brake', (v, 0., 0.), ZERO
    for sign in (-1., 1.):
        for v in (.14, .16, .18, .2, .24):
            yield 'strafe', ZERO, (0., sign * v, 0.)
        for w in (.25, .3, .33, .35, .39, .4, .5):
            yaw = sign * w
            yield 'turn', ZERO, (.35, 0., yaw)
            yield 'spin', ZERO, (0., 0., yaw)
            yield 'spin_stop', (0., 0., yaw), ZERO


def timings(name):
    # (initial stance, lead-in, ramp), in seconds. Only spin_stop needs a wider search.
    if name == 'spin_stop':
        return product((.6, .8, 1.1, 1.3), (3.2, 3.6, 4.), (.4, .8))
    warmups = (.6, .8, 1.1) if name in ('strafe', 'spin', 'turn') else (.8,)
    return product(warmups, (3.6,), (.8,))


def drive(env, actor, command, seconds, *, ramp_seconds=0., hip_scale=1.):
    rows = []
    ramp = round(ramp_seconds / DT)
    for i in range(round(seconds / DT) + ramp):
        if i <= ramp:
            env.set_commands(0, command if i == ramp else [v * (i + 1) / ramp for v in command])
        action = actor(env.obs_buf)
        if not torch.isfinite(action).all():
            raise FloatingPointError('Invalid policy output')
        if hip_scale != 1.:
            limit = .42 / env.cfg['hip_action_scale']
            action[:, ::4] = (action[:, ::4] * hip_scale).clamp(-limit, limit)
        env.step(action)
        rows.append(capture(env))
        if env.failure or env.body_contact:
            break
    return rows


@torch.inference_mode()
def record(run, ckpt, directions, hip_scale=1.):
    cfg = load_serialized_bundle(run / 'cfgs.pkl')
    if tuple(cfg.environment['joint_names']) != CANONICAL_JOINTS or cfg.environment['control_dt'] != DT:
        raise ValueError('Expected canonical 50 Hz Go2W policy')
    model = run / f'model_{ckpt}.pt'
    with model.open('rb') as file:
        kind = 'mujoco_policy' if hip_scale == 1. else 'mujoco_policy_guarded'
        source = kind + ':' + hashlib.file_digest(file, 'sha256').hexdigest()
    actor = load_actor(run, ckpt, cfg)
    env = MuJoCoEnv(cfg)
    clips = []
    try:
        for name, pre, cmd in cases():
            if hip_scale != 1. and name != 'strafe':
                continue
            for warmup, lead, ramp in timings(name):
                env.reset()
                stance = drive(env, actor, ZERO, warmup)
                if any(r['failure'] or r['contact'] for r in stance):
                    raise ValueError(f'{run}: unsafe initial stance')
                if pre != ZERO:
                    prefix = drive(env, actor, pre, lead, ramp_seconds=ramp)
                    initial = 'spin' if pre[2] else 'forward' if pre[0] > 0 else 'reverse'
                    _, reasons = filter_clip(prefix, initial, pre, require_end=True, require_lift=False)
                    if reasons:
                        print(run.name, name, pre, 'reject lead-in', reasons)
                        continue
                    rows = drive(env, actor, cmd, 3.)
                else:
                    rows = drive(env, actor, cmd, 4., ramp_seconds=.8, hip_scale=hip_scale)
                frames, reasons = filter_clip(rows, name, cmd)
                target = cmd if pre == ZERO else pre
                print(run.name, name, target, warmup, lead, ramp, hip_scale, reasons or f'pass {len(frames)}', flush=True)
                if frames is not None:
                    clips.append((name, frames, source))
                    if target[1] or target[2]:
                        directions[name, '+' if (target[1] or target[2]) > 0 else '-'] += 1
    finally:
        env.close()
    return clips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, action='append', required=True)
    parser.add_argument('--ckpt', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--offline-hip-scale', type=float, default=1.,
                        help='Add extra strafe trials with scaled hip actions and a 0.42 rad target limit')
    args = parser.parse_args()
    if not 0 < args.offline_hip_scale <= 1.:
        parser.error('Expected a hip scale in (0, 1]')
    torch.set_num_threads(1)
    directions = Counter()
    clips = [clip for run in args.run for clip in record(run, args.ckpt, directions)]
    if args.offline_hip_scale != 1.:
        for run in args.run:
            clips.extend(record(run, args.ckpt, directions, args.offline_hip_scale))
    print('Accepted directions', directions)
    for name in ('strafe', 'turn', 'spin', 'spin_stop'):
        if not (directions[name, '+'] and directions[name, '-']):
            print(name, 'missing direction, requires symmetry_aug')
    passed = Counter(c[0] for c in clips)
    print('Accepted clips', passed)
    missing = {name for name, _, _ in cases()} - passed.keys()
    if missing:
        raise ValueError(f'No accepted demonstrations for {sorted(missing)}. Supply more runs.')
    save_clips(args.out, clips)


if __name__ == '__main__':
    main()
