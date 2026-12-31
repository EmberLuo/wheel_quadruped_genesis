"""Replay 50 Hz amp_go2 joint targets through Go2W motors on flat ground."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from locomotion.mujoco_env import MuJoCoEnv
from locomotion.paths import DEFAULT_CONFIG
from locomotion.robot_model import WHEEL_RADIUS
from locomotion.training.configuration import load_config_bundle
from rsl_rl.modules.symmetry import CANONICAL_JOINTS
from .dataset import DT, save_clips
from .quality_filter import capture, filter_clip

# amp_go2: LF, RF, LH, RH with HAA, HFE, KFE. Go2W inserts a wheel after each calf.
LEG_MAP = {'LF': 'FL', 'RF': 'FR', 'LH': 'RL', 'RH': 'RR'}
LEG_JOINTS = [f'{leg}_{part}_joint' for leg in LEG_MAP.values() for part in ('hip', 'thigh', 'calf')]


def load_motion(path):
    raw = path.read_bytes()
    motion = json.loads(raw)
    frames = np.asarray(motion['Frames'], dtype=np.float64)
    if not abs(float(motion['FrameDuration']) - DT) < 1.e-6:
        raise ValueError('Expected 50 Hz Go2 motion')
    if frames.ndim != 2 or frames.shape[1] != 61 or not len(frames) or not np.isfinite(frames).all():
        raise ValueError('Expected finite 61-D amp_go2 frames')
    if not np.allclose(np.linalg.norm(frames[:, 3:7], axis=1), 1., atol=.01):
        raise ValueError('Invalid Go2 orientation')
    return frames, 'mujoco_go2_replay:' + hashlib.sha256(raw).hexdigest()


def adapt_legs(frames):
    """Preserve hip angle, sagittal direction and fractional extension of each leg."""
    hip, thigh, knee = frames[:, 7:19].reshape(-1, 4, 3).transpose(2, 0, 1)
    # Go2 has equal thigh and shank lengths. Go2W reaches the axle with unequal links.
    upper, lower = .213, .2264
    reach = (upper + lower) * np.cos(knee / 2)
    cos_knee = (reach ** 2 - upper ** 2 - lower ** 2) / (2 * upper * lower)
    if (np.abs(cos_knee) > 1.000001).any() or (knee > 0).any():
        raise ValueError('Incompatible Go2 knee angles')
    target = -np.arccos(cos_knee.clip(-1., 1.))
    offset = np.arctan2(lower * np.sin(target), upper + lower * np.cos(target))
    return np.stack((hip, thigh + knee / 2 - offset, target), axis=2).reshape(-1, 12)


@torch.inference_mode()
def replay(env, frames, regime, wheel_feedforward=False):
    names = env.cfg['joint_names']
    if tuple(names) != CANONICAL_JOINTS or env.dt != DT:
        raise ValueError('Expected canonical 50 Hz Go2W model')
    # root xyz/xyzw, leg q, feet xyz, body v/w, leg dq, feet velocity.
    vx, vy, yaw = frames[:, [31, 32, 36]].mean(0)
    commands = {'stand': (0., 0., 0.), 'strafe': (0., vy, 0.), 'spin': (0., 0., yaw),
                'forward': (vx, 0., 0.), 'reverse': (vx, 0., 0.), 'turn': (vx, 0., yaw)}
    if ((regime == 'forward' and vx <= .1) or (regime == 'reverse' and vx >= -.1)
            or (regime in ('turn', 'spin') and abs(yaw) <= .18)
            or (regime == 'turn' and abs(vx) <= .12)):
        return None, ['source motion does not match regime']
    cmd = commands[regime]
    env.reset()
    env.set_commands(0, cmd)
    legs = [names.index(name) for name in LEG_JOINTS]
    actions = torch.zeros(len(frames), 16)
    q = torch.as_tensor(adapt_legs(frames), dtype=torch.float32)
    actions[:, legs] = (q - env.io.nominal[:, legs]) / env.io.leg_scale
    if wheel_feedforward and regime in ('forward', 'reverse', 'turn'):
        actions[:, env.io.wheels] = torch.as_tensor(frames[:, 31:32], dtype=torch.float32) / (
            WHEEL_RADIUS * env.cfg['wheel_action_scale'])
    rows = []
    for action in actions:
        env.step(action[None])
        rows.append(capture(env))
        if env.failure or env.body_contact:
            return None, ['failure or body contact']
    return filter_clip(rows, regime, cmd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('motion', type=Path, nargs='+')
    parser.add_argument('--regime', choices=['stand', 'forward', 'reverse', 'turn', 'strafe', 'spin'], required=True)
    parser.add_argument('--wheel-feedforward', action='store_true')
    parser.add_argument('--merge', type=Path, help='Existing physical dataset to include')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    env = MuJoCoEnv(load_config_bundle(DEFAULT_CONFIG))
    clips = []
    try:
        for path in args.motion:
            frames, source = load_motion(path)
            states, reasons = replay(env, frames, args.regime, args.wheel_feedforward)
            print(path, reasons or f'pass {len(states)} frames')
            if states is not None:
                clips.append((args.regime, states, source))
    finally:
        env.close()
    if not clips:
        parser.exit(1, 'No Go2 replay passed screening. No dataset written.\n')
    save_clips(args.out, clips, merge=args.merge)


if __name__ == '__main__':
    main()
