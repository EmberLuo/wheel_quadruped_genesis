"""Training-only reflection across the Go2W body XZ plane."""
from functools import lru_cache

import torch

from .dream import FRAME, HISTORY, VELOCITY


CANONICAL_JOINTS = tuple(f'{leg}_{part}_joint' for leg in ('FL', 'FR', 'RL', 'RR')
                         for part in ('hip', 'thigh', 'calf', 'foot'))
JOINT_PERM = torch.arange(16) ^ 4  # FL <-> FR and RL <-> RR
JOINT_SIGN = torch.tensor([-1., 1., 1., 1.] * 4)
# Angular velocity is axial. Gravity, linear velocity and translation are polar.
# The last four joint blocks are q - nominal, dq, q and filtered actions.
FRAME_PERM = torch.cat([torch.arange(9)] + [i + JOINT_PERM for i in (9, 25, 41, 57)])
FRAME_SIGN = torch.cat((torch.tensor([-1., 1., -1., 1., -1., 1., 1., -1., -1.]), JOINT_SIGN.repeat(4)))
VEL_SIGN = torch.tensor([1., -1., 1.])


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def _maps(device, dtype):
    return (JOINT_PERM.to(device), JOINT_SIGN.to(device, dtype),
            FRAME_PERM.to(device), FRAME_SIGN.to(device, dtype), VEL_SIGN.to(device, dtype))


def mirror_action(actions):
    perm, sign, _, _, _ = _maps(actions.device, actions.dtype)
    return actions.index_select(-1, perm) * sign


def mirror_frame(frame):
    _, _, perm, sign, _ = _maps(frame.device, frame.dtype)
    return frame.index_select(-1, perm) * sign


def mirror_obs(obs):
    return mirror_frame(obs.reshape(-1, HISTORY + 1, FRAME)).reshape_as(obs)


def mirror_velocity(velocity):
    return velocity * _maps(velocity.device, velocity.dtype)[-1]


def mirror_dream_privileged(privileged):
    """Only Dream's velocity label changes. Never pass this to the critic."""
    result = privileged.clone()
    result[:, VELOCITY] = mirror_velocity(privileged[:, VELOCITY])
    return result


@torch.no_grad()
def mirror_std_inplace(std):
    perm = _maps(std.device, std.dtype)[0]
    std.copy_(.5 * (std + std.index_select(-1, perm)))


AMP_OBS_DIM = 30
AMP_TRANSITION_DIM = 2 * AMP_OBS_DIM
AMP_LAYOUT = 'leg_q_v_w_leg_dq_v1'
LEG_PERM = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
LEG_SIGN = [-1., 1., 1.] * 4
AMP_PERM = torch.tensor([*LEG_PERM, *range(12, 18), *(18 + i for i in LEG_PERM)])
AMP_SIGN = torch.tensor([*LEG_SIGN, 1., -1., 1., -1., 1., -1., *LEG_SIGN])


@lru_cache(maxsize=8)
@torch.inference_mode(False)
def _amp_maps(device, dtype):
    return AMP_PERM.to(device), AMP_SIGN.to(device, dtype)


def mirror_amp_state(state):
    """Reflect leg angles, trunk linear and angular velocity, and leg rates."""
    perm, sign = _amp_maps(state.device, state.dtype)
    return state.index_select(-1, perm) * sign


def mirror_amp_transition(transition):
    return mirror_amp_state(transition.reshape(-1, 2, AMP_OBS_DIM)).reshape_as(transition)
