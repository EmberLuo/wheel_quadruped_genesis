"""Shared control-step failure criteria for the two simulators."""
import torch


def failed(cfg, dt, age, quat, contact_force):
    w, x, y, z = quat.unbind(-1)
    roll = torch.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y)).rad2deg()
    pitch = torch.asin((2 * (w*y - z*x)).clamp(-1, 1)).rad2deg()
    failure = (roll.abs() > cfg['termination_if_roll_greater_than']) | (
        pitch.abs() > cfg['termination_if_pitch_greater_than'])
    if cfg['termination_if_base_contact_plane_than']:
        failure |= contact_force > cfg.get('contact_threshold_n', 1.)
    return failure & (age > round(cfg.get('grace_s', .3) / dt))
