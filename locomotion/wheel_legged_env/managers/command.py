"""Command sampling utilities used by curriculum and domain randomisation."""

from __future__ import annotations

import torch


class CommandManager:
    """Maintain the command buffer and curriculum scaling ranges."""

    def __init__(self, env: "WheelLeggedEnv") -> None:
        self.env = env

    def init_command_ranges(self) -> None:
        e = self.env
        cfg = e.command_cfg
        bounds = [cfg['lin_vel_x_range'], cfg['lin_vel_y_range'], cfg['ang_vel_range']]
        e.command_ranges = torch.tensor(bounds, device=e.device, dtype=torch.float32).repeat(e.num_envs, 1, 1)
        # Interleave speed groups so every terrain gets both groups.
        self.fast = torch.arange(e.num_envs, device=e.device) % 5 == 0

    def resample_commands(self, envs_idx):
        e = self.env
        low, high = e.command_ranges[envs_idx].unbind(-1)
        commands = torch.lerp(low, high, torch.rand_like(low))
        commands[:, 1] *= commands[:, 0].abs() < 1.
        commands[:, :2] *= commands[:, :2].norm(dim=1, keepdim=True) > .2
        e.heading[envs_idx] = torch.empty_like(commands[:, 0]).uniform_(-torch.pi, torch.pi)
        e.commands[envs_idx] = commands

    def update_heading(self, ids=slice(None)):
        e = self.env
        forward = e.forward_world[ids]
        delta = e.heading[ids] - torch.atan2(forward[:, 1], forward[:, 0])
        e.commands[ids, 2] = (.5 * torch.atan2(delta.sin(), delta.cos())).clamp(-2., 2.)

__all__ = ["CommandManager"]
