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
        bounds.extend([cfg['leg_length_range']] * 4)  # thigh angles, radians
        e.command_ranges = torch.tensor(bounds, device=e.device, dtype=torch.float32).repeat(e.num_envs, 1, 1)
        e.command_ranges[:, :3] *= cfg['base_range']
        e.scales = torch.full((e.num_envs, 2), float(cfg['base_range']), device=e.device)

    def resample_commands(self, envs_idx):
        e = self.env
        bounds = e.command_ranges[envs_idx]
        low, high = bounds.unbind(-1)
        commands = torch.lerp(low, high, torch.rand_like(low))
        # Include stops, pure turns and straight lines alongside combined commands.
        kind = torch.rand(len(envs_idx), device=e.device)
        commands[:, 0] *= kind >= 0.20
        commands[:, 1] *= kind >= 0.50
        commands[:, 2] *= ((kind >= 0.1) & (kind < 0.2)) | (kind >= 0.50)
        e.commands[envs_idx] = commands

    def set_commands(self, envs_idx, commands) -> None:
        self.env.commands[envs_idx] = torch.as_tensor(commands, device=self.env.device, dtype=torch.float32)


__all__ = ["CommandManager"]
