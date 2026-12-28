"""Command sampling utilities used by curriculum and domain randomisation."""

from __future__ import annotations

import torch




class CommandManager:
    """Maintain the command buffer and curriculum scaling ranges."""

    def __init__(self, env: "WheelLeggedEnv") -> None:
        self.env = env

    def init_command_ranges(self) -> None:
        self.env.command_ranges = torch.zeros(
            (self.env.num_envs, self.env.num_commands, 2), device=self.env.device, dtype=torch.float32
        )

        base_range = self.env.command_cfg["base_range"]
        lin_vel_x = self.env.command_cfg["lin_vel_x_range"]
        lin_vel_y = self.env.command_cfg["lin_vel_y_range"]
        ang_vel = self.env.command_cfg["ang_vel_range"]
        leg_length = self.env.command_cfg["leg_length_range"]

        self.env.command_ranges[:, 0, 0] = lin_vel_x[0] * base_range
        self.env.command_ranges[:, 0, 1] = lin_vel_x[1] * base_range
        self.env.command_ranges[:, 1, 0] = lin_vel_y[0] * base_range
        self.env.command_ranges[:, 1, 1] = lin_vel_y[1] * base_range
        self.env.command_ranges[:, 2, 0] = ang_vel[0] * base_range
        self.env.command_ranges[:, 2, 1] = ang_vel[1] * base_range

        for leg_idx in range(3, 7):
            self.env.command_ranges[:, leg_idx, 0] = leg_length[0]
            self.env.command_ranges[:, leg_idx, 1] = leg_length[1]

        self.env.scales = torch.full((self.env.num_envs, 2), base_range, device=self.env.device)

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
