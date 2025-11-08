"""Command sampling utilities used by curriculum and domain randomisation."""

from __future__ import annotations

import torch

from ..core.utils import gs_rand_float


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

        self.env.lin_vel_error = torch.zeros((self.env.num_envs, 1), device=self.env.device, dtype=torch.float32)
        self.env.ang_vel_error = torch.zeros((self.env.num_envs, 1), device=self.env.device, dtype=torch.float32)
        self.env.height_error = torch.zeros((self.env.num_envs, 1), device=self.env.device, dtype=torch.float32)
        self.env.curriculum_lin_vel_scale = torch.zeros(
            (self.env.num_envs, 1), device=self.env.device, dtype=torch.float32
        )
        self.env.curriculum_ang_vel_scale = torch.zeros(
            (self.env.num_envs, 1), device=self.env.device, dtype=torch.float32
        )

    def resample_commands(self, envs_idx) -> None:
        for idx in envs_idx:
            for command_idx in range(self.env.num_commands):
                low = self.env.command_ranges[idx, command_idx, 0]
                high = self.env.command_ranges[idx, command_idx, 1]
                self.env.commands[idx, command_idx] = gs_rand_float(low, high, (), self.env.device)

    def set_commands(self, envs_idx, commands) -> None:
        self.env.commands[envs_idx] = torch.tensor(commands, device=self.env.device, dtype=torch.float32)


__all__ = ["CommandManager"]
