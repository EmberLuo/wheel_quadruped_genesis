"""Observation pipeline for the wheel-legged agent."""

from __future__ import annotations

import torch


class ObservationManager:
    """Convert raw simulation tensors into policy observations."""

    def __init__(self, env: "WheelLeggedEnv") -> None:
        self.env = env

    def compute_observations(self) -> torch.Tensor:
        """Compute the latest slice observation used for history stacking."""
        ang_vel = self.env.base_ang_vel * self.env.obs_scales["ang_vel"]
        gravity = self.env.projected_gravity
        rel_dof_pos = (
            self.env.dof_pos[:, self.env.joint_dof_idx_np] - self.env.default_dof_pos[:, self.env.joint_dof_idx_np]
        ) * self.env.obs_scales["dof_pos"]
        dof_vel = self.env.dof_vel * self.env.obs_scales["dof_vel"]
        actions = self.env.actions

        slice_obs = torch.cat([ang_vel, gravity, rel_dof_pos, dof_vel, actions], axis=-1)
        return slice_obs

    def update_history(self, slice_obs: torch.Tensor) -> torch.Tensor:
        """Update the rolling observation history buffer and append commands."""
        if self.env.history_length > 1:
            self.env.history_obs_buf[:, :-1, :] = self.env.history_obs_buf[:, 1:, :].clone()
        self.env.history_obs_buf[:, -1, :] = slice_obs

        obs_buf = torch.cat(
            [self.env.history_obs_buf, slice_obs.unsqueeze(1)], dim=1
        ).view(self.env.num_envs, -1)
        obs_buf = torch.cat([obs_buf, self.env.commands * self.env.commands_scale], axis=-1)
        return obs_buf


__all__ = ["ObservationManager"]
