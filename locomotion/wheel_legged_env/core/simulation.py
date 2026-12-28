"""Simulation state utilities for the wheel-legged environment."""

from __future__ import annotations

import torch
from genesis.utils.geom import (
    inv_quat,
    quat_to_xyz,
    transform_by_quat,
    transform_quat_by_quat,
)

from .utils import get_relative_terrain_pos


class SimulationManager:
    """Reads the low level state from Genesis and stores it on the environment."""

    def __init__(self, env: "WheelLeggedEnv") -> None:
        self.env = env

    def update_simulation_state(self) -> None:
        """Fetch the latest simulation buffers from Genesis and update tensors."""
        self.env.world_pos = self.env.robot.get_pos()
        self.env.base_pos[:] = get_relative_terrain_pos(
            self.env.world_pos, self.env.terrain_height, self.env.horizontal_scale
        )
        self.env.base_quat[:] = self.env.robot.get_quat()

        self.env.base_euler = quat_to_xyz(
            transform_quat_by_quat(
                torch.ones_like(self.env.base_quat) * self.env.inv_base_init_quat,
                self.env.base_quat,
            ),
            rpy=True,
            degrees=True,
        )

        inv_base_quat = inv_quat(self.env.base_quat)
        self.env.world_vel = self.env.robot.get_vel()
        self.env.base_lin_vel[:] = transform_by_quat(self.env.world_vel, inv_base_quat)
        self.env.base_lin_acc[:] = (self.env.base_lin_vel[:] - self.env.last_base_lin_vel[:]) / self.env.dt
        self.env.base_ang_vel[:] = transform_by_quat(self.env.robot.get_ang(), inv_base_quat)
        self.env.base_ang_acc[:] = (self.env.base_ang_vel[:] - self.env.last_base_ang_vel[:]) / self.env.dt
        self.env.projected_gravity = transform_by_quat(self.env.global_gravity, inv_base_quat)

        self.env.dof_pos[:] = self.env.robot.get_dofs_position(self.env.motors_dof_idx)
        self.env.dof_vel[:] = self.env.robot.get_dofs_velocity(self.env.motors_dof_idx)
        self.env.dof_force[:] = self.env.robot.get_dofs_force(self.env.motors_dof_idx)

        self.env.last_base_lin_vel[:] = self.env.base_lin_vel[:]
        self.env.last_base_ang_vel[:] = self.env.base_ang_vel[:]


__all__ = ["SimulationManager"]
