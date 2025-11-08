"""Robot property initialisation helpers."""

from __future__ import annotations

import numpy as np
import torch
import genesis as gs


class RobotPropertiesManager:
    """Populate robot state tensors and hardware properties on environment start-up."""

    def __init__(self, env: "WheelLeggedEnv") -> None:
        self.env = env

    def init_robot_properties(self) -> None:
        """Initialize default DOF positions for the robot."""
        self.env.basic_default_dof_pos = torch.tensor(
            [self.env.env_cfg["default_joint_angles"][name] for name in self.env.env_cfg["joint_names"]],
            device=self.env.device,
            dtype=gs.tc_float,
        )

        default_dof_pos_list = [
            [self.env.env_cfg["default_joint_angles"][name] for name in self.env.env_cfg["joint_names"]]
            for _ in range(self.env.num_envs)
        ]
        self.env.default_dof_pos = torch.tensor(
            default_dof_pos_list, device=self.env.device, dtype=gs.tc_float
        )

        init_dof_pos_list = [
            [self.env.env_cfg["joint_init_angles"][name] for name in self.env.env_cfg["joint_names"]]
            for _ in range(self.env.num_envs)
        ]
        self.env.init_dof_pos = torch.tensor(
            init_dof_pos_list, device=self.env.device, dtype=gs.tc_float
        )

    def init_dof_limits(self) -> None:
        """Initialize joint limits for all controllable DOFs."""
        lower = []
        upper = []
        for name in self.env.env_cfg["joint_names"]:
            if name in self.env.env_cfg["dof_limit"]:
                lower.append(self.env.env_cfg["dof_limit"][name][0])
                upper.append(self.env.env_cfg["dof_limit"][name][1])
            else:
                lower.append(float("-inf"))
                upper.append(float("inf"))

        self.env.dof_pos_lower = torch.tensor(lower, device=self.env.device)
        self.env.dof_pos_upper = torch.tensor(upper, device=self.env.device)

    def init_force_limits(self) -> None:
        """Apply force/torque limits to the simulated robot joints."""
        lower = np.array(
            [[-self.env.env_cfg["safe_force"][name] for name in self.env.env_cfg["joint_names"]]
             for _ in range(self.env.num_envs)]
        )
        upper = np.array(
            [[self.env.env_cfg["safe_force"][name] for name in self.env.env_cfg["joint_names"]]
             for _ in range(self.env.num_envs)]
        )

        self.env.robot.set_dofs_force_range(
            lower=torch.tensor(lower, device=self.env.device, dtype=torch.float32),
            upper=torch.tensor(upper, device=self.env.device, dtype=torch.float32),
            dofs_idx_local=self.env.motors_dof_idx,
        )


__all__ = ["RobotPropertiesManager"]
