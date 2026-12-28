"""Nominal joint positions and actuator torque limits."""
import torch


class RobotPropertiesManager:
    def __init__(self, env):
        self.env = env

    def _row(self, key):
        e = self.env
        return torch.tensor([e.env_cfg[key][name] for name in e.env_cfg["joint_names"]],
                            device=e.device, dtype=torch.float32)

    def init_robot_properties(self):
        e = self.env
        e.basic_default_dof_pos = self._row("default_joint_angles")
        e.init_dof_pos = self._row("joint_init_angles").expand(e.num_envs, -1)

    def init_force_limits(self):
        e = self.env
        limits = self._row("safe_force").repeat(e.num_envs, 1)
        e.robot.set_dofs_force_range(-limits, limits, e.motors_dof_idx)
