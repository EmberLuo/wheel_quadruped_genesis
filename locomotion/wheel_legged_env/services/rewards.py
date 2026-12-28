"""Named physical quantities with signed per-second weights, as in Genesis Go2."""
import math
import torch


class RewardFunctions:
    def __init__(self, env):
        self.env = env
        cfg = env.reward_cfg
        unknown = set(cfg) - {'weights', 'failure_cost'}
        if unknown:
            raise ValueError(f'Unsupported reward options: {sorted(unknown)}')
        self.failure_cost = float(cfg['failure_cost'])
        if not math.isfinite(self.failure_cost) or self.failure_cost < 0:
            raise ValueError('failure_cost must be finite and nonnegative')
        self.terms = {}
        for name, weight in cfg['weights'].items():
            fn = getattr(self, '_reward_' + name, None)
            if fn is None or not math.isfinite(weight):
                raise ValueError(f'Invalid reward {name}={weight}')
            if weight:
                self.terms[name] = (fn, weight * env.dt)
        names = env.env_cfg['joint_names']
        self.thighs = [names.index(f'{leg}_thigh_joint') for leg in ('FL', 'FR', 'RL', 'RR')]

    def compute_total_reward(self):
        failure = self.env.termination_manager.failure_mask
        total = -self.failure_cost * failure.float()
        values = {}
        for name, (fn, scale) in self.terms.items():
            values[name] = fn()
            total.add_(values[name], alpha=scale)
        return total, values

    def _reward_tracking_lin_x_vel(self):
        e = self.env
        return torch.exp(-((e.commands[:, 0] - e.base_lin_vel[:, 0]) / .25).square())

    def _reward_tracking_lin_y_vel(self):
        e = self.env
        return torch.exp(-((e.commands[:, 1] - e.base_lin_vel[:, 1]) / .1).square())

    def _reward_tracking_ang_vel(self):
        e = self.env
        return torch.exp(-((e.commands[:, 2] - e.base_ang_vel[:, 2]) / .4).square())

    def _reward_rolling(self):
        # Longitudinal rolling residual at each contacting wheel. No commanded yaw prior.
        e = self.env
        local_x = e.robot.get_links_vel(e.feet_indices) @ e.forward_world.unsqueeze(-1)
        tread = e.dof_vel[:, e.io.wheels] * .086
        contact = e.contact_force[:, e.feet_indices].norm(dim=-1) > 1.
        return (contact * torch.exp(-((local_x.squeeze(-1) - tread) / .32).square())).mean(1)

    def _reward_thigh_angle(self):
        e = self.env
        return torch.exp(-((e.dof_pos[:, self.thighs] - e.commands[:, 3:7]) / .1).square().mean(1))

    def _reward_leg_posture(self):
        e = self.env
        offset = (e.dof_pos - e.basic_default_dof_pos)[:, e.io.legs]
        return torch.exp(-(offset / .25).square().mean(1))

    def _reward_projected_gravity(self):
        return (-self.env.projected_gravity[:, 2]).clamp(0, 1).pow(4)

    def _reward_ang_vel_xy(self):
        return torch.exp(-self.env.base_ang_vel[:, :2].square().sum(1))

    def _reward_lin_vel_z(self):
        return torch.exp(-(self.env.base_lin_vel[:, 2] / .3).square())

    def _reward_joint_action_rate(self):
        io = self.env.io
        return (io.filtered_actions - io.previous_filtered)[:, io.legs].square().sum(1)

    def _reward_wheel_action_rate(self):
        io = self.env.io
        return (io.filtered_actions - io.previous_filtered)[:, io.wheels].square().sum(1)

    def _reward_mechanical_power_w(self):
        e = self.env
        torque = e.robot.get_dofs_control_force(e.motors_dof_idx)
        return (torque * e.dof_vel).abs().sum(1)

    def _reward_survive(self):
        return (~self.env.termination_manager.failure_mask).float()
