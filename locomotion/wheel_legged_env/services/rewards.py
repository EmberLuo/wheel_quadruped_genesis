"""Named physical quantities with signed per-second weights, as in Genesis Go2."""
import math
import torch


class RewardFunctions:
    def __init__(self, env):
        self.env = env
        cfg = env.reward_cfg
        unknown = set(cfg) - {'weights', 'failure_cost', 'only_positive'}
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
        self.hips = [i for i, name in enumerate(names) if "hip" in name]

    def compute_total_reward(self):
        failure = self.env.termination_manager.failure_mask
        total = -self.failure_cost * failure.float()
        values = {}
        for name, (fn, scale) in self.terms.items():
            values[name] = fn()
            total.add_(values[name], alpha=scale)
        if self.env.reward_cfg.get('only_positive'):
            total.clamp_min_(0.)
        return total, values

    def _reward_tracking_planar(self):
        e = self.env
        return torch.exp(-4 * (e.commands[:, :2] - e.base_lin_vel[:, :2]).square().sum(1))

    def _reward_body_height(self):
        return (self.env.terrain_scan.mean(1) - .4).square()

    def _reward_angular_xy(self):
        return self.env.base_ang_vel[:, :2].square().sum(1)

    def _reward_hip_pos(self):
        e = self.env
        return (e.dof_pos - e.basic_default_dof_pos)[:, self.hips].square().sum(1)

    def _reward_leg_acc(self):
        e = self.env
        return ((e.dof_vel - e.last_dof_vel)[:, e.io.legs] / e.dt).square().sum(1)

    def _reward_wheel_acc(self):
        e = self.env
        return ((e.dof_vel - e.last_dof_vel)[:, e.io.wheels] / e.dt).square().sum(1)

    def _reward_leg_vel(self):
        e = self.env
        return e.dof_vel[:, e.io.legs].square().sum(1)

    def _reward_collision(self):
        e = self.env
        return (e.contact_force[:, e.penalised_links].norm(dim=-1) > .1).float().sum(1)

    def _reward_vertical_speed(self):
        return self.env.base_lin_vel[:, 2].square()

    def _reward_body_tilt(self):
        return self.env.projected_gravity[:, :2].square().sum(1)

    def _reward_stumble(self):
        e = self.env
        force = e.contact_force[:, e.feet_indices]
        return (force[:, :, :2].norm(dim=-1) > 4 * force[:, :, 2].abs()).any(1).float()

    def _reward_joint_error(self):
        e = self.env
        return (e.dof_pos - e.basic_default_dof_pos)[:, e.io.legs].square().sum(1)

    def _reward_stationary(self):
        e = self.env
        offset = (e.dof_pos - e.basic_default_dof_pos)[:, e.io.legs]
        return offset.abs().sum(1) * (e.commands[:, :2].norm(dim=1) < .1)

    def _reward_torques(self):
        e = self.env
        return e.robot.get_dofs_control_force(e.motors_dof_idx).square().sum(1)

    def _reward_tracking_ang_vel(self):
        e = self.env
        return torch.exp(-((e.commands[:, 2] - e.base_ang_vel[:, 2]) / .5).square())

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
