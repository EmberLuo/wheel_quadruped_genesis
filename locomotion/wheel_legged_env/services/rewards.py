"""Named physical quantities with signed per-second weights, as in Genesis Go2."""
import math
import torch

from locomotion.robot_model import WHEEL_RADIUS, WHEEL_WIDTH, wheel_offset


def wheel_support(pos, quat, vel, ang, offset):
    """Cylinder support point, lateral slip speed and planar surface speed."""
    w, x, y, z = quat.unbind(-1)
    # Local +Y is the axle. Project gravity onto its normal plane for
    # the radial part of the arm, then account for the lower tire edge.
    axis = torch.stack((2 * (x*y - w*z), 1 - 2 * (x*x + z*z), 2 * (y*z + w*x)), -1)
    az = axis[..., 2:]
    radial = az * axis
    radial[..., 2] -= 1
    arm = axis * (offset - az.sign() * WHEEL_WIDTH / 2)
    arm = arm + WHEEL_RADIUS * torch.nn.functional.normalize(radial, dim=-1, eps=1e-6)
    tangent = torch.nn.functional.normalize(axis[..., :2], dim=-1, eps=1e-6)
    planar = (vel + torch.linalg.cross(ang, arm))[..., :2]
    return pos + arm, (planar * tangent).sum(-1).abs(), planar.norm(dim=-1)


class RewardFunctions:
    def __init__(self, env):
        self.env = env
        cfg = env.reward_cfg
        unknown = set(cfg) - {'weights', 'failure_cost', 'only_positive', 'swing_height_m'}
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
        self.use_torque = bool({'torques', 'mechanical_power_w'} & self.terms.keys())
        self.use_gait = bool({'gait_lateral_prior', 'gait_duty_imbalance', 'standstill_brake'} & self.terms.keys())
        self.use_wheels = self.use_gait or bool({'swing_deficit', 'lateral_slip'} & self.terms.keys())
        if self.use_wheels:
            self.offset = torch.tensor([wheel_offset(n) for n in env.env_cfg['foot_link']],
                                       device=env.device).view(1, -1, 1)
        if self.use_gait or 'swing_deficit' in self.terms:
            self.height = cfg['swing_height_m']
            if not math.isfinite(self.height) or self.height <= 0:
                raise ValueError('Expected positive swing_height_m')
        names = env.env_cfg['joint_names']
        self.hips = [i for i, name in enumerate(names) if "hip" in name]

    def compute_total_reward(self):
        e = self.env
        total = -self.failure_cost * e.termination_manager.failure_mask.float()
        if self.use_torque:
            self.torque = e.robot.get_dofs_control_force(e.motors_dof_idx)
        if self.use_wheels:
            r, ids = e.robot, e.feet_indices
            self.point, self.side_speed, self.swing_speed = wheel_support(
                r.get_links_pos(ids), r.get_links_quat(ids), r.get_links_vel(ids),
                r.get_links_ang(ids), self.offset)
            self.loaded = e.contact_force[:, ids, 2] > e.env_cfg['contact_threshold_n']
            if self.use_gait or 'swing_deficit' in self.terms:
                self.gap = e._clearance(self.point.flatten(0, 1))[:, 2].reshape_as(self.swing_speed)
            if self.use_gait:
                self._update_gait()
        values = {}
        for name, (fn, scale) in self.terms.items():
            values[name] = fn()
            total.add_(values[name], alpha=scale)
        if self.env.reward_cfg.get('only_positive'):
            total.clamp_min_(0.)
        return total, values

    def _update_gait(self):
        e = self.env
        vx, vy, yaw = e.commands.abs().unbind(1)
        level = e.projected_gravity[:, :2].norm(dim=1) < .25
        self.idle = (e.commands[:, :2].norm(dim=1) < .08) & (yaw < .08) & level
        self.lateral = (((vy - .05) / .1).clamp(0., 1.) * (1 - vx / .4).clamp_min(0.)
                        * (1 - yaw / .5).clamp_min(0.) * ~e.route_mask * ~e.braking * level)
        air = ~self.loaded
        touchdown = self.loaded & ~e.last_loaded
        duration = e.foot_air_time
        rel_y = e.axle_positions_body()[..., 1]
        liftoff = air & e.last_loaded
        e.swing_start_y.copy_(torch.where(liftoff, rel_y, e.swing_start_y))
        shift = (rel_y - e.swing_start_y) * e.commands[:, 1:2].sign()
        progress = (shift / .04).clamp(0., 1.)
        valid = touchdown & (duration >= .08) & (duration <= .45) & (e.swing_peak_gap >= .02)
        self.landing = (valid * (duration / .28).clamp_max(1.) * (e.swing_peak_gap / self.height).clamp(0., 1.)
                        * (.3 + .7 * progress))
        e.foot_air_time.add_(e.dt).mul_(air)
        e.foot_contact_time.add_(e.dt).mul_(self.loaded)
        fl, fr, rl, rr = self.loaded.unbind(1)
        diagonal = (fl & rr & ~fr & ~rl) | (fr & rl & ~fl & ~rr)
        self.diag_active = diagonal & (duration <= .35).all(1) & (air & (self.gap >= .015)).any(1)
        e.swing_peak_gap.copy_(torch.maximum(e.swing_peak_gap, self.gap) * air)
        # Do not count continuous rolling as part of lateral stance duty.
        alpha = (self.lateral[:, None] > .1) * (e.dt / 1.5)
        e.foot_air_ema.lerp_(air.float(), alpha)
        e.last_loaded.copy_(self.loaded)

    def _reward_gait_lateral_prior(self):
        return self.lateral * (.15 * self.diag_active + 3. * self.landing.mean(1))

    def _reward_gait_duty_imbalance(self):
        duty = self.env.foot_air_ema
        band = ((duty - .275).abs() - .125).clamp_min(0.).square().mean(1)
        imbalance = 4 * duty.var(1, unbiased=False)
        hanging = (self.env.foot_air_time - .35).clamp_min(0.).square().sum(1)
        flight = (self.loaded.sum(1) < 2).float()
        return self.lateral * (band + imbalance + hanging + flight)

    def _reward_standstill_brake(self):
        e = self.env
        return self.idle * (e.base_lin_vel[:, :2].square().sum(1) + .25 * e.base_ang_vel[:, 2].square()
                            + .02 * e.dof_vel[:, e.io.wheels].square().mean(1)
                            + .25 * (~self.loaded).float().mean(1))

    def _reward_lateral_slip(self):
        return (self.side_speed * self.loaded).mean(1)

    def _reward_swing_deficit(self):
        # Rolling cancels out at the tire surface. Bound the speed factor so
        # fast wheel spin cannot dominate the reward in flight.
        deficit = (1 - self.gap / self.height).clamp(0, 1)
        return (deficit.square() * self.swing_speed.clamp(max=1.) * ~self.loaded).mean(1)

    def _reward_tracking_planar(self):
        e = self.env
        dx, dy = (e.commands[:, :2] - e.base_lin_vel[:, :2]).unbind(1)
        forward, side = e.commands[:, :2].abs().unbind(1)
        # Narrow the lateral tolerance for slow sidesteps. Fade back to
        # the usual 0.5 m/s scale near standstill and at cruising speed.
        blend = (side / .12).clamp(max=1) * (1 - forward / .5).clamp(min=0)
        sigma = .5 + blend * ((.75 * side).clamp(.10, .5) - .5)
        tracking = torch.exp(-4 * dx.square() - (dy / sigma).square())
        if e.grid:
            # All straight routes run along world +X. Keep the original scale and
            # use the command that generated this transition, including arrival.
            moving = e.route_mask & (e.commands[:, 0] > 0)
            progress = (e.world_velocity[:, 0] / e.commands[:, 0].clamp_min(.2)).clamp(-1., 1.)
            route_score = .5 * (tracking + progress)
            route_score = torch.where(route_score > 0, route_score * e.grid.stall_scale(e), route_score)
            tracking = torch.where(moving, route_score, tracking)
        return tracking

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
        return (e.termination_manager.contact_peak[:, e.penalised_links] > .1).float().sum(1)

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
        idle = (e.commands[:, :2].norm(dim=1) < .1) & (e.commands[:, 2].abs() < .1)
        return offset.abs().sum(1) * idle

    def _reward_torques(self):
        return self.torque.square().sum(1)

    def _reward_tracking_ang_vel(self):
        e = self.env
        score = torch.exp(-((e.commands[:, 2] - e.base_ang_vel[:, 2]) / .5).square())
        if getattr(e, 'grid', None):
            moving = e.route_mask & (e.commands[:, 0] > 0)
            score = torch.where(moving, score * e.grid.stall_scale(e), score)
        return score

    def _reward_joint_action_rate(self):
        io = self.env.io
        return (io.filtered_actions - io.previous_filtered)[:, io.legs].square().sum(1)

    def _reward_wheel_action_rate(self):
        io = self.env.io
        return (io.filtered_actions - io.previous_filtered)[:, io.wheels].square().sum(1)

    def _reward_mechanical_power_w(self):
        return (self.torque * self.env.dof_vel).abs().sum(1)
