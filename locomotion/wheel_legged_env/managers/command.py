"""Command sampling utilities used by curriculum and domain randomisation."""

from __future__ import annotations

import torch


class CommandManager:
    """Maintain the command buffer and curriculum scaling ranges."""

    def __init__(self, env: "WheelLeggedEnv") -> None:
        self.env = env
        cfg = env.command_cfg
        self.spin = cfg.get('spin_fraction', 0.)
        self.stop = cfg.get('standstill_fraction', 0.)
        self.spin_to_stop = cfg.get('spin_to_stop_prob', 0.)
        speeds = cfg.get('lateral_speeds', [])
        self.speeds = torch.tensor(speeds, dtype=torch.float32, device=env.device)
        # Start with the three lowest speeds. Both directions must pass to expand.
        count = min(3, len(speeds)) if env.curriculum_cfg['enabled'] else len(speeds)
        env.lateral_bins = torch.tensor([count], device=env.device)
        # Accumulate score and sample count by direction and speed.
        env.lateral_stats = torch.zeros(2, len(speeds), 2, device=env.device)
        bounds = [cfg['lin_vel_x_range'], cfg['lin_vel_y_range'], cfg['ang_vel_range']]
        env.command_ranges = torch.tensor(bounds, device=env.device, dtype=torch.float32).repeat(env.num_envs, 1, 1)
        # Interleave speed groups so every terrain gets both groups.
        self.fast = torch.arange(env.num_envs, device=env.device) % 5 == 0

        self.has_lateral = bool(cfg.get('lateral_fraction', 0.))
        grid = env.grid
        if grid:
            rows = [grid.cfg['command_mix'][name] for name in grid.names]
            self.mix = self.speeds.new_tensor(rows).cumsum(1)[:, :3]
            self.has_lateral = any(w and row[2] for w, row in zip(grid.cfg['weights'], rows))
            # Every other route slot keeps the beginner speed range, even after
            # asynchronous resets. Family assignments never change during a run.
            self.slow_route = env.route_mask.cumsum(0) % 2 == 1

    def _route_targets(self, ids, angled):
        e = self.env
        low, high, angle = e.grid.profiles[e.stair_level[ids], 1:].unbind(1)
        slow = self.slow_route[ids]
        _, slow_low, slow_high, _ = e.grid.route_profiles[0]
        speed = torch.lerp(torch.where(slow, slow_low, low), torch.where(slow, slow_high, high), torch.rand_like(low))
        # Near-zero targets are lost in the residual yaw from a random spawn.
        offset = torch.empty_like(angle).uniform_(.5, 1.) * angle.deg2rad()
        offset = torch.where(torch.rand_like(angle) < .5, -offset, offset)
        return speed, offset.masked_fill(~angled, 0.)

    def _terrain_commands(self, ids, commands, heading, low, high):
        e = self.env
        thresholds = self.mix[e.tile_type[ids]]
        mode = (torch.rand_like(heading)[:, None] >= thresholds).sum(1)
        route = e.route_mask[ids]
        mixed = mode == 3
        if hasattr(e, 'route_open_loop'):
            # Routes keep the spawn draw for straight approaches. Free tiles redraw on each command.
            e.route_open_loop[ids] = torch.where(route, e.route_open_loop[ids] & ~mixed, mode < 2)
        # Free-tile straight commands keep zero yaw rate. Only mixed commands turn freely.
        forward = e.forward_world[ids]
        direction = torch.atan2(forward[:, 1], forward[:, 0])
        limit = torch.where(mode == 1, low[:, 0], high[:, 0])
        speed = torch.lerp(.2 * limit.sign(), limit, torch.rand_like(limit))
        route_speed, approach = self._route_targets(ids, mixed)
        commands[:, 0] = torch.where(route, route_speed, torch.where(mixed, commands[:, 0], speed))
        commands[:, 1:].masked_fill_((route | ~mixed)[:, None], 0.)
        heading = torch.where(route, approach, torch.where(mixed, heading, direction))
        return heading, (mode == 2) & ~route

    def _sample_lateral(self, commands, side):
        # Keep some coverage beyond the current curriculum frontier.
        e = self.env
        explore = torch.rand(len(commands), device=e.device) < .2
        bins = torch.where(explore, len(self.speeds), e.lateral_bins)
        index = (torch.rand(len(commands), device=e.device) * bins).long()
        sign = torch.where(torch.rand(len(commands), device=e.device) < .5, 1., -1.)
        commands.masked_fill_(side[:, None], 0.)
        commands[:, 1] = torch.where(side, sign * self.speeds[index], commands[:, 1])

    def resample_commands(self, ids):
        if not len(ids):
            return
        e = self.env
        low, high = e.command_ranges[ids].unbind(-1)
        commands = torch.lerp(low, high, torch.rand_like(low))
        commands[:, 1] *= commands[:, 0].abs() < 1.
        commands[:, :2] *= commands[:, :2].norm(dim=1, keepdim=True) > .2
        heading = torch.empty_like(commands[:, 0]).uniform_(-torch.pi, torch.pi)
        u = torch.rand_like(heading)
        if e.grid:
            heading, side = self._terrain_commands(ids, commands, heading, low, high)
        elif self.has_lateral:
            side = (u >= self.spin + self.stop) & (u < self.spin + self.stop + e.command_cfg['lateral_fraction'])
        if self.has_lateral:
            self._sample_lateral(commands, side)

        free = ~(e.route_mask[ids] | e.braking[ids])
        was_spinning = free & e.direct_yaw[ids] & (e.episode_lengths[ids] > 0)
        brake = was_spinning & (torch.rand_like(u) < self.spin_to_stop)
        spin = free & (u < self.spin) & ~brake
        stop = brake | (free & (u >= self.spin) & (u < self.spin + self.stop))
        e.direct_yaw[ids] = spin
        if e.grid:
            e.route_open_loop[ids] &= ~(spin | stop)
        commands.masked_fill_((spin | stop)[:, None], 0.)
        limit = torch.where(torch.rand_like(u) < .5, low[:, 2], high[:, 2])
        rate = torch.lerp(.25 * limit.sign(), limit, torch.rand_like(u))
        commands[:, 2] = torch.where(spin, rate, commands[:, 2])
        e.heading[ids] = heading
        e.commands[ids] = commands.masked_fill_(e.braking[ids, None], 0.)

    def lateral_directions(self):
        """Masks for pure left and right commands, in that order."""
        vx, vy, yaw = self.env.commands.unbind(1)
        return torch.stack((vy > 0, vy < 0)) & (vx == 0) & (yaw == 0)

    @property
    def lateral_limit(self):
        return self.speeds[self.env.lateral_bins - 1]

    def _route_heading(self, ids, offset):
        e = self.env
        dx, dy = (e.base_pos[ids, :2] - e.grid.centres(e, ids)).unbind(1)
        # Hold the approach angle to the first edge, then blend back over 0.5 m
        # of actual travel. Straight runs use lane correction from the start.
        blend = ((dx - e.grid.approach) / .5).clamp(0., 1.).masked_fill(offset == 0, 1.)
        # Aim down world +X inside the spawn jitter. Steer back from either side.
        correction = (dy.clamp(-.1, .1) - dy).clamp(-.3, .3)
        return torch.lerp(offset, correction, blend)

    def update_heading(self, ids=slice(None)):
        e = self.env
        forward = e.forward_world[ids]
        target = e.heading[ids]
        gain = .5
        if e.grid:
            route = e.route_mask[ids]
            target = torch.where(route, self._route_heading(ids, target), target)
            gain = torch.where(route, 2., gain)
        delta = target - torch.atan2(forward[:, 1], forward[:, 0])
        low, high = e.command_ranges[ids, 2].unbind(-1)
        yaw = (gain * torch.atan2(delta.sin(), delta.cos())).clamp(low, high)
        commands = e.commands[ids]
        vx = commands[:, 0]
        direct = e.direct_yaw[ids]
        # Lateral and standstill commands must stay at zero yaw despite heading drift.
        zero_yaw = (vx == 0) & ~direct
        if e.grid and hasattr(e, 'route_open_loop'):
            zero_yaw |= e.route_open_loop[ids]
        commands[:, 2] = torch.where(direct, commands[:, 2], yaw.masked_fill(zero_yaw, 0.))
        e.commands[ids] = commands.masked_fill_(e.braking[ids, None], 0.)

__all__ = ["CommandManager"]
