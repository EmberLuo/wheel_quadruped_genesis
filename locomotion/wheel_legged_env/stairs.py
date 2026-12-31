"""Terrain assignment, curriculum and evaluation of training episodes."""
import math

import torch

from ..terrain import ROUTE_START
from .geometry import TrainingGeometry


class RoughGrid(TrainingGeometry):
    # Spawn yaw (deg), min/max speed (m/s), approach yaw (deg).
    route_profiles = ((5., .35, .60, 5.), (15., .25, .80, 10.), (35., .20, 1., 15.))

    def assign(self, n):
        # Keep families fixed. A descent must never promote an uphill episode.
        quantile = (torch.arange(n, device=self.device) + .5) / n
        weights = torch.tensor(self.cfg['weights'], device=self.device)
        return torch.searchsorted(weights.cumsum(0), quantile, right=True).clamp_max(len(self.names) - 1)

    def initialize(self, env):
        family = env.tile_type
        env.route_mask = family >= ROUTE_START
        profiles = [self.route_profiles[self.route_stage(i)] for i in range(len(self.rises))]
        self.profiles = self.rises.new_tensor(profiles)
        env.terrain_buf = family != self.FLAT
        self.initial = env.curriculum_cfg['max_init_level'] + 1
        # Interleave the review slots so even long, difficult episodes cannot
        # starve a family of easy examples. The other slots sample at reset.
        # Count within a family so that a small batch with a single slot for
        # one terrain never locks that slot into review for the whole run.
        self.family_counts = family.bincount(minlength=len(self.names))
        self.stair_families = family.new_tensor([self.MOUNTAIN, self.PIT, *range(ROUTE_START, len(self.names))])
        first = self.family_counts.cumsum(0) - self.family_counts
        idx = torch.arange(env.num_envs, device=self.device) - first[family]
        fraction = self.cfg['review_fraction']
        self.review = env.terrain_buf & ((idx * fraction).floor() < ((idx + 1) * fraction).floor())
        self.explore = self.cfg['explore_fraction'] / (1 - fraction)
        if env.curriculum_cfg['enabled']:
            env.frontier.random_(self.initial)
            env.frontier.masked_fill_(~env.terrain_buf, 0)
            env.stair_level.copy_(env.frontier)
        self.stop_steps = max(1, round(1.5 / env.dt))
        self.open_loop_fraction = float(self.cfg.get('open_loop_fraction', 0.))
        self.stall_advance_m = .08
        self.stall_grace_steps = max(1, round(2. / env.dt))
        self.stall_ramp_steps = max(1, round(1. / env.dt))

    def spawn(self, env, ids):
        counts = self._variant_counts[env.tile_type[ids], env.stair_level[ids]]
        env.route_variant[ids] = (torch.rand(len(ids), device=self.device) * counts).long()
        origin = self.centres(env, ids)
        route = env.route_mask[ids]
        env.base_pos[ids, :2] = origin + torch.empty_like(origin).uniform_(-.1, .1)
        env.base_pos[ids, 2] = 0
        env.base_pos[ids, 2] = env.base_init_pos[2] - env._clearance(env.base_pos[ids])[:, 2]
        # Face +X on a route. Free tiles still train all directions.
        open_loop = route & (torch.rand(len(ids), device=self.device) < self.open_loop_fraction)
        env.route_open_loop[ids] = open_loop
        angle = self.profiles[env.stair_level[ids], 0]
        angle = torch.where(open_loop, angle.clamp_max(3.), angle)
        half = torch.empty_like(angle).uniform_(-math.pi / 2, math.pi / 2)
        half *= torch.where(route, angle / 180., 1.)
        env.base_quat[ids, 0] = half.cos()
        env.base_quat[ids, 3] = half.sin()
        env.braking[ids] = False
        env.stop_ticks[ids] = 0
        env.had_contact[ids] = False
        env.route_progress_x[ids] = env.base_pos[ids, 0] - origin[:, 0]
        env.stall_ticks[ids] = 0

    def set_deadline(self, env, ids):
        # The last long flight can take more than 20 s even with perfect tracking.
        distance = self.finish(env, ids)
        speed = env.commands[ids, 0].clamp_min(.2)
        env.route_limit[ids] = ((8 + 2 * distance / speed) / env.dt).ceil().long()

    def stall_scale(self, env):
        excess = (env.stall_ticks - self.stall_grace_steps).clamp_min(0).float()
        return (1. - excess / self.stall_ramp_steps).clamp(0., 1.)

    def check(self, env, manager):
        """Consume one post-physics sample, before reward or command changes."""
        route = env.route_mask
        dx, dy = (env.base_pos[:, :2] - self.centres(env)).unbind(1)
        finish = self.finish(env)
        outside = route & ((dy.abs() >= 1.15) | (dx < -self.back_limit) | (dx > finish + self.overshoot))
        env.had_contact |= manager.body_contact
        # Only steps actually taken under the stop command count as braking.
        env.stop_ticks += env.braking.long()
        env.braking |= route & (dx >= finish)
        # A last-tick arrival still gets the full braking window. Reversing and
        # returning to a previous position cannot refresh the progress clock.
        moving = route & ~env.braking
        advanced = moving & (dx >= env.route_progress_x + self.stall_advance_m)
        env.route_progress_x = torch.where(advanced, dx, env.route_progress_x)
        env.stall_ticks = torch.where(moving & ~advanced, env.stall_ticks + 1, 0)
        manager.off_route = outside
        manager.route_expired = moving & (env.episode_lengths >= env.route_limit)
        manager.failure_mask |= outside | manager.route_expired

        stopped = route & (env.stop_ticks >= self.stop_steps)
        stable = ((env.projected_gravity[:, 2] < -math.cos(math.radians(10)))
                  & (env.base_pos[:, 2] > .30) & (env.world_velocity[:, :2].norm(dim=1) < .1))
        braked_ok = stable & (dx > finish - .2)
        crossed = stopped & braked_ok & ~env.had_contact
        manager.brake_failed = stopped & ~manager.failure_mask & ~braked_ok
        free_done = torch.maximum(dx.abs(), dy.abs()) >= finish
        manager.passed = torch.where(route, crossed, free_done) & ~manager.failure_mask
        return torch.where(route, stopped, free_done | (env.episode_length_buf >= env.max_episode_length))

    def promote(self, env, ids):
        if not env.curriculum_cfg['enabled']:
            return
        rows = ids[env.terrain_buf[ids]]
        passed = env.termination_manager.passed[rows]
        distance = (env.base_pos[rows, :2] - self.centres(env, rows)).norm(dim=1)
        frontier = env.frontier[rows]
        # Failed probes do not undo progress on the current level.
        short = env.route_mask[rows] | (distance < .5 * env.travel_budget[rows])
        down = ~passed & short & (env.stair_level[rows] == frontier)
        frontier = (frontier + passed.long() - down.long()).clamp(0, len(self.rises) - 1)
        review = self.review[rows]
        probe = torch.rand(len(rows), device=self.device) < self.explore
        env.frontier[rows] = torch.where(review, 0, frontier)
        env.stair_level[rows] = torch.where(review, torch.randint_like(frontier, self.initial),
                                            (frontier + probe.long()).clamp_max(len(self.rises) - 1))
