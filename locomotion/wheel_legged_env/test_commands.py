"""Terrain command sampling and heading control without a running simulator."""
import unittest
from types import SimpleNamespace

import torch

from locomotion.config import load_config
from locomotion.paths import DEFAULT_CONFIG
from locomotion.terrain import ROUTE_START, TRAINING_FAMILIES
from locomotion.wheel_legged_env.managers.command import CommandManager
from locomotion.wheel_legged_env.services.progression import CurriculumLearning
from locomotion.wheel_legged_env.stairs import RoughGrid


def make_env(tiles, mix=None, *, specials=False):
    cfg = load_config(DEFAULT_CONFIG)
    if not specials:  # Isolate the underlying per-family mix.
        cfg['commands'].update(spin_fraction=0., standstill_fraction=0.)
    stairs = cfg['terrain']['stairs']
    # Dictionary insertion order must not determine the terrain index.
    stairs['command_mix'] = dict(reversed(stairs['command_mix'].items()))
    if mix:
        stairs['command_mix'].update(mix)
    grid = RoughGrid(stairs, 'cpu')
    n = len(tiles)
    e = SimpleNamespace(device='cpu', num_envs=n, command_cfg=cfg['commands'],
                        curriculum_cfg=cfg['curriculum'], grid=grid)
    e.tile_type = torch.as_tensor(tiles)
    e.dt = .02
    e.stair_level = torch.zeros(n, dtype=torch.long)
    e.route_variant = torch.zeros_like(e.stair_level)
    e.route_open_loop = torch.zeros(n, dtype=torch.bool)
    e.frontier = torch.zeros_like(e.stair_level)
    grid.initialize(e)
    e.stair_level.zero_()
    e.command_manager = CommandManager(e)
    e.braking = torch.zeros(n, dtype=torch.bool)
    e.direct_yaw = torch.zeros(n, dtype=torch.bool)
    e.episode_lengths = torch.zeros(n, dtype=torch.long)
    e.commands = torch.zeros(n, 3)
    e.forward_world = torch.tensor([[1., 0., 0.]]).repeat(n, 1)
    e.heading = torch.zeros(n)
    e.base_pos = torch.zeros(n, 3)
    e.base_pos[:, :2] = grid.centres(e)
    return e


class CommandTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(43)

    def test_spin_stop_and_mid_episode_brake(self):
        e = make_env(torch.arange(10).repeat_interleave(2000), specials=True)
        manager = e.command_manager
        ids = torch.arange(e.num_envs)
        manager.resample_commands(ids)
        manager.update_heading()
        prev = e.commands.clone()
        spin = e.direct_yaw.clone()
        stop = (prev == 0).all(1)
        free = ~e.route_mask
        self.assertFalse((spin | stop)[~free].any())
        self.assertTrue((prev[~free, 0] > 0).all())
        self.assertAlmostEqual(spin[free].float().mean().item(), .15, delta=.015)
        self.assertAlmostEqual(stop[free].float().mean().item(), .08, delta=.015)
        self.assertTrue((prev[spin, 2].abs() >= .25).all())
        self.assertFalse(prev[spin, :2].any())
        for _ in range(4):
            e.forward_world.neg_()
            manager.update_heading()
            torch.testing.assert_close(e.commands[spin | stop], prev[spin | stop])
        e.speed_stats, e.speed_clock, e.max_episode_length = torch.zeros(2, 2), torch.tensor(0), 100
        CurriculumLearning(e).update_commands((spin | stop).float(), manager.lateral_directions())
        self.assertFalse(e.speed_stats[:, 0].any())
        e.episode_lengths.fill_(500)
        manager.resample_commands(ids[spin])
        manager.update_heading()
        stopped = (e.commands[spin] == 0).all(1).float().mean().item()
        self.assertAlmostEqual(stopped, .5 + .5 * .08, delta=.05)

    def test_mix_by_terrain_name(self):
        names = TRAINING_FAMILIES
        e = make_env(torch.arange(len(names)).repeat_interleave(4096))
        manager = e.command_manager
        manager.resample_commands(torch.arange(e.num_envs))
        manager.update_heading()
        x, y, yaw = e.commands.unbind(1)
        straight = (y == 0) & (yaw == 0)
        side = manager.lateral_directions().any(0)
        kinds = torch.stack((straight & (x > 0), straight & (x < 0), side, ~(straight | side)), 1)
        for i, name in enumerate(names):
            with self.subTest(terrain=name):
                actual = kinds[e.tile_type == i].float().mean(0)
                expected = torch.tensor(e.grid.cfg['command_mix'][name])
                torch.testing.assert_close(actual, expected, atol=.03, rtol=0.)
        self.assertTrue((x[e.route_mask] > 0).all())
        self.assertFalse(y[e.route_mask].any())
        torch.testing.assert_close(y[side].abs().unique(), manager.speeds)
        self.assertAlmostEqual((y[side] > 0).float().mean().item(), .5, delta=.04)

    def test_no_lateral_sampling(self):
        mix = {name: [1., 0., 0., 0.] for name in TRAINING_FAMILIES}
        e = make_env(torch.arange(len(mix)), mix)
        self.assertFalse(e.command_manager.has_lateral)
        e.command_manager.resample_commands(torch.arange(e.num_envs))
        self.assertTrue((e.commands[:, 0] > 0).all())
        self.assertFalse(e.commands[:, 1:].any())

    def test_route_speed_stages_and_async_resets(self):
        levels = torch.tensor([0, 2, 3, 7, 8, 11]).repeat_interleave(1000)
        e = make_env(torch.full_like(levels, ROUTE_START))
        e.stair_level.copy_(levels)
        e.command_ranges[:, 0] *= 1.5
        ids = torch.arange(e.num_envs)
        e.command_manager.resample_commands(ids)
        before = e.commands.clone()
        e.command_manager.resample_commands(ids[::3])
        torch.testing.assert_close(e.commands[ids % 3 != 0], before[ids % 3 != 0])
        for level, low, high in [(0, .35, .6), (2, .35, .6), (3, .25, .8),
                                 (7, .25, .8), (8, .2, 1.), (11, .2, 1.)]:
            with self.subTest(level=level):
                speed = e.commands[levels == level, 0]
                self.assertTrue(((speed >= low) & (speed <= high)).all())
                self.assertAlmostEqual(speed.min().item(), low, delta=.02)
                self.assertAlmostEqual(speed.max().item(), high, delta=.02)
                self.assertGreaterEqual(((speed >= .35) & (speed <= .6)).sum().item(), len(speed) / 2)

    def test_free_tile_straight_open_loop_and_resample(self):
        e = make_env([TRAINING_FAMILIES.index(name) for name in ('rough', 'flat')])
        manager = e.command_manager
        ids = torch.arange(e.num_envs)

        def sample(mix):
            manager.mix[:] = torch.tensor(mix).cumsum(0)[:3]
            manager.resample_commands(ids)

        for mode in (0, 1):
            e.forward_world[:] = torch.tensor([1., 0., 0.])
            sample([1., 0., 0., 0.] if mode == 0 else [0., 1., 0., 0.])
            self.assertTrue(e.route_open_loop.all())
            self.assertTrue((e.commands[:, 0] * (1 if mode == 0 else -1) > 0).all())
            e.forward_world[:] = torch.tensor([.8, .6, 0.])
            manager.update_heading()
            self.assertFalse(e.commands[:, 1:].any())

            # Fast mixed commands can also have vy == 0 but still need heading feedback.
            e.command_ranges[:, 0] = torch.tensor([1.2, 1.5])
            sample([0., 0., 0., 1.])
            e.heading.zero_()
            manager.update_heading()
            self.assertFalse(e.route_open_loop.any())
            self.assertTrue((e.commands[:, 0] >= 1.2).all())
            self.assertFalse(e.commands[:, 1].any())
            self.assertTrue((e.commands[:, 2] < 0).all())
            e.command_ranges[:, 0] = torch.tensor(e.command_cfg['lin_vel_x_range'])

        sample([0., 0., 1., 0.])
        e.heading.zero_()
        manager.update_heading()
        self.assertFalse(e.route_open_loop.any())
        self.assertFalse(e.commands[:, [0, 2]].any())
        self.assertTrue(e.commands[:, 1].ne(0).all())
        e.braking.fill_(True)
        manager.update_heading()
        self.assertFalse(e.commands.any())

    def test_straight_routes_without_yaw_correction(self):
        n = 4096
        e = make_env([TRAINING_FAMILIES.index('up')] * n)
        e.stair_level.fill_(11)
        e.base_init_pos = torch.tensor([0., 0., .42])
        e.base_quat = torch.zeros(n, 4)
        e._clearance = lambda pos: pos
        e.stop_ticks = torch.zeros_like(e.stair_level)
        e.stall_ticks = torch.ones_like(e.stair_level)
        e.route_progress_x = torch.zeros(n)
        e.had_contact = torch.zeros(n, dtype=torch.bool)
        ids = torch.arange(n)
        e.grid.spawn(e, ids)
        e.command_manager.resample_commands(ids)
        straight = e.heading == 0
        self.assertAlmostEqual(straight.float().mean().item(), .9, delta=.03)
        self.assertFalse(e.route_open_loop[~straight].any())
        self.assertAlmostEqual(e.route_open_loop[straight].float().mean().item(),
                               e.grid.open_loop_fraction, delta=.03)
        yaw = 2 * e.base_quat[e.route_open_loop, 3].asin().rad2deg()
        self.assertLessEqual(yaw.abs().max().item(), 3.)
        self.assertEqual(e.route_variant.unique().tolist(), [0, 1, 2])
        torch.testing.assert_close(e.route_progress_x, e.base_pos[:, 0] - e.grid.centres(e)[:, 0])
        self.assertFalse(e.stall_ticks.any())
        e.base_pos[:, 1] += .5
        e.forward_world[:, 1] = .2
        for dx in (0., 2.):
            e.base_pos[:, 0] += dx
            e.command_manager.update_heading()
            self.assertFalse(e.commands[e.route_open_loop, 2].any())
            self.assertTrue((e.commands[straight & ~e.route_open_loop, 2] < 0).all())

    def test_angled_approach_and_recovery(self):
        levels = torch.tensor([0, 3, 8]).repeat_interleave(64)
        tiles = torch.full_like(levels, TRAINING_FAMILIES.index('up'))
        e = make_env(tiles, {'up': [0., 0., 0., 1.]})
        e.stair_level.copy_(levels)
        e.base_pos[:, :2] = e.grid.centres(e)
        manager = e.command_manager
        manager.resample_commands(torch.arange(e.num_envs))
        speed = e.commands[:, 0].clone()
        manager.update_heading()
        self.assertTrue((e.commands[:, 2] * e.heading > 0).all())
        limit = torch.tensor([5., 10., 15.]).deg2rad().repeat_interleave(64)
        self.assertTrue(((e.heading.abs() >= .5 * limit) & (e.heading.abs() <= limit)).all())
        self.assertTrue((e.heading < 0).any() and (e.heading > 0).any())
        # When facing the approach direction, keep it up to the obstacle.
        e.forward_world[:, 0] = e.heading.cos()
        e.forward_world[:, 1] = e.heading.sin()
        e.base_pos[:, 0] += e.grid.approach
        e.base_pos[:, 1] += e.grid.approach * e.heading.tan()
        manager.update_heading()
        torch.testing.assert_close(e.commands[:, 2], torch.zeros_like(e.heading))
        # Past the approach, correct back towards world +X without resampling.
        e.base_pos[:, 0] += .5
        manager.update_heading()
        self.assertTrue((e.commands[:, 2] * e.heading < 0).all())
        torch.testing.assert_close(e.commands[:, 0], speed)
        self.assertFalse(e.commands[:, 1].any())
        e.forward_world[:] = torch.tensor([1., 0., 0.])
        e.base_pos[:, 1] = e.grid.centres(e)[:, 1]
        e.base_pos[:2, 1] += torch.tensor([.6, -.6])
        manager.update_heading()
        self.assertLess(e.commands[0, 2], 0.)
        self.assertGreater(e.commands[1, 2], 0.)
        torch.testing.assert_close(e.commands[2:, 2], torch.zeros_like(e.heading[2:]))

    def test_partial_heading_and_braking(self):
        e = make_env([6, 7, 8, 9, 1])
        manager = e.command_manager
        e.commands[:] = torch.tensor([.5, 0., .3])
        e.forward_world[0:2, 1] = torch.tensor([.5, -.5])
        e.braking[2] = True
        manager.update_heading(torch.tensor([2, 1, 0]))
        self.assertLess(e.commands[0, 2], 0.)
        self.assertGreater(e.commands[1, 2], 0.)
        self.assertFalse(e.commands[2].any())
        torch.testing.assert_close(e.commands[3:, 2], torch.full((2,), .3))
        e.braking[4] = True
        manager.resample_commands(torch.tensor([2, 4]))
        self.assertFalse(e.commands[e.braking].any())
        manager.update_heading()
        self.assertFalse(e.commands[e.braking].any())

    def test_routes_and_brakes_do_not_change_speed_curricula(self):
        e = make_env([1, 0, 1, 6, 1, 7])
        e.speed_stats = torch.zeros(2, 2)
        e.speed_clock = torch.tensor(0)
        e.max_episode_length = 2
        e.commands[:, 0] = .5
        e.commands[2:4] = torch.tensor([0., .12, 0.])
        e.braking[4] = True
        before = e.command_ranges.clone()
        curriculum = CurriculumLearning(e)
        scores = torch.tensor([1., 1., .5, 0., 0., 0.])
        curriculum.update_commands(scores, e.command_manager.lateral_directions())
        torch.testing.assert_close(e.speed_stats, torch.ones(2, 2))
        torch.testing.assert_close(e.lateral_stats[0, 0], torch.tensor([.5, 1.]))
        curriculum.update_commands(scores, e.command_manager.lateral_directions())
        torch.testing.assert_close(e.command_ranges[1:], before[1:])
        torch.testing.assert_close(e.command_ranges[0, 0], torch.tensor([-1.2, 1.2]))


if __name__ == '__main__':
    unittest.main()
