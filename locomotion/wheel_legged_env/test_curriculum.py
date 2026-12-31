"""Check training-only terrain state transitions independently of simulator noise."""
from types import SimpleNamespace
import unittest

import torch

from ..paths import DEFAULT_CONFIG
from ..training import load_config_bundle
from .stairs import RoughGrid
from .managers.termination import TerminationManager
from .services.rewards import RewardFunctions
from .wheel_legged_env import WheelLeggedEnv


class CurriculumTest(unittest.TestCase):
    def setUp(self):
        self.bundle = load_config_bundle(DEFAULT_CONFIG)
        self.grid = RoughGrid(self.bundle.terrain['stairs'], 'cpu')

    def batch(self, n, family=None):
        g = self.grid
        def flag():
            return torch.zeros(n, dtype=torch.bool)

        def counter():
            return torch.zeros(n, dtype=torch.long)

        manager = SimpleNamespace(failure_mask=flag(), body_contact=flag(), passed=flag(), fell=flag())
        e = SimpleNamespace(grid=g, num_envs=n, device='cpu', dt=.02,
                            curriculum_cfg=self.bundle.curriculum, tile_type=g.assign(n),
                            frontier=counter(), stair_level=counter(), travel_budget=torch.zeros(n),
                            route_variant=counter(), route_open_loop=flag(), route_progress_x=torch.zeros(n),
                            stall_ticks=counter(),
                            base_pos=torch.zeros(n, 3), world_velocity=torch.zeros(n, 3),
                            projected_gravity=torch.zeros(n, 3), braking=flag(), stop_ticks=counter(),
                            had_contact=flag(), route_limit=counter(), episode_lengths=counter(),
                            episode_length_buf=counter(), max_episode_length=1000,
                            commands=torch.zeros(n, 3), termination_manager=manager)
        if family:
            e.tile_type.fill_(g.names.index(family))
        g.initialize(e)
        e.base_pos[:, :2] = g.centres(e)
        e.projected_gravity[:, 2] = -1.
        e.base_pos[:, 2] = .4
        e.commands[:, 0] = .5
        g.set_deadline(e, torch.arange(n))
        return e, manager

    def test_curriculum_sampler(self):
        torch.manual_seed(42)
        e, manager = self.batch(1024)
        self.assertLessEqual(e.stair_level.max(), 2)
        counts = e.tile_type.bincount()
        target = torch.tensor(self.grid.cfg['weights']) * e.num_envs
        self.assertTrue(((counts - target).abs() < 1).all())
        manager.passed.fill_(True)
        for _ in range(12):
            self.grid.promote(e, torch.arange(e.num_envs))
        self.assertTrue((e.stair_level[~e.terrain_buf] == 0).all())
        for i in range(len(counts)):
            if i == self.grid.FLAT:
                continue
            rows = e.tile_type == i
            level = e.stair_level[rows]
            self.assertLessEqual(abs((level <= 2).sum().item() - .25 * len(level)), 1)
            self.assertEqual(level.max(), 11)
        # Neither a replay nor an unsuccessful probe should promote another family.
        old = e.stair_level.clone()
        manager.passed.fill_(False)
        ids = torch.where(e.route_mask & ~self.grid.review)[0]
        e.frontier[ids] = 5
        e.stair_level[ids] = 6
        self.grid.promote(e, ids)
        self.assertTrue((e.frontier[ids] == 5).all())
        self.assertTrue(torch.equal(e.stair_level[~e.route_mask], old[~e.route_mask]))
        e.stair_level[ids] = 5
        self.grid.promote(e, ids)
        self.assertTrue((e.frontier[ids] == 4).all())

    def test_single_slot_per_family_can_advance(self):
        g = self.grid
        g.cfg['weights'] = [1. / len(g.names)] * len(g.names)
        e, manager = self.batch(len(g.names))
        self.assertFalse(g.review.any())
        manager.passed.fill_(True)
        for _ in range(4):
            g.promote(e, torch.arange(e.num_envs))
        self.assertTrue((e.frontier[e.terrain_buf] >= 4).all())
        self.assertEqual(e.frontier[g.FLAT].item(), 0)

    def test_crossing_requires_stopping_only_after_arrival(self):
        g = self.grid
        e, manager = self.batch(6, 'stairs')
        e.episode_length_buf.fill_(e.max_episode_length)
        # Reach the finish on the last allowed tick. The complete 1.5 second
        # braking period must remain available even after the crossing deadline.
        e.episode_lengths.copy_(e.route_limit)
        e.base_pos[:, 0] += g.finish(e) + .01
        manager.body_contact[1] = True
        e.world_velocity[2, 0] = .12
        e.projected_gravity[3, 2] = -.92
        e.base_pos[4, 2] = .2
        self.assertFalse(g.check(e, manager).any())
        self.assertTrue(e.braking.all())
        self.assertFalse(manager.route_expired.any())
        self.assertFalse(e.stop_ticks.any())
        e.base_pos[5, 0] -= .4
        manager.body_contact.zero_()
        e.commands.zero_()
        for _ in range(74):
            e.episode_lengths += 1
            self.assertFalse(g.check(e, manager).any())
        self.assertTrue(g.check(e, manager).all())
        self.assertEqual(manager.passed.tolist(), [True, False, False, False, False, False])
        self.assertEqual(manager.brake_failed.tolist(), [False, False, True, True, True, True])

    def test_wrong_direction_and_route_timeouts(self):
        e, _ = self.batch(5, 'up')
        e.env_cfg = self.bundle.environment
        e.robot = SimpleNamespace(n_links=1)
        e.feet_indices = []
        e.contact_force = torch.zeros(5, 1, 3)
        e.base_quat = torch.tensor([[1., 0., 0., 0.]]).repeat(5, 1)
        manager = TerminationManager(e)
        e.tile_type[4] = self.grid.FLAT
        e.route_mask[4] = False
        e.base_pos[4, :2] = self.grid.centres(e)[4]
        e.episode_length_buf[4] = e.max_episode_length
        e.base_pos[0, 1] -= 1.2
        e.base_pos[1, 0] -= 1.
        e.episode_lengths[2] = e.route_limit[2]
        e.base_pos[3, 0] += .25
        self.assertEqual(manager.check_termination().tolist(), [True, True, True, False, True])
        self.assertEqual(manager.route_expired.tolist(), [False, False, True, False, False])
        self.assertEqual(manager.failure_mask.tolist(), [True, True, True, False, False])
        self.assertEqual(manager.timeout_mask.tolist(), [False, False, False, False, True])
        self.assertFalse(manager.fell.any())
        self.assertFalse(manager.passed.any())
        self.assertFalse(e.braking.any())

    def test_stall_grace_decay_and_recovery(self):
        e, manager = self.batch(3, 'up')
        g = self.grid
        e.base_lin_vel = torch.zeros_like(e.commands)
        e.base_ang_vel = torch.zeros_like(e.commands)
        reward = RewardFunctions.__new__(RewardFunctions)
        reward.env = e
        initial = reward._reward_tracking_planar()
        for tick in range(1, 151):
            # Small oscillations and a brief retreat never advance the watermark.
            e.base_pos[:, 0] = g.centres(e)[:, 0] + (-.1 if tick == 40 else .03 * (tick % 2))
            g.check(e, manager)
            if tick in (40, 100, 125, 150):
                expected = torch.full((3,), min(1., (150 - tick) / 50))
                torch.testing.assert_close(g.stall_scale(e), expected)
                torch.testing.assert_close(reward._reward_tracking_planar(), initial * expected)
                torch.testing.assert_close(reward._reward_tracking_ang_vel(), expected)
        e.world_velocity[2, 0] = -.5
        self.assertLess(reward._reward_tracking_planar()[2], 0.)
        e.base_pos[0, 0] += .081
        e.base_pos[1, 0] += g.finish(e)[1] + .01
        g.check(e, manager)
        e.commands[1] = 0.
        torch.testing.assert_close(g.stall_scale(e), torch.tensor([1., 1., 0.]))
        torch.testing.assert_close(reward._reward_tracking_planar()[:2], torch.stack((initial[0], torch.tensor(1.))))
        torch.testing.assert_close(reward._reward_tracking_ang_vel()[:2], torch.ones(2))

    def test_world_progress_and_stop(self):
        e, _ = self.batch(4, 'step')
        e.base_lin_vel = e.commands.clone()
        e.world_velocity[:, 0] = torch.tensor([.5, 0., -.5, 0.])
        e.route_mask[3] = False
        reward = RewardFunctions.__new__(RewardFunctions)
        reward.env = e
        torch.testing.assert_close(reward._reward_tracking_planar(), torch.tensor([1., .5, 0., 1.]))
        e.commands.zero_()
        e.base_lin_vel.zero_()
        e.world_velocity.zero_()
        torch.testing.assert_close(reward._reward_tracking_planar(), torch.ones(4))

    def test_levels_weighted_by_environment(self):
        e, _ = self.batch(1024)
        WheelLeggedEnv.reset_iteration(e)
        e.stair_level.copy_(e.tile_type)
        stats = WheelLeggedEnv.terrain_metrics(e)
        for i, name in enumerate(self.grid.names):
            self.assertEqual(stats[f'Curriculum/{name}_level'], i)
        stairs = e.route_mask | (e.tile_type == self.grid.MOUNTAIN) | (e.tile_type == self.grid.PIT)
        torch.testing.assert_close(stats['Curriculum/stair_level'], e.stair_level[stairs].float().mean())

    def test_metrics_and_invalid_mixes(self):
        e, _ = self.batch(4, 'stairs')
        WheelLeggedEnv.reset_iteration(e)
        e.terrain_results[-1] = torch.tensor([4, 1, 1, 2, 2, 1, 3])
        stats = WheelLeggedEnv.terrain_metrics(e)
        self.assertEqual(stats['Curriculum/stairs_pass_rate'], .25)
        self.assertEqual(stats['Curriculum/stairs_off_route_rate'], .5)
        self.assertEqual(stats['Curriculum/stairs_fall_rate'], .25)
        self.assertEqual(stats['Curriculum/stairs_timeout_rate'], .5)
        self.assertEqual(stats['Curriculum/stairs_brake_fail_rate'], .25)
        self.assertEqual(stats['Curriculum/stairs_contact_rate'], .75)
        self.assertNotIn('Curriculum/up_pass_rate', stats)
        for key in ['weights=[1]', 'rises=[0.02]', 'command_mix.step=[0,1,0,0]',
                    'command_mix.flat=[0,0,0,0]', 'review_fraction=0.9', 'open_loop_fraction=1.1',
                    'open_loop_fraction=-0.1', 'open_loop_fraction=.nan', 'open_loop_fraction=true']:
            with self.assertRaises((TypeError, ValueError), msg=key):
                load_config_bundle(DEFAULT_CONFIG, overrides=['terrain.stairs.' + key])

    def test_grid_config_requires_valid_sampling_and_lateral_speeds(self):
        with self.assertRaisesRegex(ValueError, 'command mix'):
            load_config_bundle(DEFAULT_CONFIG, overrides=['commands.lateral_fraction=0',
                                                          'commands.lateral_speeds=[]'])
        for option in ('horizontal_scale=0', 'horizontal_scale=0.3', 'horizontal_scale=0.13',
                       'vertical_scale=-0.001', 'vertical_scale=0'):
            with self.subTest(option=option), self.assertRaises(ValueError):
                load_config_bundle(DEFAULT_CONFIG, overrides=['terrain.' + option])
