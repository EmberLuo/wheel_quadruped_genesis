"""Bounded, headless Go2W regression tests. Run from the project root."""
import sys
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'rsl_rl'))
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage
from locomotion.training.configuration import load_config_bundle
from locomotion.mujoco_env import MuJoCoEnv
from locomotion.policy_io import PolicyIO


class Go2WTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config_bundle(ROOT / 'locomotion/config/wheel_legged.yaml')
        self.io = PolicyIO(self.cfg.environment, self.cfg.observations, 2, 'cpu')

    def test_history_and_partial_reset(self):
        io = self.io
        for i in range(1, 12):
            obs = io.observe(torch.full((2, 3), float(i)), torch.zeros(2, 3), io.nominal,
                             torch.zeros(2, 16), torch.zeros(2, 7))
        self.assertEqual(obs.shape, (2, 507))
        torch.testing.assert_close(obs[0, :500:50], torch.arange(2., 12.) * .25)
        io.clear([0])
        self.assertFalse(io.history[0].any())
        self.assertTrue(io.history[1].any())
        self.assertEqual(obs[0, 450], 2.75)

    def test_latency_and_wheel_order(self):
        io = self.io
        self.assertEqual(io.wheels, [3, 7, 11, 15])
        a = torch.ones(2, 16)
        self.assertFalse(io.targets(a)[1].any())
        io.clear([0])
        _, v = io.targets(a)
        self.assertFalse(v[0].any())
        torch.testing.assert_close(v[1], torch.full((4,), 5.))

    def test_physics(self):
        e = MuJoCoEnv(self.cfg)
        self.assertEqual(e.model.nv, 22)
        self.assertAlmostEqual(e.model.body_mass.sum(), 19.523, places=3)
        self.assertEqual(len(set(e.vidx)), 16)
        for _ in range(200):
            e.step(torch.zeros(1, 16))
            self.assertFalse(e.body_contact)
        self.assertGreater(e.base_pos[0, 2], .26)
        self.assertTrue(torch.isfinite(e.obs_buf).all())

        e.set_commands(0, torch.ones(7))
        e.reset()
        self.assertFalse(e.commands.any() or e.obs_buf[:, -7:].any())

    def test_height_field(self):
        from locomotion.terrain import above_ground, read_field
        e = MuJoCoEnv(self.cfg, terrain=True)
        expected = torch.from_numpy(read_field(self.cfg.terrain)).float()
        actual = torch.tensor(e.model.hfield_data).reshape(expected.T.shape).T
        torch.testing.assert_close(actual * 255., expected)
        xy = torch.tensor([[3., 4., 1.], [-1., 1., 1.]])
        z = above_ground(xy, e.heights, e.scale)[:, 2]
        torch.testing.assert_close(z, torch.tensor([1. - e.heights[30, 40], 1.]))

    def test_timeout_value(self):
        net = ActorCritic(1, 1, 1, actor_hidden_dims=[4], critic_hidden_dims=[4])
        net.critic = torch.nn.Identity()
        ppo = PPO(net, gamma=.99)
        ppo.init_storage(2, 1, [1], [1], [1])
        before = torch.full((2, 1), 2.)
        ppo.act(before, before)
        ppo.process_env_step(torch.zeros(2), torch.ones(2, dtype=torch.bool), {
            'time_outs': torch.tensor([True, False]), 'terminal_observations': torch.tensor([[5.]])})
        ppo.compute_returns(torch.full_like(before, 9.))
        torch.testing.assert_close(ppo.storage.returns.flatten(), torch.tensor([4.95, 0.]))

    def test_minibatches(self):
        buf = RolloutStorage(2, 5, [1], [None], [1])
        buf.observations.flatten().copy_(torch.arange(10))
        buf.get_statistics()
        self.assertFalse(buf.dones.any())
        torch.manual_seed(1)
        samples = torch.cat([batch[0] for batch in buf.mini_batch_generator(3, 2)]).view(2, 10)
        self.assertFalse(torch.equal(*samples))
        for epoch in samples:
            torch.testing.assert_close(epoch.sort().values, torch.arange(10.))

    def test_override_typo(self):
        with self.assertRaises(KeyError):
            load_config_bundle(ROOT / 'locomotion/config/wheel_legged.yaml', overrides=['reward.weights.typo=1'])

    def test_reward_ablation(self):
        from types import SimpleNamespace
        from locomotion.wheel_legged_env.services.rewards import RewardFunctions
        weights = dict.fromkeys(self.cfg.reward['weights'], 0.)
        env = SimpleNamespace(dt=.01, env_cfg=self.cfg.environment,
                              reward_cfg=dict(weights=weights, failure_cost=1.),
                              termination_manager=SimpleNamespace(failure_mask=torch.tensor([False, True])),
                              robot=SimpleNamespace(get_dofs_control_force=lambda idx: torch.tensor([[2., -3.]])),
                              motors_dof_idx=[0, 1], dof_vel=torch.tensor([[1., 2.], [0., 0.]]))
        total, terms = RewardFunctions(env).compute_total_reward()
        self.assertEqual(terms, {})
        torch.testing.assert_close(total, torch.tensor([0., -1.]))
        weights['mechanical_power_w'] = -1.
        total, terms = RewardFunctions(env).compute_total_reward()
        torch.testing.assert_close(terms['mechanical_power_w'], torch.tensor([8., 0.]))
        torch.testing.assert_close(total, torch.tensor([-.08, -1.]))
        weights['typo'] = 0.
        with self.assertRaises(ValueError):
            RewardFunctions(env)

    def test_contact_friction(self):
        # Genesis 1.7 diagnostics only. Check solver contacts after material mixing.
        import genesis as gs
        from genesis.utils.misc import qd_to_torch
        from locomotion.training import EnvFactory
        if not gs._initialized:
            gs.init(backend=gs.gpu, logging_level='error', seed=1)
        for terrain in (False, True):
            self.cfg.terrain['terrain'] = terrain
            env = EnvFactory(self.cfg).create_env(num_envs=3, show_viewer=False, train_mode=False)
            try:
                ratios = torch.tensor([.7, 1., 1.3], device=env.device)[:, None].repeat(1, 4)
                env.robot.set_friction_ratio(ratios, env.feet_indices)
                for _ in range(80):
                    env.step(torch.zeros_like(env.actions))
                state = env.robot.solver.collider.collider_state
                mu = qd_to_torch(state.contact_data.friction, transpose=True)
                for row, count in enumerate(qd_to_torch(state.n_contacts).tolist()):
                    self.assertGreater(count, 0)
                    torch.testing.assert_close(mu[row, :count], (.8 * ratios[row, 0]).expand(count))
            finally:
                env.close()

    def test_genesis_transition(self):
        import genesis as gs
        from locomotion.training.env_factory import EnvFactory
        if not gs._initialized:
            gs.init(backend=gs.gpu, logging_level='error', seed=1)
        self.cfg.terrain['terrain'] = False
        env = EnvFactory(self.cfg).create_env(num_envs=3, show_viewer=False)
        self.addCleanup(env.close)
        robot = env.robot
        def parameters():
            return [x.clone() for x in (robot.get_links_mass(), robot.get_links_inertia(),
                    robot.get_links_COM(), robot.get_dofs_kp(env.motors_dof_idx), robot.get_dofs_kv(env.motors_dof_idx))]

        before = parameters()
        dr = env.domain_randomization
        dr.apply_randomization(torch.tensor([1], device=env.device))
        after = parameters()
        for old, new in zip(before, after):
            torch.testing.assert_close(old[[0, 2]], new[[0, 2]], rtol=0, atol=0)
            self.assertFalse(torch.equal(old[1], new[1]))
        torch.testing.assert_close(after[1][1], dr.inertia * (after[0][1] / dr.mass)[:, None, None])
        env.episode_length_buf[2] = 1000
        env.contact_force[2, 0, 0] = 100.
        self.assertFalse(env.termination_manager.check_termination()[2])
        env.episode_length_buf[2] = 0
        # A normal timeout, a simultaneous fall and timeout, and a continuing row.
        env.episode_length_buf[:2] = env.max_episode_length - 1
        env.episode_lengths[:2] = env.max_episode_length - 1
        previous = env.io.history.clone()
        q = env.robot.get_qpos().clone()
        q[1, 3:7] = torch.tensor([0., 1., 0., 0.], device=env.device)
        env.robot.set_qpos(q, zero_velocity=True)
        obs, _, reward, done, info = env.step(torch.ones_like(env.actions) * .1)
        self.assertEqual(done.tolist(), [True, True, False])
        self.assertEqual(info['time_outs'].tolist(), [1., 0., 0.])
        self.assertEqual(env.episode_length_buf.tolist(), [0, 0, 1])
        terminal = info['terminal_observations']
        self.assertEqual(terminal.shape, (1, 507))
        torch.testing.assert_close(terminal[:, :450], previous[:1].flatten(1))
        torch.testing.assert_close(obs[2, :450], previous[2].flatten())
        self.assertFalse(obs[:2, :450].any())
        self.assertFalse(env.actions[:2].any())
        self.assertTrue(env.actions[2].any())
        self.assertLess(reward[1], reward[0])
        self.assertTrue(torch.isfinite(obs).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
