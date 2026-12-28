"""Bounded, headless Go2W regression tests. Run from the project root."""
import sys
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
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

    def test_genesis_transition(self):
        import genesis as gs
        from locomotion.training.env_factory import EnvFactory
        gs.init(backend=gs.gpu, logging_level='error', seed=1)
        self.cfg.terrain['terrain'] = False
        env = EnvFactory(self.cfg).create_env(num_envs=3, show_viewer=False)
        self.addCleanup(env.close)
        # A normal timeout, a simultaneous fall and timeout, and a continuing row.
        env.episode_length_buf[:2] = env.max_episode_length - 1
        q = env.robot.get_qpos().clone()
        q[1, 3:7] = torch.tensor([0., 1., 0., 0.], device=env.device)
        env.robot.set_qpos(q, zero_velocity=True)
        obs, _, reward, done, info = env.step(torch.ones_like(env.actions) * .1)
        self.assertEqual(done.tolist(), [True, True, False])
        self.assertEqual(info['time_outs'].tolist(), [1., 0., 0.])
        self.assertEqual(env.episode_length_buf.tolist(), [0, 0, 1])
        self.assertFalse(obs[:2, :450].any())
        self.assertFalse(env.actions[:2].any())
        self.assertTrue(env.actions[2].any())
        self.assertLess(reward[1], reward[0])
        self.assertTrue(torch.isfinite(obs).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
