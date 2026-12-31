"""Go2W physical motion prior tests. No trained policy or external dataset required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from locomotion.config import load_config
from locomotion.mujoco_env import MuJoCoEnv
from locomotion.paths import DEFAULT_CONFIG
from locomotion.training.configuration import dump_config_bundle, load_config_bundle, load_serialized_bundle
from rsl_rl.modules.amp_discriminator import AMPModule
from rsl_rl.modules.symmetry import AMP_LAYOUT, mirror_amp_transition
from rsl_rl.runners import OnPolicyRunner
from .dataset import DT, PhysicalAMPDataset, save_clips
from .quality_filter import filter_clip
from .retarget_go2 import adapt_legs, load_motion, replay

ZERO = (0., 0., 0.)


def stance(n=160):
    return [dict(frame=np.array([0., .8, -1.5] * 4 + [0.] * 18, dtype=np.float32),
                 xyz=np.array([0., 0., .36]), tilt=0., loaded=np.ones(4, bool), gap=np.zeros(4),
                 axles=np.array([[.2, .15], [.2, -.15], [-.2, .15], [-.2, -.15]]),
                 wheels=np.zeros(4), failure=False, contact=False) for _ in range(n)]


class QualityTest(unittest.TestCase):
    def test_unsafe_and_stationary(self):
        for change, reason in [({'failure': True}, 'failure'), ({'contact': True}, 'body contact'),
                               ({'tilt': 15.}, 'tilt'), ({'xyz': [0, 0, .28]}, 'height'),
                               ({'axles': np.zeros((4, 2))}, 'axle spacing'), ({'tilt': np.nan}, 'nonfinite')]:
            with self.subTest(reason=reason):
                rows = stance()
                rows[90].update(change)
                self.assertIn(reason, filter_clip(rows, 'stand', ZERO)[1])
        rows = stance()
        self.assertIn('vx', filter_clip(rows, 'forward', (.4, 0., 0.))[1])
        rows[-1]['xyz'][0] = .05
        self.assertIn('drift', filter_clip(rows, 'stand', ZERO)[1])

    def test_continuous_motion_only(self):
        rows = stance(250)
        rows[140]['frame'][0] = .6
        frames, failures = filter_clip(rows, 'stand', ZERO)
        self.assertFalse(failures)
        self.assertEqual(len(frames), 109)
        rows[-1]['frame'][18] = 36.
        self.assertIn('joint speed', filter_clip(rows, 'stand', ZERO, require_end=True)[1])
        rows[0]['contact'] = True
        self.assertIn('body contact', filter_clip(rows, 'stand', ZERO)[1])

    def test_unloading_and_gap_required(self):
        for name, cmd, limit, reason in [('strafe', (0., .16, 0.), .002, 'missing_steps'),
                                         ('spin', (0., 0., -.3), .003, 'rear_lift'),
                                         ('turn', (.35, 0., .3), .003, 'rear_lift')]:
            with self.subTest(name=name):
                rows = stance()
                for row in rows:
                    row['frame'][[12, 13, 17]] = cmd
                for i in range(4 if name == 'strafe' else 2):
                    rows[75 + i]['loaded'][i] = False
                    rows[75 + i]['gap'][i] = .01
                row = rows[78]
                row['loaded'][3] = False
                row['gap'][3] = limit
                self.assertIn(reason, filter_clip(rows, name, cmd)[1])
                row['gap'][3] += .0001
                self.assertFalse(filter_clip(rows, name, cmd)[1])
                row['loaded'][3] = True
                self.assertIn(reason, filter_clip(rows, name, cmd)[1])

    def test_brake_entry_and_drift(self):
        for name, col in [('brake', 12), ('spin_stop', 17)]:
            rows = stance(150)
            self.assertIn('weak_entry', filter_clip(rows, name, ZERO)[1])
            for row in rows[:10]:
                row['frame'][col] = -.2
            self.assertEqual(len(filter_clip(rows, name, ZERO)[0]), 150)
            rows[-1]['xyz'][1] = .041
            self.assertIn('drift', filter_clip(rows, name, ZERO)[1])


class PriorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'data.npz'
        self.cfg = load_config_bundle(DEFAULT_CONFIG.with_name('wheel_legged_amp.yaml'))
        self.cfg.train['amp'].update(dataset_path=str(self.path), batch_size=32, buffer_size=64,
                                     hidden_dims=[16, 16], num_disc_updates=1)

    def test_mirror_both_frames(self):
        x = torch.arange(1., 121.).reshape(2, 60)
        expected = x.clone().reshape(-1, 30)
        for start in (0, 18):
            legs = expected[:, start:start + 12].view(-1, 4, 3)
            legs.copy_(legs[:, [1, 0, 3, 2]])
            legs[:, :, 0].neg_()
        expected[:, [13, 15, 17]] *= -1
        torch.testing.assert_close(mirror_amp_transition(x), expected.reshape_as(x))
        torch.testing.assert_close(mirror_amp_transition(mirror_amp_transition(x)), x)

    def test_terrain_and_failure_masks(self):
        x = torch.arange(150.).reshape(5, 30)
        amp = Mock()
        amp.style_reward.return_value = torch.ones(5)
        runner = SimpleNamespace(device='cpu', env=SimpleNamespace(dt=DT), alg=SimpleNamespace(amp=amp),
                                 amp_cfg=self.cfg.train['amp'])
        # flat, rough, route, failure, first step after spawning
        info = dict(amp_next_obs=x + 1, amp_route_mask=torch.tensor([False, False, True, False, False]),
                    amp_terrain_mask=torch.tensor([False, True, True, False, False]),
                    amp_failure=torch.tensor([False, False, False, True, False]),
                    amp_valid=torch.tensor([True, True, True, True, False]))
        bonus, stats = OnPolicyRunner._amp_step(runner, x, info)
        torch.testing.assert_close(bonus, torch.tensor([1., .5, .25, 0., 1.]) * .25 * DT)
        self.assertEqual(stats[-1].item(), 1.)
        torch.testing.assert_close(amp.add_transitions.call_args.args[0], torch.cat((x[:1], x[:1] + 1), 1))

    def test_invalid_dataset(self):
        with self.assertRaises(FileNotFoundError):
            PhysicalAMPDataset(self.path, DT, 'cpu')
        self.path.write_bytes(b'invalid')
        with self.assertRaises(ValueError):
            PhysicalAMPDataset(self.path, DT, 'cpu')
        base = dict(source=PhysicalAMPDataset.source, layout=AMP_LAYOUT, dt=DT, regimes=['stand'] * 32,
                    transitions=np.zeros((32, 60), np.float32))
        for change in [dict(dt=.01), dict(layout='legacy'), dict(source='synthetic'), dict(regimes=[]),
                       dict(transitions=np.full((32, 60), np.inf, np.float32)), dict(weights=np.zeros(32)),
                       dict(transitions=np.zeros((32, 29), np.float32)), dict(weights=[-1.] * 32),
                       dict(transitions=np.zeros((32, 58), np.float32))]:
            np.savez(self.path, **(base | change))
            with self.assertRaises(ValueError):
                PhysicalAMPDataset(self.path, DT, 'cpu')

    def test_mujoco_replay_and_merge(self):
        f = np.zeros((220, 61))
        f[:, 6] = 1.
        f[:, 7:19] = [0., .8, -1.5] * 4
        path = self.path.with_suffix('.json')
        path.write_text(json.dumps(dict(FrameDuration=DT, Frames=f.tolist())))
        frames, source = load_motion(path)
        example = frames[:1].copy()
        example[0, 7:19:3] = [.1, -.1, .2, -.2]
        np.testing.assert_allclose(adapt_legs(example)[0, ::3], example[0, 7:19:3])
        env = MuJoCoEnv(self.cfg)
        self.addCleanup(env.close)
        states, reasons = replay(env, frames, 'stand')
        self.assertFalse(reasons)
        self.assertEqual(states.shape, (180, 30))
        save_clips(self.path, [('stand', states, source)])
        other = np.arange(1200, dtype=np.float32).reshape(40, 30)
        merged = self.path.with_name('merged.npz')
        save_clips(merged, [('forward', other, 'test')], merge=self.path)
        dataset = PhysicalAMPDataset(merged, DT, 'cpu')
        self.assertEqual(dataset.transitions.shape, (218, 60))
        np.testing.assert_array_equal(dataset.transitions[178, 30:].numpy(), states[-1])
        np.testing.assert_array_equal(dataset.transitions[179, :30].numpy(), other[0])
        self.assertAlmostEqual(dataset.cdf[178].item(), .5)
        with self.assertRaises(FileExistsError):
            save_clips(self.path, [('stand', states, source)])

    def test_rng_and_discriminator_restore(self):
        data = np.arange(1200, dtype=np.float32).reshape(40, 30) / 1000.
        save_clips(self.path, [('forward', data, 'test')])
        ref = PhysicalAMPDataset(self.path, DT, 'cpu')
        cfg = self.cfg.train['amp']
        rng = torch.get_rng_state()
        amp = AMPModule(cfg, ref, 'cpu', 1)
        self.assertEqual(amp.update(), {})
        amp.add_transitions(ref.transitions)
        self.assertTrue(np.isfinite(amp.update()['disc_loss']))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        saved = amp.state_dict()
        restored = AMPModule(cfg, ref, 'cpu', 2)
        restored.load_state_dict(saved)
        self.assertEqual(restored.size, 0)
        self.assertEqual(saved['amp_obs_dim'], 60)
        torch.testing.assert_close(restored.style_reward(ref.transitions), amp.style_reward(ref.transitions))
        torch.testing.assert_close(ref.sample(8, restored.generator), ref.sample(8, amp.generator))
        self.assertTrue(restored.optimizer.state)

    def test_legacy_checkpoint(self):
        from locomotion.training.cli import parse_args
        from locomotion.training.workflow import run_training
        save_clips(self.path, [('stand', np.zeros((40, 30)), 'test')])
        env = SimpleNamespace(num_envs=2, num_obs=438, num_privileged_obs=315, num_actions=16,
                              dt=DT, grid=None, training_state=lambda: {'description': b'scene'})
        runner = OnPolicyRunner(env, self.cfg.train)
        path = self.path.with_suffix('.pt')
        runner.save(str(path))
        ckpt = torch.load(path, weights_only=True)
        ckpt['amp_state_dict'] = {'amp_obs_dim': 58}
        torch.save(ckpt, path)
        self.cfg.train['amp'] = {'enabled': True, 'expert_source': 'synthetic'}
        snapshot = dump_config_bundle(path.parent, self.cfg)
        self.assertEqual(load_serialized_bundle(snapshot).train['amp'], self.cfg.train['amp'])
        with self.assertRaisesRegex(ValueError, 'warm-start'):
            run_training(parse_args(['--resume', str(path)]))
        with self.assertRaisesRegex(ValueError, 'warm-start'):
            runner.load(path)
        runner.load(path, warm_start=True)
        self.assertEqual(runner.alg.amp.discriminator.trunk[0].in_features, 60)
        self.assertFalse(runner.restored)

    def test_recursive_config_cycle(self):
        path = self.path.with_suffix('.yaml')
        path.write_text('base: other.yaml')
        path.with_name('other.yaml').write_text('base: data.yaml')
        with self.assertRaisesRegex(ValueError, 'Circular'):
            load_config(path)
