"""Bounded, headless Go2W regression tests. Run from the project root."""
from locomotion.paths import DEFAULT_CONFIG
import unittest

import numpy as np
import torch

from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage
from locomotion.training.configuration import load_config_bundle
from locomotion.courses import Course
from locomotion.mujoco_env import MuJoCoEnv
from locomotion.policy_io import PolicyIO


def genesis_device():
    import genesis as gs
    cuda = torch.cuda.is_available()
    if not gs._initialized:
        gs.init(backend=gs.gpu if cuda else gs.cpu, logging_level='error', seed=1)
    return 'cuda:0' if cuda else 'cpu'


class DreamTest(unittest.TestCase):
    def test_policy_and_auxiliary(self):
        from rsl_rl.modules.dream import DreamActor, DreamLoss
        actor = DreamActor(torch.nn.Linear(92, 16), 16)
        loss = DreamLoss(16, .01)
        obs = torch.randn(4, 438)
        scripted = torch.jit.script(actor)
        expected = actor(obs)
        self.assertEqual(expected.shape, (4, 16))
        torch.testing.assert_close(scripted(obs), expected)
        privileged = torch.zeros(4, 315)
        self.assertEqual(loss(actor, obs, privileged)[0].item(), 0.)
        privileged[1:, -1] = 1
        total, terms = loss(actor, obs, privileged)
        self.assertTrue(terms.isfinite().all())
        total.backward()
        self.assertGreater(actor.encoder[0].weight.grad.norm().item(), 0.)

    def test_predict_next_skips_resets(self):
        from rsl_rl.modules.dream import DreamActor, DreamLoss, COMMANDS
        actor = DreamActor(torch.nn.Linear(92, 16), 16, predict_next=True)
        loss = DreamLoss(16, .01)
        for param in loss.decoder.parameters():
            torch.nn.init.zeros_(param)
        obs = torch.randn(3, 438)
        privileged = torch.zeros(3, 315)
        privileged[:2, -1] = 1
        target = torch.full((3, 73), 100.)
        target[0] = 1.
        original = target.clone()
        done = torch.tensor([False, True, False])
        _, terms = loss(actor, obs, privileged, target, done)
        self.assertAlmostEqual(terms[1].item(), (73 - (COMMANDS.stop - COMMANDS.start)) / 73)
        torch.testing.assert_close(target, original)
        _, terms = loss(actor, obs, privileged, target, torch.ones_like(done))
        self.assertEqual(terms[1].item(), 0.)
        scripted = torch.jit.script(actor)
        torch.testing.assert_close(scripted(obs), actor(obs))
        self.assertFalse(hasattr(scripted, 'with_bootstrap'))

    def test_adaboot_ppo_replay(self):
        from rsl_rl.modules.dream import VELOCITY
        net = ActorCritic(438, 315, 16, actor_hidden_dims=[16], critic_hidden_dims=[8],
                          dream=dict(latent_dim=16, kl_weight=.01, predict_next=True))
        # Freeze the optimizer to compare the rollout and shuffled update distributions.
        ppo = PPO(net, adaboot=True, learning_rate=0., num_mini_batches=3, num_learning_epochs=2)
        ppo.init_storage(4, 2, [438], [315], [16])
        privileged = torch.randn(4, 315)
        privileged[:, -1] = 1.
        privileged[:, VELOCITY] = 4.
        with torch.no_grad():
            for t in (0, 1):
                obs = torch.randn(4, 438)
                obs[:, -1] = torch.arange(4) + 4*t
                ppo.p_boot = float(t)
                ppo.act(obs, privileged)
                if t:
                    torch.testing.assert_close(net.action_mean, net.act_inference(obs))
                else:
                    self.assertFalse(torch.allclose(net.action_mean, net.act_inference(obs)))
                ppo.process_env_step(torch.rand(4), torch.tensor([True, False, True, False]),
                                     {'episode_returns': torch.tensor([1., 3.])}, next_obs=obs + 1)
            ppo.compute_returns(privileged)
        self.assertTrue(ppo.use_truth[0].all() and not ppo.use_truth[1].any())
        self.assertEqual(ppo.storage.observations.shape[-1], 438)
        torch.testing.assert_close(ppo.next_frames[:, :, -1].flatten(), torch.arange(1., 9.))
        seen = []

        def verify(module, inputs, result):
            ids = inputs[0][:, -1].long()
            seen.extend(ids.tolist())
            torch.testing.assert_close(result, ppo.storage.mu.flatten(0, 1)[ids])

        def verify_targets(module, inputs):
            _, obs, _, next_frame, done = inputs
            torch.testing.assert_close(next_frame, obs[:, -73:] + 1)
            torch.testing.assert_close(done.bool(), obs[:, -1].long() % 2 == 0)

        self.addCleanup(net.actor.policy.register_forward_hook(verify).remove)
        self.addCleanup(net.auxiliary.register_forward_pre_hook(verify_targets).remove)
        ppo.update()
        self.assertEqual(sorted(seen), sorted(list(range(8)) * 2))
        self.assertAlmostEqual(ppo.p_boot, 1 - np.tanh(.5), places=6)
        ppo.last_returns.fill_(1.)
        ppo.update_bootstrap()
        self.assertEqual(ppo.p_boot, 1.)
        ppo.last_returns.zero_()
        ppo.update_bootstrap()
        self.assertEqual(ppo.p_boot, 0.)

    def test_adaboot_step_mean_and_resume(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from rsl_rl.runners.on_policy_runner import OnPolicyRunner

        cfg = load_config_bundle(DEFAULT_CONFIG)
        env = SimpleNamespace(num_envs=2, num_obs=438, num_privileged_obs=315, num_actions=16,
                              training_state=lambda: {}, restore_training_state=lambda state: None)
        runner = OnPolicyRunner(env, cfg.train)
        ppo = runner.alg
        obs = torch.zeros(2, 438)
        with torch.no_grad():
            ppo.act(obs, torch.zeros(2, 315))
            ppo.process_env_step(torch.zeros(2), torch.ones(2, dtype=torch.bool),
                                 {'episode_returns': torch.tensor([2., 10.]),
                                  'episode_lengths': torch.tensor([100, 500])}, next_obs=obs)
        ppo.update_bootstrap()
        torch.testing.assert_close(ppo.last_returns, torch.full((2,), .02))
        self.assertEqual(ppo.p_boot, 1.)
        with TemporaryDirectory() as directory:
            path = directory + '/model.pt'
            runner.save(path)
            ppo.last_returns.zero_()
            runner.load(path)
            torch.testing.assert_close(ppo.last_returns, torch.full((2,), .02))
            state = torch.load(path, weights_only=True)
            del state['adaboot_metric']
            state['last_returns'] = torch.tensor([2., 10.])
            torch.save(state, path)
            runner.load(path)
            self.assertTrue(ppo.last_returns.isnan().all())

    def test_plain_ppo_collection(self):
        from rsl_rl.modules import ActorCriticRecurrent
        for cls in (ActorCritic, ActorCriticRecurrent):
            net = cls(2, 3, 1, actor_hidden_dims=[4], critic_hidden_dims=[4])
            ppo = PPO(net)
            ppo.test_mode()
            self.assertFalse(net.training)
            ppo.train_mode()
            self.assertTrue(net.training)
            ppo.init_storage(2, 1, [2], [3], [1])
            with torch.no_grad():
                actions = ppo.act(torch.zeros(2, 2), torch.zeros(2, 3))
                self.assertEqual(actions.shape, (2, 1))
                ppo.process_env_step(torch.ones(2), torch.tensor([True, False]), {})
            with self.assertRaises(ValueError):
                PPO(net, adaboot=True)

    def test_partial_grid_centres(self):
        from types import SimpleNamespace
        from locomotion.wheel_legged_env.stairs import RoughGrid
        grid = RoughGrid(load_config_bundle(DEFAULT_CONFIG).terrain['stairs'], 'cpu')
        batch = SimpleNamespace(tile_type=grid.assign(1024), stair_level=torch.arange(1024) % len(grid.rises))
        centres = grid.centres(batch)
        for ids in (torch.tensor([842, 0, 9, 126, 8]), torch.tensor([51]), torch.empty(0, dtype=torch.long)):
            torch.testing.assert_close(grid.centres(batch, ids), centres[ids])

    def test_grid_reset_and_motors(self):
        from locomotion.training import EnvFactory
        cfg = load_config_bundle(DEFAULT_CONFIG)
        cfg.domain_randomization['enabled'] = False
        cfg.environment['random_substep_delay'] = False
        cfg.terrain['stairs'].update(weights=[.25]*4 + [0.]*6, review_fraction=0., explore_fraction=0.)
        env = EnvFactory(cfg).create_env(num_envs=4, device=genesis_device(), show_viewer=False)
        self.addCleanup(env.close)
        env.stair_level[:] = 5
        env.reset()
        self.assertEqual(env.tile_type.tolist(), [0,1,2,3])
        torch.testing.assert_close(env.base_pos[:,2], env.base_pos.new_full((4,),.42))
        top = env.grid.height(env.grid.centres(env))[2].item()
        self.assertGreater(top, 0.)
        self.assertAlmostEqual(env.robot.get_pos()[2,2].item(), top + .42, places=5)
        self.assertAlmostEqual(env.robot.get_pos()[3,2].item(), .42, places=5)
        mj = MuJoCoEnv(cfg)
        # Isolate motor dynamics from ground contact during the first 40 ms.
        qpos = env.robot.get_qpos().clone()
        qpos[:, 2] += .25
        env.robot.set_qpos(qpos, zero_velocity=True)
        mj.data.qpos[2] += .25
        action = torch.linspace(-.4,.6,16,device=env.device).repeat(4,1)
        for _ in range(2):
            env.step(action)
            mj.step(action[:1].cpu())
            np.testing.assert_allclose(env.dof_vel[1].cpu().numpy(), mj.data.qvel[mj.vidx], atol=.002)
        env.reset()
        for _ in range(85):
            env.step(torch.zeros_like(action))
        self.assertTrue((env.base_pos[:,2] - .36).abs().max() < .04)
        self.assertTrue((env.contact_force[:,env.feet_indices,2].sum(1) > 90).all())
        # A thigh contact is charged, while only base contact ends the episode.
        env.contact_force.zero_()
        env.contact_force[:, env.robot.get_link('FL_thigh').idx_local, 2] = 10.
        self.assertFalse(env.termination_manager.check_termination().any())
        self.assertTrue((env.reward_functions._reward_collision() == 1).all())
        # A hit in an earlier physics step counts once per link, even when
        # the final contact vectors read zero. Only the base ends the episode.
        early = env.contact_force.norm(dim=-1)
        early[0, 0] = 100.
        env.contact_force.zero_()
        self.assertEqual(env.termination_manager.check_termination(early).tolist(), [True, False, False, False])
        self.assertTrue(env.termination_manager.body_contact.all())
        self.assertEqual(env.reward_functions._reward_collision().tolist(), [2., 1., 1., 1.])
        self.assertFalse(env.contact_force.any())
        self.assertFalse(env.termination_manager.check_termination().any())
        self.assertFalse(env.termination_manager.body_contact.any())
        env.speed_stats.zero_()
        env.speed_clock.fill_(env.max_episode_length - 1)
        env.direct_yaw.zero_()
        env.commands[:, :2] = env.base_lin_vel[:, :2]
        env.commands[:, 0] = .1
        env.curriculum_learning.update_commands(env.reward_functions._reward_tracking_planar(),
                                                env.command_manager.lateral_directions())
        self.assertAlmostEqual(env.command_ranges[0, 0, 1].item(), 1.2, places=5)
        self.assertAlmostEqual(env.command_ranges[1, 0, 1].item(), 1., places=5)
        env.reset_idx(torch.tensor([0, 2], device=env.device))
        torch.testing.assert_close(env.terrain_scan, env._height_scan(slice(None)))
        env.stair_level[:] = 2
        env.frontier[:] = 2
        env.reset()
        env.base_pos[2:4, 1] = env.grid.centres(env)[2:4, 1] + env.grid.finish(env)[2:4] + .05
        env.episode_lengths[:] = 80
        env.contact_force[3,0,2] = 100
        ids = env.termination_manager.check_termination().nonzero().flatten()
        self.assertEqual(ids.tolist(), [2,3])
        self.assertEqual(env.termination_manager.timeout_mask.tolist(), [False,False,True,False])
        env.travel_budget[:] = 10.
        env.grid.promote(env, ids)
        self.assertEqual(env.stair_level.tolist(), [2,2,3,1])
        env.direct_yaw[0] = True
        saved = env.training_state()
        env.direct_yaw.zero_()
        env.restore_training_state(saved)
        self.assertTrue(env.direct_yaw[0])
        del saved['env']['direct_yaw']
        env.restore_training_state(saved)
        self.assertFalse(env.direct_yaw.any())


class Go2WTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config_bundle(DEFAULT_CONFIG)
        self.io = PolicyIO(self.cfg.environment, self.cfg.observations, 2, 'cpu')

    def test_history_and_partial_reset(self):
        io = self.io
        for i in range(1, 12):
            obs = io.observe(torch.full((2, 3), float(i)), torch.zeros(2, 3), io.nominal,
                             torch.zeros(2, 16), torch.zeros(2, 3))
        self.assertEqual(obs.shape, (2, 438))
        torch.testing.assert_close(obs[0, ::73], torch.arange(6., 12.) * .25)
        io.clear([0])
        self.assertFalse(io.history[0].any())
        self.assertTrue(io.history[1].any())
        self.assertEqual(obs[0, 365], 2.75)

    def test_dream_frame(self):
        io = self.io
        q = io.nominal + .2
        q[:, io.wheels] = 90.
        dq = torch.full_like(q, 3.)
        cmd = torch.ones(2, 3)
        for _ in range(6):
            obs = io.observe(cmd, cmd, q, dq, cmd)
        frames = obs.reshape(2, 6, 73)
        self.assertFalse(frames[:, :5, 6:9].any())
        torch.testing.assert_close(frames[0, -1, 6:9], torch.tensor([2., 2., .25]))
        for start in (9, 41):
            self.assertFalse(frames[:, :, start+3:start+16:4].any())
        torch.testing.assert_close(frames[:, -1, 25:41], dq * .05)
        self.assertTrue((q[:, io.wheels] == 90).all())

    def test_latency_and_wheel_order(self):
        io = self.io
        self.assertEqual(io.wheels, [3, 7, 11, 15])
        a = torch.ones(2, 16)
        torch.testing.assert_close(io.targets(a)[1], torch.full((2,4), 10.))
        io.clear([0])
        v = io.applied_actions[:, io.wheels]
        self.assertFalse(v[0].any())
        torch.testing.assert_close(v[1], torch.full((4,), 1.))

    def test_physics(self):
        e = MuJoCoEnv(self.cfg)
        np.testing.assert_allclose(e.model.geom_solref[:, 0], .01)
        self.assertAlmostEqual(e.model.opt.timestep * e.substeps, .02)
        self.assertEqual(e.model.nv, 22)
        self.assertAlmostEqual(e.model.body_mass.sum(), 19.523, places=3)
        self.assertEqual(len(set(e.vidx)), 16)
        for _ in range(1000):
            e.step(torch.zeros(1, 16))
            self.assertFalse(e.body_contact)
        self.assertGreater(e.base_pos[0, 2], .26)
        self.assertTrue(torch.isfinite(e.obs_buf).all())

        e.set_commands(0, torch.ones(3))
        e.reset()
        self.assertFalse(e.commands.any() or e.obs_buf[:, -67:-64].any())
        e.data.qpos[2] = .1  # force a leg contact beyond the reset grace period
        e.age = 70
        e.step(torch.zeros(1, 16))
        self.assertTrue(e.body_contact and e.failure)
        e.reset()
        self.assertFalse(e.body_contact or e.failure)

    def test_transient_base_contact(self):
        import mujoco as mj
        from unittest.mock import patch

        e = MuJoCoEnv(self.cfg)
        e.age = 70
        pose = e.data.qpos.copy()
        e.data.qpos[2] = .02
        step = mj.mj_step

        def single_impact(model, data):
            step(model, data)
            # Only the first substep collides. Return the robot to clear air
            # before the other three, retaining the real contact solver output.
            data.qpos[:] = pose
            data.qvel.fill(0.)

        with patch.object(mj, 'mj_step', single_impact):
            e.step(torch.zeros(1, 16))
        self.assertEqual(e.data.ncon, 0)
        self.assertTrue(e.body_contact and e.failure)
        e.step(torch.zeros(1, 16))
        self.assertFalse(e.body_contact or e.failure)

    def test_batched_motors(self):
        env = MuJoCoEnv(self.cfg)
        q, v = env.data.qpos.copy(), env.data.qvel.copy()
        v[env.vidx] = np.arange(16)
        pos = q[env.qidx[env.legs]] + .1
        vel = np.arange(4) - 25.
        torque = env.motor_torque(q, v, pos, vel)
        np.testing.assert_allclose(torque[env.legs], 5. - v[env.vidx[env.legs]], atol=1e-12)
        np.testing.assert_allclose(torque[env.wheels], np.clip(.5 * (vel - env.wheels), -23.7, 23.7))
        batch = env.motor_torque(*(np.stack([x, -x]) for x in (q, v, pos, vel)))
        np.testing.assert_allclose(batch, [torque, -torque])

    def test_stairs(self):
        import mujoco as mj
        for kind, levels in [('stairs', [1, 2, 3, 2, 1]), ('up', [1, 2, 3]), ('down', [3, 2, 1])]:
            course = Course(kind, count=3)
            env = MuJoCoEnv(self.cfg, course=course)
            self.assertAlmostEqual(env.base_pos[0, 2].item(), .42, places=5)
            self.assertEqual(len(levels), len(course.boxes))
            for i, (lo, hi, h) in enumerate(course.boxes):
                self.assertAlmostEqual(h, course.rise * levels[i])
                if i:
                    self.assertAlmostEqual(lo, course.boxes[i-1][1])
                geom = env.model.geom(f'step_{i}')
                self.assertEqual(geom.type[0], mj.mjtGeom.mjGEOM_BOX)
                self.assertNotEqual(geom.contype[0], 0)
                np.testing.assert_allclose(geom.size * 2., [hi-lo, course.width, h])
                np.testing.assert_allclose(geom.pos, [(lo+hi)/2, course.width/2, h/2])
            self.assertAlmostEqual(course.last_edge, course.boxes[-1][0 if kind == 'up' else 1])
        with self.assertRaises(ValueError):
            Course('stairs', count=0)
        with self.assertRaises(ValueError):
            MuJoCoEnv(self.cfg, terrain=True, course=course)

    def test_rough_course(self):
        import mujoco as mj
        from locomotion.terrain import above_ground

        course = Course('rough', relief=.5)
        field = course.field()
        np.testing.assert_array_equal(field, course.field())
        self.assertFalse(np.array_equal(field, Course('rough', seed=1).field()))
        self.assertEqual((field.min(), field.max()), (0, 255))
        self.assertTrue((field[[0, -1]] == 128).all())
        env = MuJoCoEnv(self.cfg, course=course)
        self.assertAlmostEqual(env.base_pos[0, 2].item(), .42, places=5)
        self.assertAlmostEqual(env.model.hfield_size[0, 2], .5)
        np.testing.assert_allclose(env.model.hfield_data, field[::-1, :].ravel() / 255.)
        # Test the interiors of both triangles, where matching grid nodes
        # alone cannot detect an incorrect diagonal or bilinear interpolation.
        xy = np.random.default_rng(37).uniform([course.edge, .01], [course.rough_end, course.width-.01], (256, 2))
        points = np.column_stack((xy, np.ones(len(xy))))
        geom = env.model.geom('terrain').id
        down = np.array([0., 0., -1.])
        distances = [mj.mj_rayHfield(env.model, env.data, geom, p, down) for p in points]
        expected = above_ground(torch.from_numpy(points), env.heights.double(), env.scale)
        np.testing.assert_allclose(distances, expected[:, 2].numpy(), atol=1e-6)

    def test_height_field(self):
        from locomotion.terrain import above_ground, read_field
        e = MuJoCoEnv(self.cfg, terrain=True)
        expected = torch.from_numpy(read_field(self.cfg.terrain)).float()
        actual = torch.tensor(e.model.hfield_data).reshape(expected.shape).flip(0)
        torch.testing.assert_close(actual * 255., expected)
        xy = torch.tensor([[3., 4., 1.], [-1., 1., 1.]])
        z = above_ground(xy, e.heights, e.scale)[:, 2]
        torch.testing.assert_close(z, torch.tensor([1. - e.heights[30, 40], 1.]))

    def test_drive_commands(self):
        from types import SimpleNamespace
        import glfw
        from locomotion.mujoco_teleop import drive_command

        self.cfg.commands.update(lin_vel_x_range=[-.6, .6], lin_vel_y_range=[-.1, .1])
        self.cfg.environment['clip_actions'] = 3.

        def check(keys, xyz, pad=None):
            np.testing.assert_allclose(drive_command(self.cfg.commands, keys, pad), xyz)

        check(set(), (0, 0, 0))
        check({glfw.KEY_W, glfw.KEY_Q}, (.4, 0, .5))
        check({glfw.KEY_E}, (0, 0, -.5))
        check({glfw.KEY_A}, (0, .04, 0))
        check({glfw.KEY_S, glfw.KEY_D, glfw.KEY_RIGHT_SHIFT}, (-.6, -.08, 0))
        check({glfw.KEY_A, glfw.KEY_E}, (0, .04, -.5))
        check({glfw.KEY_A, glfw.KEY_D, glfw.KEY_Q, glfw.KEY_E}, (0, 0, 0))
        check({glfw.KEY_UP, glfw.KEY_LEFT}, (.4, 0, .5))
        check({glfw.KEY_W, glfw.KEY_SPACE}, (0, 0, 0))
        pad = SimpleNamespace(axes=[.1, -.1, .1, 0, 0, 0], buttons=[0] * 15)
        check(set(), (0, 0, 0), pad)
        pad.axes[glfw.GAMEPAD_AXIS_LEFT_Y] = -1.
        pad.axes[glfw.GAMEPAD_AXIS_RIGHT_X] = 1.
        check(set(), (.6, 0, -1.), pad)
        pad.buttons[glfw.GAMEPAD_BUTTON_B] = 1
        check({glfw.KEY_W}, (0, 0, 0), pad)

        self.cfg.commands.update(lin_vel_y_range=[-.3, .3], base_range=1., keyboard_side_scale=2/3)
        check({glfw.KEY_A}, (0, .2, 0))
        check({glfw.KEY_D}, (0, -.2, 0))
        check({glfw.KEY_D, glfw.KEY_E, glfw.KEY_W, glfw.KEY_LEFT_SHIFT}, (.6, -.3, -1.))
        check({glfw.KEY_S, glfw.KEY_A, glfw.KEY_Q, glfw.KEY_SPACE}, (0, 0, 0))

    def test_genesis_controls(self):
        from unittest.mock import Mock, patch
        from collections import defaultdict
        import pygame as pg
        from locomotion.genesis_teleop import read_input

        cfg = self.cfg.commands
        cfg.update(lin_vel_x_range=[-.6, .6], lin_vel_y_range=[-.1, .1])
        keys = defaultdict(int, {pg.K_w: 1, pg.K_q: 1})
        with patch.object(pg.event, 'get', return_value=[]) as events, \
                patch.object(pg.key, 'get_pressed', return_value=keys), \
                patch.object(pg.key, 'get_focused', return_value=True) as focused:
            target, reset = read_input(cfg, pg, None)
            self.assertFalse(reset)
            np.testing.assert_allclose(target, [.4, 0, .5])
            focused.return_value = False
            self.assertEqual(read_input(cfg, pg, None)[0], [0, 0, 0])
            pad = Mock()
            pad.get_instance_id.return_value = 8
            pad.get_numbuttons.return_value = 6
            pad.get_button.return_value = 0
            pad.get_axis.side_effect = [1., -1., 0.]
            target, _ = read_input(cfg, pg, pad)
            np.testing.assert_allclose(target, [.6, -.08, 0])
            events.return_value = [pg.event.Event(pg.JOYBUTTONDOWN, instance_id=8, button=0)]
            self.assertEqual(read_input(cfg, pg, pad), ([0, 0, 0], True))
            events.return_value = [pg.event.Event(pg.JOYDEVICEREMOVED, instance_id=8)]
            self.assertIsNone(read_input(cfg, pg, pad))

    def test_reject_old_interface(self):
        from tempfile import TemporaryDirectory
        from locomotion.training import dump_config_bundle, load_serialized_bundle
        env = MuJoCoEnv(self.cfg)
        with self.assertRaisesRegex(ValueError, 'three commands'):
            env.set_commands(0, torch.zeros(7))
        self.cfg.commands['num_commands'] = 7
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, 'three commands'):
            load_serialized_bundle(dump_config_bundle(tmp, self.cfg))
        self.cfg.commands['num_commands'] = 3
        self.cfg.observations.update(num_slice_obs=50, history_length=9, num_obs=507, command_scale=[1]*7)
        with self.assertRaisesRegex(ValueError, 'Dream requires'):
            self.cfg.validate()

    def test_drive_session(self):
        from locomotion.mujoco_teleop import DriveSession
        env = MuJoCoEnv(self.cfg)
        initial = env.obs_buf.clone()
        move = [.4, 0., .5]
        stop = [0., 0., 0.]
        seen = []

        def policy(obs):
            seen.append(obs.clone())
            return torch.ones(1, 16)

        session = DriveSession(env, policy)
        session.step(move)
        torch.testing.assert_close(seen[0][0, -67:-64], torch.tensor(move) * env.io.command_scale)
        self.assertTrue(env.io.applied_actions.any())
        self.assertIsNone(session.stop_stats)
        origin = env.data.qpos[:2].copy()
        session.step(stop)
        self.assertTrue(env.io.applied_actions.any())
        self.assertAlmostEqual(session.stop_stats[0], env.dt)
        self.assertAlmostEqual(session.stop_stats[1], ((env.data.qpos[:2] - origin) ** 2).sum() ** .5)
        session.paused = True
        session.step(move)
        self.assertEqual((len(seen), env.age), (2, 2))
        session.reset()
        self.assertFalse(session.paused)
        self.assertIsNone(session.stop_stats)
        torch.testing.assert_close(env.obs_buf, initial)
        env.failure = True
        session.step(move)
        self.assertEqual(env.age, 0)

    def test_course_scoring(self):
        from locomotion.wheel_legged_eval import compare_course_backends, measure_course
        c = Course('stairs')
        end = dict(x=c.finish, y=c.width / 2, z=.4, world_z=.4, tilt_deg=1., heading=0.,
                   vx=0., vy=0., failure=False, body_contact=False, t=14.)
        top = dict(end, segment='cross', x=c.edge + c.count * c.tread, world_z=1.)
        cross = dict(end, segment='cross')
        stop = dict(end, segment='stop', relative_time=1.5)
        passed = measure_course([top, cross, stop], c)
        self.assertTrue(passed['passed'])
        self.assertEqual(passed['failure_reason'], 'none')
        self.assertAlmostEqual(passed['progress_m'], c.finish - c.start)
        for reason, rows in [('brake_failed', [top, cross]), ('not_climbed', [cross, stop]),
                             ('body_contact', [dict(top, body_contact=True), cross, stop]),
                             ('fall', [top, cross, dict(stop, failure=True)]),
                             ('brake_failed', [top, cross, dict(stop, vy=.5)]),
                             ('out_of_bounds', [dict(top, y=.2)]), ('timeout', [top])]:
            report = measure_course(rows, c)
            self.assertFalse(report['passed'])
            self.assertEqual(report['failure_reason'], reason)
            self.assertEqual(report['timed_out'], reason == 'timeout')
            self.assertEqual(report['brake_failed'], reason == 'brake_failed')
        gap = compare_course_backends(passed, measure_course([top], c))
        self.assertFalse(gap['passed_match'] or gap['failure_reason_match'])
        self.assertAlmostEqual(gap['progress_diff_m'], c.finish - top['x'])
        self.assertEqual(gap['x_diff_m'], gap['progress_diff_m'])
        for key in ('peak_z_diff_m', 'max_tilt_diff_deg', 'max_lateral_diff_m',
                    'max_heading_diff_deg', 'elapsed_diff_s', 'contact_steps_diff'):
            self.assertEqual(gap[key], 0)

    def test_display_geometry(self):
        import mujoco as mj
        from locomotion.mujoco_teleop import display_model
        env = MuJoCoEnv(self.cfg, terrain=True)
        model = display_model(env)
        self.assertEqual(env.model.nmesh, 0)
        visual = model.geom_group == 2
        self.assertTrue(visual.any())
        self.assertTrue((model.geom_type[visual] == mj.mjtGeom.mjGEOM_MESH).all())
        self.assertFalse(model.geom_contype[visual].any() or model.geom_conaffinity[visual].any())
        self.assertEqual(set(model.geom_bodyid[visual]), set(range(1, env.model.nbody)))
        np.testing.assert_array_equal(model.hfield_data, env.model.hfield_data)
        for name in self.cfg.environment['joint_names']:
            self.assertEqual(model.joint(name).id, env.model.joint(name).id)
        # Verify an asymmetric pose as well as the matching joint order.
        env.data.qpos[env.qidx] += np.linspace(-.15, .15, 16)
        mj.mj_fwdPosition(env.model, env.data)
        data = mj.MjData(model)
        data.qpos[:] = env.data.qpos
        mj.mj_fwdPosition(model, data)
        np.testing.assert_array_equal(data.xpos, env.data.xpos)
        np.testing.assert_array_equal(data.xmat, env.data.xmat)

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

    def test_lstm_batches_keep_critic_memory(self):
        buf = RolloutStorage(2, 3, [1], [1], [1])
        buf.dones[0, 0] = 1
        state = torch.arange(6.).reshape(3, 1, 2, 1)
        buf.saved_hidden_states_a = [state, state + 10]
        buf.saved_hidden_states_c = [state + 20, state + 30]
        actor, critic = next(buf.reccurent_mini_batch_generator(1, 1))[-2]
        for i, memory in enumerate((*actor, *critic)):
            torch.testing.assert_close(memory.flatten(), torch.tensor([0., 2., 1.]) + 10 * i)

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

    def test_invalid_training_config(self):
        for override in ('environment.substeps=true', 'environment.control_dt=0',
                         'environment.num_actions=12', 'observations.history_length=8',
                         'commands.lin_vel_x_range=[1, -1]', 'train.algorithm.gamma=1.1',
                         'commands.lateral_fraction=1.1', 'commands.lateral_speeds=[0.1, 0.61]',
                         'commands.lateral_speeds=[0.4, 0.1]', 'train.algorithm.adaboot=1',
                         'terrain.fraction=.nan', 'train.runner.save_interval=0'):
            with self.subTest(override=override), self.assertRaises((TypeError, ValueError)):
                load_config_bundle(DEFAULT_CONFIG, overrides=[override])

    def test_config_precedence(self):
        from locomotion.training import parse_args
        cfg = load_config_bundle(DEFAULT_CONFIG, experiment_name=parse_args([]).exp_name,
                                 overrides=['train.runner.experiment_name=custom',
                                            'train.runner.max_iterations=99'], max_iterations=2)
        self.assertEqual(cfg.train['runner']['experiment_name'], 'custom')
        self.assertEqual(cfg.train['runner']['max_iterations'], 2)

    def test_main_amp_only_differ_by_prior_and_name(self):
        main = load_config_bundle(DEFAULT_CONFIG).as_dict()
        amp = load_config_bundle(DEFAULT_CONFIG.with_name('wheel_legged_amp.yaml')).as_dict()
        self.assertEqual(main['train']['runner']['experiment_name'], 'go2w_main')
        self.assertEqual(amp['train']['runner']['experiment_name'], 'go2w_amp')
        self.assertFalse(main['train']['amp']['enabled'])
        self.assertTrue(amp['train']['amp']['enabled'])
        amp['train']['amp']['enabled'] = False
        amp['train']['runner']['experiment_name'] = 'go2w_main'
        self.assertEqual(main, amp)
        weights = main['reward']['weights']
        self.assertEqual(weights['gait_lateral_prior'], 0.)
        self.assertEqual(weights['gait_duty_imbalance'], 0.)
        self.assertEqual(weights['standstill_brake'], -.8)

    def test_config_snapshot(self):
        from tempfile import TemporaryDirectory
        from locomotion.training import dump_config_bundle, load_serialized_bundle
        with TemporaryDirectory() as tmp:
            restored = load_serialized_bundle(dump_config_bundle(tmp, self.cfg))
        self.assertEqual(restored.as_dict(), self.cfg.as_dict())
        restored.commands['lin_vel_y_range'][0] = -10
        self.assertNotEqual(restored.commands, self.cfg.commands)

    def test_override_typo(self):
        with self.assertRaises(KeyError):
            load_config_bundle(DEFAULT_CONFIG, overrides=['reward.weights.typo=1'])

    def test_wheel_rewards(self):
        from types import SimpleNamespace
        from locomotion.robot_model import WHEEL_RADIUS, WHEEL_WIDTH
        from locomotion.wheel_legged_env.services.rewards import RewardFunctions, wheel_support
        # Rest, rolling, loaded skid, low swing, clear swing above raised ground.
        pos = torch.zeros(5, 4, 3)
        pos[..., 2] = WHEEL_RADIUS + .1
        pos[4, :, 2] += self.cfg.reward['swing_height_m']
        quat = torch.zeros(5, 4, 4)
        quat[..., 0] = 1.
        vel, ang = torch.zeros_like(pos), torch.zeros_like(pos)
        vel[1, :, 0] = 10 * WHEEL_RADIUS
        ang[1, :, 1] = 10.
        vel[2:, :, 1] = -.4
        force = torch.zeros_like(pos)
        force[:3, :, 2] = 25.
        robot = SimpleNamespace(get_links_pos=lambda ids: pos, get_links_quat=lambda ids: quat,
                                get_links_vel=lambda ids: vel, get_links_ang=lambda ids: ang)
        env = SimpleNamespace(dt=.02, device='cpu', env_cfg=self.cfg.environment, robot=robot,
                              feet_indices=list(range(4)), contact_force=force,
                              reward_cfg=dict(failure_cost=0., swing_height_m=self.cfg.reward['swing_height_m'],
                                              weights={'lateral_slip': -1., 'swing_deficit': -1.}),
                              _clearance=lambda point: point - torch.tensor([0., 0., .1]),
                              termination_manager=SimpleNamespace(failure_mask=torch.zeros(5, dtype=torch.bool)))
        rewards = RewardFunctions(env)
        _, values = rewards.compute_total_reward()
        torch.testing.assert_close(values['lateral_slip'], torch.tensor([0., 0., .4, 0., 0.]))
        torch.testing.assert_close(values['swing_deficit'], torch.tensor([0., 0., 0., .4, 0.]))
        torch.testing.assert_close(rewards.point[0, :, 1], torch.tensor([.0481, -.0481] * 2))
        force[1].zero_()
        vel[3] = torch.tensor([.4, 0., 0.])
        _, values = rewards.compute_total_reward()
        # A wheel rolling at its surface speed stays unpenalized when unloaded.
        torch.testing.assert_close(values['swing_deficit'], torch.tensor([0., 0., 0., .4, 0.]))
        # Rolling direction turns with yaw. Tilt changes the supporting edge.
        quat[1] = torch.tensor([.5**.5, 0., 0., .5**.5])
        ang[1] = 0.
        quat[0] = torch.tensor([np.cos(.2), np.sin(.2), 0., 0.])
        point, slip, _ = wheel_support(pos, quat, vel, ang, rewards.offset)
        self.assertAlmostEqual(slip[1, 0].item(), 10 * WHEEL_RADIUS, places=5)
        self.assertAlmostEqual(point[0, 0, 2].item(), WHEEL_RADIUS + .1 - WHEEL_RADIUS * np.cos(.4)
                               + (.0481 - WHEEL_WIDTH/2) * np.sin(.4), places=5)

    def test_side_commands_and_curriculum(self):
        from types import SimpleNamespace
        from locomotion.wheel_legged_env.managers.command import CommandManager
        from locomotion.wheel_legged_env.services.progression import CurriculumLearning
        from locomotion.wheel_legged_env.services.rewards import RewardFunctions
        torch.manual_seed(32)
        n = 10000
        e = SimpleNamespace(device='cpu', num_envs=n, command_cfg=self.cfg.commands, curriculum_cfg=self.cfg.curriculum,
                            grid=None, route_mask=torch.zeros(n, dtype=torch.bool), braking=torch.zeros(n, dtype=torch.bool),
                            speed_clock=torch.tensor(0), speed_stats=torch.zeros(2, 2), max_episode_length=1,
                            commands=torch.zeros(n, 3), heading=torch.zeros(n), forward_world=torch.ones(n, 3),
                            env_cfg=self.cfg.environment, reward_cfg=self.cfg.reward, dt=.02)
        e.direct_yaw = torch.zeros(n, dtype=torch.bool)
        e.episode_lengths = torch.zeros(n, dtype=torch.long)
        mgr = e.command_manager = CommandManager(e)
        mgr.resample_commands(torch.arange(n))
        mgr.update_heading()
        e.forward_world.neg_()
        mgr.update_heading()
        x, y, yaw = e.commands.unbind(1)
        side = (x == 0) & (y != 0)
        self.assertAlmostEqual(side.float().mean().item(), .25, delta=.02)
        self.assertAlmostEqual((y[side] > 0).float().mean().item(), .5, delta=.04)
        self.assertFalse(yaw[side].any())
        self.assertLessEqual(yaw.abs().max().item(), 1.)
        torch.testing.assert_close(y[side].abs().unique(), mgr.speeds)
        e.commands.zero_()
        e.direct_yaw.zero_()
        y[::2], y[1::2] = .24, -.24
        e.base_lin_vel = e.commands * (.164/.24)
        score = RewardFunctions(e)._reward_tracking_planar()
        self.assertLess(score.max().item(), .85)
        torch.testing.assert_close(score[::2], score[1::2])
        e.base_lin_vel.zero_()
        self.assertLess(RewardFunctions(e)._reward_tracking_planar().max().item(), .2)
        curriculum = CurriculumLearning(e)
        curriculum.update_commands((y > 0).float(), mgr.lateral_directions())
        self.assertAlmostEqual(mgr.lateral_limit.item(), .24)
        # Even perfect tracking at the frontier needs both directions at lower speeds.
        curriculum.update_commands(torch.ones(n), mgr.lateral_directions())
        self.assertAlmostEqual(mgr.lateral_limit.item(), .24)
        y[:6] = torch.tensor([.12, -.12, .18, -.18, .24, -.24])
        score = RewardFunctions(e)._reward_tracking_planar()
        self.assertLess(score[:6].max().item(), .25)
        curriculum.update_commands((y != -.12).float(), mgr.lateral_directions())
        self.assertAlmostEqual(mgr.lateral_limit.item(), .24)
        curriculum.update_commands(torch.ones(n), mgr.lateral_directions())
        self.assertAlmostEqual(mgr.lateral_limit.item(), .36)
        self.assertEqual(e.command_ranges[:, 0, 1].max().item(), 1.)
        e.commands[:, 0] = .5
        score = RewardFunctions(e)._reward_tracking_planar()
        torch.testing.assert_close(score, torch.exp(-4 * e.commands[:, :2].square().sum(1)))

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
        from genesis.utils.misc import qd_to_torch
        from locomotion.training import EnvFactory
        device = genesis_device()
        for terrain in (False, True):
            self.cfg.terrain['terrain'] = terrain
            env = EnvFactory(self.cfg).create_env(num_envs=3, device=device, show_viewer=False, train_mode=False)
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
        from locomotion.training.env_factory import EnvFactory
        self.cfg.terrain['terrain'] = False
        env = EnvFactory(self.cfg).create_env(num_envs=3, device=genesis_device(), show_viewer=False)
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
        env.episode_length_buf[2] = env.max_episode_length - 1
        env.contact_force[2, 0, 0] = 100.
        self.assertFalse(env.termination_manager.check_termination()[2])
        env.episode_length_buf[2] = 0
        # A normal timeout, a simultaneous fall and timeout, and a continuing row.
        env.episode_length_buf[:2] = env.max_episode_length - 1
        env.episode_lengths[:2] = env.max_episode_length - 1
        previous = env.io.history.clone()
        env.set_commands(slice(None), [[0., .24, 0.], [0., -.24, .1], [.2, -.24, 0.]])
        q = env.robot.get_qpos().clone()
        q[1, 3:7] = torch.tensor([0., 1., 0., 0.], device=env.device)
        env.robot.set_qpos(q, zero_velocity=True)
        obs, privileged, reward, done, info = env.step(torch.ones_like(env.actions) * .1)
        self.assertEqual(done.tolist(), [True, True, False])
        torch.testing.assert_close(info['episode_returns'], reward[:2])
        self.assertEqual(env.lateral_tracking[:, 0].tolist(), [1., 0.])
        metrics = env.lateral_metrics()
        self.assertIn('Gait/left_clear_2cm', metrics)
        self.assertNotIn('Tracking/right_vy_mae', metrics)
        self.assertEqual(info['time_outs'].tolist(), [1., 0., 0.])
        self.assertEqual(env.episode_length_buf.tolist(), [0, 0, 1])
        terminal = info['terminal_observations']
        torch.testing.assert_close(env.terrain_scan, env._height_scan(slice(None)))
        self.assertEqual(terminal.shape, (1, 315))
        self.assertEqual(privileged.shape, (3, 315))
        self.assertEqual(terminal[0, -1], 1.)
        self.assertFalse(privileged[:, -1].any())
        torch.testing.assert_close(privileged[:, :73], obs[:, -73:])
        torch.testing.assert_close(obs[2, :365], previous[2].flatten())
        self.assertFalse(obs[:2, :365].any())
        self.assertFalse(env.actions[:2].any())
        self.assertTrue(env.actions[2].any())
        self.assertTrue((reward >= 0).all())
        self.assertTrue(torch.isfinite(obs).all())
        env.reset_iteration()
        env.reward_functions.terms.pop('swing_deficit')
        env.set_commands(slice(None), [0., -.12, 0.])
        env.step(torch.zeros_like(env.actions))
        metrics = env.lateral_metrics()
        self.assertNotIn('Gait/right_clear_2cm', metrics)
        self.assertNotIn('Tracking/left_vy_mae', metrics)
        self.assertAlmostEqual(metrics['Tracking/right_vy_mae'], (env.base_lin_vel[:, 1] + .12).abs().mean().item())


if __name__ == '__main__':
    unittest.main(verbosity=2)
