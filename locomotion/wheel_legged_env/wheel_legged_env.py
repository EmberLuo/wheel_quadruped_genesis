"""Batched Go2W control, episode transitions and auto-reset for PPO."""
import math
import torch
from genesis.utils.geom import inv_quat, transform_by_quat

from ..policy_io import PolicyIO
from ..terrain import above_ground
from . import checkpoint
from .core.robot_properties import RobotPropertiesManager
from .core.scene import SceneManager
from .managers.command import CommandManager
from .managers.termination import TerminationManager
from .services.progression import CurriculumLearning, DomainRandomization
from .services.rewards import RewardFunctions


class WheelLeggedEnv:
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg,
                 curriculum_cfg, domain_rand_cfg, terrain_cfg, robot_morphs="urdf",
                 show_viewer=False, num_view=1, device="cuda", train_mode=True, saved_scene=None):
        self.device = torch.device(device)
        self.mode = train_mode

        # Configuration parameters
        self.num_envs = num_envs
        self.num_obs = obs_cfg["num_obs"]
        self.num_slice_obs = obs_cfg["num_slice_obs"]
        self.history_length = obs_cfg["history_length"]
        self.num_privileged_obs = None  # 这个属性必须存在
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]

        # Configuration dictionaries
        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg
        self.curriculum_cfg = curriculum_cfg
        self.domain_rand_cfg = domain_rand_cfg
        self.terrain_cfg = terrain_cfg

        self.dt = env_cfg['control_dt']
        self.max_episode_length = math.ceil(env_cfg['episode_length_s'] / self.dt)
        self.command_period = max(1, round(env_cfg['resampling_time_s'] / self.dt))
        self.io = PolicyIO(env_cfg, obs_cfg, num_envs, self.device)
        if train_mode:
            self.reward_functions = RewardFunctions(self)
        scene = SceneManager(self)
        if saved_scene is None:
            scene.create_scene(show_viewer, num_view)
            scene.add_terrain()
            scene.add_robot(robot_morphs)
        else:
            scene.load(saved_scene, show_viewer)
        scene.build_scene()
        self.q_order = sorted(range(self.num_actions), key=self.motors_dof_idx.__getitem__)
        properties = RobotPropertiesManager(self)
        properties.init_robot_properties()
        properties.init_force_limits()
        self.feet_indices = [self.robot.get_link(name).idx_local for name in env_cfg['foot_link']]
        self.command_manager = CommandManager(self)
        self.command_manager.init_command_ranges()
        self.curriculum_learning = CurriculumLearning(self)
        self.domain_randomization = DomainRandomization(self)
        self.termination_manager = TerminationManager(self)
        self._init_buffers()
        self.reset()

    def _init_buffers(self):
        def zeros(*shape, dtype=torch.float32):
            return torch.zeros((self.num_envs, *shape), device=self.device, dtype=dtype)

        self.base_pos = zeros(3)
        self.base_quat = zeros(4)
        self.base_lin_vel = zeros(3)
        self.base_ang_vel = zeros(3)
        self.global_gravity = zeros(3)
        self.global_gravity[:, 2] = -1
        self.projected_gravity = zeros(3)
        self.forward_axis = zeros(3)
        self.forward_axis[:, 0] = 1
        self.forward_world = zeros(3)
        self.contact_force = zeros(self.robot.n_links, 3)
        self.dof_pos = zeros(self.num_actions)
        self.dof_vel = zeros(self.num_actions)
        self.commands = zeros(self.num_commands)
        self.rew_buf = zeros()
        self.episode_length_buf = zeros(dtype=torch.long)  # staggered timeout clock
        self.episode_lengths = zeros(dtype=torch.long)  # actual age since reset
        self.terrain_buf = zeros(dtype=torch.bool)
        self.tracking_sum = zeros(2)
        self.episode_sums = {}
        self.reset_iteration()

    @property
    def actions(self):
        return self.io.filtered_actions

    def set_commands(self, envs_idx, commands):
        self.command_manager.set_commands(envs_idx, commands)
        self.obs_buf[envs_idx, -self.num_commands:] = self.commands[envs_idx] * self.io.command_scale

    def _observe(self, rows=slice(None), *, advance=True):
        return self.io.observe(self.base_ang_vel, self.projected_gravity, self.dof_pos,
                               self.dof_vel, self.commands, noisy=self.mode, rows=rows, advance=advance)

    def _read_state(self):
        r = self.robot
        self.base_pos = above_ground(r.get_pos(), self.terrain_height, self.horizontal_scale)
        self.base_quat = r.get_quat()
        inv = inv_quat(self.base_quat)
        self.base_lin_vel = transform_by_quat(r.get_vel(), inv)
        self.base_ang_vel = transform_by_quat(r.get_ang(), inv)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv)
        self.forward_world = transform_by_quat(self.forward_axis, self.base_quat)
        self.dof_pos = r.get_dofs_position(self.motors_dof_idx)
        self.dof_vel = r.get_dofs_velocity(self.motors_dof_idx)
        self.contact_force = r.get_links_net_contact_force()

    def step(self, actions):
        position, velocity = self.io.targets(actions)
        self.robot.control_dofs_position(position, self.joint_dof_idx)
        self.robot.control_dofs_velocity(velocity, self.wheel_dof_idx)
        self.scene.step()
        if self.scene.get_error_envs_mask().any():
            raise FloatingPointError('Genesis reported a solver error')
        self._read_state()
        self.episode_length_buf += 1
        self.episode_lengths += 1
        done = self.termination_manager.check_termination()
        timeout = self.termination_manager.timeout_mask
        info = {'time_outs': timeout.float()}
        if self.mode:
            self._score_transition()
            # Peek before auto-reset. Neither terminal nor continuing histories advance here.
            truncated = timeout.nonzero().flatten()
            if truncated.numel():
                info['terminal_observations'] = self._observe(truncated, advance=False)
            periodic = (self.episode_lengths.remainder(self.command_period) == 0) & ~done
            self.command_manager.resample_commands(periodic.nonzero().flatten())
            ids = done.nonzero().flatten()
            if ids.numel():
                info['episode'] = self._finish_episodes(ids)
                self.reset_idx(ids)
        self.obs_buf = self._observe()
        return self.obs_buf, None, self.rew_buf, done, info

    def _score_transition(self):
        self.rew_buf, terms = self.reward_functions.compute_total_reward()
        terms['return'] = self.rew_buf
        for key, value in terms.items():
            if key not in self.episode_sums:
                self.episode_sums[key] = torch.zeros_like(self.rew_buf)
            self.episode_sums[key].add_(value)
        measured = torch.stack((self.base_lin_vel[:, 0], self.base_ang_vel[:, 2]), dim=1)
        error = (self.commands[:, [0, 2]] - measured).abs()
        self.tracking_sum += error
        self.error_sum += error.sum(0)
        self.sample_count += self.num_envs

    def _finish_episodes(self, ids):
        steps = self.episode_lengths[ids].float()
        info = {key: (value[ids] if key == 'return' else value[ids] / steps).mean() for key, value in self.episode_sums.items()}
        failures = self.termination_manager.failure_mask[ids].float().sum()
        self.failures += failures
        self.finished += len(ids)
        info.update(count=len(ids), fail_rate=failures / len(ids), length=steps.mean())
        self.curriculum_learning.update_commands(ids)
        return info

    def get_observations(self):
        return self.obs_buf

    def get_privileged_observations(self):
        return None

    def reset_iteration(self):
        self.error_sum = torch.zeros(2, device=self.device)
        self.sample_count = 0
        self.finished = 0
        self.failures = torch.zeros((), device=self.device)

    def reset_idx(self, ids):
        if not ids.numel():
            return
        self.io.clear(ids)
        self.dof_pos[ids] = self.init_dof_pos[ids]
        self.base_quat[ids] = self.base_init_quat
        self.base_pos[ids] = self.base_init_pos
        if self.terrain_cfg['terrain'] and self.mode:
            rough = torch.rand(len(ids), device=self.device) < self.terrain_cfg['fraction']
            point = torch.randint(1, len(self.base_terrain_pos), (len(ids),), device=self.device)
            self.terrain_buf[ids] = rough
            self.base_pos[ids] = self.base_terrain_pos[torch.where(rough, point, 0)]
        qpos = torch.cat((self.base_pos[ids], self.base_quat[ids], self.dof_pos[ids][:, self.q_order]), 1)
        self.robot.set_qpos(qpos, envs_idx=ids, zero_velocity=True)
        self.base_pos[ids] = above_ground(self.base_pos[ids], self.terrain_height, self.horizontal_scale)
        self.projected_gravity[ids] = transform_by_quat(self.global_gravity[ids], self.inv_base_init_quat)
        self.forward_world[ids] = transform_by_quat(self.forward_axis[ids], self.base_init_quat)
        for buffer in (self.dof_vel, self.base_lin_vel, self.base_ang_vel, self.contact_force,
                       self.episode_length_buf, self.episode_lengths, self.tracking_sum, *self.episode_sums.values()):
            buffer[ids] = 0
        if self.mode:
            self.command_manager.resample_commands(ids)
            self.domain_randomization.apply_randomization(ids)
        else:
            self.commands[ids] = 0

    def reset(self):
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self.obs_buf = self._observe()
        return self.obs_buf, None

    def training_state(self):
        return checkpoint.capture(self)

    def restore_training_state(self, state):
        checkpoint.restore(self, state)

    def close(self):
        self.scene.destroy()
