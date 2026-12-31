"""Batched Go2W control, episode transitions and auto-reset for PPO."""
import math
import torch
from genesis.utils.geom import inv_quat, transform_by_quat

from rsl_rl.modules import dream as layout

from ..policy_io import PolicyIO
from ..terrain import ROUTE_START, above_ground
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
                 show_viewer=False, num_view=1, device="cuda", train_mode=True, saved_scene=None, course=None):
        self.device = torch.device(device)
        self.mode = train_mode
        if course and (train_mode or saved_scene is not None or terrain_cfg['terrain']):
            raise ValueError('Courses require a fresh evaluation scene without PNG terrain')
        self.course = course

        # Configuration parameters
        self.num_envs = num_envs
        self.num_obs = obs_cfg["num_obs"]
        self.num_privileged_obs = obs_cfg['privileged_dim'] if train_mode else None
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
        if self.num_privileged_obs and self.num_privileged_obs != layout.VELOCITY.stop + self.robot.n_links * 3 + layout.SCAN_DIM + 1:
            raise ValueError('Critic width does not match actual robot contact links')
        self.feet_indices = [self.robot.get_link(name).idx_local for name in env_cfg['foot_link']]
        self.termination_manager = TerminationManager(self)
        self._init_buffers()
        if train_mode:
            self.penalised_links = [link.idx_local for link in self.robot.links
                                    if link.name == 'base' or link.name.endswith(('_thigh', '_calf'))]
            self.reward_functions = RewardFunctions(self)
            self.command_manager = CommandManager(self)
            self.curriculum_learning = CurriculumLearning(self)
            self.domain_randomization = DomainRandomization(self)
        self.reset()

    def _init_buffers(self):
        def zeros(*shape, dtype=torch.float32):
            return torch.zeros((self.num_envs, *shape), device=self.device, dtype=dtype)

        self.base_pos = zeros(3)
        self.base_quat = zeros(4)
        self.base_lin_vel = zeros(3)
        self.world_velocity = zeros(3)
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
        self.last_dof_vel = zeros(self.num_actions)
        self.commands = zeros(self.num_commands)
        self.rew_buf = zeros()
        self.episode_length_buf = zeros(dtype=torch.long)  # staggered timeout clock
        self.episode_lengths = zeros(dtype=torch.long)  # actual age since reset
        self.travel_budget = zeros()
        self.episode_sums = {}
        if not self.mode:
            return

        self.scan_grid = torch.cartesian_prod(torch.linspace(-.8, .8, 17, device=self.device),
                                              torch.linspace(-.5, .5, 11, device=self.device))
        self.terrain_scan = None
        self.heading = zeros()
        self.speed_stats = torch.zeros(2, 2, device=self.device)
        self.speed_clock = torch.zeros((), device=self.device, dtype=torch.long)
        self.braking = zeros(dtype=torch.bool)
        self.direct_yaw = zeros(dtype=torch.bool)
        self.collect_amp_obs = False
        self.last_loaded = zeros(4, dtype=torch.bool)
        self.foot_air_time = zeros(4)
        self.foot_contact_time = zeros(4)
        self.foot_air_ema = zeros(4)
        self.swing_peak_gap = zeros(4)
        self.swing_start_y = zeros(4)
        self.nominal_axle_y = torch.tensor([.142, -.142, .142, -.142], device=self.device)
        if self.grid:
            self.tile_type = self.grid.assign(self.num_envs)
            self.stair_level = zeros(dtype=torch.long)
            self.frontier = zeros(dtype=torch.long)
            self.route_limit = zeros(dtype=torch.long)
            self.route_variant = zeros(dtype=torch.long)
            self.route_open_loop = zeros(dtype=torch.bool)
            self.route_progress_x = zeros()
            self.stall_ticks = zeros(dtype=torch.long)
            self.stop_ticks = zeros(dtype=torch.long)
            self.had_contact = zeros(dtype=torch.bool)
            self.grid.initialize(self)
        else:
            self.terrain_buf = zeros(dtype=torch.bool)
            self.route_mask = zeros(dtype=torch.bool)
        self.reset_iteration()

    @property
    def actions(self):
        return self.io.filtered_actions

    def set_commands(self, envs_idx, commands):
        self.io.set_commands(self.obs_buf, self.commands, envs_idx, commands)

    def _observe(self, rows=slice(None), *, advance=True):
        return self.io.observe(self.base_ang_vel, self.projected_gravity, self.dof_pos,
                               self.dof_vel, self.commands, noisy=self.mode, rows=rows, advance=advance)

    def _clearance(self, pos):
        if self.course and self.terrain_height is None:
            return self.course.stair_height(pos)
        relative = above_ground(pos, self.terrain_height, self.horizontal_scale)
        if self.grid:
            relative[:, 2] -= self.grid.height(pos[:, :2])
        return relative

    def _read_state(self):
        r = self.robot
        self.base_pos = self._clearance(r.get_pos())
        self.base_quat = r.get_quat()
        inv = inv_quat(self.base_quat)
        self.world_velocity = r.get_vel()
        self.base_lin_vel = transform_by_quat(self.world_velocity, inv)
        self.base_ang_vel = transform_by_quat(r.get_ang(), inv)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv)
        self.forward_world = transform_by_quat(self.forward_axis, self.base_quat)
        self.dof_pos = r.get_dofs_position(self.motors_dof_idx)
        self.dof_vel = r.get_dofs_velocity(self.motors_dof_idx)
        self.contact_force = r.get_links_net_contact_force()
        if self.mode:
            # Reward and critic share the same clean scan. Only the critic adds noise.
            self.terrain_scan = self._height_scan(slice(None))

    def _simulate(self, actions):
        position, velocity = self.io.targets(actions)
        steps = self.env_cfg['substeps']
        delay = None
        if self.mode and self.env_cfg.get('random_substep_delay'):
            delay = torch.randint(steps, (self.num_envs, 1), device=self.device)
        peak = None
        for i in range(steps):
            last = i == steps - 1
            if delay is not None and not last:
                u = torch.where(i < delay, self.io.previous_filtered, self.actions)
                pos, vel = self.io.motor_targets(u)
            else:
                pos, vel = position, velocity
                if delay is not None:
                    self.io.applied_actions.copy_(self.actions)
            self.robot.control_dofs_position(pos, self.joint_dof_idx)
            self.robot.control_dofs_velocity(vel, self.wheel_dof_idx)
            self.scene.step(update_visualizer=last)
            if not last:  # _read_state reads the final vectors for the critic and wheel loads.
                force = self.robot.get_links_net_contact_force().norm(dim=-1)
                peak = force if peak is None else torch.maximum(peak, force)
        if self.scene.get_error_envs_mask().any():
            raise FloatingPointError('Genesis reported a solver error')
        return peak

    def axle_positions_body(self):
        relative = self.robot.get_links_pos(self.feet_indices) - self.robot.get_pos()[:, None]
        inv = inv_quat(self.base_quat).repeat_interleave(4, 0)
        return transform_by_quat(relative.flatten(0, 1), inv).reshape(self.num_envs, 4, 3)

    def get_amp_observations(self):
        """Clean physical state for the discriminator only, in the trunk frame."""
        return torch.cat((self.dof_pos[:, self.io.legs], self.base_lin_vel,
                          self.base_ang_vel, self.dof_vel[:, self.io.legs]), dim=1)

    def step(self, actions):
        self.last_dof_vel.copy_(self.dof_vel)
        earlier_contacts = self._simulate(actions)
        self._read_state()
        self.episode_length_buf += 1
        self.episode_lengths += 1
        done = self.termination_manager.check_termination(earlier_contacts)
        timeout = self.termination_manager.timeout_mask
        info = {'time_outs': timeout.float()}
        if self.mode:
            self.travel_budget += self.commands[:, :2].norm(dim=1) * self.dt
            self._score_transition()
            if self.collect_amp_obs:
                info['amp_next_obs'] = self.get_amp_observations()
                info['amp_terrain_mask'] = self.terrain_buf.clone()
                info['amp_route_mask'] = self.route_mask.clone()
                info['amp_failure'] = self.termination_manager.failure_mask.clone()
                # Exclude spawn transients from the physical replay buffer.
                info['amp_valid'] = ~info['amp_failure'] & (self.episode_lengths > 1)
            # Peek before auto-reset. Neither terminal nor continuing histories advance here.
            truncated = timeout.nonzero().flatten()
            if truncated.numel():
                terminal = self._observe(truncated, advance=False)
                info['terminal_observations'] = self._critic(terminal, truncated) if self.num_privileged_obs else terminal
            periodic = (self.episode_lengths.remainder(self.command_period) == 0) & ~done & ~self.route_mask
            self.command_manager.resample_commands(periodic.nonzero().flatten())
            ids = done.nonzero().flatten()
            if ids.numel():
                info['episode_returns'] = self.episode_sums['return'][ids]
                info['episode_lengths'] = self.episode_lengths[ids]
                info['episode'] = self._finish_episodes(ids)
                self.reset_idx(ids)
            self.command_manager.update_heading()
        self.obs_buf = self._observe()
        return self.obs_buf, self.get_privileged_observations(), self.rew_buf, done, info

    def _score_transition(self):
        self.rew_buf, terms = self.reward_functions.compute_total_reward()
        tracking = terms.get('tracking_planar')
        if tracking is None:  # Reward ablation still needs the curriculum score.
            tracking = self.reward_functions._reward_tracking_planar()
        side = self.command_manager.lateral_directions()
        self.curriculum_learning.update_commands(tracking, side)
        terms['return'] = self.rew_buf
        for key, value in terms.items():
            if key not in self.episode_sums:
                self.episode_sums[key] = torch.zeros_like(self.rew_buf)
            self.episode_sums[key].add_(value)
        measured = torch.cat((self.base_lin_vel[:, :2], self.base_ang_vel[:, 2:3]), dim=1)
        error = (self.commands - measured).abs()
        self.error_sum += error.sum(0)
        self.sample_count += self.num_envs
        if self.command_manager.has_lateral:
            self.lateral_tracking[:, 0] += side.sum(1)
            self.lateral_tracking[:, 1] += (side * error[:, 1]).sum(1)
            if 'swing_deficit' in terms:
                wheels = self.reward_functions
                clear = ((wheels.gap >= .02) & ~wheels.loaded).float().mean(1)
                self.lateral_tracking[:, 2] += (side * clear).sum(1)

    def lateral_metrics(self):
        if not self.command_manager.has_lateral:
            return {}
        stats = {'Curriculum/lateral_speed': self.command_manager.lateral_limit.item()}
        for name, (count, error, clear) in zip(('left', 'right'), self.lateral_tracking.tolist()):
            if count:
                stats[f'Tracking/{name}_vy_mae'] = error / count
                if 'swing_deficit' in self.reward_functions.terms:
                    stats[f'Gait/{name}_clear_2cm'] = clear / count
        return stats

    def terrain_metrics(self):
        # Levels are per environment. Results count all completed episodes, including repeated resets.
        stats = {}
        counts = self.grid.family_counts
        levels = torch.zeros_like(counts).index_add_(0, self.tile_type, self.stair_level)
        means = (levels / counts.clamp_min(1)).tolist()
        for i, (count, passed, fell, outside, expired, brake_failed, contact) in enumerate(self.terrain_results.tolist()):
            key = 'Curriculum/' + self.grid.names[i]
            stats[key + '_level'] = means[i]
            stats[key + '_episodes'] = count
            if count:
                stats[key + '_pass_rate'] = passed / count
                stats[key + '_fall_rate'] = fell / count
                stats[key + '_contact_rate'] = contact / count
                if i >= ROUTE_START:
                    stats[key + '_off_route_rate'] = outside / count
                    stats[key + '_timeout_rate'] = expired / count
                    stats[key + '_brake_fail_rate'] = brake_failed / count
        stairs = self.grid.stair_families
        stats['Curriculum/stair_level'] = levels[stairs].sum() / counts[stairs].sum().clamp_min(1)
        return stats

    def _finish_episodes(self, ids):
        steps = self.episode_lengths[ids].float()
        info = {key: (value[ids] if key == 'return' else value[ids] / steps).mean() for key, value in self.episode_sums.items()}
        failures = self.termination_manager.failure_mask[ids].float().sum()
        self.failures += failures
        self.finished += len(ids)
        info.update(count=len(ids), fail_rate=failures / len(ids), length=steps.mean())
        if self.grid:
            manager = self.termination_manager
            results = torch.stack((torch.ones_like(manager.passed[ids]), manager.passed[ids], manager.fell[ids],
                                   manager.off_route[ids], manager.route_expired[ids], manager.brake_failed[ids],
                                   self.had_contact[ids]), dim=1)
            self.terrain_results.index_add_(0, self.tile_type[ids], results.long())
            self.grid.promote(self, ids)
        return info

    def get_observations(self):
        return self.obs_buf

    def _height_scan(self, rows):
        # Yaw-aligned 17 x 11 samples. Recover world z from the relative base height.
        forward = torch.nn.functional.normalize(self.forward_world[rows, :2], dim=-1)
        left = torch.stack((-forward[:, 1], forward[:, 0]), dim=1)
        offsets = self.scan_grid @ torch.stack((forward, left), dim=1)
        base = self.base_pos[rows]
        ground = -self._clearance(torch.cat((base[:, :2], torch.zeros_like(base[:, 2:])), 1))[:, 2:]
        xy = base[:, None, :2] + offsets
        z = (ground + base[:, 2:])[:, None].expand(-1, xy.size(1), -1)
        points = torch.cat((xy, z), dim=-1).flatten(0, 1)
        return self._clearance(points)[:, 2].reshape(len(base), -1)

    def _critic(self, obs, rows):
        forces = self.contact_force[rows].flatten(1) / 25. - 1.
        heights = (self.terrain_scan[rows] - .5).clamp(-1., 1.) * 5
        if self.obs_cfg['noise']['use'] and self.obs_cfg['noise']['height']:
            heights += torch.empty_like(heights).uniform_(-1, 1) * self.obs_cfg['noise']['height'] * 5
        valid = (self.episode_lengths[rows, None] >= layout.HISTORY).float()
        vel = self.base_lin_vel[rows] * self.obs_cfg['obs_scales']['lin_vel']
        return torch.cat((obs[:, layout.HISTORY_DIM:], vel, forces, heights, valid), dim=1).clamp(-100, 100)

    def get_privileged_observations(self):
        if self.num_privileged_obs:
            return self._critic(self.obs_buf, slice(None))
        return None

    def reset_iteration(self):
        if self.grid:
            self.terrain_results = torch.zeros(len(self.grid.names), 7, dtype=torch.long, device=self.device)
        self.error_sum = torch.zeros(3, device=self.device)
        self.lateral_tracking = torch.zeros(2, 3, device=self.device)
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
        if self.terrain_cfg['terrain'] and self.mode and not self.grid:
            rough = torch.rand(len(ids), device=self.device) < self.terrain_cfg['fraction']
            point = torch.randint(1, len(self.base_terrain_pos), (len(ids),), device=self.device)
            self.terrain_buf[ids] = rough
            self.base_pos[ids] = self.base_terrain_pos[torch.where(rough, point, 0)]
        if self.grid:
            self.grid.spawn(self, ids)
        qpos = torch.cat((self.base_pos[ids], self.base_quat[ids], self.dof_pos[ids][:, self.q_order]), 1)
        self.robot.set_qpos(qpos, envs_idx=ids, zero_velocity=True)
        self.base_pos[ids] = self._clearance(self.base_pos[ids])
        self.projected_gravity[ids] = transform_by_quat(self.global_gravity[ids], inv_quat(self.base_quat[ids]))
        self.forward_world[ids] = transform_by_quat(self.forward_axis[ids], self.base_quat[ids])
        for buffer in (self.dof_vel, self.base_lin_vel, self.world_velocity, self.base_ang_vel, self.contact_force,
                       self.episode_length_buf, self.episode_lengths, self.travel_budget, self.last_dof_vel, *self.episode_sums.values()):
            buffer[ids] = 0
        if self.mode:
            self.last_loaded[ids] = True
            self.foot_air_ema[ids] = .25
            self.foot_air_time[ids] = 0
            self.foot_contact_time[ids] = 0
            self.swing_peak_gap[ids] = 0
            self.swing_start_y[ids] = self.nominal_axle_y
            self.direct_yaw[ids] = False
            self.command_manager.resample_commands(ids)
            self.command_manager.update_heading(ids)
            if self.grid:
                self.grid.set_deadline(self, ids)
            if len(ids) == self.num_envs:
                self.terrain_scan = self._height_scan(slice(None))
            else:
                self.terrain_scan[ids] = self._height_scan(ids)
            self.domain_randomization.apply_randomization(ids)
        else:
            self.commands[ids] = 0

    def reset(self):
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self.obs_buf = self._observe()
        return self.obs_buf, self.get_privileged_observations()

    def training_state(self):
        return checkpoint.capture(self)

    def restore_training_state(self, state):
        checkpoint.restore(self, state)

    def close(self):
        self.scene.destroy()
