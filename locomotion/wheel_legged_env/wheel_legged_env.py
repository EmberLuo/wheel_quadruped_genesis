"""
Wheel-Quadruped Robot Environment

This module implements the environment for training wheel-legged quadruped robots
using reinforcement learning. The environment provides observations, rewards,
and handles robot physics simulation.
"""

import torch
import math
import genesis as gs
from genesis.utils.geom import transform_by_quat
from ..policy_io import PolicyIO
from .core.robot_properties import RobotPropertiesManager
from .core.scene import SceneManager
from .core.simulation import SimulationManager
from .controllers.robot import RobotController
from .managers.command import CommandManager
from .managers.observation import ObservationManager
from .managers.termination import TerminationManager
from .services.progression import CurriculumLearning, DomainRandomization
from .services.rewards import RewardFunctions

class WheelLeggedEnv:
    """
    Environment for wheel-legged quadruped robot locomotion training.

    This environment simulates a quadruped robot with wheels at the end of each leg,
    providing observations and rewards for reinforcement learning training.
    """

    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg,
                 curriculum_cfg, domain_rand_cfg, terrain_cfg, robot_morphs="urdf",
                 show_viewer=False, num_view=1, device="cuda", train_mode=True):
        """
        Initialize the wheel-legged environment.

        Args:
            num_envs: Number of parallel environments
            env_cfg: Environment configuration
            obs_cfg: Observation configuration
            reward_cfg: Reward configuration
            command_cfg: Command configuration
            curriculum_cfg: Curriculum learning configuration
            domain_rand_cfg: Domain randomization configuration
            terrain_cfg: Terrain configuration
            robot_morphs: Robot description format ("urdf" or "mjcf")
            show_viewer: Whether to show the viewer
            num_view: Number of environments to visualize
            device: Computing device ("cuda" or "cpu")
            train_mode: Whether in training mode
        """
        # Device and mode setup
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

        # Terrain parameters
        self.num_respawn_points = self.terrain_cfg["num_respawn_points"]
        self.respawn_points = self.terrain_cfg["respawn_points"]

        # Simulation parameters
        self.simulate_action_latency = bool(env_cfg.get("simulate_action_latency", False))
        self.dt = env_cfg.get("control_dt", 0.01)
        self.io = PolicyIO(env_cfg, obs_cfg, num_envs, self.device)
        self.max_episode_length = math.ceil(
            env_cfg["episode_length_s"] / self.dt)

        # Scales and noise
        self.obs_scales = obs_cfg["obs_scales"]
        self.noise = obs_cfg["noise"]

        # Initialize managers
        self.scene_manager = SceneManager(self)
        self.robot_properties_manager = RobotPropertiesManager(self)
        self.command_manager = CommandManager(self)

        # Initialize scene and robot
        self.scene_manager.create_scene(show_viewer, num_view)
        self.scene_manager.add_terrain()
        self.scene_manager.add_robot(robot_morphs)
        self.scene_manager.build_scene()
        self.q_order = sorted(range(self.num_actions), key=self.motors_dof_idx.__getitem__)

        # After building scene, we have access to robot and joint indices
        # Initialize robot properties
        self.robot_properties_manager.init_robot_properties()
        self.default_dof_pos = self.io.nominal
        self.robot_properties_manager.init_force_limits()
        self._init_reward_functions()
        self.command_manager.init_command_ranges()
        self._init_buffers()
        self.terrain_buf = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.episode_lengths = torch.zeros(num_envs, device=self.device)
        self.tracking_sum = torch.zeros((num_envs, 2), device=self.device)
        self.survive_ratio_ma = torch.ones((), device=self.device)
        self.physics_steps = 0
        self._init_symmetry_indices()

        # 初始化新模块
        self.curriculum_learning = CurriculumLearning(self)
        self.domain_randomization = DomainRandomization(self)
        self.observation_manager = ObservationManager(self)
        self.robot_controller = RobotController(self)
        self.simulation_manager = SimulationManager(self)
        self.termination_manager = TerminationManager(self)

        # Reset environment
        self.reset()

    # ============================================================================
    # INITIALIZATION METHODS
    # ============================================================================

    def _init_reward_functions(self):
        """Initialize reward functions."""
        self.reward_functions = RewardFunctions(self)
        self.episode_sums = dict()  # 空字典，按r_dict动态扩展

    def _init_buffers(self):
        """Initialize observation and state buffers."""
        # Base state buffers
        self.base_lin_vel = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.last_base_lin_vel = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_lin_acc = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_ang_vel = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.last_base_ang_vel = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_ang_acc = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.projected_gravity = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.global_gravity = torch.tensor(
            [0.0, 0.0, -1.0], device=self.device, dtype=gs.tc_float).repeat(self.num_envs, 1)

        # Gait-related variables
        self.feet_air_time = torch.zeros(
            (self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.feet_contact_time = torch.zeros(
            (self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.last_contacts = torch.zeros(
            (self.num_envs, 4), device=self.device, dtype=torch.bool)

        # Foot indices
        self.feet_indices = [self.robot.get_link(name).idx_local
                             for name in self.env_cfg["foot_link"]]

        # Observation buffers
        self.obs_buf = torch.zeros(
            (self.num_envs, self.num_obs), device=self.device, dtype=gs.tc_float)
        # Reward and reset buffers
        self.rew_buf = torch.zeros(
            (self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.curriculum_rew_buf = torch.zeros_like(self.rew_buf)
        self.reset_buf = torch.ones(
            (self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.episode_length_buf = torch.zeros(
            (self.num_envs,), device=self.device, dtype=gs.tc_int)
        # Command buffers
        self.commands = torch.zeros(
            (self.num_envs, self.num_commands), device=self.device, dtype=gs.tc_float)
        self.commands_scale = self.io.command_scale
        self.actions = self.io.actions
        self.last_actions = self.io.last_actions
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.dof_force = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.base_pos = torch.zeros(
            (self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_quat = torch.zeros(
            (self.num_envs, 4), device=self.device, dtype=gs.tc_float)

        # Contact force buffer
        self.connect_force = torch.zeros(
            (self.num_envs, self.robot.n_links, 3), device=self.device, dtype=gs.tc_float)

        # Extras for logging
        self.extras = dict()

        self.reset_links = [self.robot.get_link(name).idx_local
                            for name in self.env_cfg["connect_plane_links"]]

        # Gait phase generator
        self.gait_freq = self.reward_cfg.get("gait_freq", 2.0)  # Hz，步频（从1.5提高到2.0）
        self.gait_phase = torch.zeros(self.num_envs, device=self.device)  # φ(t)，相位
        # trot 相位偏移：FL, FR, RL, RR
        self.leg_phase_offsets = torch.tensor([0.0, math.pi, math.pi, 0.0], device=self.device)  # 对角同相
        # 控制：只有在有前进/横移指令时才强制引导
        self.gait_cmd_speed_thr = self.reward_cfg.get("gait_cmd_speed_thr", 0.05)  # 降低阈值，更容易触发步态
        
        # 课程学习进度
        self.curriculum_progress = 0.0

    def _init_symmetry_indices(self):
        """Initialize symmetry indices for joints and actions."""
        # Symmetric joint pairs
        self.mirror_joints = [
            # Front left vs front right hip
            ["FL_hip_joint", "FR_hip_joint"],
            # Front left vs front right thigh
            ["FL_thigh_joint", "FR_thigh_joint"],
            # Front left vs front right calf
            ["FL_calf_joint", "FR_calf_joint"],
            # Rear left vs rear right hip
            ["RL_hip_joint", "RR_hip_joint"],
            # Rear left vs rear right thigh
            ["RL_thigh_joint", "RR_thigh_joint"],
            # Rear left vs rear right calf
            ["RL_calf_joint", "RR_calf_joint"],
        ]

        # Joint groups
        self.joint_groups = [
            ["FL_hip_joint", "FR_hip_joint", "RL_hip_joint",
                "RR_hip_joint"],      # All hips
            ["FL_thigh_joint", "FR_thigh_joint",
                "RL_thigh_joint", "RR_thigh_joint"],  # All thighs
            ["FL_calf_joint", "FR_calf_joint", "RL_calf_joint",
                "RR_calf_joint"],    # All calves
        ]

        # Create joint index mappings
        self.joint_mirror_indices = []
        for joint_pair in self.mirror_joints:
            left_idx = self.env_cfg["joint_names"].index(joint_pair[0])
            right_idx = self.env_cfg["joint_names"].index(joint_pair[1])
            self.joint_mirror_indices.append([left_idx, right_idx])

        # Create joint group index mappings
        self.joint_group_indices = []
        for joint_group in self.joint_groups:
            group_indices = [self.env_cfg["joint_names"].index(joint_name)
                             for joint_name in joint_group]
            self.joint_group_indices.append(group_indices)

    # ============================================================================
    # COMMAND METHODS
    # ============================================================================

    def _resample_commands(self, envs_idx):
        """Resample command values for specified environments."""
        self.command_manager.resample_commands(envs_idx)

    def set_commands(self, envs_idx, commands):
        """Set specific command values for specified environments."""
        self.command_manager.set_commands(envs_idx, commands)
        self.obs_buf[envs_idx, -self.num_commands:] = self.commands[envs_idx] * self.commands_scale

    # ============================================================================
    # MAIN ENVIRONMENT METHODS
    # ============================================================================

    def step(self, actions):
        """Compute reward and terminal flags on the transition, then reset only finished rows."""
        self.extras = {}
        self.robot_controller.apply_actions(actions)
        self.scene.step()
        self.physics_steps += 1
        self.simulation_manager.update_simulation_state()
        self.episode_length_buf += 1
        self.episode_lengths += 1
        self.gait_phase = (self.gait_phase + 2 * math.pi * self.gait_freq * self.dt) % (2 * math.pi)
        self.connect_force = self.robot.get_links_net_contact_force()
        self.last_contacts = self.connect_force[:, self.feet_indices].square().sum(-1) > 1.
        self.feet_air_time = (self.feet_air_time + self.dt) * ~self.last_contacts
        self.feet_contact_time = (self.feet_contact_time + self.dt) * self.last_contacts
        self.gravity_factor = (-self.projected_gravity[:, 2] / self.reward_cfg.get("gravity_gate_ceil", 0.7)).clamp(0, 1)
        done = self.termination_manager.check_termination()
        if self.scene.get_error_envs_mask().any():
            raise FloatingPointError("Genesis reported a solver error")
        self.extras["time_outs"] = self.termination_manager.timeout_mask.float()
        if self.mode:
            self.rew_buf, terms = self.reward_functions.compute_total_reward()
            for key, value in terms.items():
                if key not in self.episode_sums:
                    self.episode_sums[key] = torch.zeros_like(self.rew_buf)
                self.episode_sums[key].add_(value)
            vx_err = (self.commands[:, 0] - self.base_lin_vel[:, 0]).abs()
            yaw_err = (self.commands[:, 2] - self.base_ang_vel[:, 2]).abs()
            self.mean_lin_vel_error = vx_err.mean()
            self.mean_ang_vel_error = yaw_err.mean()
            self.tracking_sum += torch.stack((vx_err, yaw_err), dim=1)
            period = max(1, round(self.env_cfg["resampling_time_s"] / self.dt))
            periodic = (self.episode_length_buf.remainder(period) == 0) & ~done
            self._resample_commands(periodic.nonzero().flatten())
            ids = done.nonzero().flatten()
            if ids.numel():
                self._finish_episodes(ids)
                self.reset_idx(ids)
        self.obs_buf = self.observation_manager.compute_observations()
        self.last_dof_vel.copy_(self.dof_vel)
        return self.obs_buf, None, self.rew_buf, done, self.extras

    def _finish_episodes(self, ids):
        steps = self.episode_lengths[ids].clamp_min(1)
        info = {"rew_" + key: (value[ids] / steps).mean() for key, value in self.episode_sums.items()}
        failed = self.termination_manager.failure_mask[ids].float().mean()
        self.survive_ratio_ma.lerp_(1. - failed, .1)
        info.update(fail_rate=failed, survive_ratio=1. - failed, length=steps.mean())
        self.extras["episode"] = info
        self.curriculum_learning.update_commands(ids)

    def get_observations(self):
        """Get current observations."""
        return self.obs_buf

    def get_privileged_observations(self):
        """Get privileged observations (not implemented)."""
        return None

    # ============================================================================
    # RESET METHODS
    # ============================================================================

    def reset_iteration(self):
        """Reset iteration-level (algorithmic) state."""
        self.extras = {}
        if hasattr(self.termination_manager, "reset_iteration"):
            self.termination_manager.reset_iteration()

    def reset_idx(self, envs_idx):
        ids = envs_idx
        if not ids.numel():
            return
        self.io.clear(ids)
        self.dof_pos[ids] = self.init_dof_pos[ids]
        self.base_quat[ids] = self.base_init_quat
        self.base_pos[ids] = self.base_init_pos
        if self.terrain_cfg["terrain"] and self.mode:
            rough = torch.rand(len(ids), device=self.device) < self.terrain_cfg.get("fraction", .4)
            point = torch.randint(1, self.num_respawn_points, (len(ids),), device=self.device)
            self.terrain_buf[ids] = rough
            self.base_pos[ids] = self.base_terrain_pos[torch.where(rough, point, 0)]
        # Free joint first, followed by joint coordinates in the engine's order.
        qpos = torch.cat((self.base_pos[ids], self.base_quat[ids], self.dof_pos[ids][:, self.q_order]), 1)
        self.robot.set_qpos(qpos, envs_idx=ids, zero_velocity=True)
        self.projected_gravity[ids] = transform_by_quat(self.global_gravity[ids], self.inv_base_init_quat)
        for buffer in (self.dof_vel, self.last_dof_vel, self.dof_force, self.base_lin_vel, self.base_ang_vel,
                       self.last_base_lin_vel, self.last_base_ang_vel, self.base_lin_acc, self.base_ang_acc,
                       self.feet_air_time, self.feet_contact_time, self.last_contacts, self.gait_phase,
                       self.episode_length_buf, self.episode_lengths, self.tracking_sum, *self.episode_sums.values()):
            buffer[ids] = 0
        if self.mode:
            self._resample_commands(ids)
            self.domain_randomization.apply_randomization(ids)

    def reset(self):
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self.reset_buf.zero_()
        self.obs_buf = self.observation_manager.compute_observations()
        return self.obs_buf, None

    def close(self):
        self.scene.destroy()
