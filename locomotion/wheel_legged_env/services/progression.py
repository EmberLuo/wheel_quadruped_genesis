import numpy as np
import torch

from ..core.utils import adjust_scale
from ..registries import reward_registry


class CurriculumLearning:
    def __init__(self, env):
        self.env = env

    def update_commands(self):
        """更新课程学习命令范围"""
        # 当存活率太低时，冻结课程升级
        episode_survive_ma = getattr(self.env, "episode_survive_ma", 0.0)
        if episode_survive_ma < 0.3:
            return  # 不升级任何难度

        # Update errors
        self.env.lin_vel_error /= self.env.num_envs
        self.env.ang_vel_error /= self.env.num_envs

        # Adjust linear velocity range
        lin_min_range, lin_max_range = adjust_scale(
            self.env.lin_vel_error,
            self.env.curriculum_cfg["lin_vel_err_range"][0],
            self.env.curriculum_cfg["lin_vel_err_range"][1],
            self.env.curriculum_lin_vel_scale,
            self.env.curriculum_cfg["curriculum_lin_vel_step"],
            self.env.curriculum_cfg["curriculum_lin_vel_min_range"],
            self.env.command_cfg["lin_vel_x_range"]
        )
        self.env.command_ranges[:, 0, 0] = lin_min_range.squeeze()
        self.env.command_ranges[:, 0, 1] = lin_max_range.squeeze()

        # Adjust angular velocity range
        ang_min_range, ang_max_range = adjust_scale(
            self.env.ang_vel_error,
            self.env.curriculum_cfg["ang_vel_err_range"][0],
            self.env.curriculum_cfg["ang_vel_err_range"][1],
            self.env.curriculum_ang_vel_scale,
            self.env.curriculum_cfg["curriculum_ang_vel_step"],
            self.env.curriculum_cfg["curriculum_ang_vel_min_range"],
            self.env.command_cfg["ang_vel_range"]
        )

        # 限制角速度上限，防止过度增长
        max_ang_vel = 2.0 if episode_survive_ma < 0.5 else 6.0
        ang_max_range = torch.clamp(ang_max_range, max=max_ang_vel)

        self.env.command_ranges[:, 2, 0] = ang_min_range.squeeze()
        self.env.command_ranges[:, 2, 1] = ang_max_range.squeeze()

    def update_termination_conditions(self):
        """根据学习进度调整终止条件"""
        # 根据平均存活时间调整终止条件的严格程度
        mean_survival_time = self.env.episode_lengths.mean()
        # 目标为episode长度的一半
        target_survival_time = self.env.env_cfg["episode_length_s"] / \
            self.env.dt * 0.5

        # 如果平均存活时间太短，放宽终止条件
        if mean_survival_time < target_survival_time * 0.5:
            # 逐步放宽角度限制
            current_roll_limit = self.env.env_cfg["termination_if_roll_greater_than"]
            current_pitch_limit = self.env.env_cfg["termination_if_pitch_greater_than"]

            # 增加5度的宽容度，但不超过最大值
            new_roll_limit = min(current_roll_limit + 1.0, 90.0)
            new_pitch_limit = min(current_pitch_limit + 1.0, 60.0)

            self.env.env_cfg["termination_if_roll_greater_than"] = new_roll_limit
            self.env.env_cfg["termination_if_pitch_greater_than"] = new_pitch_limit

    def update_control_parameters(self):
        """根据学习进度调整控制参数"""
        # 根据平均存活时间调整PD控制器参数
        mean_survival_time = self.env.episode_lengths.mean()
        target_survival_time = self.env.env_cfg["episode_length_s"] / \
            self.env.dt * 0.5

        # 如果存活时间足够长，可以增加控制器的激进程度
        if mean_survival_time > target_survival_time * 1.5:
            # 增加PD增益以获得更精确的控制
            current_kp = self.env.env_cfg["joint_kp"]
            current_kv = self.env.env_cfg["joint_kv"]

            # 适度增加控制增益
            new_kp = min(current_kp * 1.05, 80.0)
            new_kv = min(current_kv * 1.05, 2.0)

            self.env.env_cfg["joint_kp"] = new_kp
            self.env.env_cfg["joint_kv"] = new_kv

            # 更新实际的控制器参数
            self.env.robot.set_dofs_kp(
                [new_kp] * self.env.num_actions,
                self.env.motors_dof_idx
            )
            self.env.robot.set_dofs_kv(
                [new_kv] * self.env.num_actions,
                self.env.motors_dof_idx
            )

    def update_obstacle_gate(self):
        """根据学习进度，逐步降低越障触发阈值，让 g 更早介入"""
        mean_survival_time = self.env.episode_lengths.mean()
        target = self.env.env_cfg["episode_length_s"] / self.env.dt * 0.6
        if mean_survival_time > target:
            thr = self.env.reward_cfg.get("obstacle_thr", 0.04)
            self.env.reward_cfg["obstacle_thr"] = max(0.02, thr - 0.001)

    def update_curriculum_progress(self):
        """计算课程学习进度 (0到1之间)"""
        # 基于平均存活时间计算进度
        mean_survival_time = self.env.episode_lengths.mean()
        max_survival_time = self.env.env_cfg["episode_length_s"] / self.env.dt

        # 基于命令范围计算进度
        lin_vel_range = self.env.command_cfg["lin_vel_x_range"][1] - \
            self.env.command_cfg["lin_vel_x_range"][0]
        ang_vel_range = self.env.command_cfg["ang_vel_range"][1] - \
            self.env.command_cfg["ang_vel_range"][0]

        lin_vel_progress = (self.env.command_ranges[:, 0, 1].mean() -
                            self.env.command_cfg["lin_vel_x_range"][0]) / lin_vel_range
        ang_vel_progress = (self.env.command_ranges[:, 2, 1].mean() -
                            self.env.command_cfg["ang_vel_range"][0]) / ang_vel_range

        # 综合进度：存活时间、线速度、角速度
        survival_progress = min(mean_survival_time / max_survival_time, 1.0)
        command_progress = (lin_vel_progress + ang_vel_progress) / 2

        # 取平均值，确保所有方面都有进展（替代原来的max）
        self.env.curriculum_progress = (survival_progress + command_progress) / 2
        
        # 记录到extras中，供终端输出使用
        self.env.extras.setdefault("curriculum", {})
        self.env.extras["curriculum"]["survival_progress"] = survival_progress
        self.env.extras["curriculum"]["command_progress"] = command_progress
        self.env.extras["curriculum"]["curriculum_progress"] = self.env.curriculum_progress
        
        # 根据进度调整奖励权重，实现分阶段训练
        self._adjust_reward_weights_by_progress()
        
    def _adjust_reward_weights_by_progress(self):
        """根据进度调整奖励权重，实现分阶段训练"""
        progress = self.env.curriculum_progress
        
        gait_keys = (
            "feet_air_time",
            "air_time_adjusted",
            "sinusoid_foot_height",
            "sinusoid_contact_timing",
            "anti_phase_diagonal",
        )
        default_weights = {
            key: reward_registry.get(key).meta.get("default_weight", 0.0)
            for key in gait_keys
        }

        weights_override = self.env.reward_cfg.setdefault("weights", {})

        # 阶段A：前20%进度，专注于基础移动能力（禁用步态奖励）
        if progress < 0.2:
            stage_weights = {key: 0.0 for key in gait_keys}
        # 阶段B：20%-50%进度，开始引入步态奖励
        elif progress < 0.5:
            stage_weights = {
                "feet_air_time": 0.10,
                "air_time_adjusted": 0.15,
                "sinusoid_foot_height": 0.10,
                "sinusoid_contact_timing": 0.10,
                "anti_phase_diagonal": 0.07,
            }
        # 阶段C：50%进度后，完全启用步态奖励（恢复默认权重）
        else:
            stage_weights = default_weights

        weights_override.update(stage_weights)

# domain_randomization.py


class DomainRandomization:
    def __init__(self, env):
        self.env = env

    def apply_randomization(self, envs_idx):
        """应用域随机化"""
        if len(envs_idx) == 0:
            return

        # Friction randomization
        friction_ratio = (self.env.friction_ratio_low + self.env.friction_ratio_range *
                          torch.rand(len(envs_idx), self.env.robot.n_links, device=self.env.device))
        self.env.robot.set_friction_ratio(
            friction_ratio=friction_ratio,
            links_idx_local=np.arange(0, self.env.robot.n_links),
            envs_idx=envs_idx
        )

        # Mass randomization
        base_mass_shift = (self.env.base_mass_low + self.env.base_mass_range *
                           torch.rand(len(envs_idx), 1, device=self.env.device))
        other_mass_shift = (-self.env.other_mass_low + self.env.other_mass_range *
                            torch.rand(len(envs_idx), self.env.robot.n_links - 1,
                                       device=self.env.device))
        mass_shift = torch.cat((base_mass_shift, other_mass_shift), dim=1)
        self.env.robot.set_mass_shift(
            mass_shift=mass_shift,
            links_idx_local=np.arange(0, self.env.robot.n_links),
            envs_idx=envs_idx
        )

        # Center of mass randomization
        base_com_shift = (-self.env.domain_rand_cfg["random_base_com_shift"] / 2 +
                          self.env.domain_rand_cfg["random_base_com_shift"] *
                          torch.rand(len(envs_idx), 1, 3, device=self.env.device))
        other_com_shift = (-self.env.domain_rand_cfg["random_other_com_shift"] / 2 +
                           self.env.domain_rand_cfg["random_other_com_shift"] *
                           torch.rand(len(envs_idx), self.env.robot.n_links - 1, 3, device=self.env.device))
        com_shift = torch.cat((base_com_shift, other_com_shift), dim=1)
        self.env.robot.set_COM_shift(
            com_shift=com_shift,
            links_idx_local=np.arange(0, self.env.robot.n_links),
            envs_idx=envs_idx
        )

        # PD gain randomization
        kp_shift = ((self.env.kp_low + self.env.kp_range *
                    torch.rand(len(envs_idx), self.env.num_actions, device=self.env.device)) *
                    torch.from_numpy(self.env.kp[0]).to(self.env.device))
        self.env.robot.set_dofs_kp(
            kp_shift.cpu().numpy(), self.env.motors_dof_idx, envs_idx=envs_idx)

        kv_shift = ((self.env.kv_low + self.env.kv_range *
                    torch.rand(len(envs_idx), self.env.num_actions, device=self.env.device)) *
                    torch.from_numpy(self.env.kv[0]).to(self.env.device))
        self.env.robot.set_dofs_kv(
            kv_shift.cpu().numpy(), self.env.motors_dof_idx, envs_idx=envs_idx)

        # Joint angle randomization
        dof_pos_shift = (self.env.joint_angle_low + self.env.joint_angle_range *
                         torch.rand(len(envs_idx), self.env.num_actions,
                                    device=self.env.device, dtype=torch.float))
        self.env.default_dof_pos[envs_idx] = dof_pos_shift + \
            self.env.basic_default_dof_pos

        # Damping randomization with curriculum
        if self.env.is_damping_descent:
            mean_episode_length = self.env.episode_lengths[envs_idx].mean() / \
                (self.env.env_cfg["episode_length_s"] / self.env.dt)

            if mean_episode_length > self.env.damping_threshold:
                self.env.damping_base -= self.env.damping_step
                if self.env.damping_base < self.env.damping_min:
                    self.env.damping_base = self.env.damping_min
            else:
                self.env.damping_base += self.env.damping_step
                if self.env.damping_base > self.env.damping_max:
                    self.env.damping_base = self.env.damping_max

        damping = ((self.env.dof_damping_low + self.env.dof_damping_range *
                   torch.rand(len(envs_idx), self.env.robot.n_dofs, device=self.env.device)) *
                   self.env.damping_base)
        damping[:, :6] = 0
        self.env.robot.set_dofs_damping(
            damping=damping.cpu().numpy(),
            dofs_idx_local=np.arange(0, self.env.robot.n_dofs),
            envs_idx=envs_idx)

        # Armature randomization
        armature = (self.env.dof_armature_low + self.env.dof_armature_range *
                    torch.rand(len(envs_idx), self.env.robot.n_dofs, device=self.env.device))
        armature[:, :6] = 0
        self.env.robot.set_dofs_armature(
            armature=armature.cpu().numpy(),
            dofs_idx_local=np.arange(0, self.env.robot.n_dofs),
            envs_idx=envs_idx)
