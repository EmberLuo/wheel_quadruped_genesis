"""
Unified Reward Functions for Wheel-Legged Quadruped

设计要点：
- 所有 _reward_* 函数尽量返回"越好越大"的值（多数在 [0,1]），便于稳定混合。
- 惩罚类统一转成 *_good（正向口径），能耗类以正的消耗标量进入 pen_energy。
- 注册表驱动：reward_registry.register(key, layer=..., default_weight=...)。
- 四层 mixer：task/style/safety/energy，并支持障碍门控 g 与课程缩放。
"""

from __future__ import annotations
import math
import torch
import genesis as gs
from genesis.utils.geom import transform_by_quat, inv_quat

from ..registries import reward_registry


# 统一注册：key -> (layer, fn_name, default_weight)
REWARD_ENTRIES = [
    # -------------------- Task（跟踪、可行性） --------------------
    ("rolling",                  "task",   0., "_reward_rolling"),
    ("leg_posture",              "style",  0., "_reward_leg_posture"),
    ("tracking_lin_x_vel",       "task",   0.25, "_reward_tracking_lin_x_vel"),
    ("tracking_lin_y_vel",       "task",   0.25, "_reward_tracking_lin_y_vel"),
    ("tracking_ang_vel",         "task",   0.15, "_reward_tracking_ang_vel"),
    ("tracking_lin_xy_yaw_frame", "task",  0.20, "_reward_tracking_lin_xy_yaw_frame"),
    ("upright",                  "task",   0.10, "_reward_upright_good"),
    ("feet_distance_xy_exp",     "task",   0.05, "_reward_feet_distance_xy_exp"),
    ("feet_air_time",            "task",   0.20, "_reward_feet_air_time"),
    ("tracking_leg_length",      "task",   0.10, "_reward_tracking_leg_length_pos"),

    # -------------------- Style（平滑、对称、节拍） --------------------
    ("smooth",                   "style",  0.10, "_reward_action_smooth"),
    ("symmetry",                 "style",  0.20, "_reward_symmetry_good"),
    ("air_time_adjusted",        "style",  0.30, "_reward_air_time_adjusted"),
    ("sinusoid_foot_height",     "style",  0.20, "_reward_sinusoid_foot_height"),
    ("sinusoid_contact_timing",  "style",  0.20, "_reward_sinusoid_contact_timing"),
    ("anti_phase_diagonal",      "style",  0.15, "_reward_anti_phase_diagonal"),

    # -------------------- Safety（全部"越好越大"） --------------------
    ("lin_vel_z",                "safety", 0.30, "_reward_lin_vel_z_good"),
    ("ang_vel_xy",               "safety", 0.20, "_reward_ang_vel_xy_good"),
    ("collision",                "safety", 0.30, "_reward_collision_good"),
    ("dof_acc",                  "safety", 0.05, "_reward_dof_acc_good"),
    ("dof_force",                "safety", 0.05, "_reward_dof_force_good"),
    ("projected_gravity",        "safety", 0.10, "_reward_upright_good"),
    ("feet_contact",             "safety", 0.15, "_reward_feet_contact_good"),
    ("feet_stumble",             "safety", 0.15, "_reward_feet_stumble_good"),

    # -------------------- Energy（能耗：以正值进入负项累加） --------------------
    ("joint_action_rate",        "energy", 0.05, "_pen_joint_action_rate"),
    ("wheel_action_rate",        "energy", 0.05, "_pen_wheel_action_rate"),

    # 可选：生存奖励可视作 task 的一部分（也可在总和里统一加 baseline）
    ("survive",                  "task",   0.02, "_reward_survive"),
]


class RewardFunctions:
    def __init__(self, env):
        self.env = env
        self.sides = torch.tensor([1. if env.env_cfg["joint_names"][i][1] == "L" else -1.
                                   for i in env.io.wheels], device=env.device)
        self.thigh_idx = [env.env_cfg["joint_names"].index(leg + "_thigh_joint")
                          for leg in ("FL", "FR", "RL", "RR")]

    # -------------------- 通用工具 --------------------
    @staticmethod
    def _clip01(x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, 0.0, 1.0)

    @staticmethod
    def _exp01(err: torch.Tensor, sigma: torch.Tensor | float) -> torch.Tensor:
        sigma = torch.as_tensor(sigma, device=err.device, dtype=err.dtype)
        return torch.exp(-err / (sigma**2 + 1e-9))

    def _transform_velocity_to_yaw_frame(self, velocity):
        """将速度转换到yaw对齐坐标系"""
        # Rotate by -yaw only. Quaternions use wxyz, including on sloped ground.
        w, x, y, z = self.env.base_quat.unbind(1)
        yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        c, s = yaw.cos(), yaw.sin()
        vx, vy, vz = velocity.unbind(1)
        return torch.stack((c*vx + s*vy, -s*vx + c*vy, vz), 1)

    def _reward_rolling(self):
        """Soft skid-steer prior. This is training feedback only, never an action override."""
        e = self.env
        v = e.commands[:, :1]
        w = e.commands[:, 2:3]
        speed = e.actions[:, e.io.wheels] * e.env_cfg["wheel_action_scale"] * 0.086
        goal = v - e.reward_cfg["effective_half_track"] * w * self.sides
        return torch.exp(-((goal - speed) / 0.32).square()).mean(1) * e.gravity_factor

    def _reward_leg_posture(self):
        return torch.exp(-self.env.actions[:, self.env.io.legs].square().mean(1) / .25)

    # -------------------- 门控与课程 --------------------
    def _compute_obstacle_gate(self) -> torch.Tensor:
        """基于需要的越障高度（若无则返回 0），输出 g∈[0,1]。"""
        cfg = self.env.reward_cfg
        H_THR = cfg.get("obstacle_thr", 0.04)
        KAPPA = cfg.get("obstacle_kappa", 0.02)
        h_req = getattr(self.env, "obstacle_clearance_needed", None)
        if h_req is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)
        return torch.sigmoid((h_req - H_THR) / KAPPA)

    def _is_moving_significantly(self) -> torch.Tensor:
        """判断机器人是否在显著移动"""
        lin_vel_norm = torch.linalg.norm(self.env.base_lin_vel[:, :2], dim=1)
        ang_vel_norm = torch.abs(self.env.base_ang_vel[:, 2])
        # 当线速度大于阈值或角速度大于阈值时认为在显著移动
        return (lin_vel_norm > 0.1) | (ang_vel_norm > 0.2)

    # -------------------- Velocity tracking（正向） --------------------
    def _reward_tracking_lin_x_vel(self):
        # 将线速度转到 yaw 对齐坐标系
        vel_yaw = self.vel_yaw
        
        err = torch.square(self.env.commands[:, 0] - vel_yaw[:, 0])
        sigma = self.env.reward_cfg.get("tracking_linx_sigma", 0.3)
        return self._exp01(err, sigma) * self.env.gravity_factor

    def _reward_tracking_lin_y_vel(self):
        # 将线速度转到 yaw 对齐坐标系
        vel_yaw = self.vel_yaw
        
        err = torch.square(self.env.commands[:, 1] - vel_yaw[:, 1])
        sigma = self.env.reward_cfg.get("tracking_liny_sigma", 0.3)
        return self._exp01(err, sigma) * self.env.gravity_factor

    def _reward_tracking_ang_vel(self):
        err = torch.square(self.env.commands[:, 2] - self.env.base_ang_vel[:, 2])
        sigma = self.env.reward_cfg.get("tracking_ang_sigma", 0.4)
        return self._exp01(err, sigma) * self.env.gravity_factor

    def _reward_tracking_lin_xy_yaw_frame(self):
        # 将线速度转到 yaw 对齐坐标系，再做误差
        vel_yaw = self.vel_yaw
        err = torch.sum(torch.square(self.env.commands[:, :2] - vel_yaw[:, :2]), dim=1)
        return self._exp01(err, 0.1) * self.env.gravity_factor

    # -------------------- Posture / Upright（正向） --------------------
    def _reward_upright_good(self):
        # projected_gravity 的 xy 偏差越小越好
        pen = torch.sum(torch.square(self.env.projected_gravity[:, :2]), dim=1)
        sigma = self.env.reward_cfg.get("upright_sigma", 0.25)
        return self._exp01(pen, sigma) * self.env.gravity_factor

    def _reward_tracking_leg_length_pos(self):
        # 以大腿关节为代理：与命令腿长（或目标关节角）误差越小越好
        err = (self.env.dof_pos[:, self.thigh_idx] - self.env.commands[:, 3:7]).square().mean(1)
        sigma = self.env.reward_cfg.get("tracking_leg_length_sigma", 0.1)
        return self._exp01(err, sigma) * self.env.gravity_factor

    # -------------------- Style: 平滑/对称/步态 --------------------
    def _reward_action_smooth(self):
        # 把 joint/wheel 的 action rate 惩罚转成正向平滑奖励
        ja = torch.sum(torch.square(
            self.env.last_actions[:, self.env.joint_dof_idx_np] -
            self.env.actions[:, self.env.joint_dof_idx_np]), dim=1)
        wa = torch.sum(torch.square(
            self.env.last_actions[:, self.env.wheel_dof_idx_np] -
            self.env.actions[:, self.env.wheel_dof_idx_np]), dim=1)
        return self._exp01(ja + wa, 0.5)

    def _reward_symmetry_good(self):
        # 联合关节/动作/同步的对称性 -> 统计量越小越好 -> 转正向
        pen = torch.zeros(self.env.num_envs, device=self.env.device)
        # 关节镜像
        for l, r in self.env.joint_mirror_indices:
            pen += torch.square(self.env.dof_pos[:, l] - self.env.dof_pos[:, r])
        # 动作镜像
        for l, r in self.env.joint_mirror_indices:
            pen += torch.square(torch.abs(self.env.actions[:, l]) -
                                torch.abs(self.env.actions[:, r]))
        # 组内同步（方差）
        for grp in self.env.joint_group_indices:
            if len(grp) >= 2:
                a = torch.abs(self.env.actions[:, grp])
                mu = torch.mean(a, dim=1, keepdim=True)
                pen += torch.mean(torch.square(a - mu), dim=1)
        return self._exp01(pen, self.env.reward_cfg.get("symmetry_sigma", 1.0))

    def _reward_feet_distance_xy_exp(self):
        stance_w = self.env.reward_cfg.get("stance_width", 0.4)
        stance_l = self.env.reward_cfg.get("stance_length", 0.4)
        std      = self.env.reward_cfg.get("stance_sigma", 0.1)

        feet_pos_w = torch.stack(
            [self.env.robot.get_link(n).get_pos() for n in self.env.env_cfg["foot_link"]], dim=1)  # [N,4,3]
        base_w = self.env.world_pos.unsqueeze(1)
        rel_w  = feet_pos_w - base_w

        inv_q = inv_quat(self.env.base_quat)
        feet_b = torch.zeros(self.env.num_envs, 4, 3, device=self.env.device)
        for i in range(4):
            feet_b[:, i, :] = transform_by_quat(rel_w[:, i, :], inv_q)

        N = self.env.num_envs
        L = stance_l * torch.ones((N, 1), device=self.env.device)
        W = stance_w * torch.ones((N, 1), device=self.env.device)

        # FL, FR, RL, RR
        des_x = torch.cat([ L/2,  L/2, -L/2, -L/2], dim=1)
        des_y = torch.cat([ W/2, -W/2,  W/2, -W/2], dim=1)

        dx = torch.square(des_x - feet_b[:, :, 0])
        dy = torch.square(des_y - feet_b[:, :, 1])
        return self._exp01(torch.sum(dx + dy, dim=1), std) * self.env.gravity_factor

    def _reward_feet_air_time(self):
        # 目标起落时长（可配）
        t_c = self.env.reward_cfg.get("target_contact_time", 0.25)
        t_a = self.env.reward_cfg.get("target_air_time",     0.25)
        err = torch.sum(torch.square(self.env.feet_contact_time - t_c) +
                        torch.square(self.env.feet_air_time - t_a), dim=1)
        rew = self._exp01(err, 0.1)
        # 只有在显著移动时才应用此奖励
        moving = self._is_moving_significantly()
        return torch.where(moving, rew, torch.ones_like(rew)) * self.env.gravity_factor

    def _reward_air_time_adjusted(self):
        # 由门控 g 放大/缩小
        g = self._compute_obstacle_gate()
        # 只有在显著移动时才应用此奖励
        moving = self._is_moving_significantly()
        reward = self._reward_feet_air_time() * (0.2 + 0.8 * g)
        return torch.where(moving, reward, torch.ones_like(reward))

    # ---- Sinusoidal gait（正弦步态引导） ----
    def _reward_sinusoid_foot_height(self):
        moving = self._is_moving_significantly()
        foot_w = torch.stack(
            [self.env.robot.get_link(n).get_pos() for n in self.env.env_cfg["foot_link"]], dim=1)  # [N,4,3]
        rel_w  = foot_w - self.env.world_pos.unsqueeze(1)

        inv_q = inv_quat(self.env.base_quat)
        feet_b = torch.zeros(self.env.num_envs, 4, 3, device=self.env.device)
        for i in range(4):
            feet_b[:, i, :] = transform_by_quat(rel_w[:, i, :], inv_q)
        hz = feet_b[:, :, 2]  # 高度

        phi = self.env.gait_phase.unsqueeze(1) + self.env.leg_phase_offsets.view(1, 4)
        s   = 0.5 * (1.0 + torch.sin(phi))

        A = self.env.reward_cfg.get("gait_lift_amp", 0.05)
        hz_n = torch.clamp(hz / (A + 1e-6), -1.0, 1.0) * 0.5 + 0.5
        err  = torch.sum(torch.square(hz_n - s), dim=1)
        rew  = self._exp01(err, self.env.reward_cfg.get("gait_height_sigma", 0.25))
        return torch.where(moving, rew, torch.ones_like(rew)) * self.env.gravity_factor

    def _reward_sinusoid_contact_timing(self):
        moving = self._is_moving_significantly()
        contact = self.env.last_contacts.float()  # [N,4]
        phi = self.env.gait_phase.unsqueeze(1) + self.env.leg_phase_offsets.view(1, 4)
        desired_swing = (torch.sin(phi) > 0.0).float()   # 1=swing, 0=stance
        err = torch.abs(contact - (1.0 - desired_swing))
        rew = self._exp01(torch.sum(err, dim=1), self.env.reward_cfg.get("gait_contact_sigma", 0.5))
        return torch.where(moving, rew, torch.ones_like(rew)) * self.env.gravity_factor

    def _reward_anti_phase_diagonal(self):
        moving = self._is_moving_significantly()
        phi = self.env.gait_phase.unsqueeze(1) + self.env.leg_phase_offsets.view(1, 4)
        s   = 0.5 * (1.0 + torch.sin(phi))  # [N,4]
        s = self.env.last_contacts.float()
        FL, FR, RL, RR = 0, 1, 2, 3
        same_err = torch.square(s[:, FL] - s[:, RR]) + torch.square(s[:, FR] - s[:, RL])
        anti_err = torch.square(s[:, FL] - (1.0 - s[:, FR])) + torch.square(s[:, RR] - (1.0 - s[:, RL]))
        same_rew = self._exp01(same_err, self.env.reward_cfg.get("gait_same_sigma", 0.15))
        anti_rew = self._exp01(anti_err, self.env.reward_cfg.get("gait_anti_sigma", 0.15))
        combined_rew = torch.sqrt(torch.clamp(same_rew * anti_rew, min=1e-6))
        return torch.where(moving, combined_rew, torch.ones_like(combined_rew))

    # -------------------- Safety（正向口径） --------------------
    def _reward_lin_vel_z_good(self):
        err = torch.abs(self.env.base_lin_vel[:, 2])
        return self._exp01(err**2, self.env.reward_cfg.get("lin_vel_z_sigma", 0.2))

    def _reward_ang_vel_xy_good(self):
        ang = torch.norm(self.env.base_ang_vel[:, :2], dim=1)
        return self._exp01(ang**2, self.env.reward_cfg.get("ang_vel_xy_sigma", 0.5))

    def _reward_collision_good(self):
        col = torch.zeros(self.env.num_envs, device=self.env.device, dtype=gs.tc_float)
        if self.env.env_cfg.get("termination_if_base_contact_plane_than", False):
            for idx in self.env.reset_links:
                col += torch.square(self.env.connect_force[:, idx, :]).sum(dim=1)
        return self._exp01(col, self.env.reward_cfg.get("collision_sigma", 10.0)) * self.env.gravity_factor

    def _reward_dof_acc_good(self):
        acc = torch.sum(torch.square((self.env.dof_vel - self.env.last_dof_vel) / self.env.dt), dim=1)
        return self._exp01(acc, self.env.reward_cfg.get("dof_acc_sigma", 5.0))

    def _reward_dof_force_good(self):
        f = torch.sum(torch.square(self.env.dof_force), dim=1)
        return self._exp01(f, self.env.reward_cfg.get("dof_force_sigma", 20.0))

    def _reward_feet_contact_good(self):
        expect = self.env.reward_cfg.get("expected_contact_num", 2)
        num = torch.sum(self.env.last_contacts, dim=1)
        rew = 1.0 - torch.abs(num - expect) / max(1, expect)
        # 只有在显著移动时才应用此奖励
        moving = self._is_moving_significantly()
        return torch.where(moving, rew, torch.ones_like(rew)) * self.env.gravity_factor

    def _reward_feet_stumble_good(self):
        cf = self.env.robot.get_links_net_contact_force()
        forces = cf[:, self.env.feet_indices, :]
        fz = torch.abs(forces[:, :, 2])
        fxy = torch.linalg.norm(forces[:, :, :2], dim=2)
        bad = (fxy > 4 * fz).any(dim=1).float()
        return self._exp01(bad, self.env.reward_cfg.get("stumble_sigma", 4.0)) * self.env.gravity_factor

    # -------------------- Energy（以正值进入负项） --------------------
    def _pen_joint_action_rate(self):
        return torch.sum(torch.square(
            self.env.last_actions[:, self.env.joint_dof_idx_np] -
            self.env.actions[:, self.env.joint_dof_idx_np]), dim=1)

    def _pen_wheel_action_rate(self):
        return torch.sum(torch.square(
            self.env.last_actions[:, self.env.wheel_dof_idx_np] -
            self.env.actions[:, self.env.wheel_dof_idx_np]), dim=1)

    def _pen_energy_cost(self):
        # 若想用真实功率，可替换到 τ·qdot
        if hasattr(self.env, "dof_force") and hasattr(self.env, "dof_vel"):
            p = torch.sum(torch.abs(self.env.dof_force * self.env.dof_vel), dim=1)
        else:
            p = torch.sum(torch.abs(self.env.dof_force), dim=1)
        # 保持为正的"消耗"，上层用 -wE * pen_energy 扣
        return p

    # -------------------- Survival --------------------
    def _reward_survive(self):
        return torch.ones(self.env.num_envs, device=self.env.device)

    # -------------------- 总奖励：注册表驱动 + mixer --------------------
    def compute_total_reward(self):
        self.vel_yaw = self._transform_velocity_to_yaw_frame(self.env.world_vel)
        cfg = self.env.reward_cfg
        mix = cfg.get("mix_weights", {"task": 1.0, "style": 0.5, "safety": 0.6, "energy": 0.2})

        cp = getattr(self.env, "curriculum_progress", 0.5)  # [0..1]
        g  = self._compute_obstacle_gate()                   # [0..1]

        # 可选来自配置的覆盖权重（统一替代旧 reward_scales）
        user_w = cfg.get("weights", {})   # {key: weight}

        r_task, r_style, r_safe_good = 0.0, 0.0, 0.0
        pen_energy = 0.0
        log_components = {}

        for key, entry in reward_registry.items():
            meta = entry.meta
            layer = meta.get("layer", "task")
            w_def = meta.get("default_weight", 0.0)
            w = float(user_w.get(key, 0. if cfg.get("explicit_weights") else w_def))
            if w == 0.0:
                continue
            fn = getattr(self, entry.attr, None)
            if fn is None:
                continue

            val = fn()  # 约定：task/style/safety-good ∈ [0,1]；energy 为正的开销
            # 步态类在需要迈步时放大
            if layer == "style" and key.startswith("sinusoid"):
                # 只有在显著移动且需要越障时才放大正弦步态奖励
                moving = self._is_moving_significantly()
                val = torch.where(moving, (0.5 + 0.5 * g) * val, val)

            if layer == "task":
                r_task += w * val
            elif layer == "style":
                r_style += w * val
            elif layer == "safety":
                r_safe_good += w * val
            elif layer == "energy":
                pen_energy += w * val

            log_components[key] = val

        # 裁剪/规范
        r_task  = self._clip01(r_task)
        r_style = self._clip01(r_style)
        r_safe  = self._clip01(r_safe_good)
        pen_energy = torch.clamp(pen_energy, min=0.0)

        # 顶层 mixer（style/safety/energy 按课程放大）
        wT  = mix.get("task",   1.0)
        wS  = mix.get("style",  0.8) * (0.5 + 0.5 * cp)
        wSa = mix.get("safety", 0.5) * (0.5 + 0.5 * cp)
        wE  = mix.get("energy", 0.2) * (0.5 + 0.5 * cp)

        r = wT * r_task + wS * r_style + wSa * r_safe - wE * pen_energy

        # 生存基线与尺度（稳定 early critic）
        r = cfg.get("reward_scale", 3.) * r + 0.02 * self._reward_survive()
        r = r - cfg.get("failure_cost", 0.) * self.env.termination_manager.failure_mask.float()

        # 输出分解（用于 episode_sums）
        components = {
            "task": r_task,
            "style": r_style,
            "safety": r_safe,
            "energy_pen": pen_energy,
            "gate_g": g,
            **log_components,  # 让每个子项都能被记录到
        }
        
        # 添加奖励层权重信息到extras中，供终端输出使用
        if hasattr(self.env, 'extras'):
            self.env.extras.setdefault("reward", {})
            self.env.extras["reward"]["task_weight"] = wT
            self.env.extras["reward"]["style_weight"] = wS
            self.env.extras["reward"]["safety_weight"] = wSa
            self.env.extras["reward"]["energy_weight"] = wE
            self.env.extras["reward"]["curriculum_progress"] = cp

        return r, components


for key, layer, default_weight, attr in REWARD_ENTRIES:
    reward_registry.register(key, layer=layer, default_weight=default_weight)(
        getattr(RewardFunctions, attr)
    )
