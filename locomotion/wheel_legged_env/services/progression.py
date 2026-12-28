"""Per-episode curriculum and randomization relative to immutable nominal data."""
import torch


class CurriculumLearning:
    def __init__(self, env):
        self.env = env

    def update_commands(self, ids):
        e = self.env
        if not e.curriculum_cfg.get("enabled", True):
            return
        # Errors are time means for each robot, independent of the batch size.
        error = e.tracking_sum[ids] / e.episode_lengths[ids, None].clamp_min(1)
        for col, axis, key, limits in ((0, 0, "lin", "lin_vel_x_range"), (1, 2, "ang", "ang_vel_range")):
            low, high = e.curriculum_cfg[key + "_vel_err_range"]
            step = e.curriculum_cfg["curriculum_" + key + "_vel_step"]
            minimum = e.curriculum_cfg["curriculum_" + key + "_vel_min_range"]
            ok = (error[:, col] < low) & ~e.termination_manager.failure_mask[ids]
            bad = (error[:, col] > high) | e.termination_manager.failure_mask[ids]
            scale = (e.scales[ids, col] + step * (ok.float() - bad.float())).clamp(minimum, 1.)
            e.scales[ids, col] = scale
            lower, upper = e.command_cfg[limits]
            e.command_ranges[ids, axis, 0] = scale * lower
            e.command_ranges[ids, axis, 1] = scale * upper


class DomainRandomization:
    def __init__(self, env):
        self.env = env
        self.mass = env.robot.get_links_mass()[0].clone()
        self.inertia = env.robot.get_links_inertia()[0].clone()
        self.com = env.robot.get_links_COM()[0].clone()

    def apply_randomization(self, ids):
        e = self.env
        c = e.domain_rand_cfg
        if not len(ids) or not c.get("enabled", True):
            return
        r, n = e.robot, len(ids)

        def sample(key, width=e.num_actions):
            return torch.empty((n, width), device=e.device).uniform_(*c[key])

        # Only randomize wheeled contact. Other links are checked for termination.
        r.set_friction_ratio(sample("friction_ratio_range", 4), e.feet_indices, ids)
        shift = sample("random_other_mass_shift_range", r.n_links)
        shift[:, 0:1] = sample("random_base_mass_shift_range", 1)
        mass = (self.mass + shift).clamp_min(.01)
        r.set_links_mass(mass, envs_idx=ids)
        r.set_links_inertia(self.inertia * (mass / self.mass)[..., None, None], envs_idx=ids)
        dc = torch.empty((n, r.n_links, 3), device=e.device).uniform_(-1., 1.)
        dc[:, 0] *= c["random_base_com_shift"]
        dc[:, 1:] *= c["random_other_com_shift"]
        r.set_links_COM(self.com + dc, envs_idx=ids)
        r.set_dofs_kp(e.kp[ids] * sample("random_KP"), e.motors_dof_idx, ids)
        r.set_dofs_kv(e.kv[ids] * sample("random_KV"), e.motors_dof_idx, ids)
        # Encoder reads q + offset. The position servo sees the same sensor as the actor.
        e.io.nominal[ids] = e.basic_default_dof_pos - sample("encoder_offset_rad")
        r.set_dofs_damping(sample("damping_range") * e.env_cfg["damping"], e.motors_dof_idx, ids)
        r.set_dofs_armature(sample("dof_armature_range"), e.motors_dof_idx, ids)
