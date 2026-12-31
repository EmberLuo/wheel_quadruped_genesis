"""Per-episode curriculum and randomization relative to immutable nominal data."""
import torch


class CurriculumLearning:
    def __init__(self, env):
        self.env = env

    def update_commands(self, scores, side):
        e = self.env
        cfg = e.curriculum_cfg
        if not cfg['enabled']:
            return
        # One full episode window of tracking scores, including short tile episodes.
        fast = e.command_manager.fast
        # Route speeds follow terrain difficulty. Neither routes nor braking assess free motion.
        free = ~(e.route_mask | e.braking)
        eligible = free & ~e.direct_yaw & (e.commands[:, :2].norm(dim=1) >= 1.e-4)
        lateral = side & eligible
        groups = torch.stack((fast, ~fast)) & eligible & ~lateral.any(0)
        e.speed_stats[:, 0] += torch.where(groups, scores, 0.).sum(1)
        e.speed_stats[:, 1] += groups.sum(1)
        e.speed_clock += 1
        ready = e.speed_clock >= e.max_episode_length
        good = (e.speed_stats[:, 0] > cfg['tracking_threshold'] * e.speed_stats[:, 1]).all()
        if e.command_manager.has_lateral:
            # A good fast sidestep must not hide a stalled low-speed command.
            speeds = e.command_manager.speeds
            bins = lateral[..., None] & (e.commands[:, 1:2].abs() == speeds)
            e.lateral_stats[..., 0] += torch.where(bins, scores[:, None], 0.).sum(1)
            e.lateral_stats[..., 1] += bins.sum(1)
            total, count = e.lateral_stats.unbind(-1)
            passed = total > cfg['tracking_threshold'] * count
            exploring = speeds > e.command_manager.lateral_limit
            e.lateral_bins.add_(ready & (passed | exploring).all()).clamp_(max=len(speeds))
            e.lateral_stats.mul_(~ready)
        increase = (ready & good & fast & free).float() * cfg['speed_step']
        e.command_ranges[:, 0, 0].sub_(increase).clamp_(min=-cfg['max_speed'])
        e.command_ranges[:, 0, 1].add_(increase).clamp_(max=cfg['max_speed'])
        e.speed_stats.mul_(~ready)
        e.speed_clock.remainder_(e.max_episode_length)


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
