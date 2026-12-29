from ...termination import failed


class TerminationManager:
    def __init__(self, env):
        self.env = env
        self.forbidden = [i for i in range(env.robot.n_links) if i not in env.feet_indices]

    def check_termination(self):
        e = self.env
        force = e.contact_force[:, self.forbidden].norm(dim=-1).amax(1)
        self.body_contact = force > e.env_cfg.get('contact_threshold_n', 1.)
        if e.env_cfg.get('base_contact_only'):
            force = e.contact_force[:, 0].norm(dim=-1)
        self.failure_mask = failed(e.env_cfg, e.dt, e.episode_lengths, e.base_quat, force)
        truncated = e.episode_length_buf >= e.max_episode_length
        if e.grid:
            truncated |= e.grid.reached(e)
        self.timeout_mask = truncated & ~self.failure_mask
        return self.failure_mask | self.timeout_mask
