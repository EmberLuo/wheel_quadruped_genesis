from ...termination import failed


class TerminationManager:
    def __init__(self, env):
        self.env = env
        self.forbidden = [i for i in range(env.robot.n_links) if i not in env.feet_indices]

    def check_termination(self, earlier_contacts=None):
        e = self.env
        self.contact_peak = e.contact_force.norm(dim=-1)
        if earlier_contacts is not None:
            self.contact_peak = self.contact_peak.maximum(earlier_contacts)
        force = self.contact_peak[:, self.forbidden].amax(1)
        self.body_contact = force > e.env_cfg.get('contact_threshold_n', 1.)
        if e.env_cfg.get('base_contact_only'):
            force = self.contact_peak[:, 0]
        self.fell = failed(e.env_cfg, e.dt, e.episode_lengths, e.base_quat, force)
        self.failure_mask = self.fell.clone()
        truncated = e.grid.check(e, self) if e.grid else e.episode_length_buf >= e.max_episode_length
        self.timeout_mask = truncated & ~self.failure_mask
        return self.failure_mask | self.timeout_mask
