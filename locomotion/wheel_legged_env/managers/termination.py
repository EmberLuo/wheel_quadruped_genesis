from ...termination import failed


class TerminationManager:
    def __init__(self, env):
        self.env = env
        self.forbidden = [i for i in range(env.robot.n_links) if i not in env.feet_indices]

    def check_termination(self):
        e = self.env
        force = e.contact_force[:, self.forbidden].norm(dim=-1).amax(1)
        self.failure_mask = failed(e.env_cfg, e.dt, e.episode_lengths, e.base_quat, force)
        self.timeout_mask = (e.episode_length_buf >= e.max_episode_length) & ~self.failure_mask
        return self.failure_mask | self.timeout_mask
