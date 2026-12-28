"""Read the same sensors used by the transfer runner."""


class ObservationManager:
    def __init__(self, env):
        self.env = env

    def compute_observations(self):
        e = self.env
        return e.io.observe(e.base_ang_vel, e.projected_gravity, e.dof_pos, e.dof_vel, e.commands, noisy=e.mode)
