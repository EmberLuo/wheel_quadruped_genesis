"""The policy interface shared by Genesis, exported actors and MuJoCo."""
import torch

from rsl_rl.modules import dream as layout

from .training.configuration import validate_observations


class PolicyIO:
    def __init__(self, cfg, obs, n, device):
        self.cfg, self.obs = cfg, obs
        names = cfg["joint_names"]
        self.legs = [i for i, name in enumerate(names) if cfg["joint_type"][name] == "joint"]
        self.wheels = [i for i, name in enumerate(names) if cfg["joint_type"][name] == "wheel"]
        if len(self.legs) != 12 or len(self.wheels) != 4 or len(set(names)) != 16:
            raise ValueError("Go2W needs 12 leg and 4 distinct wheel joints")
        validate_observations(obs)

        def tensor(x):
            return torch.as_tensor(x, device=device, dtype=torch.float32)

        self.nominal = tensor([cfg["default_joint_angles"][name] for name in names]).repeat(n, 1)
        self.leg_scale = tensor([cfg["hip_action_scale"]
                                 if "hip" in names[i] else cfg["joint_action_scale"] for i in self.legs])
        self.filter_alpha = cfg["action_filter_alpha"]
        self.filtered_actions = torch.zeros_like(self.nominal)
        self.previous_filtered = torch.zeros_like(self.nominal)
        self.applied_actions = torch.zeros_like(self.nominal)
        self.history = torch.zeros(n, obs["history_length"], obs["num_slice_obs"], device=device)
        self.command_scale = tensor(obs["command_scale"])

    def clear(self, idx):
        self.history[idx] = 0
        self.applied_actions[idx] = 0
        self.filtered_actions[idx] = 0
        self.previous_filtered[idx] = 0

    def targets(self, action):
        self.previous_filtered.copy_(self.filtered_actions)
        clip = self.cfg["clip_actions"]
        self.filtered_actions.lerp_(action.clamp(-clip, clip), self.filter_alpha)
        u = self.previous_filtered if self.cfg["simulate_action_latency"] else self.filtered_actions
        return self.motor_targets(u)

    def motor_targets(self, u):
        self.applied_actions.copy_(u)
        position = self.nominal[:, self.legs] + u[:, self.legs] * self.leg_scale
        velocity = u[:, self.wheels] * self.cfg["wheel_action_scale"]
        return position, velocity

    def set_commands(self, obs, commands, rows, values):
        values = torch.as_tensor(values, device=commands.device, dtype=commands.dtype)
        if values.shape[-1:] != (3,):
            raise ValueError('Expected three commands [vx, vy, yaw_rate]')
        commands[rows] = values
        obs[rows, layout.CURRENT_COMMANDS] = commands[rows] * self.command_scale

    def observe(self, ang, gravity, q, dq, commands, *, noisy=False, rows=slice(None), advance=True):
        noise = self.obs["noise"]

        def sensor(x, name):
            if not noisy or not noise["use"]:
                return x
            std, width = noise[name]
            return x + torch.randn_like(x) * std + torch.empty_like(x).uniform_(-width, width)

        s = self.obs["obs_scales"]
        # Keep wheel velocities, mask unbounded angles without mutating physics buffers.
        error = q[rows] - self.nominal[rows]
        angle = q[rows].clone()
        error[:, self.wheels] = 0
        angle[:, self.wheels] = 0
        frame = torch.cat((sensor(ang[rows], 'ang_vel') * s['ang_vel'],
                           sensor(gravity[rows], 'gravity'), commands[rows] * self.command_scale,
                           sensor(error, 'dof_pos') * s['dof_pos'], sensor(dq[rows], 'dof_vel') * s['dof_vel'],
                           angle, self.filtered_actions[rows]), 1).clamp(-100, 100)
        # Concatenate before shifting. The returned tensor must not alias mutable buffers in PPO.
        frames = torch.cat((self.history[rows], frame[:, None]), dim=1)
        if advance:
            self.history[rows] = frames[:, 1:]
            self.history[rows, -1, layout.COMMANDS] = 0
        return frames.flatten(1)
