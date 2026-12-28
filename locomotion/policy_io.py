"""The policy interface shared by Genesis, exported actors and MuJoCo."""
import torch


class PolicyIO:
    def __init__(self, cfg, obs, n, device):
        self.cfg, self.obs = cfg, obs
        names = cfg["joint_names"]
        self.legs = [i for i, name in enumerate(names) if cfg["joint_type"][name] == "joint"]
        self.wheels = [i for i, name in enumerate(names) if cfg["joint_type"][name] == "wheel"]
        if len(self.legs) != 12 or len(self.wheels) != 4 or len(set(names)) != 16:
            raise ValueError("Go2W needs 12 leg and 4 distinct wheel joints")
        if obs["num_slice_obs"] != 50 or obs["num_obs"] != (obs["history_length"] + 1) * 50 + 7:
            raise ValueError("Expected (history_length + 1) x 50 sensor values and 7 commands")

        def tensor(x):
            return torch.as_tensor(x, device=device, dtype=torch.float32)

        self.nominal = tensor([cfg["default_joint_angles"][name] for name in names]).repeat(n, 1)
        self.leg_scale = tensor([cfg.get("hip_action_scale", cfg["joint_action_scale"])
                                 if "hip" in names[i] else cfg["joint_action_scale"] for i in self.legs])
        self.low, self.high = tensor([cfg["dof_limit"][names[i]] for i in self.legs]).T
        self.filter_alpha = cfg.get("action_filter_alpha", 0.5)
        self.actions = torch.zeros_like(self.nominal)
        self.last_actions = torch.zeros_like(self.nominal)
        self.history = torch.zeros(n, obs["history_length"], 50, device=device)
        s = obs["obs_scales"]
        self.command_scale = tensor(obs.get("command_scale", [s["lin_vel"], s["lin_vel"], s["ang_vel"], 1, 1, 1, 1]))

    def clear(self, idx):
        self.history[idx] = 0
        self.actions[idx] = 0
        self.last_actions[idx] = 0

    def targets(self, action):
        self.last_actions.copy_(self.actions)
        clip = self.cfg["clip_actions"]
        self.actions.lerp_(action.clamp(-clip, clip), self.filter_alpha)
        u = self.last_actions if self.cfg["simulate_action_latency"] else self.actions
        position = self.nominal[:, self.legs] + u[:, self.legs] * self.leg_scale
        velocity = u[:, self.wheels] * self.cfg["wheel_action_scale"]
        return position.clamp(self.low, self.high), velocity.clamp(-30.1, 30.1)

    def observe(self, ang, gravity, q, dq, commands, *, noisy=False):
        noise = self.obs["noise"]

        def sensor(x, name):
            if not noisy or not noise["use"]:
                return x
            std, width = noise[name]
            return x + torch.randn_like(x) * std + torch.empty_like(x).uniform_(-width, width)

        s = self.obs["obs_scales"]
        frame = torch.cat((sensor(ang, "ang_vel") * s["ang_vel"], sensor(gravity, "gravity"),
                           sensor(q[:, self.legs] - self.nominal[:, self.legs], "dof_pos") * s["dof_pos"],
                           sensor(dq, "dof_vel") * s["dof_vel"], self.actions), dim=1)
        # Concatenate before shifting. The returned tensor must not alias mutable buffers in PPO.
        frames = torch.cat((self.history, frame[:, None]), dim=1)
        self.history.copy_(frames[:, 1:])
        return torch.cat((frames.flatten(1), commands * self.command_scale), dim=1)
