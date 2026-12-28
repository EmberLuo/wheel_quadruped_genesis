"""Closed-loop Go2W transfer. Use the actor's outputs only, no velocity servo on the base."""
import mujoco as mj
import numpy as np
import torch

from .policy_io import PolicyIO
from .robot_model import robot_xml


class MuJoCoEnv:
    def __init__(self, bundle):
        cfg = self.cfg = bundle.environment
        self.io = PolicyIO(cfg, bundle.observations, 1, "cpu")
        self.dt = cfg.get("control_dt", .01)
        self.substeps = cfg.get("substeps", 4)
        m = self.model = mj.MjModel.from_xml_string(robot_xml(cfg, ground=True))
        m.opt.timestep = self.dt / self.substeps
        wheels = {m.body(name).id for name in cfg["foot_link"]}
        self.forbidden = np.array([b != 0 and b not in wheels for b in m.geom_bodyid])
        self.data = mj.MjData(m)
        names = cfg["joint_names"]
        self.qidx = np.array([m.joint(name).qposadr[0] for name in names])
        self.vidx = np.array([m.joint(name).dofadr[0] for name in names])
        self.limit = np.array([cfg["safe_force"][name] for name in names])
        self.commands = torch.zeros((1, bundle.commands["num_commands"]))
        self.legs, self.wheels = np.array(self.io.legs), np.array(self.io.wheels)
        self.reset()

    def reset(self):
        d = self.data
        mj.mj_resetData(self.model, d)
        d.qpos[:3] = self.cfg["base_init_pos"]["urdf"]
        d.qpos[3:7] = self.cfg["base_init_quat"]
        d.qpos[self.qidx] = [self.cfg["joint_init_angles"][name] for name in self.cfg["joint_names"]]
        mj.mj_forward(self.model, d)
        self.io.clear(slice(None))
        self._observe()
        return self.obs_buf, None

    def set_commands(self, idx, commands):
        self.commands[idx] = torch.as_tensor(commands)
        self.obs_buf[:, -7:] = self.commands * self.io.command_scale

    @staticmethod
    def _row(x):
        return torch.as_tensor(x, dtype=torch.float32).reshape(1, -1)

    def _observe(self):
        d = self.data
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, d.qpos[3:7])
        rotation = rotation.reshape(3, 3)
        # Free-joint translations are world-frame, rotational velocities are body-frame.
        self.base_pos = self._row(d.qpos[:3])
        self.base_lin_vel = self._row(rotation.T @ d.qvel[:3])
        self.base_ang_vel = self._row(d.qvel[3:6])
        self.projected_gravity = self._row(-rotation[2])
        self.obs_buf = self.io.observe(self.base_ang_vel, self.projected_gravity,
                                       self._row(d.qpos[self.qidx]), self._row(d.qvel[self.vidx]), self.commands)

    def step(self, actions):
        d, c = self.data, self.cfg
        pos, vel = self.io.targets(actions)
        q, v = pos[0].numpy(), vel[0].numpy()
        self.body_contact = False
        for _ in range(self.substeps):
            dq = d.qvel[self.vidx]
            torque = -c["joint_kv"] * dq
            torque[self.legs] += c["joint_kp"] * (q - d.qpos[self.qidx[self.legs]])
            torque[self.wheels] = c["wheel_kv"] * (v - dq[self.wheels])
            d.qfrc_applied[self.vidx] = np.clip(torque, -self.limit, self.limit)
            mj.mj_step(self.model, d)
            if d.ncon and self.forbidden[d.contact.geom].any():
                self.body_contact = True
        if d.warning.number.any():
            raise FloatingPointError(f"MuJoCo warning counters: {d.warning.number}")
        self._observe()

    def close(self):
        pass
