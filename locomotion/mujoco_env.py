"""Closed-loop Go2W transfer. Use the actor's outputs only, no velocity servo on the base."""
import mujoco as mj
import numpy as np
import torch

from .policy_io import PolicyIO
from .robot_model import robot_xml
from .terrain import above_ground, eval_origin, read_field
from .termination import failed


class MuJoCoEnv:
    def __init__(self, bundle, terrain=False, *, course=None):
        cfg = self.cfg = bundle.environment
        self.io = PolicyIO(cfg, bundle.observations, 1, "cpu")
        self.dt = cfg.get("control_dt", .01)
        self.substeps = cfg.get("substeps", 4)
        self.start = np.array(cfg['base_init_pos']['urdf'], dtype=float)
        t = bundle.terrain
        self.scale = t['horizontal_scale']
        self.heights = None
        hfield = None
        self.course = course
        if course is not None:
            if terrain:
                raise ValueError('Choose a PNG terrain or a course')
            self.start += course.origin()
            if course.kind == 'rough':
                self.scale = course.resolution
                field = course.field()
                hfield = field, self.scale, course.relief / 255.
                self.heights = torch.tensor(field) * hfield[2]
        elif terrain:
            field = read_field(t)
            hfield = field, self.scale, t['vertical_scale']
            self.start += eval_origin(t, field)
            self.heights = torch.tensor(field) * t['vertical_scale']
        self.model_xml = robot_xml(cfg, ground=True, terrain=hfield, stairs=course)
        m = self.model = mj.MjModel.from_xml_string(self.model_xml)
        if hfield is not None:
            # The terrain geom is rotated +90 degrees about z. Its local
            # columns point along world +y, and its rows along world -x.
            m.hfield_data[:] = field[::-1, :].ravel() / 255.
        m.opt.timestep = self.dt / self.substeps
        wheels = {m.body(name).id for name in cfg["foot_link"]}
        self.forbidden = np.array([b != 0 and b not in wheels for b in range(m.nbody)])
        self.base_id = m.body('base').id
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
        self.commands.zero_()
        self.age = 0
        self.failure = self.body_contact = False
        d.qpos[:3] = self.start
        d.qpos[3:7] = self.cfg["base_init_quat"]
        d.qpos[self.qidx] = [self.cfg["joint_init_angles"][name] for name in self.cfg["joint_names"]]
        mj.mj_forward(self.model, d)
        self.io.clear(slice(None))
        self._observe()
        return self.obs_buf, None

    def set_commands(self, idx, commands):
        self.io.set_commands(self.obs_buf, self.commands, idx, commands)

    @staticmethod
    def _row(x):
        return torch.as_tensor(x, dtype=torch.float32).reshape(1, -1)

    def _observe(self):
        d = self.data
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, d.qpos[3:7])
        rotation = rotation.reshape(3, 3)
        # Free-joint translations are world-frame, rotational velocities are body-frame.
        self.base_pos = above_ground(self._row(d.qpos[:3]), self.heights, self.scale)
        if self.course is not None and self.heights is None:
            self.base_pos = self.course.stair_height(self.base_pos)
        self.base_lin_vel = self._row(rotation.T @ d.qvel[:3])
        self.base_ang_vel = self._row(d.qvel[3:6])
        self.projected_gravity = self._row(-rotation[2])
        self.obs_buf = self.io.observe(self.base_ang_vel, self.projected_gravity,
                                       self._row(d.qpos[self.qidx]), self._row(d.qvel[self.vidx]), self.commands)

    def motor_torque(self, qpos, qvel, position, velocity):
        """Same per-substep PD and force limits in the player and batched gait training."""
        dq = qvel[..., self.vidx]
        torque = -self.cfg['joint_kv'] * dq
        torque[..., self.legs] += self.cfg['joint_kp'] * (position - qpos[..., self.qidx[self.legs]])
        torque[..., self.wheels] = self.cfg['wheel_kv'] * (velocity - dq[..., self.wheels])
        return np.clip(torque, -self.limit, self.limit)

    def step(self, actions):
        d, c = self.data, self.cfg
        pos, vel = self.io.targets(actions)
        q, v = pos[0].numpy(), vel[0].numpy()
        # Sum simultaneous contacts on each link before taking the peak over
        # time. Opposite forces from different substeps must never cancel.
        peak = np.zeros(self.model.nbody)
        forces = np.zeros((self.model.nbody, 3))
        wrench = np.empty(6)
        for _ in range(self.substeps):
            d.qfrc_applied[self.vidx] = self.motor_torque(d.qpos, d.qvel, q, v)
            mj.mj_step(self.model, d)
            forces.fill(0.)
            for i, contact in enumerate(d.contact):
                a, b = self.model.geom_bodyid[contact.geom]
                if self.forbidden[a] or self.forbidden[b]:
                    mj.mj_contactForce(self.model, d, i, wrench)
                    world = contact.frame.reshape(3, 3).T @ wrench[:3]
                    forces[a] -= world
                    forces[b] += world
            np.maximum(peak, np.linalg.norm(forces, axis=1), out=peak)
        self.age += 1
        force = peak[self.forbidden].max()
        self.body_contact = bool(force > c.get('contact_threshold_n', 1.))
        if c.get('base_contact_only'):
            force = peak[self.base_id]
        self.failure = bool(failed(c, self.dt, self.age, self._row(d.qpos[3:7]), float(force)))
        if d.warning.number.any():
            raise FloatingPointError(f"MuJoCo warning counters: {d.warning.number}")
        self._observe()

    def close(self):
        pass
