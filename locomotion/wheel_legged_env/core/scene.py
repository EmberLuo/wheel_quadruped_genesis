"""Build a Genesis scene using the same free-base robot as MuJoCo."""
import cv2
import genesis as gs
import torch
from genesis.utils.geom import inv_quat

from ...robot_model import ROOT, robot_xml


class SceneManager:
    def __init__(self, env):
        self.env = env

    def create_scene(self, show_viewer, num_view):
        e = self.env
        e.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=e.dt, substeps=e.env_cfg.get("substeps", 4)),
            viewer_options=gs.options.ViewerOptions(
                refresh_rate=int(1 / e.dt), camera_pos=(2., -2., 1.6), camera_lookat=(0., 0., .35),
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(min(num_view, e.num_envs)))),
            rigid_options=gs.options.RigidOptions(
                enable_self_collision=False, batch_dofs_info=True, batch_links_info=True,
            ),
            show_viewer=show_viewer,
        )
        e.scene.add_entity(gs.morphs.Plane())

    def add_terrain(self):
        e = self.env
        c = e.terrain_cfg
        e.base_init_pos = torch.tensor(e.env_cfg["base_init_pos"]["urdf"], device=e.device)
        e.base_init_quat = torch.tensor(e.env_cfg["base_init_quat"], device=e.device)
        e.inv_base_init_quat = inv_quat(e.base_init_quat)
        e.horizontal_scale = c["horizontal_scale"]
        e.terrain_height = None
        e.base_terrain_pos = e.base_init_pos + torch.tensor(c["respawn_points"], device=e.device)
        if c["terrain"]:
            path = ROOT / "assets/terrain/png" / (c["train" if e.mode else "eval"] + ".png")
            field = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if field is None:
                raise FileNotFoundError(path)
            e.terrain = e.scene.add_entity(gs.morphs.Terrain(
                height_field=field, horizontal_scale=e.horizontal_scale, vertical_scale=c["vertical_scale"],
            ))
            # Genesis indexes height fields by x first, y second.
            e.terrain_height = torch.tensor(field.T, device=e.device) * c["vertical_scale"]

    def add_robot(self, robot_morphs):
        e = self.env
        if robot_morphs == "urdf":
            model = robot_xml(e.env_cfg)
        elif robot_morphs == "mjcf":
            model = e.env_cfg["mjcf"]
        else:
            raise ValueError(robot_morphs)
        e.robot = e.scene.add_entity(gs.morphs.MJCF(file=model, default_armature=None))

    def build_scene(self):
        e = self.env
        e.scene.build(n_envs=e.num_envs)
        e.motors_dof_idx = [e.robot.get_joint(name).dofs_idx_local[0] for name in e.env_cfg["joint_names"]]
        e.joint_dof_idx_np, e.wheel_dof_idx_np = e.io.legs, e.io.wheels
        e.joint_dof_idx = [e.motors_dof_idx[i] for i in e.io.legs]
        e.wheel_dof_idx = [e.motors_dof_idx[i] for i in e.io.wheels]
        e.kp = torch.full_like(e.io.nominal, e.env_cfg["joint_kp"])
        e.kv = torch.full_like(e.io.nominal, e.env_cfg["joint_kv"])
        e.kp[:, e.io.wheels] = 0
        e.kv[:, e.io.wheels] = e.env_cfg["wheel_kv"]
        e.robot.set_dofs_kp(e.kp, e.motors_dof_idx)
        e.robot.set_dofs_kv(e.kv, e.motors_dof_idx)
