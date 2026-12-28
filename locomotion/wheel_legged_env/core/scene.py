"""Build a Genesis scene using the same free-base robot as MuJoCo."""
import io
import genesis as gs
import torch
from genesis.utils.geom import inv_quat

from ...robot_model import robot_xml
from ...terrain import eval_origin, read_field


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
        e.ground = e.scene.add_entity(gs.morphs.Plane(), material=self._ground_material())

    def _ground_material(self):
        # The larger of the two friction coefficients wins at contact.
        e = self.env
        floor = e.env_cfg.get("ground_friction", .1)
        low = e.domain_rand_cfg["friction_ratio_range"][0] if e.mode else 1.
        if not 0 < floor <= e.env_cfg.get("friction", .8) * min(low, 1.):
            raise ValueError("ground_friction masks the lower end of wheel friction")
        return gs.materials.Rigid(friction=floor)

    def load(self, description, show_viewer):
        e = self.env
        e.scene = gs.Scene.load(io.BytesIO(description), show_viewer=show_viewer)
        e.ground, e.robot = e.scene.entities[0], e.scene.entities[-1]
        if len(e.scene.entities) != 2 + int(e.terrain_cfg['terrain']):
            raise ValueError('Terrain changed. Use --warm-start for a new scene.')
        self.add_terrain(loaded=True)

    def add_terrain(self, loaded=False):
        e = self.env
        c = e.terrain_cfg
        e.base_init_pos = torch.tensor(e.env_cfg["base_init_pos"]["urdf"], device=e.device)
        e.base_init_quat = torch.tensor(e.env_cfg["base_init_quat"], device=e.device)
        e.inv_base_init_quat = inv_quat(e.base_init_quat)
        e.horizontal_scale = c["horizontal_scale"]
        e.terrain_height = None
        e.base_terrain_pos = e.base_init_pos + torch.tensor(c["respawn_points"], device=e.device)
        if c["terrain"]:
            field = read_field(c, e.mode)
            e.terrain = e.scene.entities[1] if loaded else e.scene.add_entity(gs.morphs.Terrain(
                height_field=field, horizontal_scale=e.horizontal_scale, vertical_scale=c["vertical_scale"],
            ), material=self._ground_material())
            e.terrain_height = torch.tensor(field, device=e.device) * c["vertical_scale"]
            if not e.mode:
                e.base_init_pos += e.base_init_pos.new_tensor(eval_origin(c, field))

    def add_robot(self, robot_morphs):
        e = self.env
        if robot_morphs != "urdf":
            raise ValueError("Go2W requires the shared URDF to MJCF model")
        model = robot_xml(e.env_cfg)
        e.robot = e.scene.add_entity(gs.morphs.MJCF(file=model, default_armature=None))

    def build_scene(self):
        e = self.env
        e.scene.build(n_envs=e.num_envs)
        e.motors_dof_idx = [e.robot.get_joint(name).dofs_idx_local[0] for name in e.env_cfg["joint_names"]]
        e.joint_dof_idx = [e.motors_dof_idx[i] for i in e.io.legs]
        e.wheel_dof_idx = [e.motors_dof_idx[i] for i in e.io.wheels]
        e.kp = torch.full_like(e.io.nominal, e.env_cfg["joint_kp"])
        e.kv = torch.full_like(e.io.nominal, e.env_cfg["joint_kv"])
        e.kp[:, e.io.wheels] = 0
        e.kv[:, e.io.wheels] = e.env_cfg["wheel_kv"]
        e.robot.set_dofs_kp(e.kp, e.motors_dof_idx)
        e.robot.set_dofs_kv(e.kv, e.motors_dof_idx)
