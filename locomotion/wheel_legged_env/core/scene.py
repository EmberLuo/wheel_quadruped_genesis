"""Build a Genesis scene using the same free-base robot as MuJoCo."""
import io
import math
import xml.etree.ElementTree as ET

import genesis as gs
import numpy as np
import torch

from ...robot_model import robot_xml
from ..stairs import RoughGrid
from ...terrain import eval_origin, read_field


def _training_steps(grid, friction):
    """One static MJCF with a fixed link per column for Genesis broad-phase culling."""
    model = ET.Element('mujoco', model='training_steps')
    ET.SubElement(ET.SubElement(model, 'default'), 'geom', type='box', friction=f'{friction} 0.005 0.0001')
    world = ET.SubElement(model, 'worldbody')
    columns = [ET.SubElement(world, 'body', name=f'level_{i}') for i in range(len(grid.rises))]
    for pos, size in grid.boxes():
        body = columns[int(pos[0] // grid.size)]
        ET.SubElement(body, 'geom', pos=' '.join(map(str, pos)), size=' '.join(str(s/2) for s in size))
    return ET.tostring(model, encoding='unicode')


class SceneManager:
    def __init__(self, env):
        self.env = env

    def create_scene(self, show_viewer, num_view):
        e = self.env
        x, y, z = e.course.origin() if e.course else (0., 0., 0.)
        # A contact can start and end inside one policy tick. Expose every
        # physics step for scoring, including evaluation without action delay.
        e.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=e.dt / e.env_cfg['substeps'], substeps=1),
            viewer_options=gs.options.ViewerOptions(
                refresh_rate=int(1 / e.dt), camera_pos=(x + 2., y - 2., z + 1.6), camera_lookat=(x, y, z + .35),
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(min(num_view, e.num_envs)))),
            rigid_options=gs.options.RigidOptions(
                integrator=gs.integrator.Euler, enable_self_collision=False, batch_dofs_info=True, batch_links_info=True,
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
        if e.scene.substeps != 1 or not math.isclose(e.scene.dt, e.dt / e.env_cfg['substeps']):
            raise ValueError('Physics timestep changed. Use --warm-start for a new scene.')
        e.ground, e.robot = e.scene.entities[0], e.scene.entities[-1]
        self.add_terrain(loaded=True)

    def add_terrain(self, loaded=False):
        e = self.env
        c = e.terrain_cfg
        e.base_init_pos = torch.tensor(e.env_cfg["base_init_pos"]["urdf"], device=e.device)
        e.base_init_quat = torch.tensor(e.env_cfg["base_init_quat"], device=e.device)
        e.horizontal_scale = c["horizontal_scale"]
        e.terrain_height = None
        e.grid = None
        if e.mode and c['terrain'] and c.get('stairs'):
            e.grid = RoughGrid(c['stairs'], e.device)
        if loaded and len(e.scene.entities) != 2 + int(c['terrain']) + int(e.grid is not None):
            raise ValueError('Terrain changed. Use --warm-start for a new scene.')
        course = e.course
        if course:
            e.base_init_pos += e.base_init_pos.new_tensor(course.origin())
            for x0, x1, height in course.boxes:
                e.scene.add_entity(gs.morphs.Box(
                    fixed=True, pos=((x0+x1)/2, course.width/2, height/2),
                    size=(x1-x0, course.width, height),
                ), material=self._ground_material())
            if course.kind != 'rough':
                return
            e.horizontal_scale = course.resolution
            field, dz = course.field(), course.relief / 255.
        elif c["terrain"]:
            dz = c["vertical_scale"]
            field = e.grid.field(e.horizontal_scale, dz) if e.grid else read_field(c, e.mode)
            if e.mode and not e.grid:
                e.base_terrain_pos = e.base_init_pos + torch.tensor(c["respawn_points"], device=e.device)
            if not e.mode:
                e.base_init_pos += e.base_init_pos.new_tensor(eval_origin(c, field))
        else:
            return
        e.terrain = e.scene.entities[1] if loaded else e.scene.add_entity(gs.morphs.Terrain(
            height_field=field, horizontal_scale=e.horizontal_scale, vertical_scale=dz,
        ), material=self._ground_material())
        e.terrain_height = torch.tensor(field, device=e.device) * dz
        if e.grid:
            material = self._ground_material()
            steps = _training_steps(e.grid, material.friction)
            if loaded:
                # The number of entities stays constant when a seed or a tile
                # changes. The height queries must match the saved collisions.
                terrain, boxes = e.terrain.morph, e.scene.entities[2].morph
                if (not isinstance(terrain, gs.morphs.Terrain) or not isinstance(boxes, gs.morphs.MJCF)
                        or terrain.horizontal_scale != e.horizontal_scale or terrain.vertical_scale != dz
                        or not np.array_equal(terrain.height_field, field) or boxes.file != steps):
                    raise ValueError('Terrain changed. Use --warm-start for a new scene.')
            else:
                e.scene.add_entity(gs.morphs.MJCF(file=steps, batch_fixed_verts=False), material=material)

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
