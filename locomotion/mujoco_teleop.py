"""Go2W display for MuJoCo playback and interactive policy control."""
import math
import time
import xml.etree.ElementTree as ET

import glfw
import mujoco as mj
import numpy as np
import torch

from .drive import command, stick
from .paths import ROOT


def drive_command(cfg, keys, pad=None):
    """Convert window-local input into unscaled vx, vy and yaw rate."""
    forward = bool(keys & {glfw.KEY_W, glfw.KEY_UP}) - bool(keys & {glfw.KEY_S, glfw.KEY_DOWN})
    turn = bool(keys & {glfw.KEY_Q, glfw.KEY_LEFT}) - bool(keys & {glfw.KEY_E, glfw.KEY_RIGHT})
    side = (glfw.KEY_A in keys) - (glfw.KEY_D in keys)
    if glfw.KEY_SPACE in keys or (pad and pad.buttons[glfw.GAMEPAD_BUTTON_B]):
        forward = turn = side = 0
    elif pad and not (forward or turn or side):
        forward = -stick(pad.axes[glfw.GAMEPAD_AXIS_LEFT_Y])
        side = -stick(pad.axes[glfw.GAMEPAD_AXIS_LEFT_X])
        turn = -stick(pad.axes[glfw.GAMEPAD_AXIS_RIGHT_X])
        return command(cfg, forward, side, turn)
    fast = keys & {glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT}
    return command(cfg, forward, side, turn, slow=not fast)


class DriveSession:
    """Apply one policy action per control tick, and measure drift in world XY."""

    def __init__(self, env, policy):
        self.env = env
        self.policy = policy
        self.collisions = False
        self.reset()

    def reset(self):
        self.env.reset()
        if hasattr(self.policy, 'reset'):
            self.policy.reset()
        self.paused = False
        self.stop_origin = None

    @property
    def stop_stats(self):
        if self.stop_origin is None:
            return None
        start, xy = self.stop_origin
        data = self.env.data
        return data.time - start, np.linalg.norm(data.qpos[:2] - xy)

    def step(self, command):
        e = self.env
        if self.paused or e.failure:
            return
        if any(command):
            self.stop_origin = None
        elif self.stop_origin is None:
            self.stop_origin = e.data.time, e.data.qpos[:2].copy()
        e.set_commands(0, command)
        action = self.policy(e.obs_buf)
        if not torch.isfinite(action).all():
            raise FloatingPointError('Non-finite policy action')
        e.step(action)


def _add_visuals(spec, urdf):
    """Load Go2W's DAE/STL visuals in memory, with the original link transforms."""
    import trimesh

    parts = {}
    for link in ET.parse(urdf).findall('link'):
        for visual in link.findall('visual'):
            mesh = visual.find('geometry/mesh')
            if mesh is None:
                continue
            path = ROOT / 'assets' / mesh.get('filename').removeprefix('package://')
            if path not in parts:
                parts[path] = []
                # A COLLADA scene can split a link into several materials.
                for i, part in enumerate(trimesh.load_scene(path).dump()):
                    name = f'{path.stem}_{i}'
                    spec.add_mesh(name=name, uservert=part.vertices.ravel(), userface=part.faces.ravel(),
                                  needhull=False, inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL)
                    material = getattr(part.visual, 'material', None)
                    color = material.main_color / 255. if material else [.35, .39, .45, 1.]
                    if 'wheel' in path.stem:
                        color = [.11, .13, .16, 1.]
                    parts[path].append((name, color))
            body = spec.body('base' if link.get('name') == 'trunk' else link.get('name'))
            origin = visual.find('origin')
            pos = np.fromstring(origin.get('xyz'), sep=' ')
            quat = np.empty(4)
            mj.mju_euler2Quat(quat, np.fromstring(origin.get('rpy'), sep=' '), 'XYZ')
            for name, color in parts[path]:
                body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=name, group=2, pos=pos,
                              quat=quat, rgba=color, contype=0, conaffinity=0, mass=0)


def display_model(env):
    """Use a separate model for rendering. Only copy poses from the simulation."""
    spec = mj.MjSpec.from_string(env.model_xml)
    spec.add_texture(type=mj.mjtTexture.mjTEXTURE_SKYBOX, width=256, height=1536,
                     builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[.08, .14, .23], rgb2=[.46, .56, .67])
    spec.add_texture(name='grid', type=mj.mjtTexture.mjTEXTURE_2D, width=256, height=256,
                     builtin=mj.mjtBuiltin.mjBUILTIN_CHECKER, mark=mj.mjtMark.mjMARK_EDGE,
                     rgb1=[.28, .34, .40], rgb2=[.32, .39, .46], markrgb=[.48, .55, .61])
    mat = spec.add_material(name='floor', texuniform=True, texrepeat=[1., 1.], specular=.05)
    mat.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = 'grid'
    for geom in spec.geoms:
        if geom.name in ('ground', 'terrain') or geom.name.startswith('step_'):
            geom.material = 'floor'
            geom.castshadow = False
        else:
            geom.group = 1
    _add_visuals(spec, ROOT / env.cfg['urdf'])
    spec.body('base').add_light(mode=mj.mjtCamLight.mjCAMLIGHT_TRACK,
                                type=mj.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[-1., -1., 3.],
                                dir=[.4, .4, -1.], diffuse=[.56, .54, .51], castshadow=True)
    model = spec.compile()
    model.hfield_data[:] = env.model.hfield_data
    model.opt.timestep = env.model.opt.timestep
    model.vis.headlight.ambient[:] = [.33, .35, .38]
    model.vis.headlight.diffuse[:] = [.34, .34, .34]
    model.vis.headlight.specular[:] = [.15, .15, .15]
    model.vis.quality.shadowsize = 1024
    return model


def _set_camera(camera, course):
    # A wider view from the side keeps the wheels and the next steps visible.
    if course:
        camera.azimuth, camera.elevation, camera.distance = 72., -24., 2.65
    else:
        camera.azimuth, camera.elevation, camera.distance = 125., -22., 1.65


def _follow(camera, options, data, collisions):
    camera.lookat[:] = data.qpos[:3] - [0., 0., .08]
    options.geomgroup[1:3] = [collisions, not collisions]


class ReplayViewer:
    """Mirror an automatic rollout in the passive viewer without writing back to it."""

    def __init__(self, env):
        import mujoco.viewer

        self.source = env.data
        self.collisions = False
        model = display_model(env)
        self.data = mj.MjData(model)
        self.data.qpos[:] = self.source.qpos
        self.viewer = mujoco.viewer.launch_passive(model, self.data, key_callback=self._on_key,
                                                   show_left_ui=False, show_right_ui=False)
        with self.viewer.lock():
            _set_camera(self.viewer.cam, env.course)
            _follow(self.viewer.cam, self.viewer.opt, self.data, self.collisions)
        self.start = time.monotonic()

    def _on_key(self, key):
        if key == glfw.KEY_V:
            self.collisions = not self.collisions

    def sync(self):
        if not self.viewer.is_running():
            return
        with self.viewer.lock():
            self.data.time = self.source.time
            self.data.qpos[:] = self.source.qpos
            self.data.qvel[:] = self.source.qvel
            _follow(self.viewer.cam, self.viewer.opt, self.data, self.collisions)
        self.viewer.sync(state_only=True)
        time.sleep(max(0., self.start + self.source.time - time.monotonic()))

    def close(self):
        if self.viewer.is_running():
            self.viewer.close()
        # close() signals the render thread. Wait for it to release the model
        # before GLFW is torn down on interpreter exit.
        deadline = time.monotonic() + 2.
        while self.viewer.m is not None and time.monotonic() < deadline:
            time.sleep(.01)


def _heading(scene, data):
    nose = data.qpos[:3] + [0., 0., .16]
    axis = data.body('base').xmat.reshape(3, 3)[:, 0]
    kind = mj.mjtGeom.mjGEOM_ARROW
    geom = scene.geoms[scene.ngeom]
    mj.mjv_initGeom(geom, kind, (0., 0., 0.), nose, np.eye(3).ravel(), [1., .48, .09, 1.])
    mj.mjv_connector(geom, kind, .012, nose, nose + .32 * axis)
    scene.ngeom += 1


def _overlay(viewport, context, session, label, controls):
    e = session.env
    cmd = e.commands[0]
    actual = (e.base_lin_vel[0, 0], e.base_lin_vel[0, 1], e.base_ang_vel[0, 2])
    values = ['  Target     Actual'] + [f'  {v:+.3f}     {a:+.3f}' for v, a in zip(cmd, actual)]
    font = mj.mjtFont.mjFONT_NORMAL
    grid = mj.mjtGridPos
    mj.mjr_overlay(font, grid.mjGRID_TOPLEFT, viewport,
                   label + '\nForward  m/s\nSide  m/s\nTurn  rad/s', '\n'.join(values), context)
    tilt = math.degrees(math.acos(np.clip(-e.projected_gravity[0, 2].item(), -1., 1.)))
    status = 'FAILED   R to reset' if e.failure else ('PAUSED' if session.paused else 'RUNNING')
    info = f'{status}    {e.data.time:.1f} s\nTilt    {tilt:.1f} deg'
    stop = session.stop_stats
    if stop is not None:
        info += f'\nZero command    {stop[0]:.1f} s\nDrift    {stop[1] * 100:.1f} cm'
    mj.mjr_overlay(font, grid.mjGRID_TOPRIGHT, viewport, info, '', context)
    view = 'Show Go2W' if session.collisions else 'Show collisions'
    help_text = (controls + '    Space  Stop\n'
                 f'V  {view}    R  Reset    P  Pause    Esc  Exit    Mouse  Orbit / Zoom')
    mj.mjr_overlay(font, grid.mjGRID_BOTTOMLEFT, viewport, help_text, '', context)


def _bind_controls(window, session, camera):
    # The passive viewer only reports key presses. Driving also needs releases and focus.
    held = set()
    last = glfw.get_cursor_pos(window)

    def on_key(win, key, scancode, action, mods):
        if action == glfw.RELEASE:
            held.discard(key)
        elif action == glfw.PRESS:
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(win, True)
            elif key == glfw.KEY_R:
                held.clear()
                session.reset()
            elif key == glfw.KEY_P:
                session.paused = not session.paused
            elif key == glfw.KEY_V:
                session.collisions = not session.collisions
            else:
                held.add(key)

    def orbit(win, x, y):
        nonlocal last
        if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            camera.azimuth -= (x - last[0]) * .25
            camera.elevation = np.clip(camera.elevation - (y - last[1]) * .25, -88., -4.)
        last = x, y

    def zoom(win, dx, dy):
        camera.distance = np.clip(camera.distance * .9 ** dy, .7, 8.)

    glfw.set_key_callback(window, on_key)
    glfw.set_window_focus_callback(window, lambda win, focused: held.clear())
    glfw.set_cursor_pos_callback(window, orbit)
    glfw.set_scroll_callback(window, zoom)
    return held


def _run(window, model, context, session, cfg, label, gamepad):
    e = session.env
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    _set_camera(camera, e.course)
    scene = mj.MjvScene(model, maxgeom=model.ngeom + 8)
    options = mj.MjvOption()
    held = _bind_controls(window, session, camera)
    keyboard = 'W/S  Drive    A/D  Side    Q/E  Turn    Shift  Fast'
    next_frame = next_step = time.monotonic()
    while not glfw.window_should_close(window):
        glfw.poll_events()
        pad = None
        if not glfw.get_window_attrib(window, glfw.FOCUSED):
            held.clear()
        elif gamepad:
            jid = next((j for j in range(glfw.JOYSTICK_LAST + 1) if glfw.joystick_is_gamepad(j)), None)
            if jid is not None:
                pad = glfw.get_gamepad_state(jid)
        command = drive_command(cfg, held, pad)

        # Keep the training timestep independent of redraws. Bound catch-up after a stall.
        now = time.monotonic()
        next_step = max(next_step, now - .05)
        while next_step <= now:
            session.step(command)
            next_step += e.dt
        if now >= next_frame:
            next_frame = now + 1 / 60
            w, h = glfw.get_framebuffer_size(window)
            if w and h:
                data.qpos[:] = e.data.qpos
                mj.mj_fwdPosition(model, data)
                _follow(camera, options, data, session.collisions)
                mj.mjv_updateScene(model, data, options, None, camera, mj.mjtCatBit.mjCAT_ALL, scene)
                _heading(scene, data)
                viewport = mj.MjrRect(0, 0, w, h)
                mj.mjr_render(viewport, scene, context)
                controls = 'Left stick  Drive / Side    Right X  Turn    B  Stop' if pad else keyboard
                if gamepad and not pad:
                    controls = 'No pad   ' + keyboard
                _overlay(viewport, context, session, label, controls)
                glfw.swap_buffers(window)
        time.sleep(max(0., next_step - time.monotonic()))


@torch.inference_mode()
def play(env, actor, cfg, checkpoint, *, gamepad=False):
    """Run until the MuJoCo window is closed. All inputs go through the actor."""
    model = display_model(env)
    if not glfw.init():
        raise RuntimeError('MuJoCo control needs a graphical desktop with OpenGL support')
    try:
        surface = env.course.label if env.course else ('terrain' if env.heights is not None else 'flat')
        label = f'Go2W  {checkpoint}  {surface}'
        window = glfw.create_window(1120, 720, 'MuJoCo  |  ' + label, None, None)
        if not window:
            raise RuntimeError('GLFW could not create the MuJoCo window')
        glfw.set_window_size_limits(window, 840, 480, glfw.DONT_CARE, glfw.DONT_CARE)
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
        try:
            _run(window, model, context, DriveSession(env, actor), cfg, label, gamepad)
        finally:
            context.free()
    finally:
        glfw.terminate()
