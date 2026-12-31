"""Flat-ground quality gates shared by closed-loop recording and legged replay."""
import mujoco as mj
import numpy as np

from locomotion.robot_model import WHEEL_RADIUS, WHEEL_WIDTH, wheel_offset
from .dataset import DT


def capture(env):
    """Read a post-step state. Contact loads belong to the last physics substep."""
    m, d = env.model, env.data
    feet = [m.body(name).id for name in env.cfg['foot_link']]
    loads = np.zeros(m.nbody)
    wrench = np.empty(6)
    for i, contact in enumerate(d.contact):
        a, b = m.geom_bodyid[contact.geom]
        mj.mj_contactForce(m, d, i, wrench)
        fz = contact.frame.reshape(3, 3)[:, 2] @ wrench[:3]
        loads[a] -= fz
        loads[b] += fz
    # mj_step leaves link transforms at the pre-integration pose.
    mj.mj_kinematics(m, d)
    axis_z = d.xmat[feet, 7]
    center_z = d.xpos[feet, 2] + axis_z * [wheel_offset(name) for name in env.cfg['foot_link']]
    gap = (center_z - WHEEL_RADIUS * np.sqrt(np.maximum(0., 1. - axis_z ** 2))
           - .5 * WHEEL_WIDTH * np.abs(axis_z))
    axles = (d.xpos[feet] - d.qpos[:3]) @ d.xmat[env.base_id].reshape(3, 3)
    frame = np.concatenate((d.qpos[env.qidx[env.legs]], env.base_lin_vel[0].numpy(),
                            env.base_ang_vel[0].numpy(), d.qvel[env.vidx[env.legs]])).astype(np.float32)
    return dict(frame=frame, gap=gap, xyz=d.qpos[:3].copy(), axles=axles, wheels=d.qvel[env.vidx[env.wheels]],
                tilt=np.degrees(np.arccos(np.clip(d.xmat[env.base_id, 8], -1., 1.))),
                loaded=loads[feet] > env.cfg['contact_threshold_n'], failure=env.failure, contact=env.body_contact)


def filter_clip(rows, regime, command, *, require_end=False, require_lift=True):
    """Extract one continuous safe window. Brake clips include the entire stop."""
    braking = regime in ('brake', 'spin_stop')
    start = round(.8 / DT)
    if len(rows) < (round(3 / DT) if braking else start + round(2 / DT)):
        return None, ['short clip']
    s = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    if not all(np.isfinite(v).all() for v in s.values()):
        return None, ['nonfinite']
    if s['failure'].any() or s['contact'].any():
        return None, ['failure' if s['failure'].any() else 'body contact']
    f = s['frame']
    q = f[:, :12].reshape(-1, 4, 3)
    x, y = s['axles'][:, :, :2].transpose(2, 0, 1)
    bad = {
        'height': s['xyz'][:, 2] <= .28, 'tilt': s['tilt'] >= 15.,
        'joint range': ((q < [-.55, .25, -2.35]) | (q > [.55, 1.45, -.75])).any(axis=(1, 2)),
        'joint speed': np.abs(f[:, 18:]).max(axis=1) > 35.,
        'axle spacing': (y[:, ::2] - y[:, 1::2] < .12).any(1) | (x[:, :2] - x[:, 2:] < .15).any(1),
    }
    ok = ~np.logical_or.reduce(list(bad.values()))
    a, b = 0, len(rows)
    if not braking:
        ok[:start] = False
        edges = np.flatnonzero(np.diff(ok, prepend=False, append=False)).reshape(-1, 2)
        if require_end:  # A brake must start immediately after valid steady motion.
            edges = edges[edges[:, 1] == b]
        a, b = max(edges, key=lambda pair: pair[1] - pair[0], default=(0, 0))
    if b - a < round(2 / DT) or not ok[a:b].all():
        return None, [k for k, mask in bad.items() if mask[0 if braking else start:].any()] or ['short window']
    steady = slice(start if braking else a, b)
    vx, vy, yaw = f[steady, [12, 13, 17]].T
    cx, cy, cw = command
    checks = {}
    if braking:
        speed = np.abs(f[:10, 17]) if regime == 'spin_stop' else np.hypot(f[:10, 12], f[:10, 13])
        checks['weak_entry'] = speed.mean() < .15
    if regime == 'stand' or braking:
        pos = s['xyz'][steady, :2]
        checks.update(drift=np.linalg.norm(pos - pos[0], axis=1).max() >= .04,
                      rolling=np.hypot(vx, vy).max() >= .06 or np.hypot(vx, vy).mean() >= .05,
                      rotation=np.abs(yaw).max() >= .12 or np.abs(yaw).mean() >= .08,
                      wheels=np.abs(s['wheels'][steady]).mean() >= .5,
                      support=not s['loaded'][steady].all())
    elif regime == 'strafe':
        lifted = ~s['loaded'][steady] & (s['gap'][steady] > .002)
        checks.update(vy=abs(vy.mean() - cy) >= .07 or abs(vy.mean()) < .08 or vy.mean() * cy <= 0,
                      vx=abs(vx.mean()) >= .08, yaw=abs(yaw.mean()) >= .12,
                      missing_steps=not lifted.any(axis=0).all())
    elif regime in ('forward', 'reverse', 'turn', 'spin'):
        if require_lift and regime in ('turn', 'spin'):
            rear_lift = ~s['loaded'][steady, 2:] & (s['gap'][steady, 2:] > .003)
            checks['rear_lift'] = not rear_lift.any()
        checks.update(vx=np.abs(vx - cx).mean() >= {'spin': .08, 'turn': .12}.get(regime, .10),
                      vy=np.abs(vy - cy).mean() >= .08,
                      yaw=np.abs(yaw - cw).mean() >= (.18 if cw else .12))
    else:
        raise ValueError(f'Unknown regime {regime}')
    reasons = [k for k, failed in checks.items() if failed]
    return (None if reasons else f[a:b]), reasons
