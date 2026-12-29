"""Shared Go2W operator inputs, in physical units before policy scaling."""
import math


def stick(value):
    # Suppress stick drift without introducing a jump at the dead zone.
    return math.copysign(max(0., abs(value) - .15) / .85, value)


def command(cfg, forward, side, turn, *, slow=False):
    if slow:
        forward *= 2 / 3
        turn *= .5
        side *= cfg.get('keyboard_side_scale', .5)

    def scaled(axis, name):
        low, high = cfg[name]
        return min(abs(axis), 1.) * (high if axis >= 0 else low)

    # The curriculum expands x and yaw, while y stays at the initial scale.
    vx = scaled(forward, 'lin_vel_x_range')
    vy = scaled(side, 'lin_vel_y_range') * cfg['base_range']
    yaw = scaled(turn, 'ang_vel_range')
    return [vx, vy, yaw]
