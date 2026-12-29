"""Genesis manual control. Pygame is initialized only for interactive runs."""
import torch

from .drive import command, stick


def read_input(cfg, pg, pad):
    reset = False
    for event in pg.event.get():
        if event.type == pg.QUIT:
            return None
        if event.type == pg.JOYDEVICEREMOVED and pad and event.instance_id == pad.get_instance_id():
            return None
        if event.type == pg.KEYDOWN:
            if event.key == pg.K_ESCAPE:
                return None
            reset |= event.key == pg.K_r
        if pad is None or getattr(event, 'instance_id', None) != pad.get_instance_id():
            continue
        if event.type == pg.JOYBUTTONDOWN and event.button == 0:
            reset = True

    if reset:
        return command(cfg, 0, 0, 0), True
    if pad is not None:
        side, forward, turn = (-stick(pad.get_axis(i)) for i in range(3))
        if pad.get_numbuttons() > 2 and pad.get_button(2):
            forward = side = turn = 0
        return command(cfg, forward, side, turn), False

    if not pg.key.get_focused():
        return command(cfg, 0, 0, 0), False
    keys = pg.key.get_pressed()
    forward = keys[pg.K_w] - keys[pg.K_s]
    side = keys[pg.K_a] - keys[pg.K_d]
    turn = keys[pg.K_q] - keys[pg.K_e]
    if keys[pg.K_SPACE]:
        forward = side = turn = 0
    fast = keys[pg.K_LSHIFT] or keys[pg.K_RSHIFT]
    return command(cfg, forward, side, turn, slow=not fast), False


@torch.inference_mode()
def play(env, actor, cfg):
    import pygame as pg

    pg.display.init()
    try:
        pg.joystick.init()
        pad = pg.joystick.Joystick(0) if pg.joystick.get_count() else None
        if pad is None:
            pg.display.set_mode((600, 80))
            pg.display.set_caption('Go2W | W/S drive   A/D side   Q/E turn   Space stop   R reset   Esc exit')
        elif pad.get_numaxes() < 3:
            raise ValueError('Go2W requires at least three joystick axes')
        while env.scene.viewer.is_alive():
            inputs = read_input(cfg, pg, pad)
            if inputs is None:
                break
            target, reset = inputs
            if reset:
                env.reset()
                if hasattr(actor, 'reset'):
                    actor.reset()
            env.set_commands(0, target)
            env.step(actor(env.obs_buf))
    finally:
        pg.joystick.quit()
        pg.display.quit()
