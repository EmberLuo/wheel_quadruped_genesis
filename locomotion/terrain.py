"""One height field, in metres, indexed by world x then y in both engines."""
import cv2
import numpy as np
import torch

from .robot_model import ROOT


def read_field(cfg, train=False):
    name = cfg['train' if train else 'eval']
    path = ROOT / 'assets/terrain/png' / (name + '.png')
    field = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if field is None:
        raise FileNotFoundError(path)
    return field


def eval_origin(cfg, field):
    x, y = cfg.get('eval_xy', [4., 5.])
    i, j = np.rint(np.array([x, y]) / cfg['horizontal_scale']).astype(int)
    if not (0 <= i < field.shape[0] and 0 <= j < field.shape[1]):
        raise ValueError('Evaluation origin outside height field')
    return [x, y, float(field[i, j]) * cfg['vertical_scale']]


def above_ground(pos, heights, scale):
    if heights is None:
        return pos
    xy = pos[:, :2] / scale
    last = xy.new_tensor(heights.shape) - 1
    inside = ((xy >= 0) & (xy <= last)).all(1)
    ij = xy.floor().clamp_min(0).minimum(last - 1).long()
    x, y = ij.unbind(1)
    u, v = (xy - ij).unbind(1)
    h0 = torch.lerp(heights[x, y], heights[x + 1, y], u)
    h1 = torch.lerp(heights[x, y + 1], heights[x + 1, y + 1], u)
    result = pos.clone()
    result[:, 2] -= torch.lerp(h0, h1, v).masked_fill(~inside, 0)
    return result
