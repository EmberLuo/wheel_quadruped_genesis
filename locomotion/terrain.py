"""One height field, in metres, indexed by world x then y in both engines."""
import cv2
import numpy as np
import torch

from .paths import ROOT


TRAINING_FAMILIES = ('rough', 'flat', 'mountain', 'pit', 'slope', 'blocks', 'step', 'up', 'down', 'stairs')
ROUTE_START = TRAINING_FAMILIES.index('step')
TRAINING_TILE_SIZE = 10.


def training_grid_resolution(scale, dz):
    """Cells per tile. A partial cell would shift the next tile's world coordinates."""
    if not 0 < scale <= .2 or not np.isfinite(dz) or dz <= 0:
        raise ValueError('Training terrain needs positive scales and at most 20 cm per cell')
    cells = round(TRAINING_TILE_SIZE / scale)
    if not np.isclose(cells * scale, TRAINING_TILE_SIZE):
        raise ValueError('horizontal_scale must subdivide a free tile')
    return cells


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
    # Genesis splits each cell along the (1,0) to (0,1) diagonal. Both the
    # critic scan and the wheel clearance need the actual plane under (u,v).
    h00, h10 = heights[x, y], heights[x + 1, y]
    h01, h11 = heights[x, y + 1], heights[x + 1, y + 1]
    height = h00 + u * (h10 - h00) + v * (h01 - h00)
    height += (u + v - 1).clamp_min(0) * (h00 + h11 - h10 - h01)
    result = pos.clone()
    result[:, 2] -= height.masked_fill(~inside, 0)
    return result
