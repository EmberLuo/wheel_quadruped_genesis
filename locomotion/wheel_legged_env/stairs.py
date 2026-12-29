"""Eight-metre square tiles. Rows are terrain families, columns are difficulty."""
import cv2
import numpy as np
import torch


class RoughGrid:
    ROUGH, FLAT, MOUNTAIN, PIT = range(4)
    size = 8.
    platform = 1.5  # half-width of the centre spawn area

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.rises = torch.tensor(cfg['rises'], device=device)
        self.count, self.tread = cfg['count'], cfg['tread']
        self.outer = self.platform + (self.count - 1) * self.tread
        self.finish = self.outer + .6
        if self.finish > self.size / 2 - .5:
            raise ValueError('Stair flight leaves insufficient braking space inside tile')
        self.weights = torch.tensor(cfg['weights'], device=device, dtype=torch.float32)
        self.edges = self.platform + self.tread * torch.arange(self.count, device=device)

    def field(self, scale, dz):
        # Smooth seeded relief with a level spawn pad and a flat border on all sides.
        n = round(self.size / scale)
        if n < 16 or not np.isclose(n * scale, self.size):
            raise ValueError('horizontal_scale must subdivide an 8 m tile into >=16 cells')
        rng = np.random.default_rng(self.cfg['seed'])
        axis = np.linspace(-4, 4, n+1)
        r = np.maximum(abs(axis[:, None]), abs(axis))
        fade = np.clip((r - .65) / .55, 0, 1) * np.clip((4 - r) / .5, 0, 1)
        field = np.zeros((n * len(self.rises)+1, n+1), dtype=np.float32)
        for level, rise in enumerate(self.cfg['rises']):
            noise = sum(w * cv2.resize(rng.uniform(-1, 1, (k,k)), (n+1, n+1),
                                       interpolation=cv2.INTER_CUBIC)
                        for k, w in ((10, .7), (24, .3)))
            h = rise * .6 * (1 + noise.clip(-1, 1) * fade) * np.clip((4-r)/.5, 0, 1)
            field[n*level:n*(level+1)+1] = np.rint(h / dz)
        return field

    def boxes(self):
        for level, rise in enumerate(self.cfg['rises']):
            x = (level + .5) * self.size
            for i in range(self.count):
                a = self.platform + i * self.tread
                # Stack solid slabs for the mountain, surround a bare floor for the pit.
                yield (x, 20., (self.count-i-.5)*rise), (2*a, 2*a, rise)
                b = a + self.tread if i+1 < self.count else 4.
                h = (i+1)*rise
                for sign in (-1, 1):
                    d = sign * (a+b)/2
                    yield (x+d, 28., h/2), (b-a, 2*b, h)
                    yield (x, 28.+d, h/2), (2*a, b-a, h)

    def height(self, xy):
        # PNG-style height sampling handles the rough row separately.
        tile = torch.floor(xy / self.size)
        col, row = tile.long().unbind(-1)
        valid = (col >= 0) & (col < len(self.rises))
        radius = (xy - (tile + .5)*self.size).abs().amax(-1)
        steps = torch.searchsorted(self.edges, radius, right=True)
        units = (row == self.MOUNTAIN) * (self.count - steps) + (row == self.PIT) * steps
        return self.rises[col.clamp(0, len(self.rises)-1)] * units * valid

    def assign(self, n):
        # Keep the family fixed per simulator so a downhill success cannot promote uphill.
        quantile = (torch.arange(n, device=self.weights.device)+.5)/n
        return torch.searchsorted(self.weights.cumsum(0)/self.weights.sum(), quantile, right=True).clamp_max(3)

    def centres(self, env):
        return (torch.stack((env.stair_level, env.tile_type), 1).float()+.5)*self.size

    def spawn(self, env, ids):
        family = env.tile_type[ids]
        env.on_stairs[ids] = family >= self.MOUNTAIN
        env.terrain_buf[ids] = family != self.FLAT
        env.base_pos[ids, :2] = self.centres(env)[ids] + torch.empty(len(ids), 2, device=env.device).uniform_(-.1, .1)
        env.base_pos[ids, 2] = 0
        env.base_pos[ids, 2] = env.base_init_pos[2] - env._clearance(env.base_pos[ids])[:, 2]
        half = torch.empty(len(ids), device=env.device).uniform_(-torch.pi/2, torch.pi/2)
        env.base_quat[ids, 0] = half.cos()
        env.base_quat[ids, 3] = half.sin()

    def reached(self, env):
        return (env.base_pos[:, :2] - self.centres(env)).abs().amax(1) >= self.finish

    def promote(self, env, ids):
        if not env.curriculum_cfg['enabled']:
            return
        rows = ids[env.terrain_buf[ids]]
        failed = env.termination_manager.failure_mask[rows]
        passed = self.reached(env)[rows] & ~failed
        distance = (env.base_pos[rows, :2] - self.centres(env)[rows]).norm(dim=1)
        demote = ~passed & (distance < .5 * env.travel_budget[rows])
        level = env.stair_level[rows] + passed.long() - demote.long()
        count = len(self.rises)
        env.stair_level[rows] = torch.where(level >= count, torch.randint_like(level, count), level.clamp_min(0))
