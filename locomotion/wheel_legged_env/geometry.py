"""Static Go2W training terrain and batched world-space height queries, in metres."""
import cv2
import numpy as np
import torch

from ..terrain import ROUTE_START, TRAINING_FAMILIES, TRAINING_TILE_SIZE, training_grid_resolution


class TrainingGeometry:
    names = TRAINING_FAMILIES
    ROUGH, FLAT, MOUNTAIN, PIT, SLOPE, BLOCKS, STEP, UP, DOWN, STAIRS = range(len(names))

    size = TRAINING_TILE_SIZE  # level pitch and side of a free tile
    width = 4.  # straight lane width
    route_variants = 3
    platform, ring_tread, ring_count = 1.5, .31, 5
    start, approach, landing, clearance = 1.4, 1.2, 1.6, .7
    # Leave the same amount of room beyond the front and rear route limits.
    back_limit, overshoot = .65, .9
    end_margin = overshoot + (start - back_limit)

    @staticmethod
    def route_stage(level):
        """The same three stages drive flight geometry, spawn yaw and commands."""
        return 0 if level < 3 else 1 if level < 8 else 2

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = torch.device(device)
        self.rises = torch.tensor(cfg['rises'], dtype=torch.float32, device=self.device)
        levels = len(self.rises)

        # Pack only the three sampled surfaces into the Genesis height field.
        # Flat ground and the vertical-faced steps use the existing plane beyond it.
        self._lanes = ROUTE_START * self.size
        self._y = np.empty(len(self.names))
        free = (self.ROUGH, self.SLOPE, self.BLOCKS, self.FLAT, self.MOUNTAIN, self.PIT)
        for i, family in enumerate(free):
            self._y[family] = (i + .5) * self.size
        # Each route reserves its own lanes. Low levels only use the first one.
        counts = np.ones((len(self.names), levels), dtype=np.int64)
        counts[[self.UP, self.DOWN, self.STAIRS], 3:] = self.route_variants
        self._variant_counts = torch.as_tensor(counts, device=self.device)
        lane_count = counts[ROUTE_START:].max(axis=1)
        first_lane = lane_count.cumsum() - lane_count
        self._y[ROUTE_START:] = self._lanes + (first_lane + .5) * self.width
        centres = np.empty((*counts.shape, self.route_variants, 2), dtype=np.float32)
        centres[..., 1] = self._y[:, None, None]
        centres[..., 0] = self.size * np.arange(levels)[:, None]
        centres[:ROUTE_START, ..., 0] += self.size / 2
        centres[ROUTE_START:, ..., 0] += self.start

        edges = self.platform + np.arange(self.ring_count) * self.ring_tread
        self._rings = torch.tensor(edges, dtype=torch.float32, device=self.device)
        finish = np.full(centres.shape[:-1], edges[-1] + .6, dtype=np.float32)
        self._boxes = []
        intervals = []
        rng = np.random.default_rng(cfg['seed'])
        for level, rise in enumerate(cfg['rises']):
            left = level * self.size
            self._ring_boxes(left + self.size / 2, rise, edges)
            for row in range(ROUTE_START, len(self.names)):
                for variant in range(counts[row, level]):
                    lane = first_lane[row - ROUTE_START] + variant
                    y = self._y[row] + variant * self.width
                    centres[row, level, variant, 1] = y
                    count, tread = self._flight(rng, row, level, variant)
                    run = (count - 1) * tread
                    first = left + self.start + self.approach
                    last = first + (2 * run + self.landing if row == self.STAIRS else run)
                    finish[row, level, variant] = last - left - self.start + self.clearance
                    # A paired flight shares each solid layer across the two faces.
                    for i in range(count):
                        a = left if row == self.DOWN else first + i * tread
                        b = last - i * tread if row in (self.STAIRS, self.DOWN) else left + self.size
                        self._boxes.append((((a+b)/2, y, (i+.5)*rise), (b-a, self.width, rise)))
                        intervals.append((lane, a, b, (i+1)*rise))
                finish[row, level, counts[row, level]:] = finish[row, level, 0]
        self._centres = torch.as_tensor(centres, device=self.device)
        self.finish_distance = torch.as_tensor(finish, device=self.device)

        # All lanes share one sorted set of world x edges. Query one interval
        # per scan point without broadcasting the scan over the static boxes.
        edges = np.unique([(a, b) for _, a, b, _ in intervals])
        tops = np.zeros((lane_count.sum(), len(edges) + 1), dtype=np.float32)
        for lane, a, b, top in intervals:
            lo, hi = np.searchsorted(edges, (a, b)) + 1
            tops[lane, lo:hi] = top
        self._edges = torch.tensor(edges, dtype=torch.float32, device=self.device)
        self._tops = torch.as_tensor(tops, device=self.device)

    def _flight(self, rng, row, level, variant=0):
        if row == self.STEP:
            return 1, 0.
        stage = self.route_stage(level)
        if stage == 0:
            return int(rng.integers(1, level + 2)), rng.uniform(.30, .34)
        # Narrow treads and longer flights share a lane at each difficulty.
        profiles = (((4, 5, .27, .30), (3, 4, .31, .34), (2, 3, .35, .38)) if stage == 1 else
                    ((5, 8, .24, .29), (4, 6, .30, .35), (3, 4, .36, .42)))
        low, high, lo, hi = profiles[variant]
        count = int(rng.integers(low, high + 1))
        if row == self.STAIRS:
            if level == len(self.rises) - 1 and variant < 2:
                count = 5
            # Long paired flights need shorter treads to fit both runs and
            # the full landing without sacrificing stopping distance.
            room = self.size - self.start - self.approach - self.landing - self.clearance - self.end_margin
            hi = min(hi, room / (2 * (count - 1)))
        return count, rng.uniform(min(lo, hi), hi)

    def _ring_boxes(self, x, rise, edges):
        for i, a in enumerate(edges):
            # Mountain layers nest vertically. Four disjoint strips per pit
            # ring keep its floor open and give the corners the same height.
            z = (self.ring_count - i - .5) * rise
            self._boxes.append(((x, self._y[self.MOUNTAIN], z), (2*a, 2*a, rise)))
            b = edges[i+1] if i+1 < len(edges) else self.size/2
            h = (i+1)*rise
            y = self._y[self.PIT]
            for sign in (-1, 1):
                d = sign * (a+b)/2
                self._boxes.append(((x+d, y, h/2), (b-a, 2*b, h)))
                self._boxes.append(((x, y+d, h/2), (2*a, b-a, h)))

    @staticmethod
    def _indices(env, ids):
        variant = env.route_variant[ids] if hasattr(env, 'route_variant') else 0
        return env.tile_type[ids], env.stair_level[ids], variant

    def centres(self, env, ids=slice(None)):
        return self._centres[self._indices(env, ids)]

    def finish(self, env, ids=slice(None)):
        return self.finish_distance[self._indices(env, ids)]

    def boxes(self):
        """Yield world centres and full extents of fixed collision boxes."""
        return iter(self._boxes)

    def field(self, scale, dz):
        """Genesis samples in vertical-scale units, with x as the first axis."""
        n = training_grid_resolution(scale, dz)
        levels = len(self.rises)
        field = np.zeros((levels*n + 1, 3*n + 1), dtype=np.float32)
        rng = np.random.default_rng(self.cfg['seed'])
        axis = np.linspace(-self.size/2, self.size/2, n+1)
        radius = np.maximum(abs(axis[:, None]), abs(axis))
        # Keep the launch pad and the entire braking zone level. A second
        # fade outside that zone joins neighbouring tiles to the ground plane.
        fade = np.clip((radius-.8)/.6, 0., 1.) * np.clip((2.9-radius)/.6, 0., 1.)
        border = np.clip((self.size/2-radius)/.5, 0., 1.)
        # In every direction, climb a four-sided slope and descend before
        # reaching the flat apron. The centre is an unobstructed 1.8 m square.
        ramp = np.clip(np.minimum(radius - .9, 2.7 - radius), 0., .8)
        for level, rise in enumerate(self.cfg['rises']):
            difficulty = level / (levels - 1)
            tile = field[level*n:(level+1)*n+1]
            # Shorter wavelengths and 4..40 cm peak-to-trough relief. Scale
            # the two lobes separately to preserve the flat pad at mid-height.
            k = round(5 + 10*difficulty)
            noise = sum(weight * cv2.resize(rng.uniform(-1, 1, (s, s)), (n+1, n+1),
                                             interpolation=cv2.INTER_CUBIC)
                        for s, weight in ((k, .8), (2*k, .2)))
            waves = noise * fade
            waves /= np.where(waves < 0, -waves.min(), waves.max()).clip(min=1e-8)
            tile[:, :n+1] = (.02 + .18*difficulty) * (1 + waves) * border

            grade = np.tan(np.deg2rad(4 + 16*difficulty))
            tile[:, n:2*n+1] = grade * ramp
            self._blocks(tile[:, 2*n:], axis, rng, difficulty, rise)
        return np.rint(field / dz)

    @staticmethod
    def _blocks(tile, axis, rng, difficulty, rise):
        # Jitter one flat-topped obstacle per cell, shrinking footprints as
        # their density increases. No additional rigid bodies are needed.
        outer = np.linspace(.9, 2.7, 2 + round(2*difficulty))
        edges = np.r_[-outer[::-1], -.3, .3, outer]
        cells = list(zip((edges[1:] + edges[:-1])/2, np.diff(edges)))
        for x, sx in cells:
            for y, sy in cells:
                if max(abs(x), abs(y)) < .9:
                    continue
                cx, cy = (x, y) + rng.uniform(-.075, .075, 2) * (sx, sy)
                rx, ry = rng.uniform(.21, .32, 2) * (sx, sy)
                tile[np.ix_(abs(axis-cx) <= rx, abs(axis-cy) <= ry)] = rng.uniform(.45, 1.) * rise

    def height(self, xy):
        """Extra height above the sampled field, for xy of shape (..., 2)."""
        x, y = xy.unbind(-1)
        col = (x / self.size).floor().long()
        pit = y >= self._lanes - self.size
        dx = x - (col + .5) * self.size
        dy = y - torch.where(pit, self._y[self.PIT], self._y[self.MOUNTAIN])
        steps = torch.searchsorted(self._rings, torch.maximum(dx.abs(), dy.abs()), right=True)
        units = torch.where(pit, steps, self.ring_count - steps)
        rings = self.rises[col.clamp(0, len(self.rises)-1)] * units

        lane = ((y - self._lanes) / self.width).floor().long()
        interval = torch.searchsorted(self._edges, x.contiguous(), right=True)
        stairs = self._tops[lane.clamp(0, len(self._tops)-1), interval]
        valid = (col >= 0) & (col < len(self.rises)) & (lane < len(self._tops))
        return torch.where(lane >= 0, stairs, rings).masked_fill(~valid, 0)
