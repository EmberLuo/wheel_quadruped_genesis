"""Deterministic Go2W courses. All distances in metres, travel along +X."""
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
import torch


@dataclass(frozen=True)
class Course:
    kind: str
    rise: float = .12
    tread: float = .32
    count: int = 5
    relief: float = .4
    seed: int = 42

    width = 4.8
    start = .96
    edge = 1.92
    landing = 1.92
    rough_end = 7.68
    resolution = .06

    def __post_init__(self):
        if self.kind not in ('stairs', 'up', 'down', 'rough'):
            raise ValueError('Unknown course')
        if not (1 <= self.count <= 40 and .005 <= self.rise <= .3 and .1 <= self.tread <= 1.):
            raise ValueError('Invalid staircase dimensions')
        if not (0 < self.relief <= 1 and self.seed >= 0):
            raise ValueError('Invalid relief or seed')

    @property
    def last_edge(self):
        if self.kind == 'rough':
            return self.rough_end
        flight = (self.count - 1) * self.tread
        return self.edge + (2 * flight + self.landing if self.kind == 'stairs' else flight)

    @property
    def finish(self):
        return self.last_edge + .5  # clear the final edge with the rear wheels

    @cached_property
    def boxes(self):
        """Non-overlapping solid treads (x0, x1, top). The risers are vertical."""
        if self.kind == 'rough':
            return []
        x = 0. if self.kind == 'down' else self.edge
        heights = [] if self.kind == 'down' else list(range(1, self.count))
        heights.append(self.count)
        if self.kind != 'up':
            heights.extend(range(self.count - 1, 0, -1))
        boxes = []
        for i in heights:
            depth = self.tread
            if i == self.count:
                depth = {'up': 5., 'down': self.edge, 'stairs': self.landing}[self.kind]
            boxes.append((x, x + depth, i * self.rise))
            x += depth
        return boxes

    def origin(self):
        z = self.rise * self.count if self.kind == 'down' else 0.
        if self.kind == 'rough':
            z = 128 * self.relief / 255
        return self.start, self.width / 2, z

    def field(self):
        """Multiscale hills, cross slopes and short irregular bumps with level ends."""
        rng = np.random.default_rng(self.seed)
        x = np.arange(209)[:, None] * self.resolution
        y = np.arange(81)[None, :] * self.resolution - self.width / 2
        u = (x - self.edge) / (self.rough_end - self.edge)
        envelope = np.sin(np.clip(np.minimum(u, 1 - u) * 8, 0, 1) * np.pi / 2) ** 2
        phase = rng.uniform(0., 2 * np.pi, 3)
        waves = np.sin(2 * np.pi * (2.5 * u + .1 * y) + phase[0])
        waves += .23 * np.sin(2 * np.pi * (5.4 * u - .36 * y) + phase[1])
        waves += .18 * np.sin(2 * np.pi * (.65 * y + 1.2 * u) + phase[2])
        for n, amplitude in ((26, .17), (70, .09), (209, .04)):
            noise = rng.uniform(-1, 1, (n, round(n * 81 / 209)))
            waves += amplitude * cv2.resize(noise, (81, 209), interpolation=cv2.INTER_CUBIC)
        h = envelope * waves
        h = np.where(h < 0, h * (-128 / h.min()), h * (127 / h.max()))
        return np.rint(128 + h).astype(np.uint8)

    def stair_height(self, pos):
        """Vertical clearance under the base for diagnostics only."""
        x, y, z = pos.unbind(1)
        height = torch.zeros_like(z)
        for lo, hi, top in self.boxes:
            height = torch.where((x >= lo) & (x < hi), top, height)
        return torch.stack((x, y, z - height.masked_fill((y < 0) | (y > self.width), 0)), dim=1)

    @property
    def label(self):
        if self.kind == 'rough':
            return f'rough_{self.relief:g}m_seed{self.seed}'
        return f'{self.kind}_{self.count}x{self.rise:g}m_{self.tread:g}m'
