"""Check the training surfaces and collision geometry without a running simulator."""
from types import SimpleNamespace
import unittest

import cv2
import mujoco
import numpy as np
import torch

from ..config import load_config
from ..paths import DEFAULT_CONFIG
from ..terrain import ROUTE_START, TRAINING_FAMILIES, above_ground
from .core.scene import _training_steps
from .geometry import TrainingGeometry


class GeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        terrain = load_config(DEFAULT_CONFIG)['terrain']
        cls.cfg = terrain['stairs']
        cls.scale, cls.dz = terrain['horizontal_scale'], terrain['vertical_scale']
        cls.grid = g = TrainingGeometry(cls.cfg, 'cpu')
        env = SimpleNamespace(tile_type=torch.arange(10)[:, None], stair_level=torch.arange(12))
        cls.centres = g.centres(env)
        cls.boxes = np.asarray(list(g.boxes()))
        cls.field = g.field(cls.scale, cls.dz)
        cls.heights = torch.from_numpy(cls.field) * cls.dz

    def surface(self, xy):
        points = xy.reshape(-1, 2)
        pos = torch.cat((points, torch.zeros(len(points), 1)), 1)
        sampled = -above_ground(pos, self.heights, self.scale)[:, 2]
        return sampled.reshape(xy.shape[:-1]) + self.grid.height(xy)

    def tile(self, family, level):
        x, y = (self.centres[family, level] / self.scale).round().long()
        n = round(5 / self.scale)
        return self.field[x-n:x+n+1, y-n:y+n+1]

    def test_layout_and_seed(self):
        g = self.grid
        self.assertIs(g.names, TRAINING_FAMILIES)
        self.assertIs(g.cfg, self.cfg)
        self.assertEqual(ROUTE_START, 6)
        self.assertAlmostEqual(sum(self.cfg['weights'][ROUTE_START:]), .40)
        self.assertEqual(g.finish_distance.shape, (10, 12, 3))
        self.assertEqual(g._centres.shape, (10, 12, 3, 2))
        self.assertEqual(g._tops.size(0), 10)
        self.assertTrue((g._variant_counts[:g.UP] == 1).all())
        self.assertTrue((g._variant_counts[g.UP:, :3] == 1).all())
        self.assertTrue((g._variant_counts[g.UP:, 3:] == 3).all())
        self.assertTrue((g.finish_distance > 0).all())
        self.assertEqual(g.finish_distance.device, g.device)
        torch.testing.assert_close(g.rises, torch.tensor(self.cfg['rises']))
        self.assertEqual(self.centres.shape, (10, 12, 2))
        self.assertTrue((self.centres[:6, :, 0] == 5 + 10 * torch.arange(12)).all())
        self.assertTrue((self.centres[:6, 0, 1].sort().values == 5 + 10 * torch.arange(6)).all())
        self.assertTrue((g.finish_distance[:6] == 3.34).all())
        self.assertEqual(self.field.shape, (1201, 301))
        self.assertFalse(self.field[::100].any() or self.field[:, ::100].any())
        for offset in (0, 1):
            other = TrainingGeometry(dict(self.cfg, seed=self.cfg['seed'] + offset), 'cpu')
            self.assertEqual(np.array_equal(self.field, other.field(self.scale, self.dz)), offset == 0)
            self.assertEqual(list(g.boxes()) == list(other.boxes()), offset == 0)

    def test_free_spawn_and_finish_in_all_directions(self):
        axis = torch.linspace(-1, 1, 9)
        directions = torch.cartesian_prod(axis, axis)
        directions = directions[directions.abs().amax(1) == 1]
        centres = self.centres[:ROUTE_START]
        for radii in ([0., .65], [2.94, 3.34, 4.24]):
            offsets = torch.tensor(radii)[:, None, None] * directions
            h = self.surface(centres[:, :, None, None] + offsets)
            torch.testing.assert_close(h, h[:, :, :1, :1].expand_as(h))
        self.assertFalse(self.grid.height(centres[[0, 1, 4, 5]]).any())

    def test_rough_relief_and_wavelength(self):
        rough = np.stack([self.tile(self.grid.ROUGH, i)[20:-20, 20:-20] for i in range(12)])
        np.testing.assert_allclose(np.ptp(rough, axis=(1, 2)) * self.dz, np.linspace(.04, .40, 12), atol=.00051)
        # Normalise by amplitude to measure the change in spatial frequency.
        frequency = np.diff(rough, axis=1).std((1, 2)) / rough.std((1, 2))
        self.assertGreater(frequency[-3:].mean(), frequency[:3].mean())
        xy = self.centres[self.grid.ROUGH, -1] + torch.linspace(-3., 3., 60)[:, None] * torch.tensor([1., 0.])
        self.assertGreater(self.surface(xy).std().item(), .005)

    def test_four_sided_slopes_and_scattered_blocks(self):
        counts, areas, peaks = [], [], []
        for i in range(12):
            slope, blocks = (self.tile(f, i) for f in (self.grid.SLOPE, self.grid.BLOCKS))
            for tile in (slope, blocks):
                self.assertFalse(tile[41:60, 41:60].any())
                for side in range(4):
                    line = np.rot90(tile, side)[50, 50:]
                    self.assertGreater(line.max(), 0)
                    self.assertFalse(line[27:].any())
                    if tile is slope:
                        self.assertTrue((np.diff(line[9:18]) > 0).all())
                        self.assertTrue((np.diff(line[19:28]) < 0).all())
            peaks.append(slope.max())
            self.assertFalse(np.array_equal(blocks, blocks[::-1]))
            self.assertFalse(np.array_equal(blocks, blocks[:, ::-1]))
            count, _, stats, _ = cv2.connectedComponentsWithStats((blocks > 0).astype(np.uint8))
            counts.append(count - 1)
            areas.append(stats[1:, cv2.CC_STAT_AREA].mean())
        self.assertTrue((np.diff(peaks) > 0).all())
        self.assertGreater(counts[-1], counts[0])
        self.assertLess(areas[-1], areas[0])

    def test_square_rings(self):
        g = self.grid
        radii = torch.tensor([0., 1.49, 1.51, 1.82, 2.13, 2.44, 2.75, 4.24])
        axis = torch.arange(-1., 2.)
        directions = torch.cartesian_prod(axis, axis)
        offsets = radii[:, None, None] * directions[directions.any(1)]
        steps = torch.tensor([0, 0, 1, 2, 3, 4, 5, 5])
        for family, units in ((g.PIT, steps), (g.MOUNTAIN, 5 - steps)):
            xy = self.centres[family, :, None, None] + offsets
            expected = g.rises[:, None, None] * units[:, None]
            torch.testing.assert_close(g.height(xy), expected.expand(xy.shape[:-1]))

    def test_routes_and_braking_space(self):
        g = self.grid
        pos, size = self.boxes.transpose(1, 0, 2)
        for level in range(len(g.rises)):
            lanes = []
            for family in range(ROUTE_START, len(g.names)):
                flights = set()
                for variant in range(g._variant_counts[family, level]):
                    centre = g._centres[family, level, variant]
                    x, y = centre.numpy()
                    lanes.append(y)
                    inside = (pos[:, 1] == y) & (pos[:, 0] // 10 == level)
                    n = inside.sum()
                    self.assertTrue((size[inside, 1] == g.width).all())
                    low, high, shallow, deep = ((1, 3, .30, .34) if level < 3 else
                                                 (2, 5, .27, .38) if level < 8 else (3, 8, .24, .42))
                    if family == g.STEP:
                        self.assertEqual(n, 1)
                    else:
                        self.assertTrue(low <= n <= high)
                    if family == g.STAIRS and level == 11:
                        self.assertLessEqual(n, 5)
                    # Recover each riser from the physical boxes, in travel order.
                    mid = pos[inside, 0] - x
                    half = size[inside, 0] / 2
                    up = np.sort(mid - half) if family != g.DOWN else []
                    down = np.sort(mid + half) if family in (g.STAIRS, g.DOWN) else []
                    for run in (up, down):
                        depths = np.diff(run)
                        self.assertTrue(((depths >= shallow) & (depths <= deep)).all())
                    flight = down if family == g.DOWN else up
                    flights.add((n, round(flight[1] - flight[0], 5) if n > 1 else 0.))
                    if family == g.STAIRS:
                        self.assertAlmostEqual(down[0] - up[-1], 1.6)
                    edges = np.r_[up, down]
                    finish = g.finish_distance[family, level, variant].item()
                    self.assertGreaterEqual(x - 10 * level - .65, .74)
                    self.assertGreaterEqual(10 * (level + 1) - x - finish - .9, .74)
                    self.assertGreater(edges[0], 1.)
                    self.assertGreater(finish - edges[-1], .6)
                    dx = np.r_[-.65, 0., (edges[:-1] + edges[1:]) / 2, finish, finish + .9]
                    offsets = torch.cartesian_prod(torch.tensor(dx).float(), torch.tensor([-1.15, 0., 1.15]))
                    actual = g.height(centre + offsets).reshape(-1, 3)
                    steps = np.cumsum([n if family == g.DOWN else 0] + [1]*len(up) + [-1]*len(down))
                    expected = torch.tensor(np.r_[steps[0], steps, steps[-1]]) * g.rises[level]
                    torch.testing.assert_close(actual, expected[:, None].expand_as(actual))
                self.assertEqual(len(flights), g._variant_counts[family, level].item())
            self.assertTrue((np.diff(sorted(lanes)) >= g.width).all())

    def test_height_matches_solid_boxes_and_bare_ground(self):
        pos, size = self.boxes.transpose(1, 0, 2)
        samples = [np.random.default_rng(9).uniform((-1, -1), (121, 101), (2000, 2))]
        # Also check all levels along the axes and diagonal of both square rings.
        directions = np.array([(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1)])
        rays = np.linspace(0., 3.34, 23)[:, None, None] * directions
        rings = self.centres[[self.grid.MOUNTAIN, self.grid.PIT]].numpy()
        samples.append((rings[:, :, None, None] + rays).reshape(-1, 2))
        for direction in directions[:4]:
            for delta in (-.001, .001):
                samples.append(pos[:, :2] + direction * (size[:, :2] / 2 + delta))
        xy = np.concatenate(samples).astype(np.float32)
        expected = np.zeros(len(xy), dtype=np.float32)
        for centre, extent in self.boxes:
            inside = (np.abs(xy - centre[:2]) < extent[:2] / 2).all(1)
            expected[inside] = np.maximum(expected[inside], centre[2] + extent[2] / 2)
        torch.testing.assert_close(self.grid.height(torch.from_numpy(xy)), torch.from_numpy(expected))

    def test_one_fixed_mjcf_with_shared_layers(self):
        model = mujoco.MjModel.from_xml_string(_training_steps(self.grid, .1))
        self.assertEqual(model.njnt, 0)
        self.assertEqual(model.nbody, 1 + len(self.grid.rises))
        self.assertEqual(model.ngeom, len(self.boxes))
        self.assertLess(model.ngeom, 900)
        np.testing.assert_allclose(model.geom_pos, self.boxes[:, 0])
        np.testing.assert_allclose(2 * model.geom_size, self.boxes[:, 1])
        np.testing.assert_allclose(model.geom_friction[:, 0], .1)


if __name__ == '__main__':
    unittest.main()
