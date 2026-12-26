"""Tests of the two ways of counting (stokes/counting.py), check V3. Written by an AI assistant (Claude Code)."""

import unittest

import numpy as np

from stokes import counting as c
from stokes.stencils import ABSORBING, DIRICHLET, ZERO_GRAD, Face, Heat2D, Wave2D


def counted_step(model, source=None, steps=1):
    model.u = c.counted(model.u)
    if hasattr(model, "p"):
        model.p = c.counted(model.p)
    with c.counting() as n:
        for _ in range(steps):
            model.step(source=None if source is None else c.counted(source))
        return n()


class StencilCounts(unittest.TestCase):
    def test_heat(self):
        for nx, ny, src in ((4, 4, False), (7, 5, False), (6, 9, True)):
            m = Heat2D(np.ones((ny, nx)), [Face(DIRICHLET, 0.0), Face(ZERO_GRAD)] * 2, 0.1, 1.0, 0.001)
            q = np.ones((ny, nx)) if src else None
            self.assertEqual(counted_step(m, q), c.heat_step_flops(nx, ny, src))

    def test_heat_hand_count_4x4(self):
        # 16 points x (7 for the Laplacian sum + r*lap + u + ...) = 16 x 9 = 144
        self.assertEqual(c.heat_step_flops(4, 4), 144)

    def test_wave_first_and_later_steps_with_absorbing_faces(self):
        nx, ny = 8, 6
        faces = [Face(ABSORBING), Face(DIRICHLET, 0.0), Face(ABSORBING), Face(ZERO_GRAD)]
        edge = ny + nx  # west face has ny points, south face nx points
        m = Wave2D(np.random.default_rng(0).random((ny, nx)), faces, 0.1, 1.0, 0.05)
        self.assertEqual(counted_step(m), c.wave_step_flops(nx, ny, True, edge))
        self.assertEqual(counted_step(m), c.wave_step_flops(nx, ny, False, edge))
        q = np.ones((ny, nx))
        self.assertEqual(counted_step(m, q), c.wave_step_flops(nx, ny, False, edge, source=True))

    def test_counting_does_not_change_values(self):
        a = Heat2D(np.random.default_rng(1).random((5, 6)), [Face(ZERO_GRAD)] * 4, 0.1, 1.0, 0.002)
        b = Heat2D(a.interior(), [Face(ZERO_GRAD)] * 4, 0.1, 1.0, 0.002)
        counted_step(a, steps=3)
        for _ in range(3):
            b.step()
        np.testing.assert_array_equal(np.asarray(a.interior()), b.interior())


class DenseCounts(unittest.TestCase):
    def test_dense_network(self):
        rng = np.random.default_rng(2)
        for widths, samples in (([3, 5, 2], 1), ([10, 16, 16, 1], 256), ([4, 4], 7)):
            ws = [rng.random((a, b)) for a, b in zip(widths[:-1], widths[1:])]
            bs = [rng.random(b) for b in widths[1:]]
            x = c.counted(rng.random((samples, widths[0])))
            with c.counting() as n:
                c.dense_forward(x, [c.counted(w) for w in ws], [c.counted(b) for b in bs])
                got = n()
            self.assertEqual(got, c.dense_flops(widths, samples))

    def test_hand_count_small_network(self):
        # [3, 5, 2]: 2*3*5 + 5 + 5 (tanh) + 2*5*2 + 2 = 30 + 10 + 22 = 62; parameters 3*5+5 + 5*2+2 = 32
        self.assertEqual(c.dense_flops([3, 5, 2]), 62)
        self.assertEqual(c.dense_parameters([3, 5, 2]), 32)
        self.assertEqual(c.parameter_bytes(32), 256)


class LayoutCounts(unittest.TestCase):
    def test_two_ways_agree(self):
        for n, s, w, corners in ((32, 8, 1, False), (32, 16, 2, True), (24, 8, 3, False), (16, 4, 2, True)):
            lay = c.Layout(n, s, w, corners)
            for bj in range(lay.per_side):
                for bi in range(lay.per_side):
                    self.assertEqual(lay.values_received(bj, bi), lay.values_received_by_enumeration(bj, bi))

    def test_hand_counts(self):
        lay = c.Layout(128, 16, 1)
        self.assertEqual(lay.values_received(0, 0), 2 * 16)  # corner region: two neighbours
        self.assertEqual(lay.values_received(0, 3), 3 * 16)  # edge region: three
        self.assertEqual(lay.values_received(3, 3), 4 * 16)  # inner region: four
        self.assertEqual(lay.largest_region_values() * 8, 512)  # bytes at 8 bytes per value (research note example)

    def test_rejects_bad_layouts(self):
        with self.assertRaises(ValueError):
            c.Layout(30, 16)


def _read_from_others(n, s, footprint):
    """The most values any region reads from other regions in one step, by listing every point that the model
    reads at each of the region's points (offsets in `footprint`) and keeping those another region owns (#92)."""
    best = 0
    for bj in range(n // s):
        for bi in range(n // s):
            seen = set()
            for j in range(bj * s, bj * s + s):
                for i in range(bi * s, bi * s + s):
                    for dj, di in footprint:
                        jj, ii = j + dj, i + di
                        if 0 <= jj < n and 0 <= ii < n and (jj // s, ii // s) != (bj, bi):
                            seen.add((jj, ii))
            best = max(best, len(seen))
    return best


NEIGHBOURHOOD_3X3 = [(dj, di) for dj in (-1, 0, 1) for di in (-1, 0, 1)]
STENCIL_5 = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)]


class ValuesReadTests(unittest.TestCase):
    def test_counts_equal_the_points_each_model_reads(self):
        from stokes import models
        from stokes.stencils import ZERO_GRAD, Face

        n, s = 32, 8
        faces = [Face(ZERO_GRAD)] * 4
        a2 = models.SwarmA2.create(faces, width=4)
        self.assertEqual(a2.inference_columns(n, s)["largest_edge_values_received"],
                         _read_from_others(n, s, NEIGHBOURHOOD_3X3))
        a4_all_classical = models.SwarmA4(a2, "heat", 0.1, 0.002, s, np.ones((n // s, n // s), dtype=bool))
        self.assertEqual(a4_all_classical.inference_columns()["largest_edge_values_received"],
                         _read_from_others(n, s, STENCIL_5))
        a4_mixed = models.SwarmA4(a2, "heat", 0.1, 0.002, s, np.eye(n // s, dtype=bool))
        self.assertEqual(a4_mixed.inference_columns()["largest_edge_values_received"],
                         _read_from_others(n, s, NEIGHBOURHOOD_3X3))
        self.assertEqual(_read_from_others(128, 16, NEIGHBOURHOOD_3X3), 68)


if __name__ == "__main__":
    unittest.main()
