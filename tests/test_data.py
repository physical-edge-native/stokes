"""Tests of the seeded data generation (stokes/data.py). Written by an AI assistant (Claude Code)."""

import unittest

import numpy as np

from stokes import data


def run(s):
    return np.stack(list(data.trajectory(s)))


class DataTests(unittest.TestCase):
    def test_same_seed_same_bits(self):
        for kind in ("heat", "wave"):
            a = run(data.scenario(kind, 33, 60, 7, "train", 3))
            b = run(data.scenario(kind, 33, 60, 7, "train", 3))
            self.assertTrue(np.array_equal(a.view(np.uint64), b.view(np.uint64)), kind)

    def test_splits_and_indices_differ(self):
        s = [data.scenario("heat", 17, 40, 7, sp, i) for sp in data.SPLITS for i in range(3)]
        keys = {(round(x.sources[0].x0, 12), round(x.sources[0].amp, 12)) for x in s}
        self.assertEqual(len(keys), len(s))

    def test_sources_are_given_and_drive_the_field(self):
        s = data.scenario("wave", 33, 80, 1, "test", 0)
        fields = run(s)
        active = [t for t in range(s.steps) if s.source_params(t)]
        self.assertTrue(active, "at least one source is active")
        self.assertGreater(np.abs(fields[-1]).max(), 0.0)  # waves start at rest, so only sources move them
        for t in active[:5]:
            q = s.source_field(t)
            self.assertEqual(q.shape, (33, 33))
        quiet = [t for t in range(s.steps) if not s.source_params(t)]
        for t in quiet[:5]:  # Dyne adds dt*q with q = 0 whenever a source exists, so stokes passes zeros too
            self.assertTrue(np.all(s.source_field(t) == 0.0))

    def test_moving_sources_stay_in_the_square_and_fit_dyne(self):
        for i in range(20):
            s = data.scenario("heat", 17, 200, 5, "train", i)
            self.assertLessEqual(len(s.sources), data.MAX_SOURCES)
            for src in s.sources:
                self.assertTrue(0 <= src.on < src.off <= s.steps)
                for step in (0, 50, 200):
                    x, y = src.position(step * s.dt)
                    self.assertTrue(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0)

    def test_point_source_rounds_half_away_from_zero(self):
        # x0 / h = 2.5 exactly: libm::round gives 3 (NumPy's round would give 2)
        src = data.Source(0.25, 0.25, 0.0, 0.0, 1.0, 0.0, 0.0, 0, 10)
        q = data.source_density([src], 5, 5, 0.1, 0.01, 0)
        self.assertEqual(q[3, 3], 1.0 / (0.1 * 0.1))
        self.assertEqual(np.count_nonzero(q), 1)

    def test_fields_stay_finite_and_bounded(self):
        for kind in ("heat", "wave"):
            f = run(data.scenario(kind, 33, 200, 11, "validation", 2))
            self.assertTrue(np.isfinite(f).all(), kind)
            self.assertLess(np.abs(f).max(), 1e3, kind)

    def test_at_least_one_sensor_per_region(self):
        n, spacing, region = 128, 16, 16
        pos = data.sensors(n, spacing, 3)
        regions = {(j // region, i // region) for j, i in pos}
        self.assertEqual(len(regions), (n // region) ** 2)
        np.testing.assert_array_equal(pos, data.sensors(n, spacing, 3))

    def test_readings_and_noise(self):
        u = np.arange(16.0).reshape(4, 4)
        pos = np.array([[1, 2], [3, 0]])
        np.testing.assert_array_equal(data.readings(u, pos, 0.0, None), [6.0, 12.0])
        noisy = data.readings(u, pos, 0.1, data.rng_for(1, "test", 0, stream=1))
        self.assertFalse(np.array_equal(noisy, [6.0, 12.0]))


if __name__ == "__main__":
    unittest.main()
