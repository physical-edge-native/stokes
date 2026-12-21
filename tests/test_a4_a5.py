"""Tests of the classical arms A4 and A5 (stokes/models.py). Code checks, not results.
Written by an AI assistant (Claude Code)."""

import unittest

import numpy as np

from stokes import counting as c
from stokes import data, harness, models
from stokes.stencils import Heat2D


class ClassicalStepTests(unittest.TestCase):
    def test_classical_step_matches_the_stencil_and_counts(self):
        s = data.scenario("heat", 17, 30, 1, "test", 0)
        u = np.random.default_rng(0).random((17, 17))
        q = s.source_field(3)
        m = Heat2D(u, s.faces(), s.h, 1.0, s.dt)
        m.step(source=q)
        np.testing.assert_array_equal(models.classical_step("heat", s.faces(), s.h, s.dt, (u,), q), m.interior())
        self.assertEqual(models.HEAT_POINT_FLOPS * 17 * 17, c.heat_step_flops(17, 17))
        self.assertEqual(models.WAVE_POINT_FLOPS * 17 * 17, c.wave_step_flops(17, 17, first=False))


class A4Tests(unittest.TestCase):
    def test_rule_a_masks(self):
        src = data.Source(0.1, 0.1, 0.0, 0.0, 1.0, 0.05, 0.0, 0, 10)  # stays in the corner region
        mask = models.region_mask_from_sources(16, 4, [src], 0.01, 10)
        self.assertFalse(mask[0, 0])
        self.assertEqual(int(mask.sum()), 15)
        moving = data.Source(0.1, 0.1, 80.0, 0.0, 1.0, 0.05, 0.0, 0, 10)  # crosses along the bottom row
        mask = models.region_mask_from_sources(16, 4, [moving], 0.001, 10)
        self.assertTrue(np.all(~mask[0, :]) and np.all(mask[1:, :]))

    def test_rule_b_masks(self):
        prev = np.zeros((8, 8))
        cur = np.zeros((8, 8))
        cur[:4, :4] = 1.0
        mask = models.region_mask_from_change(prev, cur, 4, threshold=0.5)
        np.testing.assert_array_equal(mask, [[False, True], [True, True]])

    def test_rule_b_threshold_from_training_data(self):
        a = [np.zeros((4, 4)), np.full((4, 4), 2.0), np.full((4, 4), 2.0)]  # mean |change| per step: (2 + 0) / 2 = 1
        b = [np.zeros((4, 4)), np.full((4, 4), 4.0)]  # 4
        self.assertAlmostEqual(models.rule_b_threshold([a, b]), 0.01 * (2 + 0 + 4) / 3)
        self.assertEqual(models.RULE_B_FRACTION, 0.01)
        with self.assertRaises(ValueError):
            models.rule_b_threshold([[np.zeros((2, 2))]])

    def test_a4_is_classical_in_masked_regions_and_a2_elsewhere(self):
        s = data.scenario("heat", 16, 30, 2, "test", 1)
        a2 = models.SwarmA2.create(s.faces(), seed=3, width=5)
        mask = np.array([[True, False], [False, True]])
        a4 = models.SwarmA4(a2, "heat", s.h, s.dt, 8, mask)
        u = np.random.default_rng(1).random((16, 16))
        q = s.source_field(5)
        out = a4.step(u, q)
        cl = models.classical_step("heat", s.faces(), s.h, s.dt, (u,), q)
        le = a2.step(u, q)
        np.testing.assert_array_equal(out[:8, :8], cl[:8, :8])
        np.testing.assert_array_equal(out[:8, 8:], le[:8, 8:])
        cols = a4.inference_columns()
        self.assertEqual(cols["classical_share"], 0.5)
        self.assertEqual(cols["total"], 64 * (2 * 9 + 2 * c.dense_flops(a2.net.widths)))
        self.assertEqual(cols["central"], 0)

    def test_a4_waves_through_evaluate(self):
        s = data.scenario("wave", 16, 40, 2, "test", 0)
        a2 = models.SwarmA2.create(s.faces(), seed=1, width=4, levels=2)
        a4 = models.SwarmA4(a2, "wave", s.h, s.dt, 8, np.array([[True, True], [False, True]]))
        err = harness.evaluate(harness.HistoryArm(a4, 2), s, list(data.trajectory(s)), data.sensors(16, 4, 2),
                               starts=[20], horizons=(1, 4))
        self.assertEqual(sorted(err), [1, 4])


class A5Tests(unittest.TestCase):
    def test_correction_target_is_zero_on_own_grid_and_not_on_finer_truth(self):
        s = data.scenario("heat", 17, 30, 1, "train", 0)
        srcs = [s.source_field(t) for t in range(s.steps)]
        a5 = models.ClassicalA5.create("heat", s.faces(), s.h, s.dt, seed=1, width=4)
        _, y_own = a5.pairs(list(data.trajectory(s, refine=1)), srcs)
        _, y_fine = a5.pairs(list(data.trajectory(s)), srcs)
        self.assertEqual(float(np.abs(y_own).max()), 0.0)
        self.assertGreater(float(np.abs(y_fine).max()), 1e-8)

    def test_size_columns_and_waves(self):
        a5 = models.ClassicalA5.create("wave", [], 0.1, 0.05)
        self.assertEqual(a5.net.widths[0], 20)
        self.assertLessEqual(a5.net.parameters, models.MLP_CORE_REDUCED_PARAMS)
        cols = a5.inference_columns(128, 16)
        self.assertEqual(cols["largest_edge"], 256 * (11 + c.dense_flops(a5.net.widths) + 1))
        s = data.scenario("wave", 16, 40, 2, "test", 0)
        w = models.ClassicalA5.create("wave", s.faces(), s.h, s.dt, seed=2, width=4)
        err = harness.evaluate(harness.HistoryArm(w, 2), s, list(data.trajectory(s)), data.sensors(16, 4, 2),
                               starts=[20], horizons=(1, 4))
        self.assertEqual(sorted(err), [1, 4])

    def test_training_lowers_the_loss(self):
        s = data.scenario("heat", 17, 60, 1, "train", 0)
        fields = list(data.trajectory(s))
        srcs = [s.source_field(t) for t in range(s.steps)]
        a5 = models.ClassicalA5.create("heat", s.faces(), s.h, s.dt, seed=3, width=8)
        _, y = a5.pairs(fields, srcs)
        a5.scale_out = float(np.std(y)) or 1.0
        x, y = a5.pairs(fields, srcs)
        a5.scale_in = models.fit_scale(x)
        x, y = a5.pairs(fields, srcs)
        pred, _ = a5.net.forward(x)
        before = float(np.mean((pred - y) ** 2))
        curve = harness.train(a5.net, x, y, x, y, lr=3e-3, batch=256, epochs=40, seed=4)
        self.assertLess(curve.rows[-1][2], 0.5 * before)


if __name__ == "__main__":
    unittest.main()
