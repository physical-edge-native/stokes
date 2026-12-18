"""Tests of arm A1's code (stokes/models.py, GlobalA1) and the history arm. Code checks, not results.
Written by an AI assistant (Claude Code)."""

import unittest

import numpy as np

from stokes import counting as c
from stokes import data, harness, models
from stokes.stencils import DIRICHLET, ZERO_GRAD, Face


class A1Tests(unittest.TestCase):
    def test_widths_and_parameters(self):
        self.assertEqual(models.A1_WIDTHS, (32, 64, 128, 256))
        n = 128
        a1 = models.GlobalA1.create(n, [Face(ZERO_GRAD)] * 4, width=32)
        self.assertEqual(a1.net.widths, [2 * n * n, 32, 32, n * n])
        self.assertEqual(a1.net.parameters, 2 * n * n * 32 + 32 + 32 * 32 + 32 + 32 * n * n + n * n)

    def test_inference_operations_two_ways_and_columns(self):
        n = 9
        a1 = models.GlobalA1.create(n, [Face(ZERO_GRAD)] * 4, width=16, levels=2, seed=1)
        x = c.counted(a1.inputs((np.ones((n, n)), np.zeros((n, n))), np.ones((n, n))))
        a1.net.weights = [c.counted(w) for w in a1.net.weights]
        a1.net.biases = [c.counted(b) for b in a1.net.biases]
        with c.counting() as k:
            a1.net.forward(x)
            got = k()
        cols = a1.inference_columns(sensors=4)
        self.assertEqual(got, cols["total"])
        self.assertEqual(cols["central"], cols["total"])
        self.assertEqual(cols["largest_edge"], 0)

    def test_fixed_faces_and_history_arm_on_waves(self):
        faces = [Face(DIRICHLET, 0.25)] + [Face(ZERO_GRAD)] * 3
        a1 = models.GlobalA1.create(7, faces, width=8, seed=2)
        self.assertTrue(np.all(a1.step((np.zeros((7, 7)),))[:, 0] == 0.25))
        s = data.scenario("wave", 13, 40, 2, "test", 0)
        fields, pos = list(data.trajectory(s)), data.sensors(13, 4, 2)
        w = models.GlobalA1.create(13, s.faces(), width=8, levels=2, seed=3)
        err = harness.evaluate(harness.HistoryArm(w, 2), s, fields, pos, starts=[20], horizons=(1, 4))
        self.assertEqual(sorted(err), [1, 4])

    def test_training_on_ci_heat_data_lowers_the_loss_and_is_deterministic(self):
        s = data.scenario("heat", 13, 60, 1, "train", 0)
        fields = list(data.trajectory(s))
        srcs = [s.source_field(t) for t in range(s.steps)]
        results = []
        for _ in range(2):
            a1 = models.GlobalA1.create(13, s.faces(), width=16, seed=4)
            a1.scale_out = float(np.std(np.diff(np.stack(fields), axis=0))) or 1.0
            raw = np.concatenate([models.history_inputs((f,), q) for f, q in zip(fields[:-1], srcs)])
            a1.scale_in = models.fit_scale(raw)
            x, y = models.history_pairs(fields, srcs, a1, 1)
            pred, _ = a1.net.forward(x)
            before = float(np.mean((pred - y) ** 2))
            curve = harness.train(a1.net, x, y, x, y, lr=1e-3, batch=16, epochs=60, seed=5)
            results.append((before, curve.rows))
        self.assertLess(results[0][1][-1][2], 0.5 * results[0][0])
        self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
