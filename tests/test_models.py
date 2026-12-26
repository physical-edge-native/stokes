"""Tests of arm A2's code (stokes/models.py): gradients, counting two ways, the size rule, and that training runs.
These check the code; they are not results of the comparison. Written by an AI assistant (Claude Code)."""

import unittest

import numpy as np

from stokes import counting as c
from stokes import data, models
from stokes.stencils import DIRICHLET, ZERO_GRAD, Face


class NetworkTests(unittest.TestCase):
    def test_gradients_match_finite_differences(self):
        rng = np.random.default_rng(0)
        net = models.MLP([4, 6, 5, 2], seed=1)
        x, y = rng.normal(size=(7, 4)), rng.normal(size=(7, 2))

        def loss():
            p, _ = net.forward(x)
            return float(np.mean((p - y) ** 2))

        pred, acts = net.forward(x)
        diff = pred - y
        gw, gb = net.backward(acts, diff * (2.0 / diff.size))
        for k, (w, g) in enumerate(zip(net.weights + net.biases, gw + gb)):
            idx = tuple(rng.integers(0, s) for s in w.shape)
            old = w[idx]
            w[idx] = old + 1e-6
            up = loss()
            w[idx] = old - 1e-6
            down = loss()
            w[idx] = old
            self.assertAlmostEqual(g[idx], (up - down) / 2e-6, delta=1e-6, msg=f"parameter array {k}")

    def test_training_operations_two_ways(self):
        rng = np.random.default_rng(2)
        for widths, batch in (([10, 39, 39, 1], 64), ([3, 5, 2], 1), ([4, 8, 8, 8, 3], 17)):
            net = models.MLP(widths, seed=3)
            net.weights = [c.counted(w) for w in net.weights]
            net.biases = [c.counted(b) for b in net.biases]
            opt = models.Adam()
            x, y = c.counted(rng.normal(size=(batch, widths[0]))), c.counted(rng.normal(size=(batch, widths[-1])))
            models.train_step(net, opt, x, y)  # first step creates Adam's state
            with c.counting() as n:
                models.train_step(net, opt, x, y)
                got = n()
            self.assertEqual(got, models.train_step_flops(widths, batch), widths)

    def test_inference_operations_two_ways(self):
        net = models.MLP([10, 39, 39, 1])
        x = c.counted(np.ones((25, 10)))
        with c.counting() as n:
            net.forward(x)
            self.assertEqual(n(), c.dense_flops([10, 39, 39, 1], 25))

    def test_width_rule(self):
        w = models.widest_fitting(models.A2_INPUTS)
        self.assertEqual(w, 39)
        self.assertLessEqual(models.two_layer_params(10, w), models.MLP_CORE_REDUCED_PARAMS)
        self.assertGreater(models.two_layer_params(10, w + 1), models.MLP_CORE_REDUCED_PARAMS)
        self.assertEqual(models.MLP([10, w, w, 1]).parameters, models.two_layer_params(10, w))


class SwarmA2Tests(unittest.TestCase):
    def test_patches_layout(self):
        u = np.arange(12.0).reshape(3, 4)
        a2 = models.SwarmA2.create([Face(ZERO_GRAD)] * 4)
        x = models.patches(a2._pad(u), np.full((3, 4), 7.0))
        self.assertEqual(x.shape, (12, 10))
        np.testing.assert_array_equal(x[5, :9], u[0:3, 0:3].reshape(-1))  # inner point (1, 1)
        self.assertTrue(np.all(x[:, 9] == 7.0))

    def test_inference_columns(self):
        a2 = models.SwarmA2.create([Face(ZERO_GRAD)] * 4)
        cols = a2.inference_columns(128, 16)
        per_point = c.dense_flops([10, 39, 39, 1])
        self.assertEqual(cols["central"], 0)
        self.assertEqual(cols["total"], 128 * 128 * per_point)
        self.assertEqual(cols["largest_edge"], 16 * 16 * per_point)
        self.assertEqual(cols["largest_edge_values_received"], 4 * 16 + 4)  # sides and the 4 diagonal points (#92)
        self.assertLessEqual(cols["parameters_per_device"], 2048)

    def test_fixed_faces_are_kept(self):
        faces = [Face(DIRICHLET, 0.5)] + [Face(ZERO_GRAD)] * 3
        a2 = models.SwarmA2.create(faces, seed=4, width=4)
        u = a2.step(np.zeros((5, 6)))
        self.assertTrue(np.all(u[:, 0] == 0.5))

    def test_training_on_ci_heat_data_lowers_the_loss_and_is_deterministic(self):
        s = data.scenario("heat", 17, 60, 1, "train", 0)
        fields = list(data.trajectory(s))
        srcs = [s.source_field(t) for t in range(s.steps)]
        losses = []
        for _ in range(2):
            a2 = models.SwarmA2.create(s.faces(), seed=5, width=8)
            a2.scale_out = float(np.std(np.diff(np.stack(fields), axis=0))) or 1.0
            raw = np.concatenate([a2.inputs(f, q) for f, q in zip(fields[:-1], srcs)])
            a2.scale_in = models.fit_scale(raw)
            x, y = models.one_step_pairs(fields, srcs, a2)
            opt = models.Adam(lr=1e-2)
            first = models.train_step(a2.net, opt, x, y)
            for _ in range(200):
                last = models.train_step(a2.net, opt, x, y)
            losses.append((first, last))
        self.assertLess(losses[0][1], 0.5 * losses[0][0])
        self.assertEqual(losses[0], losses[1])


if __name__ == "__main__":
    unittest.main()


class SwarmA2WaveTests(unittest.TestCase):
    def test_two_levels_inputs_and_width(self):
        self.assertEqual(models.SwarmA2.n_inputs(2), 19)
        w = models.widest_fitting(19)
        self.assertLessEqual(models.two_layer_params(19, w), models.MLP_CORE_REDUCED_PARAMS)
        self.assertGreater(models.two_layer_params(19, w + 1), models.MLP_CORE_REDUCED_PARAMS)
        a2 = models.SwarmA2.create([Face(ZERO_GRAD)] * 4, levels=2)
        self.assertEqual(a2.net.widths, [19, w, w, 1])
        cur, prev = np.arange(12.0).reshape(3, 4), -np.arange(12.0).reshape(3, 4)
        x = a2.inputs((cur, prev), np.full((3, 4), 7.0))
        self.assertEqual(x.shape, (12, 19))
        np.testing.assert_array_equal(x[5, :9], cur[0:3, 0:3].reshape(-1))
        np.testing.assert_array_equal(x[5, 9:18], prev[0:3, 0:3].reshape(-1))
        self.assertTrue(np.all(x[:, 18] == 7.0))
        with self.assertRaises(ValueError):
            a2.inputs(cur, None)

    def test_one_level_unchanged(self):
        a2 = models.SwarmA2.create([Face(ZERO_GRAD)] * 4, seed=3, width=5)
        u = np.random.default_rng(0).random((4, 5))
        np.testing.assert_array_equal(a2.step(u), a2.step((u,)))

    def test_wave_forecast_through_evaluate(self):
        from stokes import harness
        s = data.scenario("wave", 13, 40, 2, "test", 0)
        fields, pos = list(data.trajectory(s)), data.sensors(13, 4, 2)
        a2 = models.SwarmA2.create(s.faces(), seed=1, width=6, levels=2)
        err = harness.evaluate(harness.HistoryArm(a2, 2), s, fields, pos, starts=[20], horizons=(1, 4))
        self.assertEqual(sorted(err), [1, 4])
        self.assertEqual(a2.inference_columns(128, 16)["largest_edge_values_received"], 68)
