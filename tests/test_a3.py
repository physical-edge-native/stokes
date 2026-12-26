"""Tests of arm A3's code (stokes/models.py, SwarmA3). Code checks, not results. Written by an AI assistant (Claude Code)."""

import copy
import unittest

import numpy as np

from stokes import counting as c
from stokes import data, harness, models
from stokes.stencils import ZERO_GRAD, Face


def small_a3(levels=1, seed=0):
    return models.SwarmA3.create(8, 4, [Face(ZERO_GRAD)] * 4, global_limit=200, levels=levels, seed=seed,
                                 local_width=5, global_width=6)


def samples_for(a3, rng, batch=2):
    out = []
    for _ in range(batch):
        hist = tuple(rng.normal(size=(8, 8)) for _ in range(a3.levels))
        q = rng.normal(size=(8, 8))
        base = a3._a2().inputs(hist, q) / a3.scale_in[:-1]
        out.append((base, a3.global_inputs(hist, q), rng.normal(size=(64, 1))))
    return out


class A3Tests(unittest.TestCase):
    def test_sizes_and_global_rule(self):
        a3 = models.SwarmA3.create(128, 16, [Face(ZERO_GRAD)] * 4, global_limit=10_000)
        self.assertEqual(a3.regions, 64)
        self.assertEqual(a3.local.widths[0], 11)
        self.assertLessEqual(a3.local.parameters, models.MLP_CORE_REDUCED_PARAMS)
        self.assertLessEqual(a3.glob.parameters, 10_000)
        g = a3.glob.widths[1]
        self.assertGreater(models.two_layer_params(128, g + 1, 64), 10_000)
        with self.assertRaises(ValueError):
            models.widest_global(128, 64, 100)

    def test_joint_gradient_against_finite_differences(self):
        rng = np.random.default_rng(1)
        a3 = small_a3(seed=2)
        samples = samples_for(a3, rng)

        def loss(m):
            opt_l, opt_g = models.Adam(lr=0.0), models.Adam(lr=0.0)
            return models.a3_train_step(m, opt_l, opt_g, samples)

        # analytic gradient of one global weight, recovered from one Adam step with a known learning rate is
        # awkward; instead compare the loss change for a small move along the analytic gradient direction
        base = loss(copy.deepcopy(a3))
        idx = (3, 2)
        eps = 1e-6
        up, down = copy.deepcopy(a3), copy.deepcopy(a3)
        up.glob.weights[0][idx] += eps
        down.glob.weights[0][idx] -= eps
        numeric = (loss(up) - loss(down)) / (2 * eps)
        # analytic: run the pieces of a3_train_step by hand
        gx = np.concatenate([g for _, g, _ in samples])
        cc, gacts = a3.glob.forward(gx)
        x = np.concatenate([np.concatenate([b, a3.broadcast(cc[i])[:, None]], axis=1) for i, (b, _, _) in
                            enumerate(samples)])
        y = np.concatenate([t for _, _, t in samples])
        pred, lacts = a3.local.forward(x)
        diff = pred - y
        _, _, dx = a3.local.backward(lacts, diff * (2.0 / diff.size), input_grad=True)
        dc = dx[:, -1].reshape(2, 2, 4, 2, 4).sum(axis=(2, 4)).reshape(2, -1)
        ggw, _ = a3.glob.backward(gacts, dc)
        self.assertAlmostEqual(ggw[0][idx], numeric, delta=1e-6)
        self.assertGreater(base, 0.0)

    def test_training_operations_two_ways(self):
        rng = np.random.default_rng(3)
        for levels in (1, 2):
            a3 = small_a3(levels=levels, seed=4)
            samples = samples_for(a3, rng, batch=3)
            for net in (a3.local, a3.glob):
                net.weights = [c.counted(w) for w in net.weights]
                net.biases = [c.counted(b) for b in net.biases]
            counted = [(c.counted(b), c.counted(g), c.counted(t)) for b, g, t in samples]
            opt_l, opt_g = models.Adam(), models.Adam()
            models.a3_train_step(a3, opt_l, opt_g, counted)  # creates Adam's state (counted arrays)
            with c.counting() as n:
                models.a3_train_step(a3, opt_l, opt_g, counted)
                got = n()
            self.assertEqual(got, models.a3_train_step_flops(a3, 3), levels)

    def test_columns_and_values(self):
        a3 = models.SwarmA3.create(128, 16, [Face(ZERO_GRAD)] * 4, global_limit=10_000)
        cols = a3.inference_columns()
        self.assertEqual(cols["central"], c.dense_flops(a3.glob.widths))
        self.assertEqual(cols["largest_edge"], 256 * c.dense_flops(a3.local.widths))
        self.assertEqual(cols["largest_edge_values_received"], 4 * 16 + 4 + 1)  # sides, corners, correction (#92)
        self.assertEqual(cols["values_to_central"], 64)
        self.assertEqual(cols["values_from_central"], 64)

    def test_forecasts_through_evaluate_and_training_lowers_the_loss(self):
        s = data.scenario("heat", 16, 50, 1, "train", 0)
        fields = list(data.trajectory(s))
        srcs = [s.source_field(t) for t in range(s.steps)]
        a3 = models.SwarmA3.create(16, 8, s.faces(), global_limit=500, seed=5, local_width=6)
        err = harness.evaluate(harness.FieldArm(a3), s, fields, data.sensors(16, 4, 1), starts=[20], horizons=(1, 4))
        self.assertEqual(sorted(err), [1, 4])
        a3.scale_out = float(np.std(np.diff(np.stack(fields), axis=0))) or 1.0
        raw = np.concatenate([a3._a2().inputs((f,), q) for f, q in zip(fields[:-1], srcs)])
        sc = models.fit_scale(raw)
        a3.scale_in = np.concatenate([sc, [1.0]])
        samples = [(a3._a2().inputs((fields[t],), srcs[t]) / sc, a3.global_inputs((fields[t],), srcs[t]),
                    ((fields[t + 1] - fields[t]).reshape(-1, 1)) / a3.scale_out) for t in range(0, 48, 4)]
        opt_l, opt_g = models.Adam(lr=1e-2), models.Adam(lr=1e-2)
        first = models.a3_train_step(a3, opt_l, opt_g, samples)
        for _ in range(100):
            last = models.a3_train_step(a3, opt_l, opt_g, samples)
        self.assertLess(last, 0.5 * first)
        s2 = data.scenario("wave", 16, 40, 2, "test", 0)
        w = models.SwarmA3.create(16, 8, s2.faces(), global_limit=500, levels=2, seed=6, local_width=4)
        err = harness.evaluate(harness.HistoryArm(w, 2), s2, list(data.trajectory(s2)), data.sensors(16, 4, 2),
                               starts=[20], horizons=(1,))
        self.assertEqual(list(err), [1])


if __name__ == "__main__":
    unittest.main()


class ChunkTests(unittest.TestCase):
    def test_chunked_step_matches_the_step_in_one_piece(self):
        """Tolerance 1e-12 relative: chunks change only the order of floating-point sums of the gradients."""
        rng = np.random.default_rng(7)
        for levels in (1, 2):
            a3 = small_a3(levels=levels, seed=8)
            samples = samples_for(a3, rng, batch=5)
            one, many = copy.deepcopy(a3), copy.deepcopy(a3)
            l1 = models.a3_train_step(one, models.Adam(lr=1e-2), models.Adam(lr=1e-2), samples)
            l2 = models.a3_train_step(many, models.Adam(lr=1e-2), models.Adam(lr=1e-2), samples, chunk=2)
            self.assertAlmostEqual(l1, l2, delta=1e-12 * abs(l1))
            for u, v in zip(one.local.weights + one.glob.weights, many.local.weights + many.glob.weights):
                np.testing.assert_allclose(u, v, rtol=1e-12, atol=1e-15)
            self.assertAlmostEqual(models.a3_loss(one, samples, chunk=2), models.a3_loss(one, samples, chunk=5),
                                   delta=1e-12)
