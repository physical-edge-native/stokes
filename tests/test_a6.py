"""Tests of arm A6 (stokes/transformer.py): gradients, operations two ways (check V10), sizes, forecasts and training.
Code checks, not results. Written by an AI assistant (Claude Code)."""

import unittest

import numpy as np

from stokes import counting as c
from stokes import data, harness, models
from stokes import transformer as tr
from stokes.stencils import ZERO_GRAD, Face


def loss_of(net, x, y):
    p, _ = net.forward(x)
    return float(np.mean((p - y) ** 2))


class TransformerTests(unittest.TestCase):
    def test_gradients_match_finite_differences(self):
        rng = np.random.default_rng(0)
        net = tr.Transformer(5, 6, 4, 8, layers=2, seed=1)
        x, y = rng.normal(size=(3, 5, 6)), rng.normal(size=(3, 5, 4))
        pred, cache = net.forward(x)
        diff = pred - y
        g = net.backward(cache, diff * (2.0 / diff.size))
        for key in net.params:
            w = net.params[key]
            idx = tuple(rng.integers(0, s) for s in w.shape)
            old = w[idx]
            w[idx] = old + 1e-6
            up = loss_of(net, x, y)
            w[idx] = old - 1e-6
            down = loss_of(net, x, y)
            w[idx] = old
            self.assertAlmostEqual(g[key][idx], (up - down) / 2e-6, delta=1e-6, msg=key)

    def test_operations_two_ways(self):
        rng = np.random.default_rng(2)
        for tokens, n_in, n_out, d, layers, batch in ((4, 6, 3, 8, 2, 2), (9, 10, 4, 4, 1, 3), (16, 8, 8, 16, 2, 1)):
            net = tr.Transformer(tokens, n_in, n_out, d, layers, seed=3)
            net.params = {k: c.counted(v) for k, v in net.params.items()}
            x = c.counted(rng.normal(size=(batch, tokens, n_in)))
            y = c.counted(rng.normal(size=(batch, tokens, n_out)))
            with c.counting() as n:
                net.forward(x)
                self.assertEqual(n(), tr.forward_flops(net, batch))
            opt = models.Adam()
            tr.train_step(net, opt, x, y)  # creates Adam's state (counted arrays)
            with c.counting() as n:
                tr.train_step(net, opt, x, y)
                self.assertEqual(n(), tr.train_step_flops(net, batch), (tokens, d, layers))

    def test_sizes(self):
        self.assertEqual(tr.A6_WIDTHS, (16, 32, 64, 128))
        a6 = tr.TokenA6.create(128, 16, [Face(ZERO_GRAD)] * 4, d=64)
        self.assertEqual(a6.net.n_tokens, 64)
        self.assertEqual(a6.net.n_in, 2 * 256)
        cols = a6.inference_columns()
        self.assertEqual(cols["central_placement"]["central"], tr.forward_flops(a6.net, 1))
        self.assertEqual(cols["token_per_device"]["values_received_per_device"], 2 * 2 * 64 * 63)
        self.assertEqual(64 * cols["token_per_device"]["largest_edge"], cols["total"])

    def test_tokens_round_trip(self):
        a6 = tr.TokenA6.create(8, 4, [Face(ZERO_GRAD)] * 4, d=4)
        u = np.arange(64.0).reshape(8, 8)
        np.testing.assert_array_equal(a6.from_tokens(a6.to_tokens(u)), u)
        np.testing.assert_array_equal(a6.to_tokens(u)[1], u[0:4, 4:8].reshape(-1))

    def test_forecasts_and_training(self):
        s = data.scenario("heat", 16, 50, 1, "train", 0)
        fields = list(data.trajectory(s))
        srcs = [s.source_field(t) for t in range(s.steps)]
        a6 = tr.TokenA6.create(16, 8, s.faces(), d=8, seed=4)
        err = harness.evaluate(harness.FieldArm(a6), s, fields, data.sensors(16, 4, 1), starts=[20], horizons=(1, 4))
        self.assertEqual(sorted(err), [1, 4])
        a6.scale_out = float(np.std(np.diff(np.stack(fields), axis=0))) or 1.0
        x, _ = a6.pairs(fields, srcs)
        a6.scale_in = models.fit_scale(x.reshape(-1, x.shape[-1]))
        x, y = a6.pairs(fields, srcs)
        before = loss_of(a6.net, x, y)
        opt = models.Adam(lr=3e-3)
        for _ in range(150):
            last = tr.train_step(a6.net, opt, x, y)
        self.assertLess(last, 0.5 * before)
        s2 = data.scenario("wave", 16, 40, 2, "test", 0)
        w = tr.TokenA6.create(16, 8, s2.faces(), d=8, levels=2, seed=5)
        err = harness.evaluate(harness.HistoryArm(w, 2), s2, list(data.trajectory(s2)), data.sensors(16, 4, 2),
                               starts=[20], horizons=(1,))
        self.assertEqual(list(err), [1])


if __name__ == "__main__":
    unittest.main()
