"""Tests of stokes's reference stencils (stokes/stencils.py). Bit-for-bit agreement with Dyne is checked
separately by scripts/v9.py. Written by an AI assistant (Claude Code)."""

import math
import unittest

import numpy as np

from stokes.stencils import ABSORBING, DIRICHLET, ZERO_GRAD, Face, Heat2D, Wave2D


def sin_mode(n: int) -> np.ndarray:
    x = np.arange(n) / (n - 1)
    return np.outer(np.sin(math.pi * x), np.sin(math.pi * x))


class HeatTests(unittest.TestCase):
    def test_decay_of_the_first_mode(self):
        # Fixed zero faces: sin(pi x) sin(pi y) decays like exp(-2 pi^2 t) up to the discretisation error.
        n, steps = 33, 200
        h = 1 / (n - 1)
        dt = 0.2 * h * h
        m = Heat2D(sin_mode(n), [Face(DIRICHLET, 0.0)] * 4, h, 1.0, dt)
        for _ in range(steps):
            m.step()
        ratio = m.interior()[n // 2, n // 2] / 1.0
        self.assertAlmostEqual(ratio, math.exp(-2 * math.pi**2 * steps * dt), delta=2e-3)

    def test_source_adds_dt_times_q(self):
        m = Heat2D(np.zeros((5, 6)), [Face(ZERO_GRAD)] * 4, 0.1, 1.0, 0.002)
        m.step(source=np.full((5, 6), 3.0))
        self.assertTrue(np.all(m.interior() == 0.002 * 3.0))

    def test_no_source_is_not_a_zero_source_call(self):
        # A run without sources performs Dyne's operations only (V9); a zero source gives equal values here.
        a = Heat2D(sin_mode(9), [Face(DIRICHLET, 0.0)] * 4, 1 / 8, 1.0, 0.2 / 64)
        b = Heat2D(sin_mode(9), [Face(DIRICHLET, 0.0)] * 4, 1 / 8, 1.0, 0.2 / 64)
        a.step()
        b.step(source=np.zeros((9, 9)))
        np.testing.assert_array_equal(a.interior(), b.interior())

    def test_fixed_faces_keep_their_values_and_later_faces_win_corners(self):
        faces = [Face(DIRICHLET, 1.0), Face(DIRICHLET, 2.0), Face(DIRICHLET, 3.0), Face(DIRICHLET, 4.0)]
        m = Heat2D(np.zeros((6, 7)), faces, 0.1, 1.0, 0.002)
        m.step()
        f = m.interior()
        self.assertTrue(np.all(f[1:-1, 0] == 1.0) and np.all(f[1:-1, -1] == 2.0))
        self.assertTrue(np.all(f[0, :] == 3.0) and np.all(f[-1, :] == 4.0))

    def test_rejects_absorbing_faces_and_tiny_blocks(self):
        with self.assertRaises(ValueError):
            Heat2D(np.zeros((5, 5)), [Face(ABSORBING)] * 4, 0.1, 1.0, 0.001)
        with self.assertRaises(ValueError):
            Heat2D(np.zeros((2, 5)), [Face()] * 4, 0.1, 1.0, 0.001)

    def test_nudging_rule(self):
        m = Heat2D(np.zeros((4, 4)), [Face(ZERO_GRAD)] * 4, 0.1, 1.0, 0.001)
        d = m.observe(1, 2, 2.0, 0.25)
        self.assertEqual(d, 2.0)
        self.assertEqual(m.interior()[1, 2], 0.5)


class WaveTests(unittest.TestCase):
    def test_standing_mode_period(self):
        # Fixed zero faces: the first mode returns close to its start after one period 2 / (c sqrt 2).
        n = 33
        h = 1 / (n - 1)
        dt = 0.5 * h
        steps = round(2 / math.sqrt(2) / dt)
        m = Wave2D(sin_mode(n), [Face(DIRICHLET, 0.0)] * 4, h, 1.0, dt)
        for _ in range(steps):
            m.step()
        self.assertAlmostEqual(m.interior()[n // 2, n // 2], 1.0, delta=0.05)

    def test_absorbing_faces_let_a_pulse_leave(self):
        n = 41
        x = np.arange(n) / (n - 1)
        g = np.exp(-((x[None, :] - 0.5) ** 2 + (x[:, None] - 0.5) ** 2) / (2 * 0.05**2))
        closed = Wave2D(g, [Face(ZERO_GRAD)] * 4, 1 / 40, 1.0, 0.5 / 40)
        open_ = Wave2D(g, [Face(ABSORBING)] * 4, 1 / 40, 1.0, 0.5 / 40)
        for _ in range(300):
            closed.step()
            open_.step()
        self.assertLess(np.abs(open_.interior()).max(), 0.5 * np.abs(closed.interior()).max())

    def test_source_on_first_step(self):
        m = Wave2D(np.zeros((5, 5)), [Face(ZERO_GRAD)] * 4, 0.1, 1.0, 0.05)
        m.step(source=np.ones((5, 5)))  # half of dt^2 * q on the first step, as Dyne (dyne#320)
        self.assertTrue(np.all(m.interior() == (0.5 * (0.05 * 0.05)) * 1.0))
        self.assertTrue(np.all(m.previous() == 0.0))
        before = m.interior()
        m.step(source=np.ones((5, 5)))  # later steps: the whole dt^2 * q
        self.assertTrue(np.all(m.interior() == 2.0 * before - 0.0 + (0.05 * 0.05) * 1.0))


if __name__ == "__main__":
    unittest.main()
