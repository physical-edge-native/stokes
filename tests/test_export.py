"""Tests of the .dynm export (stokes/export.py). Loading in Dyne's mlp-core is checked by scripts/dynm_check.py.
Written by an AI assistant (Claude Code)."""

import struct
import unittest

import numpy as np

from stokes import export, models


class ExportTests(unittest.TestCase):
    def test_layout_byte_for_byte(self):
        net = models.MLP([2, 3, 1], seed=0)
        net.weights = [np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), np.array([[7.0], [8.0], [9.0]])]
        net.biases = [np.array([0.1, 0.2, 0.3]), np.array([0.4])]
        b = export.to_dynm(net)
        self.assertEqual(b[:4], b"DYNM")
        self.assertEqual(struct.unpack_from("<HHIIII", b, 4), (1, 0, 2, 2, 13, 0))
        self.assertEqual(struct.unpack_from("<IIII", b, 24), (1, 2, 3, 1))  # dense 2 -> 3, tanh
        self.assertEqual(struct.unpack_from("<IIII", b, 40), (1, 3, 1, 0))  # dense 3 -> 1, no activation
        vals = np.frombuffer(b, dtype="<f8", offset=56)
        # W[out][in] row by row: rows (1, 4), (2, 5), (3, 6); then biases; then the second layer
        np.testing.assert_array_equal(vals, [1, 4, 2, 5, 3, 6, 0.1, 0.2, 0.3, 7, 8, 9, 0.4])
        self.assertEqual(len(b), 56 + 8 * 13)

    def test_round_trip(self):
        net = models.MLP([10, 39, 39, 1], seed=3)
        back = export.from_dynm(export.to_dynm(net))
        x = np.random.default_rng(0).normal(size=(5, 10))
        np.testing.assert_array_equal(back.forward(x)[0], net.forward(x)[0])
        with self.assertRaises(ValueError):
            export.from_dynm(b"NOPE" + bytes(20))


if __name__ == "__main__":
    unittest.main()
