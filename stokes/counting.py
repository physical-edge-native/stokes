"""Counting inference operations, memory and bytes exchanged, two ways (design record measures 2, 4, 5; check V3).

Operations are floating-point operations on array elements: every element produced by an element-wise NumPy ufunc
counts 1 (additions, multiplications, divisions, tanh, maximum, ...), and a matrix product (m x k) @ (k x n) counts
2·m·n·k, and a reduction (a sum over an axis) counts one per element folded in (input size − output size).
Operations on Python scalars that do not depend on the grid (for example r = alpha·dt/h² once per step) are
not counted in either way; they are a few per step whatever the grid size.

Way 1, running: `count(fn)` runs NumPy code whose arrays are wrapped in `Counted`, and adds up what each ufunc call
produced. Way 2, from shapes: the `*_flops` functions below. Tests require the two to be equal.

Written by an AI assistant (Claude Code).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

_TOTAL = [0]


class Counted(np.ndarray):
    """An ndarray whose ufunc results are counted (see the module docstring)."""

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        args = [np.asarray(x) if isinstance(x, Counted) else x for x in inputs]
        if out is not None:
            kwargs["out"] = tuple(np.asarray(o) if isinstance(o, Counted) else o for o in out)
        result = getattr(ufunc, method)(*args, **kwargs)
        if method == "__call__":
            if ufunc is np.matmul:
                a, b = np.asarray(args[0]), np.asarray(args[1])
                m = a.shape[-2] if a.ndim > 1 else 1
                k = a.shape[-1]
                n = b.shape[-1] if b.ndim > 1 else 1
                batch = int(np.prod(np.broadcast_shapes(a.shape[:-2], b.shape[:-2]))) if (a.ndim > 2 or b.ndim > 2) else 1
                _TOTAL[0] += 2 * m * n * k * batch
            else:
                _TOTAL[0] += int(np.size(result[0] if isinstance(result, tuple) else result))
        elif method == "reduce":  # e.g. a sum over an axis: one addition per element folded in
            _TOTAL[0] += int(np.size(args[0])) - int(np.size(result))
        if out is not None:
            return out[0] if len(out) == 1 else out
        if isinstance(result, np.ndarray):
            return result.view(Counted)
        return result


def counted(a) -> Counted:
    return np.asarray(a, dtype=np.float64).view(Counted)


@contextmanager
def counting():
    """Counts operations inside the block; yields a callable that returns the count so far."""
    start = _TOTAL[0]
    yield lambda: _TOTAL[0] - start


# ---------- way 2: from shapes ----------

def heat_step_flops(nx: int, ny: int, source: bool = False) -> int:
    """Reference heat step (stokes.stencils.Heat2D.step): Laplacian sum 7, r·lap 1, u + 1 = 9 per point;
    with a source, dt·q 1 and + 1 more."""
    return nx * ny * (9 + (2 if source else 0))


def wave_step_flops(nx: int, ny: int, first: bool, absorbing_edge_points: int = 0, source: bool = False) -> int:
    """Reference wave step (stokes.stencils.Wave2D.step): Laplacian sum 7, then 2 on the first step
    (half_nu2·lap, +) or 4 later (2·u, − p, nu2·lap, +); Mur's condition 3 per absorbing edge point;
    with a source, dt²·q 1 and + 1 more per point."""
    per = 7 + (2 if first else 4) + (2 if source else 0)
    return nx * ny * per + 3 * absorbing_edge_points


def dense_flops(widths: list, samples: int = 1, activation_layers: int | None = None) -> int:
    """A dense network with the given layer widths [in, h1, ..., out]: per layer 2·in·out (product) + out (bias),
    plus out for the activation on every layer but the last (unless `activation_layers` says otherwise)."""
    layers = list(zip(widths[:-1], widths[1:]))
    acts = len(layers) - 1 if activation_layers is None else activation_layers
    total = sum(2 * a * b + b for a, b in layers) + sum(b for _, b in layers[:acts])
    return total * samples


def dense_parameters(widths: list) -> int:
    return sum(a * b + b for a, b in zip(widths[:-1], widths[1:]))


def parameter_bytes(parameters: int, bytes_per_value: int = 8) -> int:
    return parameters * bytes_per_value


def dense_forward(x, weights: list, biases: list):
    """A dense network forward pass with tanh between layers (used to count way 1 and in tests)."""
    for idx, (w, b) in enumerate(zip(weights, biases)):
        x = x @ w + b
        if idx < len(weights) - 1:
            x = np.tanh(x)
    return x


# ---------- bytes exchanged between regions ----------

@dataclass(frozen=True)
class Layout:
    """A square grid of side n cut into square regions of side s, exchanging a border w points wide.
    With `corners`, diagonal neighbours also exchange their w × w corner blocks (needed when w > 1)."""

    n: int
    s: int
    w: int = 1
    corners: bool = False

    def __post_init__(self):
        if self.n % self.s or not (1 <= self.w <= self.s):
            raise ValueError("n must be a multiple of s, and 1 <= w <= s")

    @property
    def per_side(self) -> int:
        return self.n // self.s

    def values_received(self, bj: int, bi: int) -> int:
        """Way 2: values region (bj, bi) receives per step, from the number of its neighbours."""
        p = self.per_side
        sides = sum(1 for dj, di in ((0, -1), (0, 1), (-1, 0), (1, 0)) if 0 <= bj + dj < p and 0 <= bi + di < p)
        diag = sum(1 for dj in (-1, 1) for di in (-1, 1) if 0 <= bj + dj < p and 0 <= bi + di < p)
        return sides * self.s * self.w + (diag * self.w * self.w if self.corners else 0)

    def values_received_by_enumeration(self, bj: int, bi: int) -> int:
        """Way 1: label every grid point by its region, cut out the region with its border, and count the
        points that belong to another region."""
        owner = np.arange(self.per_side ** 2).reshape(self.per_side, self.per_side).repeat(self.s, 0).repeat(self.s, 1)
        j0, i0 = bj * self.s, bi * self.s
        me = owner[j0, i0]
        count = 0
        for j in range(j0 - self.w, j0 + self.s + self.w):
            for i in range(i0 - self.w, i0 + self.s + self.w):
                if not (0 <= j < self.n and 0 <= i < self.n) or owner[j, i] == me:
                    continue
                inside_j = j0 <= j < j0 + self.s
                inside_i = i0 <= i < i0 + self.s
                if inside_j or inside_i or self.corners:
                    count += 1
        return count

    def total_values(self) -> int:
        p = self.per_side
        return sum(self.values_received(j, i) for j in range(p) for i in range(p))

    def largest_region_values(self) -> int:
        p = self.per_side
        return max(self.values_received(j, i) for j in range(p) for i in range(p))
