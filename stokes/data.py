"""Seeded data for the first comparison: heat and waves with given sources, and sparse sensors.

A trajectory is defined by its split, its index and the master seed: from these, `scenario()` draws the initial
field and the sources, and `trajectory()` regenerates the fields with the reference stencils (stokes/stencils.py)
step by step. Fields are not stored: at the working-assumption sizes (1000 trajectories x 2000 steps x 128^2
values) they would take about 262 GB, while regenerating one 128^2 trajectory of 2000 steps takes about one
second on a CPU (measured 2026-12-12: heat 0.6 s, waves 1.0 s, one core).

Sources are given to every arm (maintainer's decision, stokes issue #2): `Scenario.source_params(step)` and
`source_field()` are inputs, not something to infer. Proposed values (research note section 6.1, design record
section 5) are working assumptions until the design record is merged.

Written by an AI assistant (Claude Code).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from stokes.stencils import ABSORBING, DIRICHLET, ZERO_GRAD, Face, Heat2D, Wave2D

SPLITS = {"train": 0, "validation": 1, "test": 2}
HEAT_R = 0.2  # r = alpha dt / h^2, below the limit 1/4
WAVE_COURANT = 0.5  # nu = c dt / h, below the limit 1/sqrt(2)


def rng_for(master_seed: int, split: str, index: int, stream: int = 0) -> np.random.Generator:
    """A generator for one trajectory; splits and indices never share a seed."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([master_seed, SPLITS[split], index, stream])))


@dataclass
class Source:
    x0: float  # position at step 0 (unit square)
    y0: float
    vx: float  # velocity in units per step (0 for fixed sources)
    vy: float
    strength: float
    width: float  # Gaussian width (heat) in units of length
    frequency: float  # oscillations per step (waves; 0 for heat)
    on: list  # list of (start_step, end_step) intervals, end exclusive

    def position(self, step: int) -> tuple[float, float]:
        """Position at a step, reflected at the walls of the unit square."""
        return _reflect(self.x0 + self.vx * step), _reflect(self.y0 + self.vy * step)

    def active(self, step: int) -> bool:
        return any(a <= step < b for a, b in self.on)


def _reflect(v: float) -> float:
    v = v % 2.0
    return 2.0 - v if v > 1.0 else v


@dataclass
class Scenario:
    kind: str  # "heat" or "wave"
    n: int  # grid points per side
    steps: int
    initial: np.ndarray
    sources: list = field(default_factory=list)

    @property
    def h(self) -> float:
        return 1.0 / (self.n - 1)

    @property
    def dt(self) -> float:
        return HEAT_R * self.h * self.h if self.kind == "heat" else WAVE_COURANT * self.h

    def faces(self) -> list:
        if self.kind == "heat":  # fixed temperature 0 on the west face, insulated elsewhere
            return [Face(DIRICHLET, 0.0), Face(ZERO_GRAD), Face(ZERO_GRAD), Face(ZERO_GRAD)]
        return [Face(ABSORBING)] * 4

    def source_params(self, step: int) -> list:
        """What every arm is given at a step: (x, y, strength) of each active source; strength already
        includes a wave source's oscillation."""
        out = []
        for s in self.sources:
            if not s.active(step):
                continue
            x, y = s.position(step)
            a = s.strength
            if self.kind == "wave":
                a = a * math.sin(2.0 * math.pi * s.frequency * step)
            out.append((x, y, a, s.width))
        return out

    def source_field(self, step: int) -> np.ndarray | None:
        params = self.source_params(step)
        if not params:
            return None
        g = np.arange(self.n) * self.h
        q = np.zeros((self.n, self.n))
        for x, y, a, w in params:
            q += a * np.exp(-((g[None, :] - x) ** 2 + (g[:, None] - y) ** 2) / (2.0 * w * w))
        return q


def scenario(kind: str, n: int, steps: int, master_seed: int, split: str, index: int,
             max_sources: int = 4) -> Scenario:
    """Draws one scenario (working assumptions of the research note, section 6.1)."""
    if kind not in ("heat", "wave"):
        raise ValueError("kind is 'heat' or 'wave'")
    rng = rng_for(master_seed, split, index)
    g = np.arange(n) / (n - 1)
    if kind == "heat":  # a few low Fourier modes
        initial = np.zeros((n, n))
        for _ in range(3):
            k, l = rng.integers(0, 4, size=2)
            initial += rng.normal(0.0, 0.5) * np.outer(np.cos(l * math.pi * g), np.cos(k * math.pi * g))
    else:  # at rest
        initial = np.zeros((n, n))
    sources = []
    for _ in range(int(rng.integers(1, max_sources + 1))):
        moving = kind == "heat" and rng.random() < 0.5
        speed = rng.uniform(0.2, 1.0) / steps if moving else 0.0  # crosses at most the square once
        angle = rng.uniform(0.0, 2.0 * math.pi)
        on, t = [], int(rng.integers(0, steps // 4 + 1))
        while t < steps:
            length = int(rng.integers(steps // 8 + 1, steps // 2 + 2))
            on.append((t, min(steps, t + length)))
            t += length + int(rng.integers(steps // 8 + 1, steps // 3 + 2))
        sources.append(Source(
            x0=float(rng.uniform(0.15, 0.85)), y0=float(rng.uniform(0.15, 0.85)),
            vx=speed * math.cos(angle), vy=speed * math.sin(angle),
            strength=float(rng.uniform(5.0, 20.0) if kind == "heat" else rng.uniform(50.0, 200.0)),
            width=float(rng.uniform(0.03, 0.08) if kind == "heat" else 1.5 / (n - 1)),
            frequency=0.0 if kind == "heat" else float(rng.uniform(0.01, 0.04)),
            on=on,
        ))
    return Scenario(kind=kind, n=n, steps=steps, initial=initial, sources=sources)


def trajectory(s: Scenario) -> Iterator[np.ndarray]:
    """Yields the field at steps 0..steps (a copy each time), generated with the reference stencils."""
    if s.kind == "heat":
        m = Heat2D(s.initial, s.faces(), s.h, 1.0, s.dt)
    else:
        m = Wave2D(s.initial, s.faces(), s.h, 1.0, s.dt)
    yield m.interior()
    for step in range(s.steps):
        m.step(source=s.source_field(step))
        yield m.interior()


def sensors(n: int, spacing: int, master_seed: int) -> np.ndarray:
    """Sensor positions (j, i): one per spacing x spacing cell of a lattice, each moved by a random offset of
    at most a quarter of the spacing. The same for every arm and every trajectory of a run."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([master_seed, 99])))
    half, jit = spacing // 2, max(spacing // 4, 0)
    out = []
    for j0 in range(0, n - spacing + 1, spacing):
        for i0 in range(0, n - spacing + 1, spacing):
            dj, di = (rng.integers(-jit, jit + 1, size=2) if jit else (0, 0))
            out.append((min(n - 1, max(0, j0 + half + int(dj))), min(n - 1, max(0, i0 + half + int(di)))))
    return np.array(out, dtype=np.int64)


def readings(u: np.ndarray, positions: np.ndarray, noise: float, rng: np.random.Generator | None) -> np.ndarray:
    """Sensor readings of a field; `noise` is the standard deviation (0 for none)."""
    r = u[positions[:, 0], positions[:, 1]].copy()
    if noise > 0.0:
        r += rng.normal(0.0, noise, size=r.shape)
    return r
