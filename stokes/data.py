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
REFINE = 2  # truth from a 2x finer reference (design record, #45)
HEAT_R = 0.2  # r = alpha dt / h^2, below the limit 1/4
WAVE_COURANT = 0.5  # nu = c dt / h, below the limit 1/sqrt(2)


def rng_for(master_seed: int, split: str, index: int, stream: int = 0) -> np.random.Generator:
    """A generator for one trajectory; splits and indices never share a seed."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([master_seed, SPLITS[split], index, stream])))


@dataclass
class Source:
    """One source, as Dyne's `field_source::Source` (dyne#320): position (x0, y0) at t = 0 moving at constant
    velocity (vx, vy) in length per unit time, strength `amp`, Gaussian width `sigma` (0 for a point source at the
    nearest grid point), frequency `freq` in cycles per unit time (0 for a constant strength), active for steps
    `on <= step < off`. Time is t = step * dt."""

    x0: float
    y0: float
    vx: float
    vy: float
    amp: float
    sigma: float
    freq: float
    on: int
    off: int

    def position(self, t: float) -> tuple[float, float]:
        return self.x0 + self.vx * t, self.y0 + self.vy * t

    def active(self, step: int) -> bool:
        return self.on <= step < self.off

    def args(self) -> list:
        """The nine arguments of Dyne's dyne_source_add, in order."""
        return [self.x0, self.y0, self.vx, self.vy, self.amp, self.sigma, self.freq, self.on, self.off]


MAX_SOURCES = 8  # Dyne's field_source::MAX_SOURCES


def _round_half_away(v: np.ndarray | float):
    """libm::round: halves are rounded away from zero (NumPy's round rounds them to even)."""
    return np.sign(v) * np.floor(np.abs(v) + 0.5)


@dataclass
class Scenario:
    kind: str  # "heat" or "wave"
    n: int  # grid points per side of the comparison grid
    steps: int
    modes: list  # initial field: (amplitude, k, l) of amplitude·cos(lπy)·cos(kπx); empty for a field at rest
    sources: list = field(default_factory=list)
    refine: int = REFINE  # the truth is computed on a grid this many times finer (design record, #45)

    def initial_on(self, n: int) -> np.ndarray:
        """The initial field on an n x n grid of the unit square (any resolution, from the same modes)."""
        g = np.arange(n) / (n - 1)
        u = np.zeros((n, n))
        for amp, k, l in self.modes:
            u += amp * np.outer(np.cos(l * math.pi * g), np.cos(k * math.pi * g))
        return u

    @property
    def initial(self) -> np.ndarray:
        return self.initial_on(self.n)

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
        """What every arm is given at a step: (x, y, strength, width) of each active source, strength including a
        wave source's oscillation."""
        t = step * self.dt
        out = []
        for src in self.sources:
            if not src.active(step):
                continue
            ft = math.sin(2.0 * math.pi * src.freq * t) if src.freq > 0.0 else 1.0
            x, y = src.position(t)
            out.append((x, y, src.amp * ft, src.sigma))
        return out

    def source_field(self, step: int) -> np.ndarray | None:
        """The source density q at every grid point, computed in the order of Dyne's `Sources::value` (sources in the
        order they were added, `q += amp * f(t) * space`). Returns None only when the scenario has no source at all;
        otherwise an array, zeros included, because Dyne adds `dt * q` whenever a source exists. NumPy's exp and sin
        are not guaranteed to give the same bits as Dyne's libm; scripts/v9.py reports how many values differ."""
        if not self.sources:
            return None
        return source_density(self.sources, self.n, self.n, self.h, self.dt, step)


def source_density(sources: list, nx: int, ny: int, h: float, dt: float, step: int) -> np.ndarray:
    """Dyne's `Sources::value` at every grid point (i, j) at (i*h, j*h), shape (ny, nx), in its order of operations."""
    t = float(step) * dt
    x = (np.arange(nx, dtype=np.float64) * h)[None, :]
    y = (np.arange(ny, dtype=np.float64) * h)[:, None]
    q = np.zeros((ny, nx))
    for src in sources:
        if not src.active(step):
            continue
        ft = np.sin(2.0 * math.pi * src.freq * t) if src.freq > 0.0 else 1.0
        xs, ys = src.x0 + src.vx * t, src.y0 + src.vy * t
        if src.sigma > 0.0:
            dx, dy = x - xs, y - ys
            space = np.exp(-(dx * dx + dy * dy) / (2.0 * src.sigma * src.sigma))
        else:
            space = np.zeros((ny, nx))
            pi_, pj = int(_round_half_away(xs / h)), int(_round_half_away(ys / h))
            if 0 <= pi_ < nx and 0 <= pj < ny:
                space[pj, pi_] = 1.0 / (h * h)
        q = q + src.amp * ft * space
    return q


def scenario(kind: str, n: int, steps: int, master_seed: int, split: str, index: int,
             max_sources: int = 4) -> Scenario:
    """Draws one scenario (working assumptions of the research note, section 6.1). With up to `max_sources`
    places and up to two intervals each, a scenario holds at most 8 Dyne sources (MAX_SOURCES)."""
    if kind not in ("heat", "wave"):
        raise ValueError("kind is 'heat' or 'wave'")
    rng = rng_for(master_seed, split, index)
    modes = []
    if kind == "heat":  # a few low Fourier modes
        for _ in range(3):
            k, l = rng.integers(0, 4, size=2)
            modes.append((float(rng.normal(0.0, 0.5)), int(k), int(l)))
    dt = HEAT_R * (1.0 / (n - 1)) ** 2 if kind == "heat" else WAVE_COURANT / (n - 1)
    duration = steps * dt
    sources = []
    for _ in range(int(rng.integers(1, max_sources + 1))):
        x0, y0 = float(rng.uniform(0.15, 0.85)), float(rng.uniform(0.15, 0.85))
        vx = vy = 0.0
        if kind == "heat" and rng.random() < 0.5:  # moving: ends inside [0.1, 0.9]^2 by construction
            x1, y1 = float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.1, 0.9))
            vx, vy = (x1 - x0) / duration, (y1 - y0) / duration
        amp = float(rng.uniform(5.0, 20.0) if kind == "heat" else rng.uniform(50.0, 200.0))
        sigma = float(rng.uniform(0.03, 0.08)) if kind == "heat" else 0.0  # waves: point sources
        freq = 0.0 if kind == "heat" else float(rng.uniform(0.01, 0.04)) / dt  # 25 to 100 steps per period
        # one or two active intervals; a second interval is a second Dyne source at the same place
        t0 = int(rng.integers(0, steps // 4 + 1))
        for _ in range(int(rng.integers(1, 3))):
            if t0 >= steps:
                break
            t1 = min(steps, t0 + int(rng.integers(steps // 8 + 1, steps // 2 + 2)))
            sources.append(Source(x0, y0, vx, vy, amp, sigma, freq, t0, t1))
            t0 = t1 + int(rng.integers(steps // 8 + 1, steps // 3 + 2))
    return Scenario(kind=kind, n=n, steps=steps, modes=modes, sources=sources)


def fine_steps_per_step(kind: str, refine: int) -> int:
    """Fine time steps per comparison step that keep r = 0.2 (heat: refine²) or Courant 0.5 (waves: refine)."""
    return refine * refine if kind == "heat" else refine


def trajectory(s: Scenario, refine: int | None = None) -> Iterator[np.ndarray]:
    """Yields the true field at comparison steps 0..steps on the comparison grid (a copy each time).

    The truth is computed with the reference stencils on a grid `refine` times finer in space (spacing h/refine,
    (n − 1)·refine + 1 points per side), with the time step that keeps r = 0.2 (heat) or Courant 0.5 (waves), the same
    faces and the same sources (their active steps scaled to fine steps), and sampled onto the comparison grid by
    injection at coincident points (design record, #45). `refine = 1` computes it on the comparison grid itself."""
    r = s.refine if refine is None else refine
    nf = (s.n - 1) * r + 1
    hf = 1.0 / (nf - 1)
    sub = fine_steps_per_step(s.kind, r)
    dtf = s.dt / sub
    fine_sources = [Source(x.x0, x.y0, x.vx, x.vy, x.amp, x.sigma, x.freq, x.on * sub, x.off * sub) for x in s.sources]
    cls = Heat2D if s.kind == "heat" else Wave2D
    m = cls(s.initial_on(nf), s.faces(), hf, 1.0, dtf)
    yield m.interior()[::r, ::r].copy()
    fstep = 0
    for _ in range(s.steps):
        for _ in range(sub):
            q = source_density(fine_sources, nf, nf, hf, dtf, fstep) if fine_sources else None
            m.step(source=q)
            fstep += 1
        yield m.interior()[::r, ::r].copy()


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
