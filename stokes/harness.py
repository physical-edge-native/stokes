"""Training and evaluation harness shared by every arm of the first comparison.

Follows the design record (docs/design/2026-12-11-first-comparison.md, fixed on 2026-12-14) and gal's shared
definitions: assimilation toward the same sensors for every arm, forecasts at the fixed horizons with given sources,
the variation-normalised numerical error and the horizon where it first exceeds ε, learning curves against epochs and
counted operations read at stated points, the same hyperparameter trials for every learned arm, results as median and
range over seeds, and the rule for "differ".

An arm keeps its own state, steps it with the given source, exposes the predicted field and is nudged toward the
sensors (`Arm`); how it is split over regions is the arm's own business and shows only in its counts. Written by an AI assistant (Claude Code).
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from stokes import data, models
from stokes.stencils import Heat2D, Wave2D

HORIZONS = (1, 4, 16, 64, 256)  # fixed (design record, measure 1)
EPSILON = 0.05  # fixed
MIN_SEEDS = 5  # gal: at least 5 seeds to claim a difference
EPOCH_LIMIT = 200  # fixed training limit
TRIALS = list(itertools.product((1e-3, 3e-3, 1e-2, 3e-2), (256, 1024)))  # 8 trials: (learning rate, batch size)
NUDGE_GAMMA = 0.5  # the same for every arm (Dyne's nudging rule)


class Arm(Protocol):
    """An arm keeps its own state (for example two time levels for waves) and exposes the field it predicts."""

    def start(self, u: np.ndarray): ...
    def step(self, state, q: np.ndarray | None): ...
    def field(self, state) -> np.ndarray: ...
    def nudge(self, state, positions: np.ndarray, readings: np.ndarray, gamma: float): ...


@dataclass
class ReferenceArm:
    """The finite-difference reference as an arm (stokes's copy of Dyne's stencils): R in the design record, and the
    classical part of A4 and A5. Its state is the stencil object itself (two time levels for waves). Nudging changes
    the current field only."""

    scenario: data.Scenario

    def start(self, u: np.ndarray):
        s = self.scenario
        cls = Heat2D if s.kind == "heat" else Wave2D
        return cls(u, s.faces(), s.h, 1.0, s.dt)

    def step(self, state, q):
        state.step(source=q)
        return state

    def field(self, state) -> np.ndarray:
        return state.interior()

    def nudge(self, state, positions, readings, gamma):
        for (j, i), y in zip(positions, readings):
            state.observe(int(j), int(i), float(y), gamma)
        return state

    def copy(self, state):
        import copy as _copy
        return _copy.deepcopy(state)


@dataclass
class FieldArm:
    """Wraps a predictor whose state is the field alone (`step(u, q) -> u`), such as arm A2 for heat."""

    predictor: object

    def start(self, u):
        return np.array(u, dtype=np.float64)

    def step(self, state, q):
        return self.predictor.step(state, q)

    def field(self, state):
        return state

    def nudge(self, state, positions, readings, gamma):
        return nudge(state, positions, readings, gamma)

    def copy(self, state):
        return state.copy()


@dataclass
class HistoryArm:
    """Wraps a predictor whose input is the last `levels` fields (`step(history, q) -> field`), such as A1, or A2 for
    waves. The state is that history, newest first; nudging changes the newest field only."""

    predictor: object
    levels: int

    def start(self, u):
        u = np.array(u, dtype=np.float64)
        return tuple(u.copy() for _ in range(self.levels))

    def step(self, state, q):
        return (self.predictor.step(state, q),) + state[:-1]

    def field(self, state):
        return state[0]

    def nudge(self, state, positions, readings, gamma):
        return (nudge(state[0], positions, readings, gamma),) + state[1:]

    def copy(self, state):
        return tuple(s.copy() for s in state)


def e_num(pred: np.ndarray, ref: np.ndarray) -> float:
    """Numerical error, normalised by the reference field's variation about its mean (design record, measure 1)."""
    spread = np.linalg.norm(ref - ref.mean())
    if spread == 0.0:
        return float(np.linalg.norm(pred - ref))
    return float(np.linalg.norm(pred - ref) / spread)


def nudge(u: np.ndarray, positions: np.ndarray, readings: np.ndarray, gamma: float = NUDGE_GAMMA) -> np.ndarray:
    """Dyne's nudging rule at each sensor: u ← u + γ·(y − u)."""
    u = u.copy()
    j, i = positions[:, 0], positions[:, 1]
    u[j, i] += gamma * (readings - u[j, i])
    return u


def start_estimate(readings0: np.ndarray, n: int) -> np.ndarray:
    """The same start for every arm: a uniform field at the mean of the first sensor readings."""
    return np.full((n, n), float(np.mean(readings0)))


def evaluate(arm, scenario: data.Scenario, fields: list, positions: np.ndarray, starts: list,
             horizons=HORIZONS, noise: float = 0.0, seed: int = 0) -> dict:
    """Assimilates from step 0 and forecasts from each start time; returns {k: mean e_num(k) over starts}.
    `fields` are the reference fields of the trajectory (steps 0..T). Errors are numerical errors without noise and
    estimation errors with noise (the reference is then the noise-free field)."""
    rng = data.rng_for(seed, "test", 0, stream=7)
    kmax = max(horizons)
    if max(starts) + kmax > scenario.steps:
        raise ValueError("a forecast would run past the end of the trajectory")
    state = arm.start(start_estimate(data.readings(fields[0], positions, noise, rng), scenario.n))
    errors = {k: [] for k in horizons}
    last = max(starts)
    for t in range(last + 1):
        state = arm.nudge(state, positions, data.readings(fields[t], positions, noise, rng), NUDGE_GAMMA)
        if t in starts:
            f = arm.copy(state)
            for step in range(kmax):
                f = arm.step(f, scenario.source_field(t + step))
                if step + 1 in errors:
                    errors[step + 1].append(e_num(arm.field(f), fields[t + step + 1]))
        if t < last:
            state = arm.step(state, scenario.source_field(t))
    return {k: float(np.mean(v)) for k, v in errors.items()}


def first_horizon_over(errors: dict, eps: float = EPSILON):
    """The first horizon at which the error exceeds ε, or None if it never does within the horizons."""
    for k in sorted(errors):
        if errors[k] > eps:
            return k
    return None


# ---------- training a learned arm ----------

@dataclass
class Curve:
    """A learning curve: one row per epoch (epoch, cumulative counted training operations, validation loss)."""

    rows: list = field(default_factory=list)

    def add(self, epoch: int, operations: int, val_loss: float) -> None:
        self.rows.append((epoch, operations, val_loss))

    def at_epoch(self, epoch: int) -> tuple:
        for r in self.rows:
            if r[0] == epoch:
                return r
        raise KeyError(f"epoch {epoch} not recorded")

    def at_operations(self, operations: int) -> tuple:
        """The last row whose cumulative operations do not exceed the given count (the equal-computation point)."""
        rows = [r for r in self.rows if r[1] <= operations]
        if not rows:
            raise KeyError("no epoch fits within the given operations")
        return rows[-1]


class Checkpoint:
    """A training's state saved to one file (pickle) at most every `every_seconds`, so a training stopped part-way
    continues from its last saved epoch with the same result as an uninterrupted one. Written whole, then renamed."""

    def __init__(self, path, every_seconds: float = 300.0, log: bool = False):
        self.path, self.every, self.log = str(path), every_seconds, log
        self.last = time.time()

    def load(self):
        import os
        import pickle
        if not os.path.exists(self.path):
            return None
        with open(self.path, "rb") as f:
            return pickle.load(f)

    def maybe_save(self, state: dict, final: bool = False) -> None:
        import os
        import pickle
        now = time.time()
        if not final and now - self.last < self.every:
            return
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(state, f)
        os.replace(tmp, self.path)
        self.last = now
        if self.log:
            print(f"checkpoint {self.path} epoch {state['epoch']}", flush=True)


def epoch_loop(epochs: int, seed: int, objects: dict, epoch_body: Callable, validation: Callable,
               checkpoint: Checkpoint | None = None) -> Curve:
    """The loop shared by every arm's training: per epoch, `epoch_body(rng)` trains on one shuffled pass and returns
    its counted operations, then `validation()` gives the validation loss. `objects` (networks, optimisers) are the
    state saved in a checkpoint together with the shuffling generator, the curve and the operations so far."""
    if epochs > EPOCH_LIMIT:
        raise ValueError("the training limit is fixed at 200 epochs")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 33])))
    curve, ops, start = Curve(), 0, 1
    saved = checkpoint.load() if checkpoint else None
    if saved is not None:
        for name, obj in objects.items():
            obj.__dict__.update(saved["objects"][name].__dict__)
        rng.bit_generator.state = saved["rng"]
        curve.rows, ops, start = list(saved["rows"]), saved["ops"], saved["epoch"] + 1
    for epoch in range(start, epochs + 1):
        ops += epoch_body(rng)
        curve.add(epoch, ops, validation())
        if checkpoint:
            checkpoint.maybe_save({"objects": objects, "rng": rng.bit_generator.state, "rows": curve.rows,
                                   "ops": ops, "epoch": epoch}, final=epoch == epochs)
    return curve


PREDICT_ROWS = 65536  # rows per chunk of a validation forward (memory only)


def predict(net: models.MLP, x: np.ndarray, rows: int = PREDICT_ROWS) -> np.ndarray:
    """net's output for every row of x, computed in chunks of `rows` rows without keeping the activations, so a
    validation set of tens of millions of points (A2 at 128²) fits in memory. Equal to `net.forward(x)[0]` (tests)."""
    out = np.empty((len(x), net.widths[-1]))
    for a in range(0, len(x), rows):
        out[a:a + rows] = net.forward(x[a:a + rows])[0]
    return out


def train(net: models.MLP, x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray, lr: float, batch: int,
          epochs: int, seed: int, on_epoch: Callable | None = None, checkpoint: Checkpoint | None = None) -> Curve:
    """Mean-squared-error training in shuffled minibatches, recording the learning curve. Operations are counted from
    shapes (models.train_step_flops, equal to the running count by tests); validation is not counted as training."""
    opt = models.Adam(lr=lr)
    state = {"epoch": 0}

    def body(rng):
        order = rng.permutation(len(x))
        ops = 0
        for a in range(0, len(x), batch):
            idx = order[a:a + batch]
            models.train_step(net, opt, x[idx], y[idx])
            ops += models.train_step_flops(net.widths, len(idx))
        return ops

    def validation():
        pred = predict(net, xv)
        state["epoch"] += 1
        if on_epoch:
            on_epoch(state["epoch"], net)
        return float(np.mean((pred - yv) ** 2))

    return epoch_loop(epochs, seed, {"net": net, "opt": opt}, body, validation, checkpoint)


# ---------- summaries over seeds ----------

def summary(values: list) -> dict:
    """Median and range (lowest to highest seed), as gal's shared definitions report results."""
    v = np.asarray(values, dtype=np.float64)
    return {"median": float(np.median(v)), "low": float(v.min()), "high": float(v.max()), "seeds": int(v.size)}


def differ(a: list, b: list) -> bool:
    """gal's rule: both have at least 5 seeds and their per-seed ranges do not overlap."""
    if len(a) < MIN_SEEDS or len(b) < MIN_SEEDS:
        return False
    return max(a) < min(b) or max(b) < min(a)
