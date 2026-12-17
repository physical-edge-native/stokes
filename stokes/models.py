"""Learned arms of the first comparison. This file holds arm A2: one small model shared by every region.

The network is written in NumPy with an explicit backward pass and Adam, so that its training operations can be
counted both from shapes (`*_flops` below) and by running it on counted arrays (stokes/counting.py), as gal's shared
definitions ask (training read against epochs and against operation counts, counted two ways).

A2 (design record, section 3): a per-point update shared by every point of every region. Its input at a point is the
3 x 3 neighbourhood of the current estimate and the given source density there (10 values); its output is the change
of the estimate over one reference step. A region needs one border point from each neighbour per step (4·s values for a
region of side s), and nothing central. Boundary faces are applied as in the reference stencils. A prediction k steps
ahead is k such steps.

Written by an AI assistant (Claude Code).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from stokes.counting import Layout, dense_flops
from stokes.stencils import ABSORBING, DIRICHLET, ZERO_GRAD, Face, _edge, _halo, _mirror

MLP_CORE_REDUCED_PARAMS = 2048  # Dyne mlp-core, reduced build for microcontrollers
MLP_CORE_REDUCED_IO = 256
A2_INPUTS = 10  # 3 x 3 neighbourhood + source, for one time level (heat)


def two_layer_params(n_in: int, w: int, n_out: int = 1) -> int:
    return n_in * w + w + w * w + w + w * n_out + n_out


def widest_fitting(n_in: int, n_out: int = 1, limit: int = MLP_CORE_REDUCED_PARAMS) -> int:
    """The model-size rule fixed in the design record: the widest w of two equal hidden layers within the limit."""
    w = 1
    while two_layer_params(n_in, w + 1, n_out) <= limit:
        w += 1
    return w


@dataclass
class MLP:
    """Dense network [n_in, w, ..., n_out] with tanh between layers, float64."""

    widths: list
    seed: int = 0
    weights: list = field(init=False)
    biases: list = field(init=False)

    def __post_init__(self):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, 31])))
        self.weights, self.biases = [], []
        for a, b in zip(self.widths[:-1], self.widths[1:]):
            self.weights.append(rng.normal(0.0, 1.0 / math.sqrt(a), size=(a, b)))
            self.biases.append(np.zeros(b))

    @property
    def parameters(self) -> int:
        return sum(w.size + b.size for w, b in zip(self.weights, self.biases))

    def forward(self, x):
        """Returns the output and the activations needed by `backward`."""
        acts = [x]
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ w + b
            if i < last:
                x = np.tanh(x)
            acts.append(x)
        return x, acts

    def backward(self, acts, dy):
        """Gradients of the loss given dL/d(output) = dy. The input's gradient is not computed."""
        gw, gb = [None] * len(self.weights), [None] * len(self.weights)
        last = len(self.weights) - 1
        for i in range(last, -1, -1):
            if i < last:
                a = acts[i + 1]
                dy = dy * (1.0 - a * a)  # tanh'
            gw[i] = acts[i].T @ dy
            gb[i] = dy.sum(axis=0)
            if i > 0:
                dy = dy @ self.weights[i].T
        return gw, gb


@dataclass
class Adam:
    lr: float = 1e-3
    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8
    t: int = 0
    m: list = field(default_factory=list)
    v: list = field(default_factory=list)

    def step(self, params: list, grads: list) -> None:
        if not self.m:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        c1, c2 = 1.0 - self.b1**self.t, 1.0 - self.b2**self.t
        for k, (p, g) in enumerate(zip(params, grads)):
            self.m[k] = self.b1 * self.m[k] + (1.0 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1.0 - self.b2) * (g * g)
            p -= self.lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)


def train_step(net: MLP, opt: Adam, x, y) -> float:
    """One step of mean-squared-error training on a batch; returns the loss."""
    pred, acts = net.forward(x)
    diff = pred - y
    loss = float(np.mean(diff * diff))
    dy = diff * (2.0 / diff.size)
    gw, gb = net.backward(acts, dy)
    opt.step(net.weights + net.biases, gw + gb)
    return loss


# ---------- training operations, from shapes ----------

def train_step_flops(widths: list, batch: int) -> int:
    """Operations of `train_step` on a batch, from shapes (way 2; way 1 is running it on counted arrays):
    forward; loss (diff, diff², the sum inside the mean, dy; the mean's division is on a Python scalar and not
    counted, as the module stokes.counting states); backward (tanh' 3 per value, weight gradient 2·a·b·B, bias gradient
    (B − 1)·b, input gradient 2·B·b·a except for the first layer); Adam (14 per parameter: 3 for m, 4 for v, 7 for
    the update)."""
    layers = list(zip(widths[:-1], widths[1:]))
    out = widths[-1] * batch
    total = dense_flops(widths, batch)
    total += out + out + (out - 1) + out  # pred − y; diff²; sum (reduce); diff · (2/size); mean's / size is on a scalar
    for i, (a, b) in enumerate(layers):
        if i < len(layers) - 1:
            total += 3 * batch * b
        total += 2 * a * b * batch + (batch - 1) * b
        if i > 0:
            total += 2 * batch * b * a
    params = sum(a * b + b for a, b in layers)
    return total + 14 * params


# ---------- arm A2: the shared per-point model ----------

def patches(u_padded: np.ndarray, q: np.ndarray | None) -> np.ndarray:
    """The 10 inputs of every point: its 3 x 3 neighbourhood (row by row) and the source density."""
    ny, nx = u_padded.shape[0] - 2, u_padded.shape[1] - 2
    cols = [u_padded[dj:dj + ny, di:di + nx].reshape(-1) for dj in range(3) for di in range(3)]
    cols.append(np.zeros(ny * nx) if q is None else np.asarray(q, dtype=np.float64).reshape(-1))
    return np.stack(cols, axis=1)


@dataclass
class SwarmA2:
    """A2's predictor on a grid with the given faces. `levels` is the number of time levels it sees (1 for heat, 2 for
    waves, which need the previous field too): its input at a point is the 3 x 3 neighbourhood of each of the last
    `levels` fields and the source density (9·levels + 1 values). `scale_in` and `scale_out` normalise inputs and
    outputs. `step` takes the current field, or the history (newest first) when `levels` > 1."""

    net: MLP
    faces: list
    scale_in: np.ndarray
    scale_out: float
    levels: int = 1

    @staticmethod
    def n_inputs(levels: int) -> int:
        return 9 * levels + 1

    @staticmethod
    def create(faces: list, seed: int = 0, width: int | None = None, levels: int = 1) -> "SwarmA2":
        n_in = SwarmA2.n_inputs(levels)
        w = width or widest_fitting(n_in)
        return SwarmA2(MLP([n_in, w, w, 1], seed), list(faces), np.ones(n_in), 1.0, levels)

    def _pad(self, u: np.ndarray) -> np.ndarray:
        p = np.zeros((u.shape[0] + 2, u.shape[1] + 2))
        p[1:-1, 1:-1] = u
        for f in range(4):
            if self.faces[f].kind in (ZERO_GRAD, ABSORBING):
                p[_halo(f)] = p[_mirror(f)]
            else:
                p[_halo(f)] = self.faces[f].value
        return p

    def _history(self, u) -> tuple:
        hist = u if isinstance(u, tuple) else (u,)
        if len(hist) < self.levels:
            raise ValueError(f"A2 with {self.levels} levels needs that many fields")
        return hist[: self.levels]

    def inputs(self, u, q: np.ndarray | None) -> np.ndarray:
        hist = self._history(u)
        cols = [patches(self._pad(h), None)[:, :9] for h in hist]
        n = hist[0].size
        cols.append((np.zeros(n) if q is None else np.asarray(q, dtype=np.float64).reshape(-1))[:, None])
        return np.concatenate(cols, axis=1) / self.scale_in

    def step(self, u, q: np.ndarray | None = None) -> np.ndarray:
        """One reference step; returns the new current field (shape (ny, nx))."""
        cur = self._history(u)[0]
        du, _ = self.net.forward(self.inputs(u, q))
        new = cur + (du[:, 0] * self.scale_out).reshape(cur.shape)
        for f in range(4):
            if self.faces[f].kind == DIRICHLET:
                p = self._pad(new)
                p[_edge(p, f)] = self.faces[f].value
                new = p[1:-1, 1:-1]
        return new

    def rollout(self, u: np.ndarray, k: int, sources=None) -> np.ndarray:
        """The estimate k steps ahead; `sources(step)` gives the source density of each step (or None)."""
        for t in range(k):
            u = self.step(u, None if sources is None else sources(t))
        return u

    def inference_columns(self, n: int, s: int) -> dict:
        """Measure C for one prediction step on an n x n grid cut into regions of side s, in gal's three columns
        (total / central / largest edge region), with the values the largest region receives (measure D)."""
        per_point = dense_flops(self.net.widths, 1)
        layout = Layout(n, s, 1)
        return {"total": n * n * per_point, "central": 0, "largest_edge": s * s * per_point,
                # with two levels, the previous level's border was received in the step before and is kept,
                # so a region still receives one border of the current field per step
                "largest_edge_values_received": layout.largest_region_values(),
                "parameters_per_device": self.net.parameters}


def one_step_pairs(fields: list, sources: list, model: SwarmA2):
    """Training pairs (inputs, targets) from consecutive fields of a trajectory: target is the change over one step."""
    xs, ys = [], []
    for t in range(len(fields) - 1):
        xs.append(model.inputs(fields[t], sources[t]))
        ys.append(((fields[t + 1] - fields[t]).reshape(-1, 1)) / model.scale_out)
    return np.concatenate(xs), np.concatenate(ys)


# ---------- arm A1: one large model over the whole grid ----------

A1_WIDTHS = (32, 64, 128, 256)  # the width search fixed in the design record (#29, amended on #37)


def history_inputs(history: tuple, q: np.ndarray | None) -> np.ndarray:
    """One row: the last L fields of the estimate (newest first), flattened, then the source density."""
    n2 = history[0].size
    parts = [np.asarray(h, dtype=np.float64).reshape(-1) for h in history]
    parts.append(np.zeros(n2) if q is None else np.asarray(q, dtype=np.float64).reshape(-1))
    return np.concatenate(parts)[None, :]


@dataclass
class GlobalA1:
    """A1 (design record, section 3): one dense network over the whole n x n grid. Inputs: the last `levels` fields of
    the estimate and the given source density ((levels + 1)·n² values); output: the change of the field over one
    reference step (n² values). Everything runs on the central computer; the devices only send sensor readings."""

    net: MLP
    faces: list
    n: int
    levels: int
    scale_in: np.ndarray
    scale_out: float

    @staticmethod
    def create(n: int, faces: list, width: int, levels: int = 1, seed: int = 0) -> "GlobalA1":
        n_in = (levels + 1) * n * n
        net = MLP([n_in, width, width, n * n], seed)
        return GlobalA1(net, list(faces), n, levels, np.ones(n_in), 1.0)

    def inputs(self, history: tuple, q: np.ndarray | None) -> np.ndarray:
        return history_inputs(history[: self.levels], q) / self.scale_in

    def step(self, history: tuple, q: np.ndarray | None = None) -> np.ndarray:
        du, _ = self.net.forward(self.inputs(history, q))
        new = history[0] + (du[0] * self.scale_out).reshape(self.n, self.n)
        for f in range(4):
            if self.faces[f].kind == DIRICHLET:
                p = np.zeros((self.n + 2, self.n + 2))
                p[1:-1, 1:-1] = new
                p[_edge(p, f)] = self.faces[f].value
                new = p[1:-1, 1:-1]
        return new

    def inference_columns(self, sensors: int) -> dict:
        """Measure C in gal's three columns (all central) and measure D: per step the central computer receives the
        sensor readings (the source parameters are given to every arm alike and are not counted)."""
        total = dense_flops(self.net.widths, 1)
        return {"total": total, "central": total, "largest_edge": 0, "values_to_central": sensors,
                "parameters_central": self.net.parameters}


def history_pairs(fields: list, sources: list, model, levels: int):
    """Training pairs for a predictor whose input is the last `levels` fields: target is the change over one step."""
    xs, ys = [], []
    for t in range(levels - 1, len(fields) - 1):
        hist = tuple(fields[t - i] for i in range(levels))
        xs.append(model.inputs(hist, sources[t]))
        ys.append(((fields[t + 1] - fields[t]).reshape(1, -1)) / model.scale_out)
    return np.concatenate(xs), np.concatenate(ys)


def fit_scale(raw: np.ndarray) -> np.ndarray:
    """Per-input scale from training inputs: the standard deviation, or 1 where an input never varies (for example
    points on a fixed face), so that constant inputs are not blown up."""
    sd = raw.std(axis=0)
    return np.where(sd > 0.0, sd, 1.0)
