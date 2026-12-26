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

    def backward(self, acts, dy, input_grad: bool = False):
        """Gradients of the loss given dL/d(output) = dy. With `input_grad`, also returns dL/d(input) (one more
        product, 2·B·b·a operations for the first layer), as A3's joint training needs."""
        gw, gb = [None] * len(self.weights), [None] * len(self.weights)
        last = len(self.weights) - 1
        for i in range(last, -1, -1):
            if i < last:
                a = acts[i + 1]
                dy = dy * (1.0 - a * a)  # tanh'
            gw[i] = acts[i].T @ dy
            gb[i] = dy.sum(axis=0)
            if i > 0 or input_grad:
                dy = dy @ self.weights[i].T
        if input_grad:
            return gw, gb, dy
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
        layout = Layout(n, s, 1, corners=True)  # the 3 x 3 neighbourhood holds the diagonal points (#92)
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

    def inputs(self, history, q: np.ndarray | None) -> np.ndarray:
        history = history if isinstance(history, tuple) else (history,)
        return history_inputs(history[: self.levels], q) / self.scale_in

    def step(self, history, q: np.ndarray | None = None) -> np.ndarray:
        history = history if isinstance(history, tuple) else (history,)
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


# ---------- arm A3: the swarm plus a small global model ----------

def widest_global(n_in: int, n_out: int, limit: int) -> int:
    """A3's global width: the widest two equal hidden layers [n_in, g, g, n_out] within `limit` parameters
    (the design record: at most 1/10 of A1's chosen parameters)."""
    if two_layer_params(n_in, 1, n_out) > limit:
        raise ValueError("no global model fits the limit")
    return widest_fitting(n_in, n_out, limit)


@dataclass
class SwarmA3:
    """A3 (design record, section 3): A2's local model, shared by every point, with one more input, the correction
    of the point's region; and a small global model that receives one summary per region and time level (the
    region's mean) plus the region's mean source density (given), and returns one correction per region.
    The grid is n x n with regions of side s (R = (n/s)² regions)."""

    local: MLP
    glob: MLP
    faces: list
    n: int
    s: int
    levels: int
    scale_in: np.ndarray
    scale_out: float
    scale_g: np.ndarray

    @property
    def regions(self) -> int:
        return (self.n // self.s) ** 2

    @staticmethod
    def create(n: int, s: int, faces: list, global_limit: int, levels: int = 1, seed: int = 0,
               local_width: int | None = None, global_width: int | None = None) -> "SwarmA3":
        if n % s:
            raise ValueError("n must be a multiple of s")
        r = (n // s) ** 2
        n_local = SwarmA2.n_inputs(levels) + 1
        lw = local_width or widest_fitting(n_local)
        gin = (levels + 1) * r
        gw = global_width or widest_global(gin, r, global_limit)
        return SwarmA3(MLP([n_local, lw, lw, 1], seed), MLP([gin, gw, gw, r], seed + 1), list(faces), n, s,
                       levels, np.ones(n_local), 1.0, np.ones(gin))

    def _a2(self) -> SwarmA2:
        return SwarmA2(self.local, self.faces, np.ones(SwarmA2.n_inputs(self.levels)), 1.0, self.levels)

    def region_means(self, u: np.ndarray) -> np.ndarray:
        p = self.n // self.s
        return u.reshape(p, self.s, p, self.s).mean(axis=(1, 3)).reshape(-1)

    def global_inputs(self, hist: tuple, q) -> np.ndarray:
        parts = [self.region_means(h) for h in hist[: self.levels]]
        parts.append(np.zeros(self.regions) if q is None else self.region_means(np.asarray(q, dtype=np.float64)))
        return (np.concatenate(parts) / self.scale_g)[None, :]

    def broadcast(self, c: np.ndarray) -> np.ndarray:
        """One correction per region to every point of the region (row-major points)."""
        p = self.n // self.s
        return np.repeat(np.repeat(c.reshape(p, p), self.s, 0), self.s, 1).reshape(-1)

    def local_inputs(self, hist: tuple, q, c: np.ndarray) -> np.ndarray:
        base = self._a2().inputs(hist, q)  # unscaled (scale 1) A2 inputs
        x = np.concatenate([base, self.broadcast(c)[:, None]], axis=1)
        return x / self.scale_in

    def step(self, u, q=None) -> np.ndarray:
        hist = u if isinstance(u, tuple) else (u,)
        c, _ = self.glob.forward(self.global_inputs(hist, q))
        du, _ = self.local.forward(self.local_inputs(hist, q, c[0]))
        cur = hist[0]
        new = cur + (du[:, 0] * self.scale_out).reshape(cur.shape)
        for f in range(4):
            if self.faces[f].kind == DIRICHLET:
                p = np.zeros((self.n + 2, self.n + 2))
                p[1:-1, 1:-1] = new
                p[_edge(p, f)] = self.faces[f].value
                new = p[1:-1, 1:-1]
        return new

    def inference_columns(self) -> dict:
        """Measure C in gal's three columns and measure D per step: each region receives its neighbours' borders
        (4·s values and 4 corner points at most, #92) and one correction, and sends one mean per time level; the central computer receives
        levels·R values and sends R."""
        local_pp = dense_flops(self.local.widths, 1)
        central = dense_flops(self.glob.widths, 1)
        layout = Layout(self.n, self.s, 1, corners=True)  # A2's 3 x 3 neighbourhood (#92)
        return {"total": self.n * self.n * local_pp + central, "central": central,
                "largest_edge": self.s * self.s * local_pp,
                "largest_edge_values_received": layout.largest_region_values() + 1,
                "values_to_central": self.levels * self.regions, "values_from_central": self.regions,
                "parameters_per_device": self.local.parameters, "parameters_central": self.glob.parameters}


def a3_train_step(a3: SwarmA3, opt_l: Adam, opt_g: Adam, samples: list, chunk: int | None = None) -> float:
    """One joint training step on a batch of fields. Each sample is (local base inputs (points x n_base), global
    inputs (1 x n_g), targets (points x 1)); base inputs are A2's, already scaled. Returns the mean squared error.

    With `chunk`, the local model's forward and backward run on `chunk` fields at a time and their gradients are
    summed (the same step up to the order of floating-point sums), so that a batch of many large fields fits in
    memory. Without it (or with chunk >= batch) the step is computed in one piece. The counted operations
    (`a3_train_step_flops`) are those of the step in one piece; the extra additions of summing chunks are not
    counted."""
    gx = np.concatenate([g for _, g, _ in samples])  # (B, n_g)
    c, gacts = a3.glob.forward(gx)  # (B, R)
    nb = len(samples)
    step = nb if chunk is None or chunk >= nb else chunk
    total = sum(y.size for _, _, y in samples)
    p = a3.n // a3.s
    gw = gb = None
    dcs, sq = [], []
    for a in range(0, nb, step):
        part = samples[a:a + step]
        xs, ys = [], []
        for b, (base, _, y) in enumerate(part):
            xs.append(np.concatenate([base, a3.broadcast(c[a + b])[:, None] / a3.scale_in[-1]], axis=1))
            ys.append(y)
        x, y = np.concatenate(xs), np.concatenate(ys)
        pred, lacts = a3.local.forward(x)
        diff = pred - y
        sq.append(diff * diff)
        dy = diff * (2.0 / total)
        w_, b_, dx = a3.local.backward(lacts, dy, input_grad=True)
        if gw is None:
            gw, gb = w_, b_
        else:
            gw = [u + v for u, v in zip(gw, w_)]
            gb = [u + v for u, v in zip(gb, b_)]
        dcs.append(dx[:, -1].reshape(len(part), p, a3.s, p, a3.s).sum(axis=(2, 4)).reshape(len(part), -1))
    loss = float(np.mean(sq[0])) if len(sq) == 1 else float(sum(float(np.sum(v)) for v in sq) / total)
    dc = (dcs[0] if len(dcs) == 1 else np.concatenate(dcs)) / a3.scale_in[-1]
    ggw, ggb = a3.glob.backward(gacts, dc)
    opt_l.step(a3.local.weights + a3.local.biases, gw + gb)
    opt_g.step(a3.glob.weights + a3.glob.biases, ggw + ggb)
    return loss


def a3_loss(a3: SwarmA3, samples: list, chunk: int = 16) -> float:
    """Mean squared error of the joint model on samples (as in `a3_train_step`), without training; not counted."""
    gx = np.concatenate([g for _, g, _ in samples])
    c, _ = a3.glob.forward(gx)
    s, total = 0.0, 0
    for a in range(0, len(samples), chunk):
        part = samples[a:a + chunk]
        x = np.concatenate([np.concatenate([base, a3.broadcast(c[a + b])[:, None] / a3.scale_in[-1]], axis=1)
                            for b, (base, _, _) in enumerate(part)])
        y = np.concatenate([t for _, _, t in part])
        pred, _ = a3.local.forward(x)
        s += float(np.sum((pred - y) ** 2))
        total += y.size
    return s / total


def a3_train_step_flops(a3: SwarmA3, batch: int) -> int:
    """Operations of `a3_train_step` on `batch` fields, from shapes (way 2):
    global forward; correction scaling (one division per point); the local training step as in train_step_flops
    plus its input gradient (2·N·b·a for the first layer); summing the correction gradient over each region
    (points − regions per field) and scaling it (regions per field); the global backward; Adam for both."""
    pts = a3.n * a3.n * batch
    r = a3.regions * batch
    lw, gwid = a3.local.widths, a3.glob.widths
    total = dense_flops(gwid, batch)
    total += pts  # broadcast correction / scale
    total += train_step_flops(lw, pts)
    total += 2 * pts * lw[1] * lw[0]  # input gradient of the local model's first layer
    total += (pts - r) + r  # region sums of the correction gradient, then / scale
    layers = list(zip(gwid[:-1], gwid[1:]))
    for i, (a, b) in enumerate(layers):  # global backward (no input gradient)
        if i < len(layers) - 1:
            total += 3 * batch * b
        total += 2 * a * b * batch + (batch - 1) * b
        if i > 0:
            total += 2 * batch * b * a
    total += 14 * a3.glob.parameters
    return total


# ---------- classical arms A4 and A5 ----------

HEAT_POINT_FLOPS = 9  # one heat step per point (counting.heat_step_flops)
WAVE_POINT_FLOPS = 11  # one later wave step per point (counting.wave_step_flops)


def classical_step(kind: str, faces: list, h: float, dt: float, history: tuple, q) -> np.ndarray:
    """One step of Dyne's stencil (stokes's copy) on the whole grid from a history, newest first: heat uses one level;
    waves use two and take the leapfrog step (a history (u, u) means a field at rest at that moment)."""
    from stokes.stencils import Heat2D, Wave2D

    if kind == "heat":
        m = Heat2D(history[0], faces, h, 1.0, dt)
    else:
        m = Wave2D(history[0], faces, h, 1.0, dt)
        m.p[1:-1, 1:-1] = history[1]
        m.steps = 1
    m.step(source=q)
    return m.interior()


def region_mask_from_sources(n: int, s: int, sources: list, dt: float, steps: int) -> np.ndarray:
    """Rule (a) of measure 4: True for the regions in which no source is ever placed (positions at every active step
    of the run, on the comparison grid's coordinates). Shape (n/s, n/s)."""
    p = n // s
    h = 1.0 / (n - 1)
    holds = np.zeros((p, p), dtype=bool)
    for src in sources:
        for step in range(src.on, min(src.off, steps)):
            x, y = src.position(step * dt)
            i, j = int(round(x / h)), int(round(y / h))
            if 0 <= i < n and 0 <= j < n:
                holds[j // s, i // s] = True
    return ~holds


def region_mask_from_change(previous: np.ndarray, current: np.ndarray, s: int, threshold: float) -> np.ndarray:
    """Rule (b) of measure 4: True for the regions whose mean absolute change over the last step is below a stated
    threshold, computed while running. Shape (n/s, n/s)."""
    n = current.shape[0]
    p = n // s
    change = np.abs(current - previous).reshape(p, s, p, s).mean(axis=(1, 3))
    return change < threshold


RULE_B_FRACTION = 0.01  # fixed by the coordinator on #51: 1 % of the training set's mean absolute change per step


def rule_b_threshold(training_fields: list, fraction: float = RULE_B_FRACTION) -> float:
    """Rule (b)'s threshold for one field kind: `fraction` of the mean absolute change per step over the training
    trajectories (each a list of fields). Computed once from the training data and stored with the run; never from
    test data."""
    total, count = 0.0, 0
    for fields in training_fields:
        f = np.stack(fields)
        d = np.abs(np.diff(f, axis=0))
        total += float(d.sum())
        count += d.size
    if count == 0:
        raise ValueError("no training steps")
    return fraction * total / count


def expand_mask(mask: np.ndarray, s: int) -> np.ndarray:
    return np.repeat(np.repeat(mask, s, 0), s, 1)


@dataclass
class SwarmA4:
    """A4 (design record, section 3): A2's swarm with the regions in `mask` (shape (n/s, n/s), True = classical)
    solved by Dyne's stencil, no correction. Classical regions count inference only."""

    local: SwarmA2
    kind: str
    h: float
    dt: float
    s: int
    mask: np.ndarray

    def step(self, u, q=None) -> np.ndarray:
        hist = u if isinstance(u, tuple) else (u,)
        if self.kind == "wave" and len(hist) < 2:
            hist = (hist[0], hist[0])
        classical = classical_step(self.kind, self.local.faces, self.h, self.dt, hist, q)
        learned = self.local.step(hist if self.local.levels > 1 else hist[0], q)
        return np.where(expand_mask(self.mask, self.s), classical, learned)

    def inference_columns(self) -> dict:
        per_classical = HEAT_POINT_FLOPS if self.kind == "heat" else WAVE_POINT_FLOPS
        per_learned = dense_flops(self.local.net.widths, 1)
        p = self.mask.shape[0]
        n = p * self.s
        pts = self.s * self.s
        classical_regions = int(self.mask.sum())
        learned_regions = p * p - classical_regions
        largest = pts * (per_learned if learned_regions else per_classical)
        return {"total": pts * (classical_regions * per_classical + learned_regions * per_learned), "central": 0,
                "largest_edge": largest, "classical_share": classical_regions / (p * p),
                # a learned region reads A2's 3 x 3 neighbourhood, diagonal points included; the classical
                # 5-point stencil does not (#92)
                "largest_edge_values_received": Layout(n, self.s, 1, corners=bool(learned_regions)
                                                       ).largest_region_values()}


@dataclass
class ClassicalA5:
    """A5 (design record, section 3): Dyne's stencil on every region plus a small learned correction at every point.
    The correction's input is A2's input (9·levels + 1 values) plus the classical change at the point; it is sized by
    the mlp-core rule. Classical work counts inference only; the correction is trained."""

    net: MLP
    kind: str
    faces: list
    h: float
    dt: float
    levels: int
    scale_in: np.ndarray
    scale_out: float

    @staticmethod
    def create(kind: str, faces: list, h: float, dt: float, seed: int = 0, width: int | None = None) -> "ClassicalA5":
        levels = 1 if kind == "heat" else 2
        n_in = SwarmA2.n_inputs(levels) + 1
        w = width or widest_fitting(n_in)
        return ClassicalA5(MLP([n_in, w, w, 1], seed), kind, list(faces), h, dt, levels, np.ones(n_in), 1.0)

    def _hist(self, u) -> tuple:
        hist = u if isinstance(u, tuple) else (u,)
        if self.kind == "wave" and len(hist) < 2:
            hist = (hist[0], hist[0])
        return hist

    def classical(self, u, q) -> np.ndarray:
        return classical_step(self.kind, self.faces, self.h, self.dt, self._hist(u), q)

    def inputs(self, u, q, classical: np.ndarray) -> np.ndarray:
        hist = self._hist(u)
        a2 = SwarmA2(self.net, self.faces, np.ones(SwarmA2.n_inputs(self.levels)), 1.0, self.levels)
        base = a2.inputs(hist if self.levels > 1 else hist[0], q)
        change = (classical - hist[0]).reshape(-1, 1)
        return np.concatenate([base, change], axis=1) / self.scale_in

    def step(self, u, q=None) -> np.ndarray:
        c = self.classical(u, q)
        corr, _ = self.net.forward(self.inputs(u, q, c))
        new = c + (corr[:, 0] * self.scale_out).reshape(c.shape)
        for f in range(4):
            if self.faces[f].kind == DIRICHLET:
                p = np.zeros((c.shape[0] + 2, c.shape[1] + 2))
                p[1:-1, 1:-1] = new
                p[_edge(p, f)] = self.faces[f].value
                new = p[1:-1, 1:-1]
        return new

    def pairs(self, fields: list, sources: list):
        """Training pairs from a trajectory of true fields: target is the truth minus the classical step, scaled."""
        xs, ys = [], []
        for t in range(self.levels - 1, len(fields) - 1):
            hist = tuple(fields[t - i] for i in range(self.levels))
            c = self.classical(hist, sources[t])
            xs.append(self.inputs(hist, sources[t], c))
            ys.append(((fields[t + 1] - c).reshape(-1, 1)) / self.scale_out)
        return np.concatenate(xs), np.concatenate(ys)

    def inference_columns(self, n: int, s: int) -> dict:
        """Per point: the stencil, the network, and the classical change fed to it (one subtraction). As for every
        arm, input and output scaling (foldable into the weights) and the final addition of the update to the field
        (one per point in every arm) are not counted."""
        per_point = (HEAT_POINT_FLOPS if self.kind == "heat" else WAVE_POINT_FLOPS) + dense_flops(self.net.widths, 1) + 1
        return {"total": n * n * per_point, "central": 0, "largest_edge": s * s * per_point,
                "largest_edge_values_received": Layout(n, s, 1, corners=True).largest_region_values(),  # 3 x 3 (#92)
                "parameters_per_device": self.net.parameters}
