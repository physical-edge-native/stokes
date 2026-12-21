"""Arm A6 of the first comparison: a transformer over region tokens (design record, G2, fixed on #47).

One token per region of side s (R = (n/s)² tokens). Each token embeds its region's last `levels` fields and the
source density ((levels + 1)·s² values) with a linear map and a learned position; `layers` blocks follow, each with
one head of full self-attention over all tokens (so every token sees the whole field in every layer) and a tanh
feed-forward block of width 4·d, both with residual connections; no layer normalisation. A linear map gives each
token's change of its s² points over one step.

Written in NumPy with an explicit backward pass, so that inference and training operations are counted both from
shapes (`*_flops`) and by running on counted arrays (stokes/counting.py), as check V10 asks.

Written by an AI assistant (Claude Code).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from stokes.models import Adam
from stokes.stencils import DIRICHLET, _edge

A6_WIDTHS = (16, 32, 64, 128)  # fixed in the design record (#47)


@dataclass
class Transformer:
    n_tokens: int
    n_in: int  # values per token in
    n_out: int  # values per token out
    d: int
    layers: int = 2
    seed: int = 0
    params: dict = field(init=False)

    def __post_init__(self):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, 53])))
        d, f = self.d, 4 * self.d

        def w(a, b):
            return rng.normal(0.0, 1.0 / math.sqrt(a), size=(a, b))

        p = {"We": w(self.n_in, d), "be": np.zeros(d), "pos": rng.normal(0.0, 0.02, size=(self.n_tokens, d))}
        for i in range(self.layers):
            p.update({f"Wq{i}": w(d, d), f"Wk{i}": w(d, d), f"Wv{i}": w(d, d), f"Wo{i}": w(d, d),
                      f"W1{i}": w(d, f), f"b1{i}": np.zeros(f), f"W2{i}": w(f, d), f"b2{i}": np.zeros(d)})
        p["Wd"] = w(d, self.n_out)
        p["bd"] = np.zeros(self.n_out)
        self.params = p

    @property
    def parameters(self) -> int:
        return sum(v.size for v in self.params.values())

    def forward(self, x):
        """x: (B, T, n_in) → (B, T, n_out), with what backward needs."""
        p, c = self.params, 1.0 / math.sqrt(self.d)
        h = x @ p["We"] + p["be"] + p["pos"]
        cache = {"x": x, "blocks": []}
        for i in range(self.layers):
            q, k, v = h @ p[f"Wq{i}"], h @ p[f"Wk{i}"], h @ p[f"Wv{i}"]
            s = (q @ k.transpose(0, 2, 1)) * c
            s = s - s.max(axis=-1, keepdims=True)
            e = np.exp(s)
            a = e / e.sum(axis=-1, keepdims=True)
            o = a @ v
            h1 = h + o @ p[f"Wo{i}"]
            m = np.tanh(h1 @ p[f"W1{i}"] + p[f"b1{i}"])
            h2 = h1 + (m @ p[f"W2{i}"] + p[f"b2{i}"])
            cache["blocks"].append((h, q, k, v, a, o, h1, m))
            h = h2
        cache["out_in"] = h
        return h @ p["Wd"] + p["bd"], cache

    def backward(self, cache, dy) -> dict:
        """Gradients of the loss given dL/d(output) = dy, shape (B, T, n_out)."""
        p, c = self.params, 1.0 / math.sqrt(self.d)
        g = {}

        def wgrad(a, b):  # sum over batch and tokens of a^T b
            return a.reshape(-1, a.shape[-1]).T @ b.reshape(-1, b.shape[-1])

        h = cache["out_in"]
        g["Wd"] = wgrad(h, dy)
        g["bd"] = dy.sum(axis=(0, 1))
        dh = dy @ p["Wd"].T
        for i in range(self.layers - 1, -1, -1):
            h0, q, k, v, a, o, h1, m = cache["blocks"][i]
            g[f"W2{i}"] = wgrad(m, dh)
            g[f"b2{i}"] = dh.sum(axis=(0, 1))
            dm = (dh @ p[f"W2{i}"].T) * (1.0 - m * m)
            g[f"W1{i}"] = wgrad(h1, dm)
            g[f"b1{i}"] = dm.sum(axis=(0, 1))
            dh1 = dh + dm @ p[f"W1{i}"].T
            g[f"Wo{i}"] = wgrad(o, dh1)
            do = dh1 @ p[f"Wo{i}"].T
            da = do @ v.transpose(0, 2, 1)
            dv = a.transpose(0, 2, 1) @ do
            ds = a * (da - (da * a).sum(axis=-1, keepdims=True))
            ds = ds * c
            dq = ds @ k
            dk = ds.transpose(0, 2, 1) @ q
            g[f"Wq{i}"] = wgrad(h0, dq)
            g[f"Wk{i}"] = wgrad(h0, dk)
            g[f"Wv{i}"] = wgrad(h0, dv)
            dh = dh1 + dq @ p[f"Wq{i}"].T + dk @ p[f"Wk{i}"].T + dv @ p[f"Wv{i}"].T
        g["We"] = wgrad(cache["x"], dh)
        g["be"] = dh.sum(axis=(0, 1))
        g["pos"] = dh.sum(axis=0)
        return g


def train_step(net: Transformer, opt: Adam, x, y) -> float:
    pred, cache = net.forward(x)
    diff = pred - y
    loss = float(np.mean(diff * diff))
    dy = diff * (2.0 / diff.size)
    g = net.backward(cache, dy)
    keys = list(net.params)
    opt.step([net.params[k] for k in keys], [g[k] for k in keys])
    return loss


# ---------- operations from shapes (way 2) ----------

def forward_flops(net: Transformer, batch: int) -> int:
    """Inference operations of `forward` on `batch` fields, from shapes. Conventions as in stokes.counting: every
    element produced by a ufunc counts 1; a matrix product (m × k)(k × n) counts 2·m·n·k; a reduction counts input size
    minus output size."""
    B, T, d, f = batch, net.n_tokens, net.d, 4 * net.d
    bt = B * T
    total = 2 * bt * net.n_in * d + bt * d + bt * d  # embedding, + be, + pos
    per_layer = (
        3 * 2 * bt * d * d  # q, k, v
        + 2 * B * T * T * d + B * T * T  # q k^T, · c
        + (B * T * T - bt) + B * T * T  # max (reduce), subtract
        + B * T * T + (B * T * T - bt) + B * T * T  # exp, sum (reduce), divide
        + 2 * B * T * T * d  # a v
        + 2 * bt * d * d + bt * d  # · Wo, residual
        + 2 * bt * d * f + bt * f + bt * f  # · W1, + b1, tanh
        + 2 * bt * f * d + bt * d + bt * d  # · W2, + b2, residual
    )
    return total + net.layers * per_layer + 2 * bt * d * net.n_out + bt * net.n_out


def train_step_flops(net: Transformer, batch: int) -> int:
    """Operations of `train_step` on `batch` fields, from shapes (way 2)."""
    B, T, d, f, o = batch, net.n_tokens, net.d, 4 * net.d, net.n_out
    bt = B * T
    out = bt * o
    total = forward_flops(net, batch)
    total += out + out + (out - 1) + out  # pred − y; diff²; sum inside the mean; dy (the mean's / is on a scalar)
    total += 2 * d * bt * o + (bt - 1) * o + 2 * bt * o * d  # Wd, bd, dh
    per_layer = (
        2 * f * bt * d + (bt - 1) * d  # W2, b2
        + 2 * bt * d * f + bt * f + bt * f + bt * f  # dm = (dh W2^T) * (1 − m m): product, m m, 1 −, *
        + 2 * d * bt * f + (bt - 1) * f  # W1, b1
        + 2 * bt * f * d + bt * d  # dh1 = dh + dm W1^T
        + 2 * d * bt * d  # Wo
        + 2 * bt * d * d  # do
        + 2 * B * T * d * T  # da
        + 2 * B * T * T * d  # dv
        + B * T * T + (B * T * T - bt) + B * T * T + B * T * T  # da·a, sum, da −, a ·
        + B * T * T  # · c
        + 2 * B * T * T * d + 2 * B * T * T * d  # dq, dk
        + 3 * 2 * d * bt * d  # Wq, Wk, Wv
        + 3 * 2 * bt * d * d + 3 * bt * d  # dh = dh1 + three products
    )
    total += net.layers * per_layer
    total += 2 * net.n_in * bt * d + (bt - 1) * d + (B - 1) * T * d  # We, be, pos
    return total + 14 * net.parameters


# ---------- arm A6 on the grid ----------

@dataclass
class TokenA6:
    """A6 on an n x n grid with regions of side s; `levels` time levels (1 heat, 2 waves)."""

    net: Transformer
    faces: list
    n: int
    s: int
    levels: int
    scale_in: np.ndarray
    scale_out: float

    @staticmethod
    def create(n: int, s: int, faces: list, d: int, levels: int = 1, seed: int = 0, layers: int = 2) -> "TokenA6":
        if n % s:
            raise ValueError("n must be a multiple of s")
        tokens = (n // s) ** 2
        n_in = (levels + 1) * s * s
        return TokenA6(Transformer(tokens, n_in, s * s, d, layers, seed), list(faces), n, s, levels, np.ones(n_in), 1.0)

    def to_tokens(self, u: np.ndarray) -> np.ndarray:
        p = self.n // self.s
        return u.reshape(p, self.s, p, self.s).transpose(0, 2, 1, 3).reshape(p * p, self.s * self.s)

    def from_tokens(self, t: np.ndarray) -> np.ndarray:
        p = self.n // self.s
        return t.reshape(p, p, self.s, self.s).transpose(0, 2, 1, 3).reshape(self.n, self.n)

    def inputs(self, u, q) -> np.ndarray:
        hist = u if isinstance(u, tuple) else (u,)
        parts = [self.to_tokens(h) for h in hist[: self.levels]]
        parts.append(self.to_tokens(np.zeros((self.n, self.n)) if q is None else np.asarray(q, dtype=np.float64)))
        return (np.concatenate(parts, axis=1) / self.scale_in)[None, :, :]

    def step(self, u, q=None) -> np.ndarray:
        hist = u if isinstance(u, tuple) else (u,)
        du, _ = self.net.forward(self.inputs(hist, q))
        new = hist[0] + self.from_tokens(du[0] * self.scale_out)
        for f in range(4):
            if self.faces[f].kind == DIRICHLET:
                p = np.zeros((self.n + 2, self.n + 2))
                p[1:-1, 1:-1] = new
                p[_edge(p, f)] = self.faces[f].value
                new = p[1:-1, 1:-1]
        return new

    def pairs(self, fields: list, sources: list):
        xs, ys = [], []
        for t in range(self.levels - 1, len(fields) - 1):
            hist = tuple(fields[t - i] for i in range(self.levels))
            xs.append(self.inputs(hist, sources[t]))
            ys.append(self.to_tokens(fields[t + 1] - fields[t])[None] / self.scale_out)
        return np.concatenate(xs), np.concatenate(ys)

    def inference_columns(self) -> dict:
        """Measure C and D for both placements. Central: everything on one computer, which receives the sensor values.
        One token per device: each device computes its token's share and, per layer, receives every other token's
        key and value (2·d values from each of T − 1 tokens)."""
        net = self.net
        T, d = net.n_tokens, net.d
        total = forward_flops(net, 1)
        per_layer_token = (3 * 2 * d * d + 2 * T * d + T + (T - 1) + T + T + (T - 1) + T + 2 * T * d
                           + 2 * d * d + d + 2 * d * 4 * d + 4 * d + 4 * d + 2 * 4 * d * d + d + d)
        per_token = 2 * net.n_in * d + 2 * d + net.layers * per_layer_token + 2 * d * net.n_out + net.n_out
        return {"total": total, "central_placement": {"central": total, "largest_edge": 0},
                "token_per_device": {"central": 0, "largest_edge": per_token,
                                     "values_received_per_device": net.layers * 2 * d * (T - 1)},
                "parameters": net.parameters}
