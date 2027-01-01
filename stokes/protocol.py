"""The fixed protocol of the first comparison, as one driver (design record, section 5; #37, #45).

For one arm and one field: draw the fixed training sample (the same for every arm), fit input and output scales on it,
train the 8 hyperparameter trials on one seed, choose one, train it on 5 seeds, evaluate each seed on the test set
against the 2× finer reference at the fixed horizons, and write a JSON record of everything (every trial, every seed,
every curve). Arms plug in through a small adapter (`ARMS`); A2 is the first.

No number this driver produces is a result of the comparison until the design record's conditions hold for the run
(validity checks V1–V11) and the run is reported as the design record says.

Written by an AI assistant (Claude Code).
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from stokes import data, harness, models
from stokes import transformer as tr

SAMPLE_SEED = 20261216  # published seed of the fixed training sample (#37)
ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    name: str
    n: int = 128
    steps: int = 2000
    train_pool: int = 1000  # training trajectories the sample is drawn from
    sample_trajectories: int = 50  # fixed training sample (#37)
    sample_steps: int = 20
    validation: int = 100
    validation_steps: int = 20  # validation pairs per validation trajectory (for choosing a trial)
    test: int = 100
    starts: tuple = (500, 1000, 1500)
    horizons: tuple = harness.HORIZONS
    epochs: int = harness.EPOCH_LIMIT
    trials: tuple = tuple(harness.TRIALS)
    seeds: int = harness.MIN_SEEDS
    sensor_spacing: int = 8
    master_seed: int = 2026
    region: int = 16
    a1_widths: tuple = (32, 64, 128, 256)  # A1's width search (design record)
    a3_chunk: int = 16  # fields per chunk of A3's training step (memory only; the same step)
    a6_widths: tuple = tr.A6_WIDTHS  # A6's width search (design record, #47)
    a6_chunk: int = 64  # fields per chunk of A6's validation forward (memory only)


CONFIGS = {
    "full": Config("full"),
    # small enough for CI: checks that the driver runs end to end; never a result
    "ci": Config("ci", n=16, steps=40, train_pool=6, sample_trajectories=3, sample_steps=4, validation=2,
                 validation_steps=4, test=2, starts=(12,), horizons=(1, 4, 16), epochs=2,
                 trials=((1e-3, 16), (1e-2, 16)), seeds=2, sensor_spacing=4, region=8, a1_widths=(4, 8),
                 a3_chunk=2, a6_widths=(4, 8), a6_chunk=2),
}


def training_sample(cfg: Config, levels: int) -> list:
    """The fixed sample: (trajectory index, step) pairs, the same for every arm of a field, from the published seed.
    Steps leave room for the earlier time levels and the next step."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SAMPLE_SEED, cfg.n, cfg.steps])))
    trajs = sorted(int(i) for i in rng.choice(cfg.train_pool, size=cfg.sample_trajectories, replace=False))
    out = []
    lo = 1  # the same for heat and waves, so both fields' samples are drawn alike
    for i in trajs:
        steps = sorted(int(t) for t in rng.choice(np.arange(lo, cfg.steps), size=cfg.sample_steps, replace=False))
        out.extend((i, t) for t in steps)
    return out


def _fields_at(s: data.Scenario, wanted: set) -> dict:
    keep = {}
    for t, u in enumerate(data.trajectory(s)):
        if t in wanted:
            keep[t] = u
        if t >= max(wanted):
            break
    return keep


def gather(cfg: Config, kind: str, split: str, picks: list, levels: int) -> list:
    """For each (trajectory, step): (history newest first, source at the step, next field)."""
    by_traj = {}
    for i, t in picks:
        by_traj.setdefault(i, []).append(t)
    out = []
    for i, ts in sorted(by_traj.items()):
        s = data.scenario(kind, cfg.n, cfg.steps, cfg.master_seed, split, i)
        need = {t - k for t in ts for k in range(levels)} | {t + 1 for t in ts}
        f = _fields_at(s, need)
        for t in ts:
            hist = tuple(f[t - k] for k in range(levels))
            out.append((hist, s.source_field(t), f[t + 1]))
    return out


# ---------- arm adapters ----------

def _stack(xs: list, ys: list):
    """np.concatenate of the arrays the callables give, filled into one preallocated array each, so the pieces and
    the whole are not held together (A2's 32.8 million validation rows). Same values as np.concatenate."""
    out = []
    for parts in (xs, ys):
        first = parts[0]()
        whole = np.empty((len(first) * len(parts),) + first.shape[1:])
        whole[:len(first)] = first
        for i, f in enumerate(parts[1:], 1):
            v = f()
            if len(v) != len(first):
                raise ValueError("every item must give the same number of rows")
            whole[i * len(first):(i + 1) * len(first)] = v
        out.append(whole)
    return out[0], out[1]


class Adapter:
    """What an arm supplies to the driver. Defaults fit an arm whose trainable part is one dense network `model.net`."""

    trainable = True

    def widths(self) -> list:
        return [None]

    def parameters(self, model) -> int:
        return model.net.parameters

    def train(self, model, x, y, xv, yv, lr, batch, epochs, seed, checkpoint=None):
        return harness.train(model.net, x, y, xv, yv, lr=lr, batch=batch, epochs=epochs, seed=seed,
                             checkpoint=checkpoint)

    def apply_scales(self, model, scales):
        model.scale_in = np.asarray(scales["scale_in"])
        model.scale_out = scales["scale_out"]

    def arm(self, model, scenario=None):
        return harness.HistoryArm(model, self.levels) if self.levels > 1 else harness.FieldArm(model)


class A2Adapter(Adapter):
    name = "A2"

    def __init__(self, kind: str, cfg: Config):
        self.kind, self.cfg = kind, cfg
        self.levels = 1 if kind == "heat" else 2
        self.faces = data.scenario(kind, cfg.n, cfg.steps, cfg.master_seed, "train", 0).faces()

    def make(self, seed: int, width=None):
        return models.SwarmA2.create(self.faces, seed=seed, levels=self.levels)

    def raw(self, model, items):
        model.scale_in = np.ones(model.net.widths[0])
        model.scale_out = 1.0
        return _stack([lambda h=h, q=q: model.inputs(h if self.levels > 1 else h[0], q) for h, q, _ in items],
                      [lambda h=h, nxt=nxt: (nxt - h[0]).reshape(-1, 1) for h, _, nxt in items])

    def fit_scales(self, model, items) -> dict:
        x, y = self.raw(model, items)
        return {"scale_in": models.fit_scale(x).tolist(), "scale_out": float(np.std(y)) or 1.0}

    def pairs(self, model, items, scales):
        x, y = self.raw(model, items)
        x /= np.asarray(scales["scale_in"])  # in place: the same values as x / scale_in, one copy fewer
        y /= scales["scale_out"]
        return x, y

    def counts(self, model) -> dict:
        cols = model.inference_columns(self.cfg.n, self.cfg.region)
        return {k: v for k, v in cols.items()}


class A1Adapter(Adapter):
    name = "A1"

    def __init__(self, kind: str, cfg: Config):
        self.kind, self.cfg = kind, cfg
        self.levels = 1 if kind == "heat" else 2
        self.faces = data.scenario(kind, cfg.n, cfg.steps, cfg.master_seed, "train", 0).faces()

    def widths(self) -> list:
        return list(self.cfg.a1_widths)

    def make(self, seed: int, width=None):
        return models.GlobalA1.create(self.cfg.n, self.faces, width=width or self.cfg.a1_widths[0],
                                      levels=self.levels, seed=seed)

    def raw(self, model, items):
        x = np.concatenate([models.history_inputs(h[: self.levels], q) for h, q, _ in items])
        y = np.concatenate([(nxt - h[0]).reshape(1, -1) for h, _, nxt in items])
        return x, y

    def fit_scales(self, model, items) -> dict:
        x, y = self.raw(model, items)
        return {"scale_in": models.fit_scale(x).tolist(), "scale_out": float(np.std(y)) or 1.0}

    def pairs(self, model, items, scales):
        x, y = self.raw(model, items)
        x /= np.asarray(scales["scale_in"])  # in place: the same values as x / scale_in, one copy fewer
        y /= scales["scale_out"]
        return x, y

    def counts(self, model) -> dict:
        return model.inference_columns(sensors=len(data.sensors(self.cfg.n, self.cfg.sensor_spacing,
                                                                 self.cfg.master_seed)))


class A5Adapter(Adapter):
    name = "A5"

    def __init__(self, kind: str, cfg: Config):
        self.kind, self.cfg = kind, cfg
        self.levels = 1 if kind == "heat" else 2
        sc = data.scenario(kind, cfg.n, cfg.steps, cfg.master_seed, "train", 0)
        self.faces, self.h, self.dt = sc.faces(), sc.h, sc.dt

    def make(self, seed: int, width=None):
        return models.ClassicalA5.create(self.kind, self.faces, self.h, self.dt, seed=seed)

    def raw(self, model, items):
        model.scale_in = np.ones(model.net.widths[0])
        model.scale_out = 1.0
        xs, ys = [], []
        for h, q, nxt in items:
            c = model.classical(h, q)
            xs.append(model.inputs(h, q, c))
            ys.append((nxt - c).reshape(-1, 1))
        return np.concatenate(xs), np.concatenate(ys)

    def fit_scales(self, model, items) -> dict:
        x, y = self.raw(model, items)
        return {"scale_in": models.fit_scale(x).tolist(), "scale_out": float(np.std(y)) or 1.0}

    def pairs(self, model, items, scales):
        x, y = self.raw(model, items)
        x /= np.asarray(scales["scale_in"])  # in place: the same values as x / scale_in, one copy fewer
        y /= scales["scale_out"]
        return x, y

    def counts(self, model) -> dict:
        return model.inference_columns(self.cfg.n, self.cfg.region)


def a1_parameters(a1_record: dict) -> int:
    """A1's parameters at its chosen width, from its run record."""
    w = a1_record["chosen_trial"]["width"]
    return int(next(t["parameters"] for t in a1_record["trials"] if t["width"] == w))


class A3Adapter(Adapter):
    """A3 (design record, section 3): A2's local model with one more input (its region's correction) and a small
    global model (region means of each time level and of the given source density in, one correction per region
    out), trained jointly. The global model has at most 1/10 of A1's parameters (#29), taken from A1's run record.
    A training sample is one field, as for A1, so a trial's batch size counts fields."""

    name = "A3"

    def __init__(self, kind: str, cfg: Config):
        self.kind, self.cfg = kind, cfg
        self.levels = 1 if kind == "heat" else 2
        self.faces = data.scenario(kind, cfg.n, cfg.steps, cfg.master_seed, "train", 0).faces()
        self.global_limit = None
        self.limit_source = None

    def set_a1(self, a1_record: dict):
        if a1_record["arm"] != "A1" or a1_record["field"] != self.kind or a1_record["config"]["name"] != self.cfg.name:
            raise ValueError("A3 needs the A1 record of the same field and configuration")
        p = a1_parameters(a1_record)
        self.global_limit = p // 10
        self.limit_source = {"rule": "global model parameters <= 1/10 of A1's at its chosen width (#29)",
                             "a1_parameters": p, "a1_width": a1_record["chosen_trial"]["width"],
                             "a1_stokes_commit": a1_record["machine"]["stokes_commit"], "limit": self.global_limit}

    def make(self, seed: int, width=None):
        if self.global_limit is None:
            raise ValueError("A3 needs A1's run record first (set_a1)")
        return models.SwarmA3.create(self.cfg.n, self.cfg.region, self.faces, self.global_limit, levels=self.levels,
                                     seed=seed)

    def parameters(self, model) -> int:
        return model.local.parameters + model.glob.parameters

    def _hist(self, h):
        return h[: self.levels]

    def fit_scales(self, model, items) -> dict:
        model.scale_g = np.ones_like(model.scale_g)
        base = np.concatenate([model._a2().inputs(self._hist(h), q) for h, q, _ in items])
        glob = np.concatenate([model.global_inputs(self._hist(h), q) for h, q, _ in items])
        y = np.concatenate([(nxt - h[0]).reshape(-1) for h, _, nxt in items])
        return {"scale_in": models.fit_scale(base).tolist() + [1.0], "scale_g": models.fit_scale(glob).tolist(),
                "scale_out": float(np.std(y)) or 1.0}

    def apply_scales(self, model, scales):
        model.scale_in = np.asarray(scales["scale_in"])
        model.scale_g = np.asarray(scales["scale_g"])
        model.scale_out = scales["scale_out"]

    def pairs(self, model, items, scales):
        """One sample per field: (scaled base inputs, scaled global inputs, scaled targets)."""
        si = np.asarray(scales["scale_in"])[:-1]
        out = [(model._a2().inputs(self._hist(h), q) / si, model.global_inputs(self._hist(h), q),
                ((nxt - h[0]).reshape(-1, 1)) / scales["scale_out"]) for h, q, nxt in items]
        return out, None

    def train(self, model, x, y, xv, yv, lr, batch, epochs, seed, checkpoint=None):
        opt_l, opt_g = models.Adam(lr=lr), models.Adam(lr=lr)

        def body(rng):
            order = rng.permutation(len(x))
            ops = 0
            for a in range(0, len(x), batch):
                part = [x[i] for i in order[a:a + batch]]
                models.a3_train_step(model, opt_l, opt_g, part, chunk=self.cfg.a3_chunk)
                ops += models.a3_train_step_flops(model, len(part))
            return ops

        return harness.epoch_loop(epochs, seed, {"local": model.local, "glob": model.glob, "opt_l": opt_l,
                                                 "opt_g": opt_g}, body,
                                  lambda: models.a3_loss(model, xv, chunk=self.cfg.a3_chunk), checkpoint)

    def arm(self, model, scenario=None):
        return harness.HistoryArm(model, self.levels) if self.levels > 1 else harness.FieldArm(model)

    def counts(self, model) -> dict:
        cols = model.inference_columns()
        cols["parameters"] = self.parameters(model)
        return cols

    def extra(self) -> dict:
        return {"global_limit": self.limit_source, "batch_unit": "fields (one training sample is one field, as A1)",
                "chunk_fields": self.cfg.a3_chunk}


class A6Adapter(Adapter):
    """A6 (design record, G2; #47): a transformer over region tokens. A training sample is one field, as for A1 and
    A3, so a trial's batch size counts fields. Its width is searched as A1's, over A6's own widths."""

    name = "A6"
    width_rule = "smallest of A6's widths whose chosen trial (seed 0) reaches validation e_num <= epsilon (#47)"

    def __init__(self, kind: str, cfg: Config):
        self.kind, self.cfg = kind, cfg
        self.levels = 1 if kind == "heat" else 2
        self.faces = data.scenario(kind, cfg.n, cfg.steps, cfg.master_seed, "train", 0).faces()

    def widths(self) -> list:
        return list(self.cfg.a6_widths)

    def make(self, seed: int, width=None):
        return tr.TokenA6.create(self.cfg.n, self.cfg.region, self.faces, d=width or self.cfg.a6_widths[0],
                                 levels=self.levels, seed=seed)

    def raw(self, model, items):
        model.scale_in = np.ones(model.net.n_in)
        model.scale_out = 1.0
        x = np.concatenate([model.inputs(h[: self.levels], q) for h, q, _ in items])
        y = np.concatenate([model.to_tokens(nxt - h[0])[None] for h, _, nxt in items])
        return x, y

    def fit_scales(self, model, items) -> dict:
        x, y = self.raw(model, items)
        return {"scale_in": models.fit_scale(x.reshape(-1, x.shape[-1])).tolist(), "scale_out": float(np.std(y)) or 1.0}

    def pairs(self, model, items, scales):
        x, y = self.raw(model, items)
        x /= np.asarray(scales["scale_in"])  # in place: the same values as x / scale_in, one copy fewer
        y /= scales["scale_out"]
        return x, y

    def train(self, model, x, y, xv, yv, lr, batch, epochs, seed, checkpoint=None):
        opt = models.Adam(lr=lr)
        ch = self.cfg.a6_chunk

        def body(rng):
            order = rng.permutation(len(x))
            ops = 0
            for a in range(0, len(x), batch):
                idx = order[a:a + batch]
                tr.train_step(model.net, opt, x[idx], y[idx])
                ops += tr.train_step_flops(model.net, len(idx))
            return ops

        def validation():
            sq = sum(float(np.sum((model.net.forward(xv[b:b + ch])[0] - yv[b:b + ch]) ** 2))
                     for b in range(0, len(xv), ch))
            return sq / yv.size

        return harness.epoch_loop(epochs, seed, {"net": model.net, "opt": opt}, body, validation, checkpoint)

    def counts(self, model) -> dict:
        return model.inference_columns()


class A4Arm:
    """A4 (and A4g, with A3's swarm as `a2`) as an arm of the harness. The state is (history newest first, the field before the last step or None).
    Rule (a): one mask per scenario. Rule (b): before each step, the regions whose mean absolute change from the
    field before the last step to the current field (after nudging) is below the stored threshold are solved
    classically; at the first step there is no last step, so every region is learned. The arm counts the regions and
    region-steps it solved classically."""

    def __init__(self, a2, kind, scenario, region, rule, threshold=None):
        self.kind, self.rule, self.threshold, self.s = kind, rule, threshold, region
        n = scenario.n
        p = n // region
        mask = (models.region_mask_from_sources(n, region, scenario.sources, scenario.dt, scenario.steps)
                if rule == "a" else np.zeros((p, p), dtype=bool))
        self.a4 = models.SwarmA4(a2, kind, scenario.h, scenario.dt, region, mask)
        self.levels = a2.levels
        self.region_steps = 0
        self.classical_region_steps = 0

    def start(self, u):
        u = np.array(u, dtype=np.float64)
        return (tuple(u.copy() for _ in range(self.levels)), None)

    def step(self, state, q):
        hist, prev = state
        if self.rule == "b":
            p = hist[0].shape[0] // self.s
            self.a4.mask = (models.region_mask_from_change(prev, hist[0], self.s, self.threshold)
                            if prev is not None else np.zeros((p, p), dtype=bool))
        self.region_steps += self.a4.mask.size
        self.classical_region_steps += int(self.a4.mask.sum())
        new = self.a4.step(hist if self.levels > 1 else hist[0], q)
        return ((new,) + hist[:-1], hist[0].copy())

    def field(self, state):
        return state[0][0]

    def nudge(self, state, positions, readings, gamma):
        hist, prev = state
        return ((harness.nudge(hist[0], positions, readings, gamma),) + hist[1:], prev)

    def copy(self, state):
        hist, prev = state
        return (tuple(h.copy() for h in hist), None if prev is None else prev.copy())


class _ClassicalRegions:
    """What A4 and A4g share: the regions chosen by rule (a) or rule (b) are solved by Dyne's stencil with no
    correction; the rest are the base arm's (A2 for A4, A3 for A4g). Rule (b)'s threshold comes from the fixed
    training sample's trajectories (every step of each), is computed once and stored with the run."""

    rule = "a"

    def _init_rules(self, prefix: str):
        self.name = prefix + self.rule
        self.threshold = None
        self.shares = []  # per evaluated scenario: the arm, which counts its region-steps
        if self.rule == "b":
            trajs = sorted({i for i, _ in training_sample(self.cfg, self.levels)})
            fields = [list(data.trajectory(data.scenario(self.kind, self.cfg.n, self.cfg.steps, self.cfg.master_seed,
                                                         "train", i))) for i in trajs]
            self.threshold = models.rule_b_threshold(fields)

    def arm(self, model, scenario=None):
        a = A4Arm(model, self.kind, scenario, self.cfg.region, self.rule, self.threshold)
        self.shares.append(a)
        return a

    def classical_share(self) -> float:
        done = [a for a in self.shares if a.region_steps]
        return float(np.mean([a.classical_region_steps / a.region_steps for a in done])) if done else 0.0

    def rule_details(self) -> dict:
        per = [{"region_steps": a.region_steps, "classical_region_steps": a.classical_region_steps,
                "share": a.classical_region_steps / a.region_steps if a.region_steps else 0.0} for a in self.shares]
        return {"rule": self.rule,
                "rule_text": ("(a) regions in which no given source is ever placed during the run" if self.rule == "a"
                              else "(b) regions whose mean absolute change over the last step is below "
                                   f"{models.RULE_B_FRACTION:.0%} of the training set's mean absolute change per step"),
                "rule_b_threshold": self.threshold, "rule_b_fraction": models.RULE_B_FRACTION if self.rule == "b"
                else None, "per_scenario_classical_share": per,
                "note": "shares of the last evaluation (the last seed on the test set); classical regions count "
                        "inference only"}


class A4Adapter(_ClassicalRegions, A2Adapter):
    """A4 (design record, section 3; measure 4): A2's swarm, trained exactly as A2 (the same sample, trials and
    seeds), with the regions chosen by rule (a) or rule (b) solved by Dyne's stencil and no correction. Only the
    evaluation differs from A2; `derive` evaluates A2's saved models instead of training them again (#100)."""

    def __init__(self, kind: str, cfg: Config):
        super().__init__(kind, cfg)
        self._init_rules("A4")

    def extra(self) -> dict:
        return self.rule_details()

    def counts(self, model) -> dict:
        n, s = self.cfg.n, self.cfg.region
        per_classical = models.HEAT_POINT_FLOPS if self.kind == "heat" else models.WAVE_POINT_FLOPS
        per_learned = models.dense_flops(model.net.widths, 1)
        share = self.classical_share()
        return {"total": n * n * (share * per_classical + (1 - share) * per_learned), "central": 0,
                "largest_edge": s * s * per_learned, "classical_share": share,
                "parameters": model.net.parameters,
                "note": "total at the measured mean share of region-steps solved classically; the largest edge "
                        "region is a learned one"}


class A4bAdapter(A4Adapter):
    rule = "b"


class A4gAdapter(_ClassicalRegions, A3Adapter):
    """A4g (design record, section 1a; #96, #100): A3's trained swarm and global model, unchanged, with the regions
    chosen by A4's rule (a) or (b) solved by Dyne's stencil. A classical region takes no correction but still sends
    its region means to the global model (the global model sees the whole field, as in A3). Nothing is retrained:
    the arm is evaluated from A3's saved models with `derive`. Through `run` it would train exactly as A3."""

    def __init__(self, kind: str, cfg: Config):
        super().__init__(kind, cfg)
        self._init_rules("A4g")

    def extra(self) -> dict:
        return {**A3Adapter.extra(self), **self.rule_details()}

    def counts(self, model) -> dict:
        n, s = self.cfg.n, self.cfg.region
        per_classical = models.HEAT_POINT_FLOPS if self.kind == "heat" else models.WAVE_POINT_FLOPS
        per_learned = models.dense_flops(model.local.widths, 1)
        central = models.dense_flops(model.glob.widths, 1)
        share = self.classical_share()
        return {"total": n * n * (share * per_classical + (1 - share) * per_learned) + central, "central": central,
                "largest_edge": s * s * per_learned, "classical_share": share,
                "parameters": self.parameters(model),
                "note": "total at the measured mean share of region-steps solved classically, plus the global "
                        "model once per step; the largest edge region is a learned one"}


class A4gbAdapter(A4gAdapter):
    rule = "b"


class ReferenceAdapter(Adapter):
    """R: the classical reference alone (Dyne's 128² stencil against the 2x finer truth); nothing to train."""

    name = "R"
    trainable = False

    def __init__(self, kind: str, cfg: Config):
        self.kind, self.cfg = kind, cfg
        self.levels = 1 if kind == "heat" else 2

    def make(self, seed: int, width=None):
        return None

    def arm(self, model, scenario=None):
        return harness.ReferenceArm(scenario)

    def counts(self, model) -> dict:
        per = models.HEAT_POINT_FLOPS if self.kind == "heat" else models.WAVE_POINT_FLOPS
        n, s = self.cfg.n, self.cfg.region
        return {"total": n * n * per, "central": 0, "largest_edge": s * s * per, "parameters": 0}


ARMS = {"A1": A1Adapter, "A2": A2Adapter, "A3": A3Adapter, "A4a": A4Adapter, "A4b": A4bAdapter,
        "A4ga": A4gAdapter, "A4gb": A4gbAdapter, "A5": A5Adapter,
        "A6": A6Adapter, "R": ReferenceAdapter}


# ---------- saving and resuming, parallel processes ----------

_POOL_FN = {}


def _pool_work(i):
    return _POOL_FN["fn"](i)


class _Store:
    """Saved pieces of one run (JSON per piece, pickled models), keyed by name. Without a directory nothing is saved.
    A directory holds one arm, field and configuration only: a mismatch is refused."""

    def __init__(self, state_dir, arm, kind, cfg, checkpoint_seconds=300.0, progress=False):
        self.dir = Path(state_dir) if state_dir else None
        self.checkpoint_seconds, self.progress = checkpoint_seconds, progress
        if self.dir is None:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        ident = {"arm": arm, "field": kind, "config": json.loads(json.dumps(asdict(cfg)))}
        f = self.dir / "run.json"
        if f.exists():
            if json.loads(f.read_text()) != ident:
                raise ValueError(f"{self.dir} holds another run")
        else:
            f.write_text(json.dumps(ident, indent=1))

    def _path(self, key):
        return self.dir / f"{key}.json"

    def has(self, key) -> bool:
        return self.dir is not None and self._path(key).exists()

    def load(self, key):
        return json.loads(self._path(key).read_text())

    def put(self, key, value):
        if self.dir is not None:
            tmp = self._path(key).with_suffix(".tmp")
            tmp.write_text(json.dumps(value))
            os.replace(tmp, self._path(key))  # whole pieces only, even if stopped while writing
        return json.loads(json.dumps(value))  # the same types whether saved or not (tuples become lists)

    def get(self, key, fn):
        if self.has(key):
            return self.load(key)
        v = self.put(key, fn())
        self.drop_checkpoint(key)
        return v

    def checkpoint(self, key):
        """A checkpoint for the training of piece `key`, or None without a directory or a key."""
        if self.dir is None or key is None:
            return None
        return harness.Checkpoint(self.dir / f"{key}.ckpt", self.checkpoint_seconds, self.progress)

    def drop_checkpoint(self, key):
        if self.dir is not None and (self.dir / f"{key}.ckpt").exists():
            os.remove(self.dir / f"{key}.ckpt")  # the piece itself is saved

    def get_pickle(self, key, fn):
        """Large inputs (gathered fields), pickled; computed once per directory."""
        import pickle
        if self.dir is None:
            return fn()
        f = self.dir / f"{key}.pkl"
        if f.exists():
            with open(f, "rb") as h:
                return pickle.load(h)
        v = fn()
        tmp = self.dir / f"{key}.pkl.tmp"
        with open(tmp, "wb") as h:
            pickle.dump(v, h, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, f)
        return v

    def many(self, keys, fn, jobs):
        """fn(i) for every key not saved yet, in `jobs` processes (fork) when jobs > 1; saved as each finishes."""
        todo = [i for i, k in enumerate(keys) if not self.has(k)]
        done = {}
        if jobs > 1 and len(todo) > 1:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            _POOL_FN["fn"] = fn
            # ProcessPoolExecutor raises BrokenProcessPool when a worker dies (e.g. out of memory), where
            # multiprocessing.Pool.imap would wait for ever (#71).
            with ProcessPoolExecutor(min(jobs, len(todo)), mp_context=mp.get_context("fork")) as pool:
                for i, v in zip(todo, pool.map(_pool_work, todo)):
                    done[i] = self.put(keys[i], v)
                    self.drop_checkpoint(keys[i])
        else:
            for i in todo:
                done[i] = self.put(keys[i], fn(i))
                self.drop_checkpoint(keys[i])
        return [done[i] if i in done else self.load(k) for i, k in enumerate(keys)]

    def save_model(self, key, model):
        if self.dir is not None:
            import pickle
            tmp = self.dir / f"{key}.tmp"
            with open(tmp, "wb") as f:
                pickle.dump(model, f)
            os.replace(tmp, self.dir / f"{key}.pkl")


# ---------- the driver ----------

TIE = 1e-12  # coordinator's decision on #57


def choose_trial(trials: list) -> tuple:
    """The rule fixed on #57: the lowest final validation loss (one-step prediction) on seed 0; trials within 1e-12 of
    the lowest go to fewer parameters, then to the lower index. Returns (index, whether the tie-break was used)."""
    best = min(t["final_validation_loss"] for t in trials)
    near = [k for k, t in enumerate(trials) if t["final_validation_loss"] - best <= TIE]
    if len(near) == 1:
        return near[0], False
    return min(near, key=lambda k: (trials[k]["parameters"], k)), True


def machine() -> dict:
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:  # noqa: BLE001 — a record without git still says so
            return "unknown"

    return {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
            "cpus": os.cpu_count(), "python": platform.python_version(), "numpy": np.__version__,
            "stokes_commit": git("rev-parse", "HEAD"),
            "dyne_pin": (ROOT / "tools" / "DYNE_REV").read_text().strip(),
            "blas_threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                            "MKL_NUM_THREADS")}}


def _evaluate_all(ad, model, kind, cfg, split, count, horizons):
    positions = data.sensors(cfg.n, cfg.sensor_spacing, cfg.master_seed)
    per_traj = []
    for i in range(count):
        sc = data.scenario(kind, cfg.n, cfg.steps, cfg.master_seed, split, i)
        per_traj.append(harness.evaluate(ad.arm(model, sc), sc, list(data.trajectory(sc)), positions,
                                         list(cfg.starts), horizons))
    return {str(k): float(np.mean([e[k] for e in per_traj])) for k in horizons}


def run(arm_name: str, kind: str, cfg: Config, out_path: str | None = None, a1_record: dict | None = None,
        state_dir: str | None = None, jobs: int = 1, checkpoint_seconds: float = 300.0,
        progress: bool = False) -> dict:
    """`a1_record`: A1's run record of the same field and configuration; A3 needs it for its global model's limit.
    `state_dir`: where each finished trial, width check and seed (with its trained model) is saved; a run started
    again with the same directory continues from what is there. `jobs`: processes that train trials (then seeds) at
    the same time; the record does not depend on it. `checkpoint_seconds`: how often a training in progress is
    saved, so that it continues from its last saved epoch (the same result as without stopping). The gathered
    training and validation fields are saved in the directory too. `progress`: print a line at each checkpoint."""
    t0 = time.time()
    ad = ARMS[arm_name](kind, cfg)
    if hasattr(ad, "set_a1"):
        if a1_record is None:
            raise ValueError("A3 needs A1's run record (a1_record)")
        ad.set_a1(a1_record)
    record = {"arm": arm_name, "field": kind, "config": asdict(cfg), "machine": machine(),
              "error_label": "error against the 2x finer reference (numerical)", "sample_seed": SAMPLE_SEED,
              "status": "not a result until the design record's validity conditions are checked for this run",
              "written_by": "stokes run driver (AI assistant, Claude Code)"}

    if not ad.trainable:  # #57, condition 4: no trial step for an arm without trainable parameters
        model = ad.make(0)
        errors = _evaluate_all(ad, model, kind, cfg, "test", cfg.test, cfg.horizons)
        record.update({"trials": [], "trial_step": "skipped: no trainable parameters (#57, condition 4)",
                       "seeds": [{"seed": None, "errors": errors, "note": "deterministic; one evaluation",
                                  "first_horizon_over_epsilon": harness.first_horizon_over(
                                      {int(k): v for k, v in errors.items()})}],
                       "summary": {k: harness.summary([v]) for k, v in errors.items()},
                       "counts": ad.counts(model)})
    else:
        sample = training_sample(cfg, ad.levels)
        store = _Store(state_dir, arm_name, kind, cfg, checkpoint_seconds, progress)
        train_items = store.get_pickle(f"items-train-l{ad.levels}", lambda: gather(cfg, kind, "train", sample,
                                                                                  ad.levels))
        vrng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SAMPLE_SEED, 1])))
        vpicks = [(i, int(t)) for i in range(cfg.validation)
                  for t in sorted(vrng.choice(np.arange(1, cfg.steps), size=cfg.validation_steps, replace=False))]
        val_items = store.get_pickle(f"items-validation-l{ad.levels}", lambda: gather(cfg, kind, "validation",
                                                                                     vpicks, ad.levels))

        def train_one(width, lr, batch, seed, scales, key=None):
            model = ad.make(seed, width)
            ad.apply_scales(model, scales)
            x, y = ad.pairs(model, train_items, scales)
            xv, yv = ad.pairs(model, val_items, scales)
            ad.apply_scales(model, scales)  # pairs() may reset them (raw() builds unscaled inputs); #82
            curve = ad.train(model, x, y, xv, yv, lr, batch, cfg.epochs, seed, checkpoint=store.checkpoint(key))
            return model, curve

        widths = ad.widths()
        search = []
        for width in widths:
            scales = store.get(f"scales-w{width}", lambda: ad.fit_scales(ad.make(0, width), train_items))

            def trial(k, width=width, scales=scales):
                lr, batch = cfg.trials[k]
                model, curve = train_one(width, lr, batch, 0, scales, key=f"trial-w{width}-{k}")
                return {"width": width, "lr": lr, "batch": batch, "seed": 0, "curve": curve.rows,
                        "final_validation_loss": curve.rows[-1][2], "parameters": ad.parameters(model)}

            trials = store.many([f"trial-w{width}-{k}" for k in range(len(cfg.trials))], trial, jobs)
            chosen, tie_break = choose_trial(trials)
            entry = {"width": width, "scales": scales, "trials": trials, "chosen": chosen, "tie_break_used": tie_break}
            if len(widths) > 1:  # width search (A1, A6): validation forecasts of the chosen trial

                def check(width=width, scales=scales, chosen=chosen):
                    lr, batch = cfg.trials[chosen]
                    model, _ = train_one(width, lr, batch, 0, scales, key=f"check-w{width}")
                    k = 64 if 64 in cfg.horizons else max(cfg.horizons)
                    verr = _evaluate_all(ad, model, kind, cfg, "validation", cfg.validation, (k,))[str(k)]
                    return {"validation_horizon": k, "validation_error": verr,
                            "reaches_epsilon": verr <= harness.EPSILON}

                entry.update(store.get(f"check-w{width}", check))
            search.append(entry)
            if len(widths) > 1 and entry["reaches_epsilon"]:
                break
        if len(widths) > 1:
            picked = next((e for e in search if e["reaches_epsilon"]), search[-1])
            record["width_search"] = {
                "rule": getattr(ad, "width_rule", "smallest width whose chosen trial (seed 0) reaches validation "
                                                  "e_num <= epsilon (#29, #37)"),
                "reached": bool(picked["reaches_epsilon"]), "width": picked["width"],
                "note": None if picked["reaches_epsilon"] else "no width reached epsilon; the widest is used and "
                                                                "this is reported as such"}
        else:
            picked = search[0]
        width, scales, chosen = picked["width"], picked["scales"], picked["chosen"]
        lr, batch = cfg.trials[chosen]

        def one_seed(seed):
            model, curve = train_one(width, lr, batch, seed, scales, key=f"seed-{seed}")
            if hasattr(ad, "shares"):
                ad.shares = []
            errors = _evaluate_all(ad, model, kind, cfg, "test", cfg.test, cfg.horizons)
            out = {"seed": seed, "curve": curve.rows, "errors": errors,
                   "first_horizon_over_epsilon": harness.first_horizon_over({int(k): v for k, v in errors.items()}),
                   "counts": ad.counts(model)}
            if hasattr(ad, "extra"):
                out["arm_details"] = ad.extra()
            store.save_model(f"model-seed{seed}", model)
            return out

        seeds = store.many([f"seed-{k}" for k in range(cfg.seeds)], one_seed, jobs)
        last = seeds[-1]
        if "arm_details" in last:
            details = last.pop("arm_details")
            for s_ in seeds:
                s_.pop("arm_details", None)
            record["arm_details"] = details
        counts = last["counts"]
        for s_ in seeds:
            s_.pop("counts", None)
        record.update({
            "training_sample": sample, "scales": scales,
            "trials": [t for e in search for t in e["trials"]],
            "chosen_trial": {"width": width, "index": chosen, "lr": lr, "batch": batch,
                             "rule": "lowest final validation loss (one-step), seed 0; ties within 1e-12 to fewer "
                                     "parameters, then lower index (#57)",
                             "tie_break_used": picked["tie_break_used"]},
            "seeds": seeds, "summary": {k: harness.summary([s["errors"][k] for s in seeds]) for k in seeds[0]["errors"]},
            "counts": counts})
        if state_dir:
            record["state_dir_models"] = sorted(str(p_) for p_ in Path(state_dir).glob("model-seed*.pkl"))
    if hasattr(ad, "extra") and "arm_details" not in record:
        record["arm_details"] = ad.extra()
    record["wall_clock_seconds_for_reference_only"] = time.time() - t0
    if out_path:
        with open(out_path, "w") as f:
            json.dump(record, f, indent=1)
    return record


def reevaluate(record: dict, state_dir: str, jobs: int = 1, reason: str = "") -> dict:
    """The record with every seed evaluated again from its saved model, after applying the record's fitted scales
    (#82, #84: models trained before #82 were evaluated and saved with unit scales; their networks are right). The
    corrected models are saved back. Only the seeds' errors, first horizons over ε and the summary change."""
    import copy
    import pickle
    if record["arm"] not in ("A2", "A5", "A6"):  # A4's per-seed shares (arm_details) would need recomputing too
        raise ValueError("re-evaluation is implemented for A2, A5 and A6 (no full run of A4a/A4b existed before #82)")
    ad = ARMS[record["arm"]](record["field"], CONFIGS[record["config"]["name"]])
    cfg, kind = ad.cfg, record["field"]
    store = _Store(state_dir, record["arm"], kind, cfg)

    def one(k):
        with open(Path(state_dir) / f"model-seed{k}.pkl", "rb") as f:
            model = pickle.load(f)
        ad.apply_scales(model, record["scales"])
        errors = _evaluate_all(ad, model, kind, cfg, "test", cfg.test, cfg.horizons)
        store.save_model(f"model-seed{k}", model)
        return {"errors": errors,
                "first_horizon_over_epsilon": harness.first_horizon_over({int(h): v for h, v in errors.items()})}

    seeds = [s["seed"] for s in record["seeds"]]
    # saved per seed as it finishes (reeval-seed-{k}.json), so a stopped re-evaluation continues (#86)
    new = store.many([f"reeval-seed-{k}" for k in seeds], lambda i: one(seeds[i]), jobs)
    out = copy.deepcopy(record)
    for s_, n_ in zip(out["seeds"], new):
        s_.update(n_)
    out["summary"] = {h: harness.summary([s["errors"][h] for s in out["seeds"]]) for h in out["seeds"][0]["errors"]}
    out["reevaluated"] = {"stokes_commit": machine()["stokes_commit"],
                          "reason": reason or "models evaluated with unit scales before #82; re-evaluated with the "
                                              "record's fitted scales (#84); networks, curves, trials unchanged"}
    return out


# ---------- arms evaluated from another arm's trained models (#100) ----------

DERIVED_FROM = {"A4a": "A2", "A4b": "A2", "A4ga": "A3", "A4gb": "A3"}


def derive(arm_name: str, base_record: dict, base_state_dir: str, state_dir: str | None = None,
           out_path: str | None = None, jobs: int = 1) -> dict:
    """The record of `arm_name` (A4a, A4b, A4ga or A4gb) evaluated from the base arm's saved models (A2's for A4,
    A3's for A4g), with nothing trained again (#96, #100). Before a model is used, it must reproduce its base
    record: evaluated as the base arm, its horizon-1 test error must equal the record's bit for bit, or the
    derivation stops. The SHA-256 of each model file is stored with the record. `state_dir` (not the base's) keeps
    each finished seed, so a stopped derivation continues."""
    import hashlib
    import pickle
    base = DERIVED_FROM.get(arm_name)
    if base is None:
        raise ValueError(f"{arm_name} is not evaluated from another arm's models")
    if base_record["arm"] != base:
        raise ValueError(f"{arm_name} needs {base}'s run record, not {base_record['arm']}'s")
    t0 = time.time()
    kind, cfg = base_record["field"], CONFIGS[base_record["config"]["name"]]
    if json.loads(json.dumps(asdict(cfg))) != json.loads(json.dumps(base_record["config"])):
        raise ValueError("the base record's configuration differs from this code's")
    ad, base_ad = ARMS[arm_name](kind, cfg), ARMS[base](kind, cfg)
    if hasattr(ad, "limit_source"):
        ad.limit_source = base_record.get("arm_details", {}).get("global_limit")
    store = _Store(state_dir, arm_name, kind, cfg)
    seeds = [s["seed"] for s in base_record["seeds"]]

    def one(i):
        k = seeds[i]
        blob = (Path(base_state_dir) / f"model-seed{k}.pkl").read_bytes()
        model = pickle.loads(blob)
        base_ad.apply_scales(model, base_record["scales"])
        again = _evaluate_all(base_ad, model, kind, cfg, "test", cfg.test, (1,))["1"]
        if again != base_record["seeds"][i]["errors"]["1"]:
            raise ValueError(f"model-seed{k}.pkl does not reproduce {base}'s record (horizon 1: {again!r} != "
                             f"{base_record['seeds'][i]['errors']['1']!r})")
        ad.shares = []
        errors = _evaluate_all(ad, model, kind, cfg, "test", cfg.test, cfg.horizons)
        return {"seed": k, "model_sha256": hashlib.sha256(blob).hexdigest(), "errors": errors,
                "first_horizon_over_epsilon": harness.first_horizon_over({int(h): v for h, v in errors.items()}),
                "counts": ad.counts(model), "arm_details": ad.extra()}

    done = store.many([f"derived-seed-{k}" for k in seeds], one, jobs)
    details, counts = done[-1]["arm_details"], done[-1]["counts"]
    for s_ in done:
        s_.pop("arm_details", None)
        s_.pop("counts", None)
    record = {"arm": arm_name, "field": kind, "config": base_record["config"], "machine": machine(),
              "error_label": base_record["error_label"], "sample_seed": base_record["sample_seed"],
              "status": "not a result until the design record's validity conditions are checked for this run",
              "written_by": "stokes run driver (AI assistant, Claude Code)",
              "derived_from": {"arm": base, "stokes_commit": base_record["machine"]["stokes_commit"],
                               "rule": "evaluation only: the base arm's trained models, unchanged; each reproduces "
                                       "its base record's horizon-1 test error bit for bit before use (#100)"},
              "training_sample": base_record["training_sample"], "scales": base_record["scales"],
              "trials": [], "trial_step": f"not trained: {base}'s trials and chosen trial (see derived_from)",
              "chosen_trial": base_record["chosen_trial"], "seeds": done,
              "summary": {h: harness.summary([s["errors"][h] for s in done]) for h in done[0]["errors"]},
              "counts": counts, "arm_details": details,
              "wall_clock_seconds_for_reference_only": time.time() - t0}
    if out_path:
        with open(out_path, "w") as f:
            json.dump(record, f, indent=1)
    return record
