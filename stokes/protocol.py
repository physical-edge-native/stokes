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


CONFIGS = {
    "full": Config("full"),
    # small enough for CI: checks that the driver runs end to end; never a result
    "ci": Config("ci", n=16, steps=40, train_pool=6, sample_trajectories=3, sample_steps=4, validation=2,
                 validation_steps=4, test=2, starts=(12,), horizons=(1, 4, 16), epochs=2,
                 trials=((1e-3, 16), (1e-2, 16)), seeds=2, sensor_spacing=4, region=8),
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

class A2Adapter:
    name = "A2"

    def __init__(self, kind: str, cfg: Config):
        self.kind, self.cfg = kind, cfg
        self.levels = 1 if kind == "heat" else 2
        self.faces = data.scenario(kind, cfg.n, cfg.steps, cfg.master_seed, "train", 0).faces()

    def make(self, seed: int):
        return models.SwarmA2.create(self.faces, seed=seed, levels=self.levels)

    def raw(self, model, items):
        model.scale_in = np.ones(model.net.widths[0])
        model.scale_out = 1.0
        x = np.concatenate([model.inputs(h if self.levels > 1 else h[0], q) for h, q, _ in items])
        y = np.concatenate([(nxt - h[0]).reshape(-1, 1) for h, _, nxt in items])
        return x, y

    def fit_scales(self, model, items) -> dict:
        x, y = self.raw(model, items)
        return {"scale_in": models.fit_scale(x).tolist(), "scale_out": float(np.std(y)) or 1.0}

    def apply_scales(self, model, scales):
        model.scale_in = np.asarray(scales["scale_in"])
        model.scale_out = scales["scale_out"]

    def pairs(self, model, items, scales):
        x, y = self.raw(model, items)
        return x / np.asarray(scales["scale_in"]), y / scales["scale_out"]

    def arm(self, model):
        return harness.HistoryArm(model, self.levels) if self.levels > 1 else harness.FieldArm(model)

    def counts(self, model) -> dict:
        cols = model.inference_columns(self.cfg.n, self.cfg.region)
        return {k: v for k, v in cols.items()}


ARMS = {"A2": A2Adapter}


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
            "dyne_pin": (ROOT / "tools" / "DYNE_REV").read_text().strip()}


def run(arm_name: str, kind: str, cfg: Config, out_path: str | None = None) -> dict:
    t0 = time.time()
    ad = ARMS[arm_name](kind, cfg)
    sample = training_sample(cfg, ad.levels)
    train_items = gather(cfg, kind, "train", sample, ad.levels)
    vrng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SAMPLE_SEED, 1])))
    vpicks = [(i, int(t)) for i in range(cfg.validation)
              for t in sorted(vrng.choice(np.arange(1, cfg.steps), size=cfg.validation_steps, replace=False))]
    val_items = gather(cfg, kind, "validation", vpicks, ad.levels)
    scales = ad.fit_scales(ad.make(0), train_items)  # training sample only

    def train_one(lr, batch, seed):
        model = ad.make(seed)
        ad.apply_scales(model, scales)
        x, y = ad.pairs(model, train_items, scales)
        xv, yv = ad.pairs(model, val_items, scales)
        curve = harness.train(model.net, x, y, xv, yv, lr=lr, batch=batch, epochs=cfg.epochs, seed=seed)
        return model, curve

    trials = []
    for lr, batch in cfg.trials:
        model, curve = train_one(lr, batch, 0)
        trials.append({"lr": lr, "batch": batch, "seed": 0, "curve": curve.rows,
                       "final_validation_loss": curve.rows[-1][2], "parameters": model.net.parameters})
    chosen, tie_break = choose_trial(trials)
    lr, batch = cfg.trials[chosen]

    positions = data.sensors(cfg.n, cfg.sensor_spacing, cfg.master_seed)
    tests = [data.scenario(kind, cfg.n, cfg.steps, cfg.master_seed, "test", i) for i in range(cfg.test)]
    test_fields = [list(data.trajectory(s)) for s in tests]
    seeds = []
    for seed in range(cfg.seeds):
        model, curve = train_one(lr, batch, seed)
        per_traj = [harness.evaluate(ad.arm(model), s, f, positions, list(cfg.starts), cfg.horizons)
                    for s, f in zip(tests, test_fields)]
        errors = {str(k): float(np.mean([e[k] for e in per_traj])) for k in cfg.horizons}
        seeds.append({"seed": seed, "curve": curve.rows, "errors": errors,
                      "first_horizon_over_epsilon": harness.first_horizon_over({int(k): v for k, v in errors.items()})})
        last_model = model
    summary = {k: harness.summary([s["errors"][k] for s in seeds]) for k in seeds[0]["errors"]}
    record = {
        "arm": arm_name, "field": kind, "config": asdict(cfg), "machine": machine(),
        "error_label": "error against the 2x finer reference (numerical)",
        "sample_seed": SAMPLE_SEED, "training_sample": sample, "scales": scales,
        "trials": trials, "chosen_trial": {"index": chosen, "lr": lr, "batch": batch,
                                           "rule": "lowest final validation loss (one-step), seed 0; ties within 1e-12 to fewer parameters, then lower index (#57)",
                                           "tie_break_used": tie_break},
        "seeds": seeds, "summary": summary, "counts": ad.counts(last_model),
        "wall_clock_seconds_for_reference_only": time.time() - t0,
        "status": "not a result until the design record's validity conditions are checked for this run",
        "written_by": "stokes run driver (AI assistant, Claude Code)",
    }
    if out_path:
        with open(out_path, "w") as f:
            json.dump(record, f, indent=1)
    return record
