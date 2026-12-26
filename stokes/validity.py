"""Validity checks V1-V11 of a run record (research note section 7, design record section 6; issue #81).

Each check returns a dict with "check", "status" ("pass", "fail", "not applicable" or "pending") and the evidence.
The split runs here build every region's halo from its neighbours' own values and from the grid's face rules,
without the whole-grid padding code, so that they check the whole-grid code rather than repeat it.

Written by an AI assistant (Claude Code).
"""

from __future__ import annotations

import math

import numpy as np

from stokes import counting, data, harness, models
from stokes.stencils import ABSORBING, DIRICHLET, ZERO_GRAD, Heat2D

# V2's margin (level-0 choice written in #81 before the check was run): observed order in space in [1.8, 2.2]
ORDER_RANGE = (1.8, 2.2)
# the tolerance fixed for products computed in pieces of a different size (design record, "Validation forward in
# chunks"): BLAS kernels may add in a different order for a different number of rows
PIECES_TOLERANCE = 1e-12


def _face_value(u: np.ndarray, faces: list, j: int, i: int) -> float:
    """The value at (j, i) of the grid padded by one point, for a point outside the grid: a face's rule when one
    index is outside (zero gradient and absorbing: the mirror one point in from the edge point; Dirichlet: the
    face's value), and 0 at the four corners of the padding, as the whole-grid code does."""
    n_y, n_x = u.shape
    out_j = j < 0 or j >= n_y
    out_i = i < 0 or i >= n_x
    if out_j and out_i:
        return 0.0
    if out_i:
        f = faces[0] if i < 0 else faces[1]
        if f.kind in (ZERO_GRAD, ABSORBING):
            return float(u[j, 1 if i < 0 else n_x - 2])
        return float(f.value)
    f = faces[2] if j < 0 else faces[3]
    if f.kind in (ZERO_GRAD, ABSORBING):
        return float(u[1 if j < 0 else n_y - 2, i])
    return float(f.value)


def region_padded(u: np.ndarray, faces: list, s: int, bj: int, bi: int) -> np.ndarray:
    """Region (bj, bi) of side s with a one-point halo, corners included: points inside the grid come from the
    regions that own them (the values a neighbour sends), points outside from the face rules."""
    j0, i0 = bj * s, bi * s
    p = np.empty((s + 2, s + 2))
    p[1:-1, 1:-1] = u[j0:j0 + s, i0:i0 + s]
    n_y, n_x = u.shape
    for a in range(s + 2):
        for b in range(s + 2):
            if 1 <= a <= s and 1 <= b <= s:
                continue
            j, i = j0 + a - 1, i0 + b - 1
            p[a, b] = u[j, i] if (0 <= j < n_y and 0 <= i < n_x) else _face_value(u, faces, j, i)
    return p


def split_heat_step(u: np.ndarray, faces: list, r: float, dt: float, q, s: int) -> np.ndarray:
    """One explicit heat step computed region by region (each from its padded copy), in the stencil's order of
    operations; Dirichlet edge points are set after the update, as the whole-grid stencil does."""
    new = np.empty_like(u)
    per = u.shape[0] // s
    for bj in range(per):
        for bi in range(per):
            p = region_padded(u, faces, s, bj, bi)
            c = p[1:-1, 1:-1]
            lap = (p[1:-1, :-2] - 2.0 * c + p[1:-1, 2:]) + (p[:-2, 1:-1] - 2.0 * c + p[2:, 1:-1])
            v = c + r * lap
            if q is not None:
                v = v + dt * np.asarray(q, dtype=np.float64)[bj * s:(bj + 1) * s, bi * s:(bi + 1) * s]
            new[bj * s:(bj + 1) * s, bi * s:(bi + 1) * s] = v
    for f, sl in ((0, (slice(None), 0)), (1, (slice(None), -1)), (2, (0, slice(None))), (3, (-1, slice(None)))):
        if faces[f].kind == DIRICHLET:
            new[sl] = faces[f].value
    return new


def v1_reference_split(sc: data.Scenario, s: int, steps: int) -> dict:
    """V1: the finite-difference heat reference run over s x s regions equals the single-domain run bit for bit."""
    if sc.kind != "heat":
        raise ValueError("V1 is implemented for heat")
    whole = Heat2D(sc.initial, sc.faces(), sc.h, 1.0, sc.dt)
    u = whole.interior()
    r = 1.0 * sc.dt / (sc.h * sc.h)
    for t in range(steps):
        q = sc.source_field(t)
        whole.step(source=q)
        u = split_heat_step(u, sc.faces(), r, sc.dt, q, s)
    ref = whole.interior()
    differing = int(np.count_nonzero(u.view(np.uint64) != ref.view(np.uint64)))
    return {"check": "V1", "status": "pass" if differing == 0 else "fail",
            "evidence": {"grid": sc.n, "region": s, "steps": steps, "values_with_different_bits": differing,
                         "max_abs_difference": float(np.abs(u - ref).max())}}


def v2_reference_order(sc: data.Scenario, steps: list, refines=(1, 2, 4)) -> dict:
    """V2: observed order of convergence in space of the reference, from runs on the comparison grid refined 1x, 2x
    and 4x (time step scaled to keep r = 0.2), sampled at the comparison grid's points:
    p = log2(|u1 - u2| / |u2 - u4|) at each requested step."""
    runs = {}
    for r in refines:
        fields = {}
        for t, f in enumerate(data.trajectory(sc, refine=r)):
            if t in steps:
                fields[t] = f
            if t >= max(steps):
                break
        runs[r] = fields
    orders = {}
    for t in steps:
        d1 = np.linalg.norm(runs[refines[0]][t] - runs[refines[1]][t])
        d2 = np.linalg.norm(runs[refines[1]][t] - runs[refines[2]][t])
        orders[str(t)] = float(math.log2(d1 / d2)) if d2 > 0 else None
    ok = all(v is not None and ORDER_RANGE[0] <= v <= ORDER_RANGE[1] for v in orders.values())
    return {"check": "V2", "status": "pass" if ok else "fail",
            "evidence": {"grid": sc.n, "refinements": list(refines), "observed_order_by_step": orders,
                         "range": list(ORDER_RANGE)}}


def v3_counts_a2(model: models.SwarmA2, n: int, s: int, record_counts: dict) -> dict:
    """V3 for A2: the record's counts against both ways of counting. Operations: way 1 runs the network on the
    region's s*s inputs with counted arrays; way 2 is the formula from the widths. Values received: way 1 enumerates
    the points of A2's 3 x 3 neighbourhood that belong to another region (corners included, since the
    neighbourhood holds the diagonal points); way 2 is the count from the number of neighbours."""
    x = counting.counted(np.zeros((s * s, model.net.widths[0])))
    with counting.counting() as c:
        model.net.forward(x)
        way1_region = c()
    way2_region = counting.dense_flops(model.net.widths, s * s)
    lay = counting.Layout(n, s, 1, corners=True)
    per = n // s
    way1_values = max(lay.values_received_by_enumeration(j, i) for j in range(per) for i in range(per))
    way2_values = lay.largest_region_values()
    expected = {"total": way2_region * per * per, "largest_edge": way2_region,
                "largest_edge_values_received": way2_values, "parameters_per_device": model.net.parameters}
    agree = way1_region == way2_region and way1_values == way2_values
    mismatches = {k: {"record": record_counts.get(k), "counted": v} for k, v in expected.items()
                  if record_counts.get(k) != v}
    return {"check": "V3", "status": "pass" if agree and not mismatches else "fail",
            "evidence": {"operations_largest_region": {"way1_running": way1_region, "way2_shapes": way2_region},
                         "values_received_largest_region": {"way1_enumeration": way1_values,
                                                            "way2_neighbours": way2_values},
                         "record": record_counts, "mismatches": mismatches,
                         "scope": "operations of the network on the region's points; the input scaling and the "
                                  "update of the field (a few element-wise operations per point) are outside it"}}


def split_a2_step(model: models.SwarmA2, u: np.ndarray, q, s: int) -> np.ndarray:
    """One A2 step (heat, one level) computed region by region, each from its padded copy (corners included)."""
    new = np.empty_like(u)
    per = u.shape[0] // s
    for bj in range(per):
        for bi in range(per):
            p = region_padded(u, model.faces, s, bj, bi)
            qr = None if q is None else np.asarray(q, dtype=np.float64)[bj * s:(bj + 1) * s, bi * s:(bi + 1) * s]
            x = models.patches(p, qr) / model.scale_in
            du, _ = model.net.forward(x)
            new[bj * s:(bj + 1) * s, bi * s:(bi + 1) * s] = p[1:-1, 1:-1] + (du[:, 0] * model.scale_out).reshape(s, s)
    for f, sl in ((0, (slice(None), 0)), (1, (slice(None), -1)), (2, (0, slice(None))), (3, (-1, slice(None)))):
        if model.faces[f].kind == DIRICHLET:
            new[sl] = model.faces[f].value
    return new


def v4_whole_and_split_a2(trained: list, u: np.ndarray, q, s: int) -> dict:
    """V4: each trained A2 run over s x s regions with a one-point halo equals the whole-grid run for one step, bit
    for bit or within PIECES_TOLERANCE (relative to the largest change of the field), with the reason."""
    rows = []
    for k, model in trained:
        whole = model.step(u, q)
        split = split_a2_step(model, u, q, s)
        differing = int(np.count_nonzero(whole.view(np.uint64) != split.view(np.uint64)))
        change = float(np.abs(whole - u).max())
        diff = float(np.abs(whole - split).max())
        rows.append({"seed": k, "values_with_different_bits": differing, "max_abs_difference": diff,
                     "largest_change": change, "within_tolerance": diff <= PIECES_TOLERANCE * max(change, 1e-300)})
    ok = all(r["within_tolerance"] for r in rows)
    return {"check": "V4", "status": "pass" if ok else "fail",
            "evidence": {"region": s, "seeds": rows, "tolerance_relative_to_largest_change": PIECES_TOLERANCE,
                         "reason": "the network's products over a region's rows and over the whole grid's rows may "
                                   "be added in a different order by BLAS (design record, validation forward in "
                                   "chunks)"}}


def v5_reevaluation(record: dict, errors_again: dict) -> dict:
    """V5: errors from evaluating each saved model again equal the record's bit for bit."""
    rows = []
    for s_ in record["seeds"]:
        k = s_["seed"]
        if k not in errors_again:
            continue
        same = all(float(errors_again[k][h]) == float(v) for h, v in s_["errors"].items())
        rows.append({"seed": k, "bit_for_bit": same})
    done = len(rows) == len(record["seeds"])
    ok = done and all(r["bit_for_bit"] for r in rows)
    return {"check": "V5", "status": "pass" if ok else ("fail" if rows and not all(r["bit_for_bit"] for r in rows)
                                                        else "pending"),
            "evidence": {"seeds": rows, "training_determinism": "tests/test_protocol.py (resume tests: a stopped "
                                                                "and continued training equals an uninterrupted one)"}}


def v6_training_budget(record: dict) -> dict:
    """V6 as decided on #81: every trial and seed trained the full epochs with the fixed trials; the counted
    training operations are reported (no band)."""
    epochs = record["config"]["epochs"]
    short = [("trial", i, len(t["curve"])) for i, t in enumerate(record["trials"]) if len(t["curve"]) != epochs]
    short += [("seed", s["seed"], len(s["curve"])) for s in record["seeds"] if len(s["curve"]) != epochs]
    ops = {"seed_" + str(s["seed"]): int(s["curve"][-1][1]) for s in record["seeds"]}
    trials = len(record["trials"])
    widths = {t["width"] for t in record["trials"]}
    expected_trials = len(record["config"]["trials"]) * len(widths)
    ok = not short and trials == expected_trials
    return {"check": "V6", "status": "pass" if ok else "fail",
            "evidence": {"epochs": epochs, "trials": trials, "expected_trials": expected_trials,
                         "not_full_length": short, "counted_training_operations": ops}}


def not_applicable(check: str, reason: str) -> dict:
    return {"check": check, "status": "not applicable", "evidence": {"reason": reason}}


def overall(entries: list) -> str:
    st = [e["status"] for e in entries]
    if "fail" in st:
        return "fail"
    if "pending" in st:
        return "pending"
    return "pass"
