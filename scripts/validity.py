"""Runs the validity checks V1-V11 of an A2 heat run record and writes a report (issue #81).

    python scripts/validity.py --record results/a2-heat-full/record.json --state-dir state/a2-heat \
        --out results/a2-heat-full/validity.json --jobs 2

V5 evaluates every saved model again (the longest part: about 45 minutes per seed at full size); each seed's errors
are saved in the state directory as validity-v5-seed-{k}.json, so a stopped run continues. --skip-v5 leaves V5
pending. V9 runs scripts/v9.py (needs Rust's cargo); --skip-v9 leaves it pending. V11 is Dyne's own check of a split
run and is recorded from --v11-evidence (pending without it).

Written by an AI assistant (Claude Code).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stokes import data, protocol, validity  # noqa: E402

V1_STEPS = 500  # steps of the split and single-domain reference runs (V1)
V2_STEPS = [16, 64, 256]  # steps at which the observed order is measured (V2)
V4_STEP = 500  # the test field of V4: step 500 of test trajectory 0 (the first forecast start, as the Dyne files)


def report(record: dict, state_dir: str, jobs: int = 1, skip_v5: bool = False, skip_v9: bool = False,
           v11_evidence: str | None = None) -> dict:
    if (record["arm"], record["field"]) != ("A2", "heat"):
        raise ValueError("this report is implemented for the A2 heat record")
    cfg = protocol.CONFIGS[record["config"]["name"]]
    sc = data.scenario("heat", cfg.n, cfg.steps, cfg.master_seed, "test", 0)
    s = cfg.region
    seeds = [x["seed"] for x in record["seeds"]]
    trained = []
    for k in seeds:
        with open(Path(state_dir) / f"model-seed{k}.pkl", "rb") as f:
            m = pickle.load(f)
        protocol.A2Adapter("heat", cfg).apply_scales(m, record["scales"])
        trained.append((k, m))
    entries = [validity.v1_reference_split(sc, s, min(V1_STEPS, cfg.steps)),
               validity.v2_reference_order(sc, [t for t in V2_STEPS if t <= cfg.steps])]
    entries.append(validity.v3_counts_a2(trained[0][1], cfg.n, s, record["counts"]))
    step = min(V4_STEP, cfg.steps - 1)
    u = protocol._fields_at(sc, {step})[step]
    entries.append(validity.v4_whole_and_split_a2(trained, u, sc.source_field(step), s))
    if skip_v5:
        entries.append({"check": "V5", "status": "pending", "evidence": {"reason": "not run (--skip-v5)"}})
    else:
        ad = protocol.A2Adapter("heat", cfg)
        store = protocol._Store(state_dir, "A2", "heat", cfg)
        models_ = dict(trained)

        def one(i):
            return protocol._evaluate_all(ad, models_[seeds[i]], "heat", cfg, "test", cfg.test, cfg.horizons)

        again = store.many([f"validity-v5-seed-{k}" for k in seeds], one, jobs)
        entries.append(validity.v5_reevaluation(record, dict(zip(seeds, again))))
    entries.append(validity.v6_training_budget(record))
    entries.append(validity.not_applicable("V7", "A2 has no classical regions"))
    entries.append(validity.not_applicable("V8", "A2 has no mixed learned and classical regions"))
    entries.append(validity.not_applicable("V10", "V10 counts arm A6's operations (attention); A2 has none"))
    if skip_v9:
        entries.append({"check": "V9", "status": "pending", "evidence": {"reason": "not run (--skip-v9)"}})
    else:
        p = subprocess.run([sys.executable, str(ROOT / "scripts" / "v9.py")], capture_output=True, text=True)
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("V9")]
        entries.append({"check": "V9", "status": "pass" if p.returncode == 0 else "fail",
                        "evidence": {"dyne_rev": (ROOT / "tools" / "DYNE_REV").read_text().strip(),
                                     "exit_code": p.returncode, "output": lines}})
    entries.sort(key=lambda e: int(e["check"][1:]))
    if v11_evidence:
        entries.append({"check": "V11", "status": "pass", "evidence": {"recorded": v11_evidence}})
    else:
        entries.append({"check": "V11", "status": "pending",
                        "evidence": {"reason": "Dyne's split check with the files of the fitted scales (dyne#545) "
                                               "has not been recorded; dyne#535 passed with the earlier files of "
                                               "unit scales, which checks the pipeline only"}})
    return {"record": {"arm": record["arm"], "field": record["field"], "config": cfg.name,
                       "stokes_commit": record["machine"]["stokes_commit"],
                       "reevaluated_commit": record.get("reevaluated", {}).get("stokes_commit")},
            "checked_at_commit": protocol.machine()["stokes_commit"],
            "checks": entries, "overall": validity.overall(entries),
            "written_by": "stokes, scripts/validity.py (AI assistant, Claude Code)"}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--record", required=True)
    p.add_argument("--state-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--skip-v5", action="store_true")
    p.add_argument("--skip-v9", action="store_true")
    p.add_argument("--v11-evidence")
    a = p.parse_args()
    with open(a.record) as f:
        record = json.load(f)
    rep = report(record, a.state_dir, a.jobs, a.skip_v5, a.skip_v9, a.v11_evidence)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    for e in rep["checks"]:
        print(e["check"], e["status"])
    print("overall", rep["overall"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
