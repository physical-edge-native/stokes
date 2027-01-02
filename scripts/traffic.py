"""Writes results/traffic/first-comparison.json: traffic per prediction step as two amounts (divided, and gathered on
one device) for every arm of the first comparison on heat and waves (issue #98). Computed from the layout; no run is
needed. Written by an AI assistant (Claude Code)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stokes import data, protocol, traffic  # noqa: E402

ARMS = ("A1", "A2", "A3", "A4", "A4g", "A5", "A6", "R")


def report(config: str = "full") -> dict:
    cfg = protocol.CONFIGS[config]
    sensors = len(data.sensors(cfg.n, cfg.sensor_spacing, cfg.master_seed))
    fields = {}
    for kind, levels in (("heat", 1), ("waves", 2)):
        fields[kind] = [traffic.two_amounts(a, cfg.n, cfg.region, levels, sensors) for a in ARMS]
    return {"config": config, "grid": cfg.n, "region": cfg.region, "sensor_spacing": cfg.sensor_spacing,
            "sensors": sensors, "fields": fields, "kind": "counted (computed from the layout)",
            "written_by": "stokes, scripts/traffic.py (AI assistant, Claude Code)"}


if __name__ == "__main__":
    out = ROOT / "results" / "traffic" / "first-comparison.json"
    out.write_text(json.dumps(report(), indent=1) + "\n")
    print(out)
