"""Evaluates every seed of a run record again from its saved model with the record's fitted scales (#84), after the
bug of #82 (models evaluated and saved with unit scales). Writes the corrected record and saves the corrected models.

    python scripts/reevaluate_seeds.py --record state/a2-heat-full.json --state-dir state/a2-heat \
        --out state/a2-heat-full-reevaluated.json --jobs 2

Written by an AI assistant (Claude Code).
"""

import argparse
import json
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stokes import protocol  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--record", required=True)
    p.add_argument("--state-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    record = json.loads(Path(a.record).read_text())
    out = protocol.reevaluate(record, a.state_dir, jobs=a.jobs)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{record['arm']} {record['field']}: {len(out['seeds'])} seeds re-evaluated, record written to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
