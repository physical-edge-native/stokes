"""Runs one arm on one field with a named configuration of the fixed protocol and writes its JSON record.

    python scripts/run_comparison.py --arm A2 --field heat --config ci --out record.json
    python scripts/run_comparison.py --arm A2 --field heat --config full --out a2.json --state-dir state/a2-heat --jobs 4
    python scripts/run_comparison.py --arm A3 --field heat --config ci --out a3.json --a1-record a1.json

The `ci` configuration only checks that the driver runs; its numbers are never results. Written by an AI assistant
(Claude Code).
"""

import argparse
import os
import sys

# one BLAS thread per process, set before NumPy loads, so that results do not depend on the thread count
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stokes import protocol  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=sorted(protocol.ARMS))
    p.add_argument("--field", required=True, choices=("heat", "wave"))
    p.add_argument("--config", default="ci", choices=sorted(protocol.CONFIGS))
    p.add_argument("--out", required=True)
    p.add_argument("--state-dir", help="save finished trials and seeds here, and continue from them when run again")
    p.add_argument("--jobs", type=int, default=1, help="processes training trials (then seeds) at once (fork; used on Linux)")
    p.add_argument("--progress", action="store_true", help="print a line at each checkpoint")
    p.add_argument("--a1-record", help="A1's run record of the same field and configuration (needed by A3)")
    p.add_argument("--base-record", help="evaluate --arm (A4a, A4b, A4ga, A4gb) from this base run record's saved "
                                         "models instead of training (#100)")
    p.add_argument("--base-state-dir", help="the base run's state directory, holding its model-seed*.pkl files")
    a = p.parse_args()
    if a.base_record:
        import json
        if not a.base_state_dir:
            p.error("--base-record needs --base-state-dir")
        with open(a.base_record) as f:
            base = json.load(f)
        rec = protocol.derive(a.arm, base, a.base_state_dir, state_dir=a.state_dir, out_path=a.out, jobs=a.jobs)
        print(f"{rec['arm']} {rec['field']} ({a.config}): evaluated from {base['arm']}'s {len(rec['seeds'])} "
              f"models, record written to {a.out}")
        return 0
    a1 = None
    if a.a1_record:
        import json
        with open(a.a1_record) as f:
            a1 = json.load(f)
    rec = protocol.run(a.arm, a.field, protocol.CONFIGS[a.config], a.out, a1_record=a1,
                       state_dir=a.state_dir, jobs=a.jobs, progress=a.progress)
    print(f"{rec['arm']} {rec['field']} ({a.config}): {len(rec['trials'])} trials, {len(rec['seeds'])} seeds, "
          f"record written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
