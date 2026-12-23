"""Runs one arm on one field with a named configuration of the fixed protocol and writes its JSON record.

    python scripts/run_comparison.py --arm A2 --field heat --config ci --out record.json
    python scripts/run_comparison.py --arm A3 --field heat --config ci --out a3.json --a1-record a1.json

The `ci` configuration only checks that the driver runs; its numbers are never results. Written by an AI assistant
(Claude Code).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stokes import protocol  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=sorted(protocol.ARMS))
    p.add_argument("--field", required=True, choices=("heat", "wave"))
    p.add_argument("--config", default="ci", choices=sorted(protocol.CONFIGS))
    p.add_argument("--out", required=True)
    p.add_argument("--a1-record", help="A1's run record of the same field and configuration (needed by A3)")
    a = p.parse_args()
    a1 = None
    if a.a1_record:
        import json
        with open(a.a1_record) as f:
            a1 = json.load(f)
    rec = protocol.run(a.arm, a.field, protocol.CONFIGS[a.config], a.out, a1_record=a1)
    print(f"{rec['arm']} {rec['field']} ({a.config}): {len(rec['trials'])} trials, {len(rec['seeds'])} seeds, "
          f"record written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
