"""Writes the files stokes hands to Dyne for its split-run check of A2 (#73): the trained network as .dynm with its
scales, one test field, stokes's NumPy output for one step from it, and a manifest with the commit and hashes.

    python scripts/handoff_dyne.py --state-dir state/a2-heat --out handoff/a2-heat

Then checks that the files alone reproduce the output bit for bit. Written by an AI assistant (Claude Code).
"""

import argparse
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from stokes import handoff  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--state-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    man = handoff.write(a.state_dir, a.out, seed=a.seed)
    again, written = handoff.read_and_step(a.out)
    same = bool(np.array_equal(again, written))
    print(f"wrote {a.out}: commit {man['stokes_commit']}, widths {man['widths']}; reproduced bit for bit: {same}")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
