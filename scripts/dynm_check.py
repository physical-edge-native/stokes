"""Exports A2's network (heat and waves) to Dyne's .dynm, loads it in Dyne's mlp-core (reduced build, at the pinned
commit) through tools/dynm-check, and compares its outputs with NumPy's on random inputs: at most 1e-12 relative per
value (the tolerance fixed in the design record for H3d, V11). Exits non-zero on any failure.

Requires Python 3 with NumPy and Rust's cargo. Written by an AI assistant (Claude Code).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stokes import export, models  # noqa: E402
from stokes.stencils import ZERO_GRAD, Face  # noqa: E402

TOLERANCE = 1e-12  # relative per value (design record, V11)
EXE = ".exe" if os.name == "nt" else ""


def main() -> int:
    rev = (ROOT / "tools" / "DYNE_REV").read_text().strip()
    found = sorted(set(re.findall(r'rev = "([0-9a-f]+)"', (ROOT / "tools" / "dynm-check" / "Cargo.toml").read_text())))
    if found != [rev]:
        sys.exit(f"dynm-check pins {found}, tools/DYNE_REV says {rev}")
    tool = ROOT / "tools" / "dynm-check"
    subprocess.run(["cargo", "build", "--release", "--locked", "--quiet"], cwd=tool, check=True)
    exe = tool / "target" / "release" / ("dynm-check" + EXE)
    ok = True
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as tmp:
        for levels, name in ((1, "A2 heat"), (2, "A2 waves")):
            a2 = models.SwarmA2.create([Face(ZERO_GRAD)] * 4, seed=11, levels=levels)
            path = os.path.join(tmp, f"a2-{levels}.dynm")
            export.write(path, a2.net, a2.scale_in, a2.scale_out)
            x = rng.normal(size=(500, a2.net.widths[0]))
            x.astype("<f8").tofile(path + ".in")
            res = subprocess.run([str(exe), path, path + ".in", path + ".out"], check=True, capture_output=True,
                                 text=True)
            ours, _ = a2.net.forward(x)
            theirs = np.fromfile(path + ".out", dtype="<f8").reshape(ours.shape)
            rel = np.abs(theirs - ours) / np.maximum(np.abs(ours), np.finfo(float).tiny)
            worst = float(rel.max())
            exact = int((theirs.view(np.uint64) == ours.view(np.uint64)).sum())
            good = worst <= TOLERANCE
            ok &= good
            print(f"dynm {'pass' if good else 'FAIL'} {name}: {res.stdout.strip()}; {a2.net.parameters} parameters; "
                  f"largest relative difference {worst:.1e} (limit {TOLERANCE:.0e}); {exact} of {ours.size} equal bit "
                  f"for bit")
    print("dynm: PASS" if ok else "dynm: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
