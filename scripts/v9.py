"""Check V9: stokes's reference stencils equal Dyne's components bit for bit on source-free runs.

Builds tools/dyne-dump-heat and tools/dyne-dump-wave (Dyne at the commit in tools/DYNE_REV), runs each
configuration below with Dyne, starts stokes's stencils from Dyne's own initial field (so that no
transcendental function is compared), steps the same number of times, and requires every value of the
final field (and, for waves, the previous field) to have the same bits. Exits non-zero on any difference.

Requires Python 3 with NumPy, and Rust's cargo. Written by an AI assistant (Claude Code).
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

from stokes.data import Source, source_density  # noqa: E402
from stokes.stencils import ABSORBING, DIRICHLET, ZERO_GRAD, Face, Heat2D, Wave2D  # noqa: E402

DYNE_KIND = {DIRICHLET: 0, ZERO_GRAD: 2, ABSORBING: 2}
EXE = ".exe" if os.name == "nt" else ""

# (name, nx, ny, h, coefficient, dt, steps, faces); faces = [(kind, value)] for W, E, S, N
HEAT = [
    ("heat-dirichlet", 33, 33, 1 / 32, 1.0, 0.2 / 32**2, 400, [(DIRICHLET, 0.0)] * 4),
    ("heat-mixed", 41, 27, 1 / 40, 0.7, 0.2 / 40**2 / 0.7, 500,
     [(DIRICHLET, 0.25), (ZERO_GRAD, 0.0), (ZERO_GRAD, 0.0), (DIRICHLET, -0.5)]),
    ("heat-insulated", 20, 35, 1 / 34, 1.3, 0.24 / 34**2 / 1.3, 300, [(ZERO_GRAD, 0.0)] * 4),
]
# (name, nx, ny, h, c, dt, steps, faces, ic, gx, gy, sigma)
WAVE = [
    ("wave-sin-dirichlet", 33, 33, 1 / 32, 1.0, 0.5 / 32, 400, [(DIRICHLET, 0.0)] * 4, 0, 0.5, 0.5, 0.05),
    ("wave-gauss-absorbing", 49, 37, 1 / 48, 1.0, 0.5 / 48, 600, [(ABSORBING, 0.0)] * 4, 1, 0.4, 0.3, 0.06),
    ("wave-gauss-mixed", 30, 45, 1 / 44, 0.8, 0.6 / 44 / 0.8, 500,
     [(ABSORBING, 0.0), (DIRICHLET, 0.0), (ZERO_GRAD, 0.0), (ABSORBING, 0.0)], 1, 0.3, 0.6, 0.07),
    ("wave-cos-insulated", 25, 25, 1 / 24, 1.0, 0.7 / 24, 300, [(ZERO_GRAD, 0.0)] * 4, 2, 0.5, 0.5, 0.05),
]


# Runs with sources (dyne#320): (name, kind, nx, ny, h, coefficient, dt, steps, faces, sources)
SOURCED = [
    ("heat-sources", "heat", 41, 33, 1 / 40, 1.0, 0.2 / 40**2, 400, [(DIRICHLET, 0.0)] + [(ZERO_GRAD, 0.0)] * 3,
     [Source(0.3, 0.4, 0.0, 0.0, 12.0, 0.05, 0.0, 10, 300),
      Source(0.7, 0.2, -3.0, 4.0, 8.0, 0.04, 0.0, 50, 400),
      Source(0.5, 0.5, 0.0, 0.0, 5.0, 0.0, 0.0, 0, 200)]),
    ("wave-sources", "wave", 49, 37, 1 / 48, 1.0, 0.5 / 48, 500, [(ABSORBING, 0.0)] * 4,
     [Source(0.4, 0.3, 0.0, 0.0, 100.0, 0.0, 3.0, 0, 300),
      Source(0.6, 0.5, 0.0, 0.0, 80.0, 0.06, 1.5, 100, 500)]),
]


def check_pin() -> str:
    rev = (ROOT / "tools" / "DYNE_REV").read_text().strip()
    for tool in ("dyne-dump-heat", "dyne-dump-wave"):
        text = (ROOT / "tools" / tool / "Cargo.toml").read_text()
        found = sorted(set(re.findall(r'rev = "([0-9a-f]+)"', text)))
        if found != [rev]:
            sys.exit(f"V9: {tool}/Cargo.toml pins {found}, tools/DYNE_REV says {rev}")
    return rev


def build(tool: str) -> Path:
    d = ROOT / "tools" / tool
    subprocess.run(["cargo", "build", "--release", "--locked", "--quiet"], cwd=d, check=True)
    return d / "target" / "release" / (tool + EXE)


def read(path: str, ny: int, nx: int) -> np.ndarray:
    return np.fromfile(path, dtype="<f8").reshape(ny, nx)


def compare(name: str, ours: np.ndarray, dyne: np.ndarray, init: np.ndarray) -> bool:
    if np.array_equal(dyne, init) or not np.isfinite(dyne).all():
        print(f"V9 FAIL {name}: Dyne's final field is unchanged from its initial field or not finite")
        return False
    diff = ours.view(np.uint64) != dyne.view(np.uint64)
    if diff.any():
        j, i = np.argwhere(diff)[0]
        print(f"V9 FAIL {name}: {int(diff.sum())} of {diff.size} values differ; first at (i={i}, j={j}): "
              f"stokes {ours[j, i]!r}, Dyne {dyne[j, i]!r}")
        return False
    print(f"V9 pass {name}: {dyne.size} values equal bit for bit")
    return True


def faces_args(faces):
    return [str(DYNE_KIND[k]) for k, _ in faces] + [repr(v) for _, v in faces]


def main() -> int:
    rev = check_pin()
    print(f"V9: Dyne at {rev}")
    heat_exe, wave_exe = build("dyne-dump-heat"), build("dyne-dump-wave")
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, nx, ny, h, a, dt, steps, faces in HEAT:
            out = os.path.join(tmp, name)
            subprocess.run([str(heat_exe), str(nx), str(ny), repr(h), repr(a), repr(dt), str(steps),
                            *faces_args(faces), out], check=True)
            m = Heat2D(read(out + ".init", ny, nx), [Face(k, v) for k, v in faces], h, a, dt)
            for _ in range(steps):
                m.step()
            ok &= compare(name, m.interior(), read(out + ".final", ny, nx), read(out + ".init", ny, nx))
        for name, nx, ny, h, c, dt, steps, faces, ic, gx, gy, sg in WAVE:
            out = os.path.join(tmp, name)
            absorb = sum(1 << f for f, (k, _) in enumerate(faces) if k == ABSORBING)
            subprocess.run([str(wave_exe), str(nx), str(ny), repr(h), repr(c), repr(dt), str(steps),
                            *faces_args(faces), str(ic), repr(gx), repr(gy), repr(sg), str(absorb), out],
                           check=True)
            m = Wave2D(read(out + ".init", ny, nx), [Face(k, v) for k, v in faces], h, c, dt)
            for _ in range(steps):
                m.step()
            init = read(out + ".init", ny, nx)
            ok &= compare(name + " (current)", m.interior(), read(out + ".final", ny, nx), init)
            ok &= compare(name + " (previous)", m.previous(), read(out + ".prev", ny, nx), init)
        for name, kind, nx, ny, h, a, dt, steps, faces, sources in SOURCED:
            out = os.path.join(tmp, name)
            src_file = out + ".sources"
            with open(src_file, "w") as f:
                for s in sources:
                    f.write(" ".join(repr(v) if isinstance(v, float) else str(v) for v in s.args()) + "\n")
            if kind == "heat":
                cmd = [str(heat_exe), str(nx), str(ny), repr(h), repr(a), repr(dt), str(steps), *faces_args(faces), out,
                       src_file]
            else:
                absorb = sum(1 << f for f, (k, _) in enumerate(faces) if k == ABSORBING)
                cmd = [str(wave_exe), str(nx), str(ny), repr(h), repr(a), repr(dt), str(steps), *faces_args(faces),
                       "0", "0.5", "0.5", "0.05", str(absorb), out, src_file]
            subprocess.run(cmd, check=True)
            init = read(out + ".init", ny, nx)
            q = np.fromfile(out + ".q", dtype="<f8").reshape(steps, ny, nx)
            cls = Heat2D if kind == "heat" else Wave2D
            m = cls(init, [Face(k, v) for k, v in faces], h, a, dt)
            differ, worst = 0, 0.0
            for step in range(steps):
                m.step(source=q[step])
                ours = source_density(sources, nx, ny, h, dt, step)
                d = ours.view(np.uint64) != q[step].view(np.uint64)
                differ += int(d.sum())
                if d.any():
                    worst = max(worst, float(np.max(np.abs(ours[d] - q[step][d]) / np.abs(q[step][d]))))
            ok &= compare(name + " (Dyne's q)", m.interior(), read(out + ".final", ny, nx), init)
            if kind == "wave":
                ok &= compare(name + " (Dyne's q, previous)", m.previous(), read(out + ".prev", ny, nx), init)
            print(f"V9 info {name}: stokes's own q (NumPy exp/sin) differs from Dyne's (libm) in {differ} of "
                  f"{q.size} values, largest relative difference {worst:.1e} (reported, not a pass condition)")
    print("V9: PASS" if ok else "V9: FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
