"""The files stokes hands to Dyne for its check of a split A2 run (#73, dyne#528): A2's trained network as `.dynm` with
its scales beside it, one test field (the input field and the source density on the full grid), stokes's NumPy output
for one step from that field, and a manifest naming the stokes commit and the SHA-256 of every file.

Arrays are written as raw little-endian float64, row-major (index [j][i], j the row), shape in the manifest.
Written by an AI assistant (Claude Code).
"""

from __future__ import annotations

import hashlib
import json
import pickle
import subprocess
from pathlib import Path

import numpy as np

from stokes import data, export, models, protocol

FORM = ("A2: one dense network [9*levels + 1, w, w, 1] shared by every grid point, tanh after each hidden layer, linear "
        "output, float64. Inputs at a point: the 3 x 3 neighbourhood of each of the last `levels` fields, newest first, "
        "row by row (row offset -1..1 outer, column offset -1..1 inner), then the source density; divided by scale_in. "
        "Output times scale_out is the change of the field over one step; new = current + change, then Dirichlet faces "
        "are set back to their value. Halo at the grid edge: zero-gradient and absorbing faces mirror about the "
        "edge point (the halo takes the value one point in from the edge point, u[-1] = u[1]), Dirichlet faces the face value; the four corner points of the halo stay 0 (they enter the 3 x 3 of "
        "the four corner points of the grid). Faces in order west, east, south, north (west = column 0, "
        "south = row 0).")


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parent.parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(state_dir: str, out_dir: str, seed: int = 0, split: str = "test", index: int = 0, step: int | None = None):
    """Writes the handoff files of the A2 run saved in `state_dir` (model of `seed`) into `out_dir`. The test field is
    trajectory `index` of `split` at `step` (default: the first evaluation start step). Returns the manifest."""
    state, out = Path(state_dir), Path(out_dir)
    ident = json.loads((state / "run.json").read_text())
    if ident["arm"] != "A2":
        raise ValueError("the handoff is defined for A2 only")
    kind = ident["field"]
    cfg = protocol.CONFIGS[ident["config"]["name"]]
    with open(state / f"model-seed{seed}.pkl", "rb") as f:
        model = pickle.load(f)
    step = cfg.starts[0] if step is None else step
    sc = data.scenario(kind, cfg.n, cfg.steps, cfg.master_seed, split, index)
    fields = protocol._fields_at(sc, set(range(step - model.levels + 1, step + 1)))
    hist = tuple(fields[step - k] for k in range(model.levels))
    q = sc.source_field(step)
    source = np.zeros_like(hist[0]) if q is None else np.asarray(q, dtype=np.float64)
    result = model.step(hist if model.levels > 1 else hist[0], q)

    # Read the commit and whether the working tree is clean before writing: rewriting committed files changes it (#88).
    commit, tree = _git("rev-parse", "HEAD"), _git("rev-parse", "HEAD^{tree}")
    clean = _git("status", "--porcelain", "--untracked-files=no") == ""
    out.mkdir(parents=True, exist_ok=True)
    name = f"a2-{kind}.dynm"
    export.write(str(out / name), model.net, model.scale_in, model.scale_out)
    arrays = {"output.f64": result}
    for k, h in enumerate(hist):
        arrays["input.f64" if k == 0 else f"input-previous-{k}.f64"] = h
    arrays["source.f64"] = source
    for fname, a in arrays.items():
        (out / fname).write_bytes(np.ascontiguousarray(a, dtype="<f8").tobytes())
    manifest = {
        "written_by": "stokes, scripts/handoff_dyne.py (AI assistant, Claude Code)",
        "stokes_commit": commit, "stokes_tree": tree, "stokes_worktree_clean": clean,
        "arm": "A2", "field": kind, "config": cfg.name, "seed": seed, "widths": list(model.net.widths),
        "parameters": model.net.parameters, "levels": model.levels,
        "faces": [{"kind": f.kind, "value": float(f.value)} for f in model.faces],
        "test_field": {"split": split, "trajectory": index, "step": step,
                       "meaning": "input = field at `step` (truth of the scenario), source = source density at `step`, "
                                  "output = stokes's NumPy A2 step from them"},
        "arrays": {"dtype": "float64 little-endian", "order": "row-major [j][i]", "shape": list(result.shape)},
        "form": FORM,
        "sha256": {p.name: _sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def read_and_step(out_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """From the handoff files alone: A2's step on the test field, and the written output (for the check)."""
    out = Path(out_dir)
    man = json.loads((out / "manifest.json").read_text())
    for fname, h in man["sha256"].items():
        if _sha(out / fname) != h:
            raise ValueError(f"{fname}: hash differs from the manifest")
    shape = tuple(man["arrays"]["shape"])

    def arr(fname):
        return np.frombuffer((out / fname).read_bytes(), dtype="<f8").reshape(shape).copy()

    name = f"a2-{man['field']}.dynm"
    net = export.from_dynm((out / name).read_bytes())
    scales = json.loads((out / (name + ".json")).read_text())
    from stokes.stencils import Face
    faces = [Face(f["kind"], f["value"]) for f in man["faces"]]
    model = models.SwarmA2(net, faces, np.asarray(scales["scale_in"]), scales["scale_out"], man["levels"])
    hist = tuple(arr("input.f64" if k == 0 else f"input-previous-{k}.f64") for k in range(man["levels"]))
    return model.step(hist if man["levels"] > 1 else hist[0], arr("source.f64")), arr("output.f64")
