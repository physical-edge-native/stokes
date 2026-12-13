# Tools

Small programs that run Dyne's components for stokes's checks. Dyne is pinned at the commit in
[`DYNE_REV`](DYNE_REV); both `Cargo.toml` files must name the same commit (checked by `scripts/v9.py`).
Moving the pin is its own issue and pull request, and V9 must pass after it.

| Tool | What it does |
|---|---|
| `dyne-dump-heat` | runs Dyne's `heat2d-actor` on one block and writes the initial and final fields |
| `dyne-dump-wave` | runs Dyne's `wave2d-actor` on one block and writes the initial, final and previous fields |

`python scripts/v9.py` builds both (Rust's cargo is needed), runs them on several configurations, and
requires stokes's reference stencils (`stokes/stencils.py`) to give the same bits. Written by an AI assistant
(Claude Code).
