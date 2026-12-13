"""Reference stencils for 2D heat and 2D waves on one block.

The update formulas, the order of operations and the handling of each face follow Dyne's
`crates/heat2d-actor` and `crates/wave2d-actor` (pinned in `tools/DYNE_REV`), so that a run equals Dyne's bit
for bit when given the same source term (check V9, `scripts/v9.py`). Sources follow Dyne's (dyne#320); nudging of
the wave field is stokes's own addition (Dyne's wave solver has no entry point for it).

Arrays carry a one-point halo, like Dyne's: shape (ny + 2, nx + 2), point (i, j) at [j + 1, i + 1].
Faces are numbered W=0, E=1, S=2, N=3 as in Dyne.

Written by an AI assistant (Claude Code).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FACE_W, FACE_E, FACE_S, FACE_N = 0, 1, 2, 3
DIRICHLET, ZERO_GRAD, ABSORBING = "dirichlet", "zero_grad", "absorbing"


@dataclass
class Face:
    kind: str = DIRICHLET
    value: float = 0.0  # used when kind == DIRICHLET


def _edge(a: np.ndarray, face: int) -> tuple:
    """Index of the block's own points on a face (inside the halo)."""
    return {
        FACE_W: (slice(1, -1), 1),
        FACE_E: (slice(1, -1), -2),
        FACE_S: (1, slice(1, -1)),
        FACE_N: (-2, slice(1, -1)),
    }[face]


def _halo(face: int) -> tuple:
    return {
        FACE_W: (slice(1, -1), 0),
        FACE_E: (slice(1, -1), -1),
        FACE_S: (0, slice(1, -1)),
        FACE_N: (-1, slice(1, -1)),
    }[face]


def _mirror(face: int) -> tuple:
    """One point inward from the face (Dyne's mirror_point)."""
    return {
        FACE_W: (slice(1, -1), 2),
        FACE_E: (slice(1, -1), -3),
        FACE_S: (2, slice(1, -1)),
        FACE_N: (-3, slice(1, -1)),
    }[face]


def _laplacian_sum(u: np.ndarray) -> np.ndarray:
    """(u_W - 2u + u_E) + (u_S - 2u + u_N) on the block's own points, in Dyne's order."""
    c = u[1:-1, 1:-1]
    return (u[1:-1, :-2] - 2.0 * c + u[1:-1, 2:]) + (u[:-2, 1:-1] - 2.0 * c + u[2:, 1:-1])


@dataclass
class _Block:
    faces: list = field(default_factory=lambda: [Face() for _ in range(4)])
    u: np.ndarray = None  # padded, shape (ny + 2, nx + 2)

    @property
    def nx(self) -> int:
        return self.u.shape[1] - 2

    @property
    def ny(self) -> int:
        return self.u.shape[0] - 2

    def interior(self) -> np.ndarray:
        """The block's own points, shape (ny, nx), row j = y index."""
        return self.u[1:-1, 1:-1].copy()

    def _check(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < 3 or values.shape[1] < 3:
            raise ValueError("a block needs at least 3 x 3 points")
        if len(self.faces) != 4:
            raise ValueError("four faces (W, E, S, N) are needed")
        return values

    def observe(self, j: int, i: int, y: float, gamma: float) -> float:
        """Nudging toward a reading (stokes's addition for waves; for heat the same rule as
        Dyne's dyne_observe): u <- u + gamma * (y - u). Returns y - u before nudging."""
        d = y - self.u[j + 1, i + 1]
        self.u[j + 1, i + 1] += gamma * d
        return float(d)


class Heat2D(_Block):
    """Explicit heat step u' = u + r * lap, r = alpha * dt / h^2 (as Dyne's heat2d-actor)."""

    def __init__(self, initial: np.ndarray, faces: list, h: float, alpha: float, dt: float):
        super().__init__(faces=list(faces))
        if any(f.kind == ABSORBING for f in self.faces):
            raise ValueError("absorbing faces exist only for waves")
        initial = self._check(initial)
        self.h, self.alpha, self.dt = float(h), float(alpha), float(dt)
        self.u = np.zeros((initial.shape[0] + 2, initial.shape[1] + 2))
        self.u[1:-1, 1:-1] = initial
        self._apply_dirichlet()
        self.steps = 0

    def _apply_dirichlet(self) -> None:
        for f in range(4):
            if self.faces[f].kind == DIRICHLET:
                self.u[_edge(self.u, f)] = self.faces[f].value

    def _fill_halo(self) -> None:
        for f in range(4):
            if self.faces[f].kind == ZERO_GRAD:
                self.u[_halo(f)] = self.u[_mirror(f)]
            else:
                self.u[_halo(f)] = self.faces[f].value

    def step(self, source: np.ndarray | None = None) -> None:
        """One step. `source` (shape (ny, nx)) is added as dt * q after the diffusion update and before the fixed
        faces are re-applied, as Dyne's heat2d-actor does since dyne#320; None leaves the source-free step."""
        self._fill_halo()
        r = self.alpha * self.dt / (self.h * self.h)
        new = self.u[1:-1, 1:-1] + r * _laplacian_sum(self.u)
        if source is not None:
            new = new + self.dt * np.asanyarray(source, dtype=np.float64)
        self.u[1:-1, 1:-1] = new
        self._apply_dirichlet()
        self.steps += 1


class Wave2D(_Block):
    """Leapfrog wave step u^{n+1} = 2u^n - u^{n-1} + nu^2 * lap, first step u^1 = u^0 + (nu^2/2) * lap,
    nu = c * dt / h, with Mur's absorbing faces (as Dyne's wave2d-actor). Initial velocity is zero."""

    def __init__(self, initial: np.ndarray, faces: list, h: float, c: float, dt: float):
        super().__init__(faces=list(faces))
        initial = self._check(initial)
        self.h, self.c, self.dt = float(h), float(c), float(dt)
        nu = self.c * self.dt / self.h
        self.nu2 = nu * nu
        self.half_nu2 = 0.5 * self.nu2
        self.kmur = (nu - 1.0) / (nu + 1.0)
        self.u = np.zeros((initial.shape[0] + 2, initial.shape[1] + 2))
        self.p = np.zeros_like(self.u)
        self.u[1:-1, 1:-1] = initial
        self._apply_dirichlet()
        self.steps = 0

    def _apply_dirichlet(self) -> None:
        for f in range(4):
            if self.faces[f].kind == DIRICHLET:
                self.u[_edge(self.u, f)] = self.faces[f].value

    def _fill_halo(self) -> None:
        for f in range(4):
            if self.faces[f].kind in (ZERO_GRAD, ABSORBING):
                self.u[_halo(f)] = self.u[_mirror(f)]
            else:
                self.u[_halo(f)] = self.faces[f].value

    def previous(self) -> np.ndarray:
        """u^{n-1} on the block's own points."""
        return self.p[1:-1, 1:-1].copy()

    def step(self, source: np.ndarray | None = None) -> None:
        """One step. `source` (shape (ny, nx)) is added as dt^2 * q to the new value, half of it on the first step,
        before the absorbing faces, as Dyne's wave2d-actor does since dyne#320; None leaves the source-free step."""
        self._fill_halo()
        u = self.u[1:-1, 1:-1]
        lap = _laplacian_sum(self.u)
        if self.steps == 0:
            new = u + self.half_nu2 * lap
        else:
            new = 2.0 * u - self.p[1:-1, 1:-1] + self.nu2 * lap
        if source is not None:
            w2 = self.dt * self.dt
            q = np.asanyarray(source, dtype=np.float64)
            new = new + ((0.5 * w2) * q if self.steps == 0 else w2 * q)
        self.p[1:-1, 1:-1] = new
        for f in range(4):
            if self.faces[f].kind != ABSORBING:
                continue
            e, m = _edge(self.p, f), _mirror(f)
            self.p[e] = self.u[m] + self.kmur * (self.p[m] - self.u[e])
        self.u, self.p = self.p, self.u
        self._apply_dirichlet()
        self.steps += 1
