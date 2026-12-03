"""Same-direction lanes beside the route lane (index 0 = route lane, +k left, -k right)."""

import math
from dataclasses import dataclass

import numpy as np

from hybrid_av.planning.route import Route


@dataclass(frozen=True, slots=True)
class LaneSet:
    route: Route
    n_left: int = 0
    n_right: int = 0

    def pose(self, s: float, lane: int) -> tuple[float, float, float]:
        d = self.route.sample(np.array([s]))
        psi, off = float(d["psi"][0]), lane * float(d["lane_width"][0])
        return float(d["x"][0]) - off * math.sin(psi), float(d["y"][0]) + off * math.cos(psi), psi

    def lane_of(self, x: float, y: float, s_hint: float | None = None) -> int | None:
        pr = self.route.project(x, y, s_hint)
        u = pr.lateral / float(np.interp(pr.s, self.route.s, self.route.lane_width))
        k = round(u)
        return k if -self.n_right <= k <= self.n_left and abs(u - k) <= 0.5 else None

    def edge_lines(self) -> np.ndarray:
        """(E, M, 2) lane boundaries along the route grid, outer road edges included."""
        r = self.route
        off = (np.arange(-self.n_right - 1, self.n_left + 1) + 0.5)[:, None] * r.lane_width
        return np.stack([r.x - off * np.sin(r.psi), r.y + off * np.cos(r.psi)], axis=-1)
