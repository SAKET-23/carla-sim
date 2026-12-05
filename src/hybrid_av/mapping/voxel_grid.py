"""Scrolling log-odds voxel grid (topics/mapping-1-online.md task 6).

Storage is a ring buffer in all three axes: world cell (i, j, k) lives at (i % nx, j % ny, k % nz), so a scroll
only clears the slabs that enter the window and copies nothing.
"""

import math

import numpy as np

_STEP = 0.35  # cells between free-space samples along a ray (shortcut: finer than 1 so corner cells are not skipped)
_FLUSH = 1024  # updates between flushes of denormal-sized values (repeated decay would reach them)


class VoxelGrid:
    def __init__(
        self,
        size_xyz=(80.0, 80.0, 6.4),
        res=0.2,
        origin_z=-1.6,
        l_occ=0.85,
        l_free=-0.4,
        l_min=-2.0,
        l_max=3.5,
        decay=0.98,
    ):
        self.res, self.origin_z, self.decay = res, origin_z, decay
        self.l_occ, self.l_free, self.l_min, self.l_max = l_occ, l_free, l_min, l_max
        self._n = tuple(round(s / res) for s in size_xyz)
        self._L = np.zeros(self._n, np.float32)
        # scratch: free cells of one update by window-local linear index; the pad absorbs a float32 sample that
        # lands one cell past the window edge
        self._F = np.zeros(self._L.size + self._n[1] * self._n[2] + self._n[2] + 1, bool)
        self._i0 = self._window(0.0, 0.0, 0.0)  # world cell index of the window's low corner
        self._updates = 0

    def _window(self, x, y, z):
        c = (x, y, z + self.origin_z)
        return tuple(
            math.floor(v / self.res + 0.5) - (n // 2 if a < 2 else 0)
            for a, (v, n) in enumerate(zip(c, self._n, strict=True))
        )

    def scroll(self, ego_xyz):
        """Move the window to follow the ego by whole cells in x, y and z; entering slabs are cleared."""
        new = self._window(*ego_xyz)
        d = [a - b for a, b in zip(new, self._i0, strict=True)]
        if any(abs(v) >= n for v, n in zip(d, self._n, strict=True)):
            self._L.fill(0.0)
        else:
            for ax, (v, n) in enumerate(zip(d, self._n, strict=True)):
                if v:
                    lo = self._i0[ax] + n if v > 0 else new[ax]
                    self._L[(slice(None),) * ax + (np.arange(lo, lo + abs(v)) % n,)] = 0.0
        self._i0 = new

    def update(self, points_odom, origin_odom, hit_mask=None, weights=None):
        """Decay, carve free space from origin to every point, then add hits.

        Points not finite are dropped. A point outside the window records no hit but its ray is clipped at the window
        edge and carves the in-window part (needs the origin inside the window). With nothing left the update is a
        no-op (the map does not age on an empty frame). hit_mask False: the ray still carves but no hit is added.
        weights (N,) scales l_occ per point; a cell hit by several points takes the largest weight.
        """
        nx, ny, nz = self._n
        pts = np.asarray(points_odom, np.float64).reshape(-1, 3)
        lo = np.array(self._i0, np.float64) * self.res
        p = (pts - lo) / self.res  # window-local cell coordinates
        o = (np.asarray(origin_odom, np.float64) - lo) / self.res
        n3 = np.array((nx, ny, nz), np.float64)
        inside = ((p >= 0) & (p < n3)).all(1)  # NaN and inf fail the comparison
        hit = inside if hit_mask is None else inside & np.asarray(hit_mask, bool)
        keep = inside
        if ((o >= 0) & (o < n3)).all():
            keep = np.isfinite(p).all(1)
            out = keep & ~inside
            v = p[out] - o
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(v > 0, (n3 - o) / v, np.where(v < 0, -o / v, np.inf)).min(1)
            p[out] = o + v * (t * (1 - 1e-6))[:, None]  # strictly inside the window
        if not keep.any():
            return
        p, hit = p[keep], hit[keep]
        w = None if weights is None else np.asarray(weights, np.float32).reshape(-1)[keep]

        self._L *= np.float32(self.decay)
        self._updates += 1
        if self._updates % _FLUSH == 0:
            self._L[np.abs(self._L) < 1e-9] = 0.0

        hit_lin, inv = np.unique(self._lin(p[hit].astype(np.int32)), return_inverse=True)
        if w is not None:
            w_cell = np.zeros(len(hit_lin), np.float32)
            np.maximum.at(w_cell, inv, w[hit])
        if ((o >= 0) & (o < (nx, ny, nz))).all():  # no origin in the window: no carving, hits only
            self._carve(p, o)
            self._F[hit_lin] = False  # a hit beats a free pass through the same cell
        # the scratch grid is window-local: rolling it by the window origin puts the free cells in storage order
        n = self._n
        Fw = self._F[: self._L.size].reshape(n)
        free = np.flatnonzero(np.roll(Fw, tuple(v % m for v, m in zip(self._i0, n, strict=True)), (0, 1, 2)))
        self._F[:] = False
        Lf = self._L.reshape(-1)
        hit_lin = self._storage(hit_lin)
        inc = np.float32(self.l_occ) if w is None else np.float32(self.l_occ) * w_cell
        Lf[free] = np.maximum(Lf[free] + np.float32(self.l_free), self.l_min)
        Lf[hit_lin] = np.minimum(Lf[hit_lin] + inc, self.l_max)

    def _lin(self, c):
        _, ny, nz = self._n
        return (c[..., 0] * ny + c[..., 1]) * nz + c[..., 2]

    def _storage(self, lin):
        """Window-local linear index to ring-buffer linear index."""
        nx, ny, nz = self._n
        cx, rest = np.divmod(lin, ny * nz)
        cy, cz = np.divmod(rest, nz)
        i0 = self._i0
        return (((cx + i0[0]) % nx) * ny + (cy + i0[1]) % ny) * nz + (cz + i0[2]) % nz

    def _carve(self, p, o):
        """Mark free cells into the scratch grid: one ray per endpoint cell, sampled from the origin up to that cell."""
        _, ny, nz = self._n
        end = p.astype(np.int32)
        _, first = np.unique(self._lin(end), return_index=True)
        v = p[first] - o
        r = np.linalg.norm(v, axis=1)
        ok = r > 1e-6
        v, r = v[ok], r[ok]
        cnt = np.floor(r / _STEP).astype(np.int64)  # samples at (k + 0.5) * _STEP, all before the end cell
        by_len = np.argsort(-cnt)
        cnt, v, r = cnt[by_len], v[by_len], r[by_len]
        d = (v / r[:, None]).astype(np.float32)
        inc = d * np.float32(_STEP)
        pos = (o + 0.5 * _STEP * d).astype(np.float32)
        px, py, pz = (np.ascontiguousarray(pos[:, a]) for a in range(3))
        ix, iy, iz = (np.ascontiguousarray(inc[:, a]) for a in range(3))
        alive = np.searchsorted(
            -cnt, -np.arange(int(cnt[0]) if len(cnt) else 0)
        )  # rays with more than k samples
        F = self._F
        a, b, c = (np.empty(len(cnt), np.int32) for _ in range(3))  # reused cell-index buffers
        for m in alive:
            a_, b_, c_ = a[:m], b[:m], c[:m]
            np.copyto(a_, px[:m], casting="unsafe")
            np.copyto(b_, py[:m], casting="unsafe")
            np.copyto(c_, pz[:m], casting="unsafe")
            a_ *= ny * nz
            b_ *= nz
            a_ += b_
            a_ += c_
            F[a_] = True
            px[:m] += ix[:m]
            py[:m] += iy[:m]
            pz[:m] += iz[:m]

    def log_odds(self):
        """float32 copy in window order (index 0 is the low corner)."""
        return np.roll(self._L, tuple(-v for v in self._i0), axis=(0, 1, 2))

    def occupied(self, threshold=0.4):
        return self.log_odds() > threshold

    def unknown(self, band=0.2):
        return np.abs(self.log_odds()) < band
