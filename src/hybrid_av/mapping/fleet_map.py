"""Fleet voxel-hash map (topics/mapping-1-online.md task 11): log-odds blocks in the `map` frame, shared by vehicles.

Same update rule as VoxelGrid (hit +l_occ, ray free -l_free, clamped) but no decay and no scrolling: blocks of
`block_m` x `block_m` x window-height are allocated the first time a ray or hit touches them.
ICP is a numpy point-to-plane loop on scipy's KD-tree (Open3D is not installed on this Mac; no new dependency). It
runs on the raw points of the static, non-ground returns (not on cell centres, whose 0.2 m quantisation biases the
fit) with PCA normals, and solves only x, y and yaw (2.5-D): z stays fixed, so a floor cannot slide the scan.
"""

import numpy as np
from scipy.spatial import cKDTree

_STEP = 0.35  # cells between free-space samples along a ray, as in VoxelGrid
_ICP_THIN = 0.1  # m: the ICP target keeps one raw point per voxel of this size
_NORMAL_K = 10  # neighbours for a target normal
_PLANAR = 0.1  # smallest/middle covariance eigenvalue below which a neighbourhood counts as a plane
_HUBER = 0.2  # m: residuals beyond this are down-weighted in the ICP solve


def _key(c):
    """One int64 per cell (x, y within +-2^20 cells, z within 64) so cell sets use 1-D unique and isin."""
    return ((c[:, 0] + (1 << 20)) * (1 << 21) + c[:, 1] + (1 << 20)) * 64 + c[:, 2]


class FleetMap:
    def __init__(
        self,
        block_m=16.0,
        res=0.2,
        size_z=6.4,
        origin_z=-1.6,
        l_occ=0.85,
        l_free=-0.4,
        l_min=-2.0,
        l_max=3.5,
        occ_threshold=0.4,
        delay_s=float("inf"),
        loss=0.0,
        seed=0,
        min_fitness=0.5,
        icp_max_dist=1.0,
        icp_iters=30,
    ):
        self.res, self.origin_z = res, origin_z
        self.l_occ, self.l_free, self.l_min, self.l_max, self.occ = l_occ, l_free, l_min, l_max, occ_threshold
        self.delay_s, self.loss, self.min_fitness = delay_s, loss, min_fitness
        self.icp_max_dist, self.icp_iters = icp_max_dist, icp_iters
        self._nb, self._nz = round(block_m / res), round(size_z / res)
        self._blocks: dict[tuple[int, int], np.ndarray] = {}
        self._rng = np.random.default_rng(seed)
        self._icp_pts: list[np.ndarray] = []
        self.n_dropped_late = self.n_dropped_loss = 0

    @property
    def n_blocks(self):
        return len(self._blocks)

    def _cells(self, p):
        """World cell indices (M, 3) of points; z relative to the window bottom."""
        c = np.floor((p - [0.0, 0.0, self.origin_z]) / self.res).astype(np.int64)
        return c[(c[:, 2] >= 0) & (c[:, 2] < self._nz)]

    def _add(self, cells, delta, lo, hi):
        bx, by = np.divmod(cells[:, 0], self._nb), np.divmod(cells[:, 1], self._nb)
        key = bx[0] * 100003 + by[0]  # block id (int hash is enough for distinct (bx, by) at this scale)
        for k in np.unique(key):
            m = key == k
            b = (int(bx[0][m][0]), int(by[0][m][0]))
            blk = self._blocks.setdefault(b, np.zeros((self._nb, self._nb, self._nz), np.float32))
            i = (bx[1][m], by[1][m], cells[m, 2])
            blk[i] = np.clip(blk[i] + delta, lo, hi)

    def integrate(self, vehicle_id, points_map, origin_map, stamp, now=None, static=None):
        """Add one scan (points in `map`). `static` (bool per point, default all) marks the non-ground returns kept as
        ICP targets. `now` is the receiver's clock (default: the stamp itself); a scan older
        than `delay_s` at `now` is dropped, and a random `loss` share of scans is dropped (seeded)."""
        if now is not None and now - stamp > self.delay_s:
            self.n_dropped_late += 1
            return
        if self.loss and self._rng.random() < self.loss:
            self.n_dropped_loss += 1
            return
        pts = np.asarray(points_map, np.float64).reshape(-1, 3)
        keep = np.isfinite(pts).all(1)
        if static is not None:
            static = np.asarray(static, bool)[keep]
        pts = pts[keep]
        self._icp_pts.append(pts if static is None else pts[static])
        o = np.asarray(origin_map, np.float64)
        end = self._cells(pts)
        end = end[np.unique(_key(end), return_index=True)[1]]
        if not len(end):
            return
        o_c = (o - [0.0, 0.0, self.origin_z]) / self.res
        v = end + 0.5 - o_c
        r = np.linalg.norm(v, axis=1)
        n = np.maximum(np.floor(r / _STEP).astype(np.int64), 0)
        ray = np.repeat(np.arange(len(end)), n)
        k = np.arange(len(ray)) - np.repeat(np.cumsum(n) - n, n)
        free = np.floor(o_c + v[ray] / r[ray, None] * ((k + 0.5) * _STEP)[:, None]).astype(np.int64)
        free = free[(free[:, 2] >= 0) & (free[:, 2] < self._nz)]
        free = free[np.unique(_key(free), return_index=True)[1]]
        free = free[~np.isin(_key(free), _key(end))]  # a hit beats a free pass through the same cell
        self._add(free, self.l_free, self.l_min, self.l_max)
        self._add(end, self.l_occ, self.l_min, self.l_max)

    def crop(self, center_xy, half):
        """Dense (n, n, nz) log-odds window, [0, 0] at (center - half); never allocates blocks."""
        n = round(2 * half / self.res)
        i0 = np.floor((np.asarray(center_xy, float) - half) / self.res + 0.5).astype(np.int64)
        out = np.zeros((n, n, self._nz), np.float32)
        nb = self._nb
        for bx in range(i0[0] // nb, (i0[0] + n - 1) // nb + 1):
            for by in range(i0[1] // nb, (i0[1] + n - 1) // nb + 1):
                blk = self._blocks.get((bx, by))
                if blk is None:
                    continue
                x0, y0 = max(i0[0], bx * nb), max(i0[1], by * nb)
                x1, y1 = min(i0[0] + n, (bx + 1) * nb), min(i0[1] + n, (by + 1) * nb)
                out[x0 - i0[0] : x1 - i0[0], y0 - i0[1] : y1 - i0[1]] = blk[
                    x0 - bx * nb : x1 - bx * nb, y0 - by * nb : y1 - by * nb
                ]
        return out

    def to_pointcloud(self):
        """(N, 3) centres of occupied cells."""
        out = [
            (np.argwhere(b > self.occ) + [bx * self._nb, by * self._nb, 0] + 0.5) * self.res
            + [0.0, 0.0, self.origin_z]
            for (bx, by), b in self._blocks.items()
        ]
        return np.vstack(out) if out else np.zeros((0, 3))

    def _target(self):
        """(points, unit normals) of the ICP target: raw static points thinned to one per 0.1 m voxel, with PCA normals
        where the neighbourhood is planar (other points get NaN normals and are not used)."""
        if not self._icp_pts:
            return np.zeros((0, 3)), np.zeros((0, 3))
        p = np.vstack(self._icp_pts)
        c = np.floor(p / _ICP_THIN).astype(np.int64)
        p = p[np.unique(_key(c - [0, 0, c[:, 2].min()]), return_index=True)[1]]
        if len(p) < _NORMAL_K:
            return p, np.full_like(p, np.nan)
        _, nb = cKDTree(p).query(p, _NORMAL_K)
        q = p[nb] - p[nb].mean(1, keepdims=True)
        w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", q, q))
        n = v[:, :, 0]  # eigenvector of the smallest eigenvalue
        n[~(w[:, 0] < _PLANAR * w[:, 1])] = np.nan
        return p, n

    def align(self, points_map, init_T):
        """Point-to-plane ICP of non-ground scan points against the static target: (4x4 transform, fitness). Only x,
        y and yaw are solved (z fixed). Fitness is the share of points within `icp_max_dist` of the target at the end.
        Below `min_fitness` the result is rejected and `init_T` is returned unchanged."""
        tgt, nrm = self._target()
        src = np.asarray(points_map, np.float64).reshape(-1, 3)
        if len(src) > 8000:  # shortcut: a stride subsample, a random one if scans arrive in a fixed order
            src = src[:: len(src) // 8000 + 1]
        init_T = np.asarray(init_T, float)
        if len(tgt) < 3 or len(src) < 3:
            return init_T, 0.0
        tree = cKDTree(tgt)
        T = init_T.copy()
        for _ in range(self.icp_iters):
            p = src @ T[:3, :3].T + T[:3, 3]
            d, j = tree.query(p, distance_upper_bound=self.icp_max_dist)
            ok = np.isfinite(d)
            ok[ok] = np.isfinite(nrm[j[ok]]).all(1)
            if ok.sum() < 3:
                break
            a, n = p[ok], nrm[j[ok]]
            r = np.einsum("ij,ij->i", n, a - tgt[j[ok]])
            c = a.mean(0)  # rotate about the centroid: yaw and translation stay decoupled
            u = a - c
            J = np.c_[n[:, 0], n[:, 1], n[:, 1] * u[:, 0] - n[:, 0] * u[:, 1]]
            wt = 1.0 / np.maximum(1.0, np.abs(r) / _HUBER)
            dx, dy, th = np.linalg.solve(J.T @ (J * wt[:, None]) + 1e-9 * np.eye(3), -J.T @ (wt * r))
            cs, sn = np.cos(th), np.sin(th)
            dT = np.eye(4)
            dT[:2, :2] = [[cs, -sn], [sn, cs]]
            dT[:2, 3] = c[:2] - dT[:2, :2] @ c[:2] + [dx, dy]
            T = dT @ T
            if np.hypot(dx, dy) < 1e-4 and abs(th) < 1e-5:
                break
        d, _ = tree.query(src @ T[:3, :3].T + T[:3, 3], distance_upper_bound=self.icp_max_dist)
        fit = float(np.isfinite(d).mean())
        return (T, fit) if fit >= self.min_fitness else (init_T, fit)


def fill_unknown(own, fleet, band=0.2):
    """Shared layer: take the fleet value only where the own grid is unknown (|L| < band); observed cells win."""
    return np.where(np.abs(own) < band, fleet, own)
