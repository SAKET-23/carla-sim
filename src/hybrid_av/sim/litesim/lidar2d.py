"""Planar ray-cast LiDAR for LiteSim: rays versus oriented 2D boxes, one return per ray per height slab."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from hybrid_av.types import EgoState, ObjectState


def lidar2d(
    ego: EgoState,
    objects: Sequence[ObjectState],
    n_rays: int = 720,
    max_range: float = 100.0,
    slabs: Sequence[tuple[float, float]] = ((0.0, 0.8), (0.8, 1.6), (1.6, 2.4)),
    mount_z: float = 1.9,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """((N,4) x y z intensity in the sensor frame, (N,) int object ids).

    A ray hits the nearest oriented box whose z-range [z - height/2, z + height/2] (z = box centre,
    world frame, as everywhere else in the repo) overlaps the slab. Hit z is the slab centre minus mount_z; intensity is 1.
    """
    if noise_std > 0.0 and rng is None:
        raise ValueError("noise_std > 0 needs an explicit rng (the sim RNG is never used implicitly)")
    ang = np.linspace(-np.pi, np.pi, n_rays, endpoint=False)
    dirs = np.stack([np.cos(ang), np.sin(ang)], axis=1)  # sensor frame
    pts, ids = [], []
    c, s = np.cos(ego.psi), np.sin(ego.psi)
    for z0, z1 in slabs:
        rng_hit = np.full(n_rays, np.inf)
        hit_id = np.full(n_rays, -1, dtype=np.int64)
        for o in objects:
            if o.z - o.height / 2 >= z1 or o.z + o.height / 2 <= z0:
                continue
            dx, dy = o.x - ego.x, o.y - ego.y
            ctr = np.array([c * dx + s * dy, -s * dx + c * dy])  # box centre in the sensor frame
            ca, sa = np.cos(o.yaw - ego.psi), np.sin(o.yaw - ego.psi)
            org = np.array(
                [ca * -ctr[0] + sa * -ctr[1], -sa * -ctr[0] + ca * -ctr[1]]
            )  # ray origin, box frame
            d = np.stack([ca * dirs[:, 0] + sa * dirs[:, 1], -sa * dirs[:, 0] + ca * dirs[:, 1]], axis=1)
            half = np.array([o.length / 2, o.width / 2])
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (-half - org) / d, (half - org) / d
            # parallel rays: inside the slab they never leave, outside they miss
            par = d == 0.0
            inside = np.abs(org) <= half
            t1 = np.where(par, np.where(inside, -np.inf, np.inf), t1)
            t2 = np.where(par, np.where(inside, np.inf, -np.inf), t2)
            t_in = np.minimum(t1, t2).max(axis=1)
            t_out = np.maximum(t1, t2).min(axis=1)
            ok = (t_in <= t_out) & (t_in >= 0.0) & (t_in <= max_range) & (t_in < rng_hit)
            rng_hit[ok], hit_id[ok] = t_in[ok], o.id
        m = np.isfinite(rng_hit)
        r = rng_hit[m]
        if noise_std > 0.0:
            r = np.clip(r + rng.normal(0.0, noise_std, r.shape), 0.0, max_range)
        z = np.full(r.shape, 0.5 * (z0 + z1) - mount_z)
        pts.append(np.stack([r * dirs[m, 0], r * dirs[m, 1], z, np.ones_like(r)], axis=1))
        ids.append(hit_id[m])
    if not pts:
        return np.zeros((0, 4)), np.zeros(0, dtype=np.int64)
    return np.concatenate(pts), np.concatenate(ids)
