"""Small synthetic evidence pack (generated, never committed): a car driving past two actors, every stream present."""

import numpy as np
from PIL import Image

from hybrid_av.viz.evidence.pack import EGO_COLS, PackWriter

N, DT = 12, 0.1


def ego_row(k: int) -> np.ndarray:
    d = dict.fromkeys(EGO_COLS, 0.0)
    d.update(x=1.5 * k, y=0.0, psi=0.0, vx=15.0, steer=0.01 * k, throttle=0.3, brake=0.0, x_est=1.5 * k + 0.1)
    return np.array([d[c] for c in EGO_COLS])


def make_pack(root, streams=None, n=N, record_every=2, hide=()):
    """`streams`: names to leave out are removed by passing the complement; None = everything."""
    keep = (lambda s: True) if streams is None else (lambda s: s in streams)
    w = PackWriter(root, dt=DT, record_every=record_every)
    route = np.column_stack([np.linspace(0, 100, 101), np.zeros(101)])
    w.set_static("route_xy", route)
    rng = np.random.default_rng(0)
    for k in range(n):
        full = k % record_every == 0
        gt = np.array([[7, 0, 20.0, 1.0, 0.8, 4.5, 1.9, 1.5, 0.0, 5.0, 0.0],
                       [8, 3, 12.0, -4.0, 0.9, 0.6, 0.6, 1.7, 0.0, 1.0, 0.0]])  # fmt: skip
        gt[:, 2] -= 1.5 * k  # ego moves forward
        raw, out, rimg, oimg = {"ego": ego_row(k)}, {}, {}, {}
        if full:
            pts = rng.uniform(-40, 40, (500, 4)).astype(np.float32)
            for i, a in enumerate(gt):  # 30 points inside each box the LiDAR sees (ids in `hide` get none)
                if int(a[0]) not in hide:
                    pts[30 * i : 30 * i + 30, :3] = a[2:5] + rng.uniform(-0.4, 0.4, (30, 3)) * a[5:8]
            raw.update(
                lidar=pts, actors=gt, radar=np.array([[20.0, 0.0, 0.0, 3.0, 0], [15.0, 0.3, 0, -2.0, 1]])
            )
            rimg["camera_front"] = Image.fromarray(rng.integers(0, 255, (72, 128, 3), dtype=np.uint8))
            for cam in ("cam_F", "cam_FL", "cam_FR", "cam_R", "cam_RL", "cam_RR"):
                rimg[cam] = Image.fromarray(rng.integers(0, 255, (45, 80, 3), dtype=np.uint8))
                oimg[cam] = rng.integers(0, 5, (45, 80), dtype=np.uint8)
            det = np.column_stack([gt[:, 2:9] + 0.2, [0.9, 0.8], gt[:, 1]])
            out.update(
                detections=det,
                tracks=np.column_stack([gt[:, 0], gt[:, 2:4], gt[:, 9:11], gt[:, 1]]),  # id x y vx vy cls
                predictions=np.stack(
                    [
                        np.column_stack(
                            [gt[i, 2] + np.arange(5), gt[i, 3] + 0 * np.arange(5), np.linspace(0.1, 1, 5)]
                        )
                        for i in range(2)
                    ]
                ),
                costmap=(rng.random((40, 40)) > 0.9).astype(np.uint8),
                bev_gt=(rng.random((40, 40)) > 0.9).astype(np.uint8),
                pose=np.array([1.5 * k + 0.1, 0.05, 0.0, 0.2]),
                traj=np.column_stack([1.5 * k + np.arange(10), np.zeros(10)]),
            )
        out.update(
            mpc=np.column_stack([1.5 * k + np.arange(21) * 0.75, 0.01 * np.arange(21)]),
            supervisor=np.array([0.0 if k < 8 else 1.0, 0.0, 0.0]),
            watchdog=np.array([[0, 0.01, 0.1, 0], [1, 0.02, 0.1, 0]]),
        )
        for name in [m for m in list(raw) + list(out) if not keep(m)]:
            raw.pop(name, None), out.pop(name, None)
        rimg = {i: v for i, v in rimg.items() if keep("cameras")}
        oimg = {i: v for i, v in oimg.items() if keep("segmentation")}
        w.add(k, k * DT, 1000 + k, full=full, raw=raw, outputs=out, raw_images=rimg, out_images=oimg)
    tr = {
        "vx": np.full(n, 15.0), "cross_track": 0.1 * np.arange(n), "heading_err": np.zeros(n), "steer": 0.01 * np.arange(n),
        "throttle": np.full(n, 0.3), "brake": np.zeros(n), "ax": np.zeros(n), "solve_ms": np.full(n, 4.0), "mu_est": np.full(n, 0.8),
        "mu_true": np.full(n, 0.8), "slack_f": np.zeros(n), "ttc_min": np.full(n, 9.0), "route_s": 1.5 * np.arange(n),
        "infraction": np.zeros(n, int), "obj_dx": np.linspace(20.0, 4.0, n), "obj_dy": np.zeros(n),
        "obj_vx": np.zeros(n), "obj_vy": np.zeros(n), "vy": np.zeros(n),
    }  # fmt: skip
    w.finalize(
        {"scenario": "synthetic"}, trace=tr, route_length=100.0, speed_limit=20.0, bars={"bev_iou": 0.5}
    )
    return root
