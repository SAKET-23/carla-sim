"""mapping_node core: base_link scan + ego + tracks + radar -> grid -> costmap, dynamic layer, voxels. No rclpy."""

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from hybrid_av.mapping.config import MappingConfig
from hybrid_av.mapping.costmap import build_costmap
from hybrid_av.mapping.dynamic import points_in_boxes, radar_dynamic_cells
from hybrid_av.mapping.fleet_map import fill_unknown
from hybrid_av.mapping.ground import segment_ground
from hybrid_av.mapping.voxel_grid import VoxelGrid
from hybrid_av.types import Costmap, EgoState, ObjectState


@dataclass(frozen=True, slots=True)
class MappingOutput:
    costmap: Costmap  # .cost, .dynamic: (H, W) [row = y, col = x]
    voxels: np.ndarray  # (N, 3) occupied voxel centres in odom


def map_to_odom_points(p_map: np.ndarray, m2o: tuple[float, float, float]) -> np.ndarray:
    """m2o is the pose of odom in map (x, y, yaw), as localization_node publishes it."""
    x, y, yaw = m2o
    c, s = math.cos(yaw), math.sin(yaw)
    d = np.asarray(p_map, np.float64) - [x, y, 0.0]
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]]


def objects_map_to_odom(objs: Sequence[ObjectState], m2o: tuple[float, float, float]) -> list[ObjectState]:
    x, y, yaw = m2o
    c, s = math.cos(yaw), math.sin(yaw)

    def rot(a, b):
        return c * a + s * b, -s * a + c * b

    out = []
    for o in objs:
        (px, py), (vx, vy) = rot(o.x - x, o.y - y), rot(o.vx, o.vy)
        out.append(dataclasses.replace(o, x=px, y=py, vx=vx, vy=vy, yaw=o.yaw - yaw))
    return out


class MappingCore:
    def __init__(self, cfg: MappingConfig, lidar_mount: tuple[float, ...], radar_exts: dict) -> None:
        self.cfg, self.mount, self.exts = cfg, np.asarray(lidar_mount[:3], np.float64), radar_exts
        self.grid = VoxelGrid(
            cfg.size_xyz, cfg.res, cfg.origin_z, cfg.l_occ, cfg.l_free, cfg.l_min, cfg.l_max, cfg.decay
        )

    def step(self, pts_base, ego: EgoState, tracks_odom, radar, stamp: float, fleet_map=None,
             map_to_odom=(0.0, 0.0, 0.0)) -> MappingOutput:  # fmt: skip
        """pts_base (N, >=3) in base_link (mount already applied), ego and tracks in odom; fleet_map (M, 3) in map,
        re-expressed with the current map -> odom every call, so a jump shows in the next cycle."""
        g, cfg = self.grid, self.cfg
        p = np.asarray(pts_base, np.float64)[:, :3]
        c, s = math.cos(ego.psi), math.sin(ego.psi)
        rot = lambda q: np.c_[ego.x + c * q[:, 0] - s * q[:, 1], ego.y + s * q[:, 0] + c * q[:, 1], q[:, 2]]
        po = rot(p)
        gm = segment_ground(p, None) if len(p) else np.zeros(0, bool)
        in_box = points_in_boxes(po, tracks_odom)
        g.scroll((ego.x, ego.y, 0.0))
        g.update(po, rot(self.mount[None])[0], hit_mask=~gm & ~in_box)
        nx, ny = g._n[:2]
        i0 = g._i0
        ij = np.floor(po[:, :2] / g.res).astype(int) - i0[:2]
        ok = (ij >= 0).all(1) & (ij < (nx, ny)).all(1)
        gz, n = (
            np.zeros((nx, ny)),
            np.zeros((nx, ny)),
        )  # shortcut: ground column height = mean of its ground points
        sel = ok & gm
        np.add.at(gz, (ij[sel, 0], ij[sel, 1]), po[sel, 2])
        np.add.at(n, (ij[sel, 0], ij[sel, 1]), 1)
        gz = np.where(n > 0, gz / np.maximum(n, 1), np.nan)
        dyn = radar_dynamic_cells(
            radar, self.exts, ego, (i0[0] * g.res, i0[1] * g.res), g.res, (nx, ny), cfg.v_min
        )
        dyn[ij[ok & in_box, 0], ij[ok & in_box, 1]] = True
        L = g.log_odds()
        if fleet_map is not None and len(fleet_map):
            L = fill_unknown(L, self._fleet_layer(fleet_map, map_to_odom), cfg.unknown_band)
        view = type(
            "View", (), {"log_odds": lambda _: L, "res": g.res, "_i0": i0}
        )()  # build_costmap reads these three
        cm = build_costmap(view, gz, None, dyn, h_lo=cfg.h_lo, h_hi=cfg.h_hi, r_inscribed=cfg.r_inscribed,
                           r_inflate=cfg.r_inflate, k=cfg.k, stamp=stamp)  # fmt: skip
        idx = np.argwhere(L > cfg.occ_threshold)
        vox = (idx + [i0[0], i0[1], i0[2]] + 0.5) * g.res
        return MappingOutput(cm, vox)

    def _fleet_layer(self, fleet_map, m2o) -> np.ndarray:
        """Window-order log-odds with the fleet's occupied cells (odom via the current map -> odom) at l_occ."""
        g = self.grid
        q = map_to_odom_points(fleet_map, m2o)
        c = np.floor(q / g.res).astype(int) - g._i0
        c = c[(c >= 0).all(1) & (c < g._n).all(1)]
        F = np.zeros(g._n, np.float32)
        F[c[:, 0], c[:, 1], c[:, 2]] = g.l_occ
        return F
