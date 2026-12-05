"""Mapping parameters (topics/mapping-1-online.md); every value below is a starting value M1-E2/E4 may tune."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MappingConfig:
    size_xyz: tuple[float, float, float] = (80.0, 80.0, 6.4)
    res: float = 0.2
    origin_z: float = -1.6  # window bottom relative to the ego
    l_occ: float = 0.85
    l_free: float = -0.4
    l_min: float = -2.0
    l_max: float = 3.5
    decay: float = 0.98
    occ_threshold: float = 0.4
    unknown_band: float = 0.2
    z_ground_offset: float = 0.0  # X0 B2 measurement replaces this
    voxel_downsample: float = 0.2
    h_lo: float = 0.3
    h_hi: float = 2.2
    r_inscribed: float = 1.25  # ego half-width 0.95 + 0.3 m (D3)
    r_inflate: float = 1.5
    k: float = 3.0
    v_min: float = 0.75  # radar dynamic gate: 3 x the 0.25 m/s Doppler sigma
    static_tags: tuple[int, ...] = (
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        20,
        26,
        28,
    )  # CARLA semantic tags that stay put; confirm on the X0 B3 bag
