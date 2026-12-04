"""NMPC model: Pacejka dynamic bicycle written once as CasADi expressions."""

from dataclasses import dataclass

import casadi as ca

from hybrid_av.vehicle.dynamics import TAU_KIN, V_BLEND_LO, V_FLOOR_EPS, V_KIN_SWITCH
from hybrid_av.vehicle.params import TyreParams, VehicleParams, stiffness_to_B


@dataclass
class CasadiModel:
    f: ca.Function  # (x8, u2, p) -> xdot8; x8 = [X, Y, psi, vx, vy, r, delta, ax], u = [ddelta, jx]
    nx: int = 8
    nu: int = 2
    np: int = 1  # p = [mu]


def build_model(params: VehicleParams | None = None, tyre: TyreParams | None = None) -> CasadiModel:
    p, t = params or VehicleParams(), tyre or TyreParams()
    x, u, mu = ca.SX.sym("x", 8), ca.SX.sym("u", 2), ca.SX.sym("mu")
    psi, vx, vy, r, delta, ax = (x[i] for i in range(2, 8))
    v = 0.5 * (vx + ca.sqrt(vx * vx + V_FLOOR_EPS**2))
    af = delta - ca.atan2(vy + p.a * r, v)
    ar = -ca.atan2(vy - p.b * r, v)
    Bf = stiffness_to_B(t.C_alpha_f, t.C, t.D, t.Fzf)
    Br = stiffness_to_B(t.C_alpha_r, t.C, t.D, t.Fzr)
    fyf = mu * t.Fzf * t.D * ca.sin(t.C * ca.atan(Bf * af))
    fyr = mu * t.Fzr * t.D * ca.sin(t.C * ca.atan(Br * ar))
    cd = ca.cos(delta)
    dyn = ca.vertcat(
        ax + r * vy,
        (fyf * cd + fyr) / p.m - r * vx,
        (p.a * fyf * cd - p.b * fyr) / p.Iz,
    )
    r_kin = vx * ca.tan(delta) / p.L
    kin = ca.vertcat(ax, (p.b * r_kin - vy) / TAU_KIN, (r_kin - r) / TAU_KIN)
    s = (vx - V_BLEND_LO) / (V_KIN_SWITCH - V_BLEND_LO)
    w = ca.if_else(s <= 0, 0, ca.if_else(s >= 1, 1, s * s * (3 - 2 * s)))
    rates = (1 - w) * kin + w * dyn  # [vx_dot, vy_dot, r_dot]
    xd = ca.vertcat(
        vx * ca.cos(psi) - vy * ca.sin(psi),
        vx * ca.sin(psi) + vy * ca.cos(psi),
        r,
        rates,
        u,
    )
    return CasadiModel(ca.Function("f_pacejka", [x, u, mu], [xd]))
