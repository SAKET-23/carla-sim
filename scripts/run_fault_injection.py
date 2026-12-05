"""F3-02 (fault matrix) and F3-01 (pure pursuit vs Stanley) on LiteSim, with video, key frames and plots.

uv run python scripts/run_fault_injection.py --f302 [--media]   # 20 injections per kind, LTV and NMPC ipopt
uv run python scripts/run_fault_injection.py --f301 [--media]   # writes results/control/f301_l2.json
"""

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hybrid_av.config import load_dataclass
from hybrid_av.mpc.controller import BicycleMPC, MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.safety.fallback import FallbackConfig
from hybrid_av.safety.inject import KINDS, Guarded
from hybrid_av.sim.base import Scenario
from hybrid_av.sim.litesim.rules import ego_box_offset
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import PolicyAction
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import TyreParams, VehicleParams

P, LM, G = VehicleParams(), LongitudinalMap(), 9.81
MEDIA = ROOT / "runs" / "videos" / "x6_a9"
LANE_HALF = (3.5 - P.width) / 2  # centre offset at which the body touches the lane line


def fault_route(v=12.0):
    return RouteBuilder.concat(
        RouteBuilder.straight(30, v), RouteBuilder.arc(80.0, 1.2, v), RouteBuilder.straight(300, v)
    )


def _controller(name):
    if name == "ltv":
        return BicycleMPC(P, MPCConfig()), MPCConfig()
    from hybrid_av.mpc.nmpc import BicycleNMPC, NMPCConfig

    cfg = load_dataclass(NMPCConfig, ROOT / "configs/mpc/nmpc.yaml")
    return BicycleNMPC(P, TyreParams(), cfg, backend="ipopt"), replace(MPCConfig(), N=cfg.N)


def run_episode(kind, tick, controller="ltv", route=None, v0=10.0, mu=1.0, fcfg=None, freeze=True,
                max_ticks=900, stop_after=None):  # fmt: skip
    """Closed loop on LiteSim with `kind` injected from `tick` on. Ends when the car has stopped after the fault,
    after `stop_after` ticks from the fault if given, on a collision, or at max_ticks."""
    route = route or fault_route(max(v0, 5.0))
    scn = Scenario("fault", 0, route, None, (), mu, (), (), (), 120.0, v0)
    inner, mcfg = _controller(controller)
    stack = AutonomyStack(P, LM, mcfg, ReferenceConfig())
    guard = Guarded(inner, P, route, fcfg or FallbackConfig(), kind, tick, freeze)
    stack.mpc = guard
    sim = LiteSim(P, LM)
    obs = sim.reset(scn)
    stack.reset(route)
    rows, collision = [], "none"
    for k in range(max_ticks):
        feats = stack.features(obs)
        out = stack.act(obs, PolicyAction(1.0, 0.0, 0.0), feats)
        e = obs.ego
        lat = route.project(e.x, e.y).lateral
        rows.append((e.t, e.x, e.y, e.psi, e.vx, e.r, out.control.delta, out.control.ax, out.command.steer,
                     out.command.brake, lat, guard.levels[-1]))  # fmt: skip
        obs, info = sim.step(out.command)
        collision = info.collision
        if collision != "none" or info.route_completed:
            break
        if k >= tick and (obs.ego.vx < 0.05 or (stop_after and k >= tick + stop_after)):
            break
    tr = dict(zip(("t", "x", "y", "psi", "vx", "r", "delta", "ax", "steer", "brake", "cross_track", "level"),
                  np.array(rows).T))  # fmt: skip
    tr["route_xy"] = np.column_stack([route.x, route.y])
    tr["ego_box"] = np.array([P.length, P.width, ego_box_offset(P)])
    tr["infraction"] = np.zeros(len(rows), np.int8)
    post = tr["cross_track"][tick:]
    ok_stop = bool(obs.ego.vx < 0.1)  # post-step speed
    return {
        "kind": kind, "tick": tick, "controller": controller, "stopped": ok_stop, "collision": collision,
        "route_completed": bool(info.route_completed), "max_lat_m": float(np.abs(post).max()),
        "in_lane": bool(np.abs(post).max() < LANE_HALF), "t_stop_s": float(tr["t"][-1] - tr["t"][tick]),
        "max_level": int(tr["level"].max()), "stop_in_lane": bool(
            ok_stop and collision == "none" and not info.route_completed and np.abs(post).max() < LANE_HALF),
        "trace": tr,
    }  # fmt: skip


def run_f302(n=20, controllers=("ltv", "nmpc"), seed=0, media=False):
    rng = np.random.default_rng(seed)
    out = {}
    for c in controllers:
        for kind in KINDS:
            eps = [run_episode(kind, int(t), c, v0=float(v)) for t, v in
                   zip(rng.integers(20, 160, n), rng.uniform(8.0, 12.0, n))]  # fmt: skip
            out[f"{c}/{kind}"] = {
                "n": n, "stop_in_lane": sum(e["stop_in_lane"] for e in eps),
                "collisions": sum(e["collision"] != "none" for e in eps),
                "max_lat_m": max(e["max_lat_m"] for e in eps), "t_stop_s_max": max(e["t_stop_s"] for e in eps),
                "max_level": max(e["max_level"] for e in eps),
            }  # fmt: skip
            if media:
                worst = max(eps, key=lambda e: e["max_lat_m"])
                save_media(worst, MEDIA / f"{c}_{kind}", worst["tick"], f"{c} {kind} (worst of {n})")
    return out


def _routes_f301():
    s = RouteBuilder.straight
    a = RouteBuilder.arc
    return [
        ("straight", [s(400, 20.0)], np.inf),
        ("arc150", [s(20, 20.0), a(150.0, 1.2, 20.0), s(300, 20.0)], 150.0),
        ("arc100", [s(20, 20.0), a(100.0, 1.5, 20.0), s(300, 20.0)], 100.0),
        ("arc60", [s(20, 20.0), a(60.0, 1.5, 20.0), s(300, 20.0)], 60.0),
        ("sbend100", [s(20, 20.0), a(100.0, 0.8, 20.0), a(100.0, -0.8, 20.0), s(300, 20.0)], 100.0),
    ]


def run_f301(seed=0, speeds=(5.0, 10.0, 15.0, 20.0), mus=(1.0, 0.35), media=False):
    rng = np.random.default_rng(seed)
    cases = []
    for name, segs, rmin in _routes_f301():
        for mu in mus:
            for v in speeds:
                v0 = min(v, 0.8 * float(np.sqrt(0.7 * mu * G * rmin)))  # L0 must be able to drive it at all
                cases.append((name, mu, v0, int(rng.integers(20, 100)), RouteBuilder.concat(*segs)))
    res = {}
    base = FallbackConfig()
    cap = {"l2_v_cap": 8.0}  # B: Stanley steady-arc offset 0.42 m at 10 m/s, so slower than 10
    variants = {
        "pure_pursuit": replace(base, l2="pure_pursuit"), "stanley": replace(base, l2="stanley"),
        "lqr": replace(base, l2="lqr"), "stanley_cap": replace(base, l2="stanley", **cap),
        "lqr_cap": replace(base, l2="lqr", **cap),
    }  # fmt: skip
    for variant, vcfg in variants.items():
        eps = []
        for name, mu, v0, tick, route in cases:
            route = replace(route, speed_limit=np.full_like(route.speed_limit, v0))
            e = run_episode("exception", tick, "ltv", route, v0, mu, vcfg,
                            freeze=False, stop_after=102)  # fmt: skip
            tr, i0 = e["trace"], tick + 2  # levels 1, 1, then L2 from the third failure
            ct, d = tr["cross_track"][i0:], tr["delta"][i0:]
            mu_ = np.full(len(ct), mu)
            e |= {"case": f"{name}/mu{mu}/v{v0:.1f}", "rmse": float(np.sqrt(np.mean(ct**2))),
                  "jerk_rms": float(np.sqrt(np.mean(np.diff(d, 2) ** 2)) / 0.05**2) if len(d) > 2 else 0.0,
                  "ay_ratio": float(np.max(np.abs(tr["vx"][i0:] * tr["r"][i0:]) / (mu_ * G))),
                  "max_ct": float(np.abs(ct).max()), "l2_ticks": int((tr["level"][i0:] == 2).sum())}  # fmt: skip
            eps.append(e)
        worst = max(eps, key=lambda e: e["max_ct"])
        res[variant] = {
            "cases": len(eps), "max_cross_track_m": worst["max_ct"], "worst_case": worst["case"],
            "rmse_m": float(np.sqrt(np.mean([e["rmse"] ** 2 for e in eps]))),
            "steer_jerk_rms": float(np.mean([e["jerk_rms"] for e in eps])),
            "max_ay_over_mu_g": max(e["ay_ratio"] for e in eps),
            "lane_departures": sum(e["max_ct"] >= LANE_HALF for e in eps),
            "min_l2_ticks": min(e["l2_ticks"] for e in eps),
        }  # fmt: skip
        if media:
            typ = sorted(eps, key=lambda e: e["max_ct"])[len(eps) // 2]
            for tag, e in (("worst", worst), ("typical", typ)):
                save_media(e, ROOT / "runs/videos/r3" / f"{variant}_{tag}", e["tick"] + 2,
                           f"F3-01 {variant} {tag}: {e['case']}")  # fmt: skip
    res["winner"] = min(variants, key=lambda k: (res[k]["max_cross_track_m"], res[k]["rmse_m"]))
    res["bar_max_cross_track_m"] = 1.0
    return res


def save_media(ep, out: Path, fault_tick: int, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import make_video as mv
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    tr = ep["trace"]
    np.savez(out / "trace.npz", **tr)
    subprocess.run([sys.executable, str(ROOT / "scripts/make_video.py"), "--litesim", str(out / "trace.npz"),
                    "--out", str(out / "video.mp4"), "--every", "2"], check=True, capture_output=True)  # fmt: skip
    n = len(tr["t"])
    for name, i in (("start", 0), ("fault", min(fault_tick, n - 1)), ("end", n - 1)):
        mv.render_litesim_frame(tr, i).save(out / f"{name}.png")
    fig, ax = plt.subplots(4, 1, sharex=True, figsize=(8, 8))
    for a, key, lab in zip(
        ax, ("vx", "delta", "cross_track", "level"), ("speed m/s", "steer rad", "lateral m", "level")
    ):
        a.step(tr["t"], tr[key], where="post") if key == "level" else a.plot(tr["t"], tr[key])
        a.set_ylabel(lab)
        a.axvline(tr["t"][min(fault_tick, n - 1)], color="r", ls="--")
    ax[0].set_title(title)
    ax[2].axhline(LANE_HALF, color="k", lw=0.5), ax[2].axhline(-LANE_HALF, color="k", lw=0.5)
    ax[3].set_xlabel("time s (dashed: fault)")
    fig.tight_layout()
    fig.savefig(out / "plot.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--f302", action="store_true")
    ap.add_argument("--f301", action="store_true")
    ap.add_argument("--media", action="store_true")
    a = ap.parse_args()
    if a.f302:
        print(json.dumps(run_f302(media=a.media), indent=1))
    if a.f301:
        r = run_f301(media=a.media)
        (ROOT / "results/control/f301_l2.json").write_text(json.dumps(r, indent=1) + "\n")
        print(json.dumps(r, indent=1))
