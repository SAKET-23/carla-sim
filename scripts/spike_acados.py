"""acados spikes on a toy 2D point-mass OCP (10 stages): per-stage C, rti_phase, CBF stage coupling.

Verdicts merge into results/control/spikes.json. Generated C code goes to build/acados/ (ignored).
"""

import json
import time
from pathlib import Path

import casadi as ca
import numpy as np
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver

ROOT = Path(__file__).resolve().parents[1]
SPIKES = ROOT / "results/control/spikes.json"
N, DT, GAMMA, D_OBJ, P_OBJ = 10, 0.1, 0.3, 2.0, np.array([12.0, 0.3])


def record(key, verdict, outcome, **numbers):
    """Merge `key: verdict` and `key_detail: {outcome, **numbers}` into spikes.json."""
    data = json.loads(SPIKES.read_text()) if SPIKES.exists() else {}
    data[key] = verdict
    data[f"{key}_detail"] = {"outcome": outcome, **numbers}
    SPIKES.write_text(json.dumps(data, indent=2) + "\n")


def _step(x, u):
    return ca.vertcat(x[0] + DT * x[2], x[1] + DT * x[3], x[2] + DT * u[0], x[3] + DT * u[1])


def _h(x):
    return (x[0] - P_OBJ[0]) ** 2 + (x[1] - P_OBJ[1]) ** 2 - D_OBJ**2


def build(name, mode, rti=True):
    """mode: 'C' soft linear stage row, 'h' soft h(x,p)=p.x row, 'sub'/'extra' CBF variants, 'none'."""
    x, u, p = ca.SX.sym("x", 4), ca.SX.sym("u", 2), ca.SX.sym("p", 4)
    m = AcadosModel()
    m.name = f"spike_{name}"
    m.u = u
    m.x = ca.vertcat(x, ca.SX.sym("z")) if mode == "extra" else x
    z = m.x[4] if mode == "extra" else None
    m.disc_dyn_expr = ca.vertcat(_step(x, u), _h(x)) if mode == "extra" else _step(x, u)
    ocp = AcadosOcp()
    ocp.model = m
    nx = m.x.shape[0]
    if mode == "h":
        m.p = p
        m.con_h_expr = ca.dot(p, x)
    if mode == "sub":
        m.con_h_expr = _h(_step(x, u)) - (1 - GAMMA) * _h(x)
    if mode == "extra":
        m.con_h_expr = _h(x) - (1 - GAMMA) * z
    ocp.parameter_values = np.zeros(4) if mode == "h" else np.zeros(0)
    ocp.solver_options.N_horizon = N
    ocp.solver_options.tf = N * DT
    ocp.cost.cost_type = ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.model.cost_y_expr = ca.vertcat(x, u)
    ocp.model.cost_y_expr_e = x
    ocp.cost.W = np.diag([1, 1, 1, 1, 0.01, 0.01])
    ocp.cost.W_e = np.diag([1, 1, 1, 1.0])
    ocp.cost.yref, ocp.cost.yref_e = np.zeros(6), np.zeros(4)
    ocp.constraints.x0 = np.zeros(nx)
    ocp.constraints.lbu, ocp.constraints.ubu, ocp.constraints.idxbu = (
        -8 * np.ones(2),
        8 * np.ones(2),
        np.arange(2),
    )
    slack = {"zl": np.array([1e3]), "zu": np.array([1e3]), "Zl": np.array([1e4]), "Zu": np.array([1e4])}
    if mode == "C":
        ocp.constraints.C, ocp.constraints.D = np.zeros((1, nx)), np.zeros((1, 2))
        ocp.constraints.lg, ocp.constraints.ug, ocp.constraints.idxsg = -np.ones(1), np.ones(1), np.array([0])
        ocp.cost.zl, ocp.cost.zu, ocp.cost.Zl, ocp.cost.Zu = slack.values()
    elif mode == "h":
        ocp.constraints.lh, ocp.constraints.uh, ocp.constraints.idxsh = -np.ones(1), np.ones(1), np.array([0])
        ocp.cost.zl, ocp.cost.zu, ocp.cost.Zl, ocp.cost.Zu = slack.values()
    elif mode in ("sub", "extra"):
        ocp.constraints.lh, ocp.constraints.uh, ocp.constraints.idxsh = (
            np.zeros(1),
            1e9 * np.ones(1),
            np.array([0]),
        )
        ocp.cost.zl, ocp.cost.zu, ocp.cost.Zl, ocp.cost.Zu = slack.values()
    ocp.solver_options.integrator_type = "DISCRETE"
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    ocp.solver_options.nlp_solver_type = "SQP_RTI" if rti else "SQP"
    out = ROOT / "build/acados" / f"spike_{name}"
    out.mkdir(parents=True, exist_ok=True)
    ocp.code_export_directory = str(out / "c_generated_code")
    return AcadosOcpSolver(ocp, verbose=False), nx


def _set_ref(s, xref):
    for k in range(N):
        s.cost_set(k, "yref", np.concatenate([xref, [0, 0]]))
    s.cost_set(N, "yref", xref)


def spike_stage_C():
    xref, x0 = np.array([3.0, 0, 0, 0]), np.array([0.0, 0, 2.0, 0])
    res = {}
    for mode in ("C", "h"):
        s, _ = build(f"stageC_{mode}", mode, rti=False)
        _set_ref(s, xref)
        s.set(0, "lbx", x0), s.set(0, "ubx", x0)
        s.solve()
        free = s.get(3, "x")[0]
        row = np.array([3.0, 0, 0, 0])  # 3 x <= 1, i.e. x_3 <= 0.33 (free x_3 is about 0.6)
        try:
            if mode == "C":
                s.constraints_set(3, "C", row.reshape(1, 4))
            else:
                s.set(3, "p", row)
            for _ in range(5):
                s.solve()
            x3 = s.get(3, "x")[0]
            res[mode] = {
                "free_x3": float(free),
                "constrained_x3": float(x3),
                "works": bool(x3 < free - 0.1 and x3 <= 0.4),
            }
        except Exception as e:  # noqa: BLE001  the spike records any rejection
            res[mode] = {"error": repr(e)[:200], "works": False}
    if res["C"]["works"]:
        verdict, outcome = "settable", "PASSED"
    elif res["h"]["works"]:
        verdict, outcome = "use_h_params", "FAILED"  # claim fails, fallback works
    else:
        verdict, outcome = "neither", "FAILED"
    record("stage_C", verdict, outcome, **{f"{k}_route": v for k, v in res.items()})
    return verdict


def spike_rti_phase(n_solves=1000):
    xref, x0 = np.array([3.0, 1.0, 0, 0]), np.array([0.0, 0, 1.0, 0])
    a, _ = build("rti_a", "none")
    b, _ = build("rti_b", "none")
    for s in (a, b):
        _set_ref(s, xref)
    try:
        a.options_set("rti_phase", 1)
    except Exception as e:  # noqa: BLE001
        record("rti_phase", "absent", "FAILED", error=repr(e)[:200])
        return "absent"
    stale = np.array([5.0, 5.0, 0, 0])
    a.set(0, "lbx", stale), a.set(0, "ubx", stale)
    a.solve()
    a.set(0, "lbx", x0), a.set(0, "ubx", x0)
    a.options_set("rti_phase", 2)
    a.solve()
    b.options_set("rti_phase", 0)
    b.set(0, "lbx", x0), b.set(0, "ubx", x0)
    b.solve()
    diff = float(np.max(np.abs(a.get(0, "u") - b.get(0, "u"))))
    prep, fb = [], []
    for _ in range(n_solves):
        a.options_set("rti_phase", 1)
        t = time.perf_counter()
        a.solve()
        prep.append(time.perf_counter() - t)
        a.options_set("rti_phase", 2)
        t = time.perf_counter()
        a.solve()
        fb.append(time.perf_counter() - t)
    verdict = "present" if diff < 1e-8 else "present_mismatch"
    record(
        "rti_phase",
        verdict,
        "PASSED" if verdict == "present" else "FAILED",
        u0_diff=diff,
        prep_ms_median=float(np.median(prep) * 1e3),
        feedback_ms_median=float(np.median(fb) * 1e3),
        n_solves=n_solves,
    )
    return verdict


def spike_cbf(variant, steps=40):
    s, nx = build(f"cbf_{variant}", variant)
    x = np.array([0.0, 0, 5.0, 0])
    xs, us = ca.SX.sym("x", 4), ca.SX.sym("u", 2)
    hf = ca.Function("h", [xs], [_h(xs)])
    step = ca.Function("f", [xs, us], [_step(xs, us)])
    z_prev = float(hf(x))
    xref = np.array([20.0, 0, 5.0, 0])
    _set_ref(s, xref)
    guess = np.zeros(nx)
    guess[:4] = x
    for k in range(N + 1):
        s.set(k, "x", guess)
    times, hmin, first_status = [], float(hf(x)), None
    for t in range(steps):
        x0 = np.append(x, z_prev) if variant == "extra" else x
        s.set(0, "lbx", x0), s.set(0, "ubx", x0)
        for _ in range(5 if t == 0 else 1):
            t0 = time.perf_counter()
            status = s.solve()
            times.append(time.perf_counter() - t0)
            if t == 0:
                first_status = status
        z_prev = float(hf(x))
        x = np.array(step(x, s.get(0, "u"))).ravel()
        hmin = min(hmin, float(hf(x)))
    ok = bool(first_status == 0 and hmin >= -1e-3)
    out = {
        "first_status": int(first_status),
        "min_h": hmin,
        "solve_ms": float(np.median(times) * 1e3),
        "ok": ok,
        "end_x": float(x[0]),
    }
    record(f"cbf_{variant}", "ok" if ok else "failed", "PASSED" if ok else "FAILED", **out)
    return out


def record_cbf_verdict():
    d = json.loads(SPIKES.read_text())
    sub, ex = d.get("cbf_sub_detail"), d.get("cbf_extra_detail")
    verdict = (
        "substitution_ok"
        if sub and sub["outcome"] == "PASSED"
        else ("extra_state_ok" if ex and ex["outcome"] == "PASSED" else "neither")
    )
    record(
        "cbf_coupling",
        verdict,
        "PASSED" if verdict != "neither" else "FAILED",
        substitution=sub,
        extra_state=ex,
    )
    return verdict
