"""Layout compositor (evidence-recording.md section 5): render_frame(pack, "L1".."L7", tick) -> (1920x1080 image, texts).

`texts` lists every (pane, string) drawn, so tests and reviewers can compare the on-screen numbers with metrics_per_tick.csv.
A pane whose stream is absent is drawn as a labelled NOT RECORDED pane, never blank.
"""

import numpy as np
from PIL import Image

from hybrid_av.perception.visibility import actors_visible
from hybrid_av.sensors.calibration import Pinhole, project
from hybrid_av.viz.evidence.draw import (
    AMBER,
    APPROACHING,
    BG,
    BLUE,
    DIM,
    EDGES,
    FG,
    GREEN,
    HDR,
    PALETTE,
    RECEDING,
    RED,
    STATIC,
    Bev,
    Pane,
    corners,
    line_plot,
    to_ego,
)  # fmt: skip
from hybrid_av.viz.evidence.metrics import CLASSES, bar_met
from hybrid_av.viz.evidence.pack import BEV_GROUND, EGO_COLS, Pack

SUP_STATES = ("NOMINAL", "DEGRADED", "TOR", "MRM")
CAM_MOUNT = {
    "camera_front": (1.5, 0.0, 1.6),
    "cam_F": (0.0, 0.0, 1.8),
}  # x, y, z in base_link (rig yaml); both look forward
SURROUND = (
    ("cam_F", "F"),
    ("cam_FL", "FL"),
    ("cam_FR", "FR"),
    ("cam_R", "R"),
    ("cam_RL", "RL"),
    ("cam_RR", "RR"),
)
SEG_RGB = np.array(
    [[(i * 67) % 256, (i * 131 + 60) % 256, (i * 29 + 110) % 256] for i in range(32)], np.uint8
)
GROUND_RGB = {"road": (90, 90, 96), "sidewalk": (140, 150, 90)}
BEV_RGB = np.array(
    [[30, 32, 40], *[PALETTE[c] for c in CLASSES], *[GROUND_RGB[g] for g in BEV_GROUND]], np.uint8
)
ROW = 26


def _ego(pack, tick):
    e = pack.get("ego", tick)
    return (
        (e[EGO_COLS.index("x")], e[EGO_COLS.index("y")], e[EGO_COLS.index("psi")])
        if e is not None
        else (0.0, 0.0, 0.0)
    )


def _cls_color(c) -> tuple:
    return PALETTE[CLASSES[int(c)]]


CARLA_ONLY = (
    "lidar",
    "radar",
    "camera",
    "image",
    "segmentation",
    "costmap",
    "BEV GT",
    "pose",
    "mesh",
    "detections",
)


HIDDEN = (110, 110, 110)  # GT boxes the LiDAR cannot see: drawn, not scored


def _gt(pack, tick) -> list:
    """[(actor row, colour)] of the GT actors: class colour when scored, grey when hidden (too few LiDAR points)."""
    a, pts = pack.get("actors", tick), pack.get("lidar", tick)
    if a is None:
        return []
    vis = actors_visible(pts, a) if pts is not None and len(a) else [True] * len(a)
    return [(r, _cls_color(r[1]) if v else HIDDEN) for r, v in zip(a, vis, strict=True)]


def _f3(v: float) -> str:
    return "n/a" if np.isnan(v) else f"{v:.3f}"


def _nr(pane_name, pack, tick, w, h, what) -> Pane:
    p = Pane(pane_name, w, h).header(pack, tick)
    if pack.manifest.get("backend") in ("litesim", "ros-litesim") and any(k in what for k in CARLA_ONLY):
        host = pack.manifest.get("host") or "this host"
        return p.not_available(f"not available on {host}: needs CARLA (pod)")
    return p.not_recorded(what)


# ---------------------------------------------------------------- BEV panes
def bev_world_pane(pack, tick, w, h, title, range_m=45.0) -> Pane:
    """Ego-centred BEV: route, GT actors with ids, MPC horizon, chosen trajectory, predictions."""
    p = Pane(title, w, h).header(pack, tick)
    bev = Bev(p, (0, HDR, w, h - HDR), range_m)
    bev.grid()
    ego, y = _ego(pack, tick), h - 20
    for name, color, label in (
        ("route_xy", (90, 200, 120), "route"),
        ("lane_edges_xy", (90, 94, 106), "lane edges"),
    ):
        a = pack.static(name)
        if a is not None:
            bev.poly(to_ego(a, ego), color, 2 if name == "route_xy" else 1)
    for stream, color, label in (
        ("mpc", AMBER, "MPC horizon"),
        ("traj", (80, 210, 230), "chosen trajectory"),
    ):
        a = pack.get(stream, tick)
        if a is not None:
            bev.poly(to_ego(a, ego), color, 3)
            p.text((8, y), f"{label}: {len(a)} pts", fill=color, size=14)
            y -= 18
    actors = pack.get("actors", tick)
    if actors is None:
        p.text((8, y), "actors: not recorded this tick", fill=AMBER, size=14)
    else:
        for r in actors:
            bev.box(
                r[2], r[3], r[5], r[6], r[8], _cls_color(r[1]), label=f"#{int(r[0])} {CLASSES[int(r[1])]}"
            )
        p.text((8, y), f"GT actors within 80 m: {len(actors)}", size=14)
    pred = pack.get("predictions", tick)
    for tr in pred if pred is not None else []:
        bev.poly(tr[:, :2], (230, 230, 230), 1)
    return p


def lidar_bev_pane(pack, tick, w, h, title="LiDAR BEV +-50 m", range_m=50.0) -> Pane:
    """Points by height, GT (dashed) vs detections (solid), track ids, prediction cones."""
    pts = pack.get("lidar", tick)
    if pts is None:
        return _nr(title, pack, tick, w, h, "lidar")
    p = Pane(title, w, h).header(pack, tick)
    bev = Bev(p, (0, HDR, w, h - HDR), range_m)
    bev.grid()
    bev.points(pts.astype(np.float32))
    for r, c in _gt(pack, tick):
        bev.box(r[2], r[3], r[5], r[6], r[8], c, dashed=True)
    tracks = pack.get("tracks", tick)
    for d in pack.get("detections", tick) if pack.get("detections", tick) is not None else []:
        tid = ""
        if tracks is not None and len(tracks):
            j = int(np.argmin(np.hypot(tracks[:, 1] - d[0], tracks[:, 2] - d[1])))
            tid = f" #{int(tracks[j, 0])}" if np.hypot(tracks[j, 1] - d[0], tracks[j, 2] - d[1]) < 3 else ""
        bev.box(d[0], d[1], d[3], d[4], d[6], _cls_color(d[8]), label=f"{d[7]:.2f}{tid}")
    for tr in pack.get("predictions", tick) if pack.get("predictions", tick) is not None else []:
        bev.poly(tr[:, :2], (235, 235, 235), 1)
        for x, y, sg in tr[:: max(1, len(tr) // 4)]:
            cx, cy = bev.px(x, y)
            e = max(sg * bev.s, 2)
            p.d.ellipse([cx - e, cy - e, cx + e, cy + e], outline=(200, 200, 200))
    n_det = len(pack.get("detections", tick)) if pack.get("detections", tick) is not None else None
    p.text(
        (8, h - 20),
        f"{len(pts)} points  detections: "
        + ("not recorded" if n_det is None else str(n_det))
        + "   dashed = GT (grey = hidden, not scored), solid = detection",
        size=14,
    )
    return p


STATIC_MS = 0.1  # |Doppler| below this is noise around zero (all returns are +-0.0 at standstill)


def radar_pane(pack, tick, w, h, title="Radar BEV (Doppler)") -> Pane:
    r = pack.get("radar", tick)
    if r is None:
        return _nr(title, pack, tick, w, h, "radar")
    p = Pane(title, w, h).header(pack, tick)
    bev = Bev(p, (0, HDR, w, h - HDR), 60.0)
    bev.grid(20.0)
    for rng, az, _, v, _ in r:
        x, y = rng * np.cos(az), rng * np.sin(az)
        a, b = bev.px(x, y)
        col = (
            STATIC if abs(v) < STATIC_MS else APPROACHING if v < 0 else RECEDING
        )  # CARLA: negative = toward the sensor
        p.d.ellipse([a - 4, b - 4, a + 4, b + 4], fill=col)
    v = r[:, 3]
    n_app, n_rec, n_0 = (
        int((v <= -STATIC_MS).sum()),
        int((v >= STATIC_MS).sum()),
        int((abs(v) < STATIC_MS).sum()),
    )
    p.text(
        (8, h - 40),
        f"{len(r)} detections  approaching (red) {n_app}  receding (blue) {n_rec}  static/zero (grey) {n_0}",
        size=14,
    )
    p.text((8, h - 20), "sign check: Doppler < 0 = toward the sensor (CARLA)", fill=DIM, size=13)
    return p


def track_map_pane(pack, tick, w, h, title="Map and trajectory (est vs GT)") -> Pane:
    """Estimated map (LiDAR scans placed by the estimated pose) growing, with estimated and GT trajectories."""
    if not pack.has("pose") or not pack.has("lidar"):
        return _nr(title, pack, tick, w, h, "pose" if not pack.has("pose") else "lidar")
    c = pack.__dict__.setdefault("_map", {"tick": -1, "pts": np.zeros((0, 2))})
    if tick < c["tick"]:
        c.update(tick=-1, pts=np.zeros((0, 2)))
    for k in (k for k in pack.ticks() if c["tick"] < k <= tick):
        pose, scan = pack.get("pose", k), pack.get("lidar", k)
        if pose is not None and scan is not None:
            s = scan[::25, :2].astype(float)
            cs, sn = np.cos(pose[2]), np.sin(pose[2])
            c["pts"] = np.vstack(
                [
                    c["pts"],
                    np.column_stack(
                        [pose[0] + cs * s[:, 0] - sn * s[:, 1], pose[1] + sn * s[:, 0] + cs * s[:, 1]]
                    ),
                ]
            )
    c["tick"] = tick
    ticks = [k for k in pack.ticks() if k <= tick and pack.get("pose", k) is not None]
    est = np.array([pack.get("pose", k)[:2] for k in ticks]).reshape(-1, 2)
    gt = np.array([_ego(pack, k)[:2] for k in ticks]).reshape(-1, 2)
    p = Pane(title, w, h).header(pack, tick)
    allp = np.vstack([c["pts"], est, gt]) if len(est) else c["pts"]
    if not len(allp):
        return p.not_recorded("map points")
    lo, hi = allp.min(0), allp.max(0)
    s = min((w - 20) / max(hi[0] - lo[0], 1), (h - HDR - 20) / max(hi[1] - lo[1], 1))
    pt = lambda a: (10 + (a[0] - lo[0]) * s, h - 10 - (a[1] - lo[1]) * s)
    p.d.point([pt(a) for a in c["pts"]], fill=(120, 130, 150))
    for tr, col in ((gt, GREEN), (est, AMBER)):
        if len(tr) > 1:
            p.d.line([pt(a) for a in tr], fill=col, width=3)
    p.text((8, HDR + 6), "GT trajectory (green)  estimated (amber)  loop closures: not recorded", size=14)
    p.text((8, HDR + 24), f"map points {len(c['pts'])}  keyframes {len(ticks)}", size=14)
    return p


# ---------------------------------------------------------------- camera panes
def camera_pane(pack, tick, w, h, title="Front camera (3D boxes)") -> Pane:
    cid = next((c for c in CAM_MOUNT if pack.image("raw", c, tick) is not None), None)
    if cid is None:
        return _nr(title, pack, tick, w, h, "front camera")
    img = pack.image("raw", cid, tick)
    p = Pane(title, w, h).header(pack, tick)
    s, ox, oy = p.fit(img)
    cam, (mx, my, mz) = Pinhole.from_fov(img.width, img.height, 90.0), CAM_MOUNT[cid]

    def draw(box, color, dashed, label):
        c = corners(*box)
        cc = np.column_stack([-(c[:, 1] - my), -(c[:, 2] - mz), c[:, 0] - mx])  # right, down, forward
        uv, _ = project(cc, cam)
        uv = uv * s + [ox, oy]
        front = cc[:, 2] > 0.2
        for a, b in EDGES:
            if front[a] and front[b]:
                (p.dashed if dashed else lambda u, v, f, width: p.d.line([*u, *v], fill=f, width=width))(
                    tuple(uv[a]), tuple(uv[b]), color, 2
                )
        if front[4:].any():
            p.text(tuple(uv[4:][front[4:]].min(0)), label, fill=color, size=14)

    for r, c in _gt(pack, tick):
        draw((r[2], r[3], r[4], r[5], r[6], r[7], r[8]), c, True, "")
    tracks = pack.get("tracks", tick)
    for d in pack.get("detections", tick) if pack.get("detections", tick) is not None else []:
        tid = ""
        if tracks is not None and len(tracks):
            j = int(np.argmin(np.hypot(tracks[:, 1] - d[0], tracks[:, 2] - d[1])))
            tid = f" #{int(tracks[j, 0])}"
        draw((*d[:7],), _cls_color(d[8]), False, f"{CLASSES[int(d[8])]} {d[7]:.2f}{tid}")
    p.text(
        (8, h - 20),
        "dashed = GT (grey = hidden, not scored), solid = detection (class colour)",
        fill=DIM,
        size=13,
    )
    return p


def seg_tile(pack, tick, w, h, cam, name) -> Pane:
    title = f"{name} cam + seg"
    img = pack.image("raw", cam, tick)
    if img is None:
        return _nr(title, pack, tick, w, h, f"{cam} image and segmentation")
    seg = pack.image("out", cam, tick)
    p = Pane(title, w, h).header(pack, tick)
    if seg is None:
        p.fit(img)
        p.text((8, h - 20), "NOT RECORDED: segmentation", fill=AMBER, size=14)
        return p
    ov = Image.blend(img, Image.fromarray(SEG_RGB[seg % len(SEG_RGB)]).resize(img.size, Image.NEAREST), 0.5)
    m = pack.ego_mask(cam)
    if m is not None:  # our own body: not scored, drawn gray
        a = np.array(ov)
        a[m] = 70
        ov = Image.fromarray(a)
    p.fit(ov)
    v = pack.at(f"seg_miou_{cam}", tick)
    run = pack.summary(tick).get(f"seg_miou_{cam}", float("nan"))
    p.text((8, h - 20), f"mIoU {_f3(v)}  mean {_f3(run)}  {len(np.unique(seg))} classes", fill=FG, size=13)
    return p


def bev_sem_pane(pack, tick, w, h, key, title) -> Pane:
    a = pack.get(key, tick)
    if a is None:
        return _nr(title, pack, tick, w, h, "costmap" if key == "costmap" else "BEV GT")
    p = Pane(title, w, h).header(pack, tick)
    p.fit(
        Image.fromarray(BEV_RGB[np.clip(a, 0, len(BEV_RGB) - 1)]).resize(
            (a.shape[1] * 4, a.shape[0] * 4), Image.NEAREST
        )
    )
    r = pack.manifest["bev_range"]
    note = "" if pack.has("detections") else "  objects: needs evidence_det"
    p.text((8, h - 20), f"BEV +-{r:.0f} m, up = forward{note}", fill=DIM, size=13)
    return p


def iou_pane(pack, tick, w, h, title="BEV IoU per class") -> Pane:
    if not pack.has("costmap") or not pack.has("bev_gt"):
        return _nr(title, pack, tick, w, h, "costmap IoU (costmap + BEV GT)")
    p = Pane(title, w, h).header(pack, tick)
    y = HDR + 16
    for c in (*BEV_GROUND, *CLASSES):
        v = pack.at(f"iou_{c}", tick)
        hist = pack.metric(f"iou_{c}")[: tick + 1] if f"iou_{c}" in pack._cols else np.full(1, np.nan)
        run = float(np.nanmean(hist)) if np.isfinite(hist).any() else float("nan")
        p.bar(
            (170, y, w - 420, 22),
            0.0 if np.isnan(v) else v,
            PALETTE.get(c) or GROUND_RGB[c],
            f"{c} IoU {_f3(v)}  mean {_f3(run)}"
            if c in BEV_GROUND or pack.has("detections")
            else f"{c}: needs evidence_det",
        )
        p.text((12, y), c, size=18)
        y += 46
    s = pack.summary(tick).get("bev_iou", float("nan"))
    bar = pack.manifest["bars"].get("bev_iou")
    if bar is None:
        p.text((12, y + 10), f"costmap IoU (mean over classes, running) {s:.3f}   no bar set", size=20)
    else:
        ok = bar_met(s, bar)
        thr = bar["value"] if isinstance(bar, dict) else bar
        p.text(
            (12, y + 10),
            f"costmap IoU (running) {s:.3f}   bar {thr:.2f}   {'MET' if ok else 'MISSED'}",
            fill=GREEN if ok else RED,
            size=22,
        )
    return p


def counters_pane(pack, tick, w, h, title="Per-frame counters") -> Pane:
    if not pack.has("detections") or not pack.has("actors"):
        return _nr(title, pack, tick, w, h, "detections (TP/FP/FN need GT actors + detections)")
    p = Pane(title, w, h).header(pack, tick)
    g = lambda k: int(np.nan_to_num(pack.at(k, tick)))
    p.text((12, HDR + 8), f"this frame: TP {g('tp')}  FP {g('fp')}  FN {g('fn')}", size=22)
    y = HDR + 44
    for c in CLASSES:
        p.text(
            (12, y), f"{c}: TP {g('tp_' + c)}  FP {g('fp_' + c)}  FN {g('fn_' + c)}", fill=PALETTE[c], size=18
        )
        y += 26
    s = pack.summary(tick)
    tp, fp, fn = s.get("tp", 0), s.get("fp", 0), s.get("fn", 0)
    p.text(
        (12, y + 8),
        f"running: TP {tp}  FP {fp}  FN {fn}  precision {tp / max(tp + fp, 1):.3f}  recall {tp / max(tp + fn, 1):.3f}",
        size=18,
    )
    ap = {k: v for k, v in pack.metrics_summary().items() if k.startswith("ap_r40_")}
    if ap:
        p.text(
            (12, y + 40),
            "AP@R40 (whole pack): " + "  ".join(f"{k[7:]} {v:.3f}" for k, v in ap.items()),
            size=15,
        )
    if "gt_visible" in pack.metrics_summary():
        ms = pack.metrics_summary()
        p.text(
            (12, y + 84),
            f"GT visible {g('gt_visible')} / hidden {g('gt_hidden')} (pack: {ms['gt_visible']} / {ms['gt_hidden']})",
            size=15,
        )
    p.text((12, y + 62), "ADE/FDE, ID switches: not computed in this pack", fill=AMBER, size=15)
    return p


# ---------------------------------------------------------------- numbers and plots
def hud_pane(pack, tick, w, h, title="HUD") -> Pane:
    p = Pane(title, w, h).header(pack, tick)
    if not np.isfinite(pack.at("speed", tick)):
        return p.not_recorded("trace metrics (speed, cross-track, ...)")
    a = lambda k: pack.at(k, tick)
    y = HDR + 8
    p.text((12, y), f"speed {a('speed'):.2f} m/s   limit {a('speed_limit'):.2f} m/s", size=24)
    y += 40
    p.bar((12, y, 220, 18), a("steer"), (90, 170, 255), f"steer {a('steer'):+.2f}", centered=True)
    p.bar((12, y + 28, 220, 18), a("throttle"), GREEN, f"throttle {a('throttle'):.2f}")
    p.bar((12, y + 56, 220, 18), a("brake"), RED, f"brake {a('brake'):.2f}")
    y += 90
    sup = pack.get("supervisor", tick)
    state = "not recorded" if sup is None else f"{SUP_STATES[min(int(sup[0]), 3)]}{'  AEB' if sup[1] else ''}"
    for line in (
        f"cross-track {a('cross_track'):+.2f} m   heading error {a('heading_err'):+.2f} rad   TTC {a('ttc_closing'):.2f} s (cap 10)",
        f"MPC solve {a('solve_ms'):.1f} ms   supervisor {state}   ODD flag: not recorded",
        f"driving score {a('driving_score'):.1f}   route completion {a('route_completion'):.3f}   infraction code {int(a('infraction'))}",
    ):
        p.text((12, y), line, size=18)
        y += 26
    s, y = pack.summary(tick), y + 8
    p.text(
        (12, y),
        f"running: cross-track RMSE {s['cross_track_rmse']:.3f} m   min TTC {s['min_ttc']:.2f} s   infraction ticks {s['infraction_ticks']}",
        size=16,
    )
    for name, bar in pack.manifest["bars"].items():
        if name in s:
            y += 22
            ok = bar_met(s[name], bar)
            p.text(
                (12, y),
                f"bar {name} {s[name]:.3f} vs {bar if not isinstance(bar, dict) else bar['op'] + str(bar['value'])}  {'MET' if ok else 'MISSED'}",
                fill=GREEN if ok else RED,
                size=16,
            )
    return p


def plot_pane(pack, tick, w, h, title, series, bar=None, bar_label="") -> Pane:
    """series: [(column, label, color)] drawn in one plot with the tick cursor and live values."""
    cols = [
        (pack.metric(c), lb, col)
        for c, lb, col in series
        if c in pack.columns and np.isfinite(pack.metric(c)).any()
    ]
    if not cols:
        return _nr(title, pack, tick, w, h, "/".join(c for c, _, _ in series))
    p = Pane(title, w, h).header(pack, tick)
    line_plot(
        p,
        (8, HDR + 6, w - 16, h - HDR - 14),
        pack.metric("sim_time"),
        cols,
        pack.frame(tick)["sim_time"],
        bar,
        bar_label,
    )
    return p


def timeline_pane(pack, tick, w, h, title="Timeline: speed, cross-track, gap") -> Pane:
    rows = [
        ("speed", "speed m/s", GREEN),
        ("cross_track", "cross-track m", AMBER),
        ("nearest_obj_m", "nearest object m", BLUE),
    ]
    rows = [r for r in rows if r[0] in pack.columns and np.isfinite(pack.metric(r[0])).any()]
    if not rows:
        return _nr(title, pack, tick, w, h, "trace metrics")
    p = Pane(title, w, h).header(pack, tick)
    hh = (h - HDR - 8) // len(rows)
    for i, (c, lb, col) in enumerate(rows):
        line_plot(
            p,
            (8, HDR + 4 + i * hh, w - 16, hh - 4),
            pack.metric("sim_time"),
            [(pack.metric(c), lb, col)],
            pack.frame(tick)["sim_time"],
        )
    return p


def supervisor_pane(pack, tick, w, h, title="Supervisor state timeline") -> Pane:
    if not pack.has("supervisor"):
        return _nr(title, pack, tick, w, h, "supervisor (run with --safety)")
    p = Pane(title, w, h).header(pack, tick)
    n = len(pack.frames)
    sup = [pack.get("supervisor", k) for k in range(n)]
    x0, bw, y = 12, w - 24, HDR + 30
    cols = [GREEN, AMBER, (230, 120, 40), RED]
    for k, s in enumerate(sup):
        if s is not None:
            p.d.rectangle([x0 + k / n * bw, y, x0 + (k + 1) / n * bw, y + 40], fill=cols[min(int(s[0]), 3)])
            if s[1]:
                p.d.rectangle([x0 + k / n * bw, y + 46, x0 + (k + 1) / n * bw, y + 62], fill=RED)
    cx = x0 + tick / n * bw
    p.d.line([cx, y - 8, cx, y + 70], fill=FG, width=2)
    s = sup[tick]
    p.text(
        (12, y + 80),
        f"state {SUP_STATES[min(int(s[0]), 3)]}  AEB {'ON' if s[1] else 'off'}  (red strip = AEB)"
        if s is not None
        else "state: n/a",
        size=20,
    )
    p.text(
        (12, y + 110),
        "fault injections: not recorded   at-fault oracle verdict: not recorded",
        fill=AMBER,
        size=15,
    )
    return p


def watchdog_pane(pack, tick, w, h, title="Watchdog") -> Pane:
    a = pack.get("watchdog", tick)
    if a is None:
        return _nr(title, pack, tick, w, h, "watchdog")
    p = Pane(title, w, h).header(pack, tick)
    names = pack.manifest.get("watchdog_nodes", [])
    p.text((12, HDR + 8), "node            last heartbeat s   deadline s   state", fill=DIM, size=16)
    for i, (n, hb, dl, st) in enumerate(a):
        nm = names[int(n)] if int(n) < len(names) else f"node {int(n)}"
        p.text(
            (12, HDR + 34 + i * 24),
            f"{nm:<15} {hb:>10.3f}   {dl:>10.3f}   {('ok', 'LATE', 'DEAD')[int(st)]}",
            fill=(GREEN, AMBER, RED)[int(st)],
            size=16,
        )
    return p


def rate_pane(pack, tick, w, h, title="Sensor / stream rate vs spec") -> Pane:
    p = Pane(title, w, h).header(pack, tick)
    dt, every = pack.manifest["dt"], pack.manifest["record_every"]
    n_all, full = len(pack.frames), pack.ticks()
    rows = [("ego", True), ("mpc", True), ("radar", True), ("lidar", False), ("actors", False)]
    y = HDR + 14
    for name, per_tick in rows:
        ticks = range(n_all) if per_tick else full
        got = sum(pack.get(name, k) is not None for k in ticks)
        hz, spec = (
            got * (1 / dt) / n_all if per_tick else got / (n_all * dt),
            1 / dt if per_tick else 1 / (dt * every),
        )
        ok = got == len(ticks)
        p.bar(
            (120, y, w - 420, 20), hz / spec, GREEN if ok else RED, f"{name}: {hz:.1f} Hz vs spec {spec:.1f}"
        )
        p.text((12, y), name, size=17)
        y += 36
    for cam in pack.manifest.get("cameras", []):
        got = sum(pack.image("raw", cam, k) is not None for k in full)
        spec = 1 / (dt * every)
        p.bar(
            (120, y, w - 420, 20),
            got / len(full) if full else 0,
            GREEN if got == len(full) else RED,
            f"{cam}: {got / (n_all * dt):.1f} Hz vs spec {spec:.1f}",
        )
        p.text((12, y), cam[:11], size=15)
        y += 30
    return p


def ros_rate_pane(pack, tick, w, h, title="ROS topic rate vs expected (Hz)") -> Pane:
    p = Pane(title, w, h).header(pack, tick)
    y = HDR + 12
    for topic, r in pack.manifest["ros_timing"].items():
        if r["expected_hz"] is None or r["hz"] is None:
            p.text(
                (12, y), f"{topic}: {r['n']} msg (latched / many per tick, no rate bar)", fill=DIM, size=14
            )
        else:
            ok = r["hz"] >= 0.95 * r["expected_hz"]
            p.bar(
                (12, y + 18, w - 330, 14),
                r["hz"] / r["expected_hz"],
                GREEN if ok else RED,
                f"{r['hz']:.1f} / {r['expected_hz']:.1f} Hz",
            )
            p.text((12, y), topic, size=14)
            y += 18
        y += 24
    return p


def ros_latency_pane(pack, tick, w, h, title="Latency to odometry and stamp sync error") -> Pane:
    p = Pane(title, w, h).header(pack, tick)
    y = HDR + 12
    p.text(
        (12, y),
        "wall-clock receive delay vs /odom of the same sim stamp (p50 / p99 ms), stamp skew ms",
        fill=DIM,
        size=13,
    )
    y += 22
    for topic, r in pack.manifest["ros_timing"].items():
        if r.get("latency_ms_p50") is None:
            continue
        p.text((12, y), topic, size=14)
        p.bar(
            (12, y + 18, w - 330, 12),
            min(r["latency_ms_p99"] / 50.0, 1.0),
            BLUE,
            f"p50 {r['latency_ms_p50']:.1f}  p99 {r['latency_ms_p99']:.1f} ms  skew {r['stamp_skew_ms']:.2f} ms",
        )
        y += 44
    return p


def _l7(sensor_pane, ros_pane):
    return lambda pk, t, w, h: (
        ros_pane(pk, t, w, h) if "ros_timing" in pk.manifest else sensor_pane(pk, t, w, h)
    )


def _l7_sync(pack, tick, w, h):
    return (
        ros_latency_pane(pack, tick, w, h)
        if "ros_timing" in pack.manifest
        else _nr("Sync error per sensor pair", pack, tick, w, h, "per-sensor timestamps")
    )


def _l7_wd(pack, tick, w, h):
    return (
        watchdog_pane(pack, tick, w, h, "Watchdog node states")
        if "ros_timing" in pack.manifest
        else _nr("Probe cases (radar sign, LiDAR height, IMU rate)", pack, tick, w, h, "probe results")
    )


# ---------------------------------------------------------------- layouts
def _half(pack, tick, w, h, builder, *a):
    return builder(pack, tick, w, h, *a)


def _chase(pack, tick, w, h):
    img = pack.image("raw", "chase", tick)
    if img is not None:
        p = Pane("Chase camera", w, h).header(pack, tick)
        p.fit(img)
        return p
    if pack.manifest.get("backend") == "litesim":  # LiteSim: its BEV stands in for the chase camera
        return bev_world_pane(pack, tick, w, h, "LiteSim BEV (no chase camera)", 70.0)
    return _nr("Chase camera", pack, tick, w, h, "chase camera")


def _plots(specs):
    return [(lambda pk, t, w, h, s=s: plot_pane(pk, t, w, h, *s)) for s in specs]


L5_PLOTS = _plots([
    ("Speed vs limit (m/s)", [("speed", "speed", GREEN), ("speed_limit", "limit", AMBER)]),
    ("Cross-track (m)", [("cross_track", "cross-track", AMBER)]),
    ("Steer and steer rate", [("steer", "steer", BLUE), ("steer_rate", "rate 1/s", RED)]),
    ("Accel and jerk", [("ax", "ax m/s2", GREEN), ("jerk", "jerk m/s3", RED)]),
    ("Friction estimate mu", [("mu_est", "mu_est", GREEN)]),
    ("Constraint activity (slack)", [("slack", "friction slack", AMBER)]),
    ("MPC solve time (ms), budget 50", [("solve_ms", "solve ms", BLUE)]),
])  # fmt: skip
_L5_NOTE = lambda pk, t, w, h: _note(pk, t, w, h)


def _note(pack, tick, w, h):
    p = Pane("Planner status", w, h).header(pack, tick)
    p.text((12, HDR + 10), "behaviour state: not recorded", fill=AMBER, size=16)
    p.text((12, HDR + 34), "candidate trajectories: not recorded", fill=AMBER, size=16)
    p.text((12, HDR + 58), "speed reference: route speed limit shown", fill=DIM, size=14)
    return p


def _grid(cols, rows, x0, y0, w, h, builders):
    return [((x0 + (i % cols) * w, y0 + (i // cols) * h, w, h), b) for i, b in enumerate(builders)]


_BEVW = lambda pk, t, w, h: bev_world_pane(pk, t, w, h, "BEV: route, MPC horizon, actors")
LAYOUTS = {
    "L1": [
        ((0, 0, 960, 540), _chase),
        ((960, 0, 960, 540), _BEVW),
        ((0, 540, 960, 540), hud_pane),
        ((960, 540, 960, 540), timeline_pane),
    ],
    "L2": [
        ((0, 0, 960, 540), camera_pane),
        ((960, 0, 960, 540), lidar_bev_pane),
        ((0, 540, 960, 540), radar_pane),
        ((960, 540, 960, 540), counters_pane),
    ],
    "L3": [
        *_grid(
            3,
            2,
            0,
            0,
            400,
            270,
            [lambda pk, t, w, h, c=c, n=n: seg_tile(pk, t, w, h, c, n) for c, n in SURROUND],
        ),
        (
            (1200, 0, 360, 540),
            lambda pk, t, w, h: bev_sem_pane(pk, t, w, h, "costmap", "BEV semantic (predicted)"),
        ),
        ((1560, 0, 360, 540), lambda pk, t, w, h: bev_sem_pane(pk, t, w, h, "bev_gt", "BEV semantic (GT)")),
        ((0, 540, 1920, 540), iou_pane),
    ],
    "L4": [
        ((0, 0, 960, 540), lambda pk, t, w, h: lidar_bev_pane(pk, t, w, h, "Current LiDAR scan", 40.0)),
        ((960, 0, 960, 540), track_map_pane),
        (
            (0, 540, 960, 540),
            lambda pk, t, w, h: plot_pane(
                pk, t, w, h, "ATE live (m)", [("ate", "ATE", AMBER), ("pos_err", "pose error", BLUE)]
            ),
        ),
        ((960, 540, 960, 540), lambda pk, t, w, h: _nr("TSDF mesh snapshot", pk, t, w, h, "mesh")),
    ],
    "L5": [
        (
            (0, 0, 960, 540),
            lambda pk, t, w, h: bev_world_pane(pk, t, w, h, "BEV: route, chosen + MPC path, obstacles", 40.0),
        ),
        ((960, 0, 960, 540), _chase),
        *_grid(4, 2, 0, 540, 480, 270, [*L5_PLOTS, _note]),
    ],
    "L6": [
        ((0, 0, 640, 360), _chase),
        ((640, 0, 640, 360), _BEVW),
        ((1280, 0, 640, 360), supervisor_pane),
        ((0, 360, 640, 360), watchdog_pane),
        (
            (640, 360, 640, 360),
            lambda pk, t, w, h: plot_pane(
                pk,
                t,
                w,
                h,
                "Clearance (m) and TTC (s)",
                [("nearest_obj_m", "nearest obj m", BLUE), ("ttc_closing", "TTC s (cap 10)", AMBER)],
            ),
        ),
        (
            (1280, 360, 640, 360),
            lambda pk, t, w, h: plot_pane(
                pk,
                t,
                w,
                h,
                "Decel used vs available (m/s2)",
                [("decel_used", "used", RED), ("decel_avail", "available", GREEN)],
            ),
        ),
        ((0, 720, 960, 360), hud_pane),
        ((960, 720, 960, 360), timeline_pane),
    ],
    "L7": [
        ((0, 0, 960, 1080), _l7(rate_pane, ros_rate_pane)),
        ((960, 0, 960, 540), _l7_sync),
        ((960, 540, 960, 540), _l7_wd),
    ],
}


def render_frame(pack: Pack, layout: str, tick: int) -> tuple[Image.Image, list[tuple[str, str]]]:
    canvas, texts = Image.new("RGB", (1920, 1080), BG), []
    for (x, y, w, h), build in LAYOUTS[layout]:
        pane = build(pack, tick, w, h)
        canvas.paste(pane.img, (x, y))
        texts += pane.texts
    return canvas, texts


def critical_tick(pack: Pack) -> int:
    """The tick of the first infraction, else the lowest TTC, else the largest |cross-track|; snapped to a recorded tick."""
    ticks, m = pack.ticks(), pack.metric
    inf = np.flatnonzero(np.nan_to_num(m("infraction")) > 0) if "infraction" in pack.columns else []
    if len(inf):
        k = int(inf[0])
    elif (
        "ttc_closing" in pack.columns
        and np.isfinite(m("ttc_closing")).any()
        and np.nanmin(m("ttc_closing")) < 9.99
    ):
        k = int(np.nanargmin(m("ttc_closing")))
    elif "cross_track" in pack.columns and np.isfinite(m("cross_track")).any():
        k = int(np.nanargmax(np.abs(m("cross_track"))))
    else:
        k = ticks[-1]
    return min(ticks, key=lambda t: abs(t - k))
