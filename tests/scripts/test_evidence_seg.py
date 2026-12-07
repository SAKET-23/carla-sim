import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from hybrid_av.viz.evidence.ipm import bev_from_cameras
from hybrid_av.viz.evidence.metrics import SURROUND_CAMS
from hybrid_av.viz.evidence.pack import Pack
from hybrid_av.viz.evidence.render import render_frame
from tests.viz.evidence.synth import make_pack

_S = Path(__file__).resolve().parents[2] / "scripts/evidence_seg.py"
_YAW = dict(zip(SURROUND_CAMS, (0, 0.96, -0.96, 3.14159, 2.18166, -2.18166), strict=True))
_KEEP = {"ego", "cameras", "lidar", "radar", "actors", "detections", "tracks", "predictions", "pose", "mpc"}


def _mod():
    spec = importlib.util.spec_from_file_location("evidence_seg", _S)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_ipm_puts_a_ground_pixel_in_the_right_cell():
    w, h, f = 80, 45, 40.0  # FOV 90: f = w/2
    lab = np.zeros((h, w), np.uint8)
    # ground point 10 m ahead, 2 m left of a camera 1.8 m up: u = w/2 - f*2/10, v = h/2 + f*1.8/10
    u, v = round(w / 2 - f * 0.2 - 0.5), round(h / 2 + f * 0.18 - 0.5)
    lab[v, u - 3 : u + 4] = 3  # a cell is wider than a pixel at 10 m
    bev = bev_from_cameras({"cam_F": lab}, {"cam_F": (0.0, 0.0, 1.8, 0.0)}, n=100, rng=50.0)
    i, j = np.argwhere(bev == 3).mean(0)
    s = 100 / 100
    assert abs((50 - (i + 0.5) * s) - 10) < 2 and abs((50 - (j + 0.5) * s) - 2) < 2  # row 0 = +x, col 0 = +y


def test_evidence_seg_fills_l3(tmp_path, monkeypatch):
    make_pack(tmp_path, streams=_KEEP)
    rig = [
        {"id": c, "mount": {"x": 0.0, "y": 0.0, "z": 1.8, "yaw": _YAW[c]}, "attributes": {"fov": "90"}}
        for c in SURROUND_CAMS
    ]
    (tmp_path / "rig.yaml").write_text(yaml.safe_dump({"sensors": rig}))
    gt = np.zeros((45, 80), np.uint8)
    gt[25:40, 30:60] = 14  # CARLA Car tag
    gt[40:, :] = 1  # CARLA Roads tag
    for ck in Pack(tmp_path).ticks():
        for c in SURROUND_CAMS:
            d = tmp_path / "raw/cam" / ("sem_" + c[4:])
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(gt).save(d / f"{ck:06d}.png")
    pred = np.zeros((45, 80), np.uint8)
    pred[25:40, 30:45] = 2  # train class vehicle: half of the GT car
    pred[42:, :] = 0  # train class road: most of the GT road strip
    import hybrid_av.perception.segmentation_torch as st

    cfgs = []
    monkeypatch.setattr(st, "build", lambda cfg: cfgs.append(cfg) or (lambda rgb: pred))
    _mod().run(tmp_path, Path("none.pth"), cells=100)

    p = Pack(tmp_path)
    assert p.image("out", "cam_F", 2).shape == (45, 80)
    assert p.get("costmap", 2).shape == (100, 100) and p.get("bev_gt", 2).shape == (100, 100)
    assert p.get("bev_gt", 2).sum() > p.get("costmap", 2).sum() > 0
    summ = json.loads((tmp_path / "metrics.json").read_text())["summary"]
    assert 0 < summ["seg_miou"] < 1 and {f"seg_miou_{c}" for c in SURROUND_CAMS} <= set(summ)
    assert summ["bev_iou_Car"] > 0
    assert cfgs[0]["input_hw"] == [48, 80]  # camera size rounded to 8, not the config's 720x1280 upscale
    assert 0 < summ["bev_iou_road"] < 1
    texts = render_frame(p, "L3", p.ticks()[-1])[1]
    assert not any("NOT RECORDED" in t for _, t in texts)
    shown = [float(m) for _, t in texts for m in re.findall(r"mean (\d\.\d{3})", t) if t.startswith("mIoU")]
    assert shown and all(abs(s - summ["seg_miou_cam_F"]) < 1e-3 for s in shown[:1])
    assert any(t.startswith("road IoU") and f"mean {summ['bev_iou_road']:.3f}" in t for _, t in texts)
