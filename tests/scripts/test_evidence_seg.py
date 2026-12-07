import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from hybrid_av.viz.evidence.ipm import bev_from_cameras, boxes_bev, clear_ego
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


def test_boxes_bev_rasterises_rotated_boxes_and_ego_footprint_is_cleared():
    b = boxes_bev(np.array([[10.0, 0.0, 4.0, 2.0, 0.0, 1], [0.0, 10.0, 4.0, 2.0, np.pi / 2, 2]]), 100, 50.0)
    assert (b == 1).sum() in range(6, 11) and (b == 2).sum() in range(6, 11)
    i, j = np.argwhere(b == 2).mean(0)  # yaw 90: long axis along y, so the box is wider in cols than in rows
    assert abs((50 - (i + 0.5)) - 0) < 1.5 and abs((50 - (j + 0.5)) - 10) < 1.5
    assert np.ptp(np.argwhere(b == 2)[:, 1]) > np.ptp(np.argwhere(b == 2)[:, 0])
    b[:] = 5
    assert clear_ego(b, 50.0)[50, 50] == 0 and clear_ego(b, 50.0)[0, 0] == 5


def _setup(tmp_path, monkeypatch, streams=_KEEP):
    make_pack(tmp_path, streams=streams)
    rig = [
        {"id": c, "mount": {"x": 0.0, "y": 0.0, "z": 1.8, "yaw": _YAW[c]}, "attributes": {"fov": "90"}}
        for c in SURROUND_CAMS
    ]
    (tmp_path / "rig.yaml").write_text(yaml.safe_dump({"sensors": rig}))
    for ck in Pack(tmp_path).ticks():
        gt = np.zeros((45, 80), np.uint8)
        gt[40:, :] = 1  # CARLA Roads tag
        gt[43:, :20] = 14  # ego body: a vehicle in every frame
        if ck % 4 == 0:
            gt[25:40, 30:60] = 14  # a real car, in half the frames
        for c in SURROUND_CAMS:
            d = tmp_path / "raw/cam" / ("sem_" + c[4:])
            d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(gt).save(d / f"{ck:06d}.png")
    pred = np.zeros((45, 80), np.uint8)
    pred[25:40, 30:45] = 2  # train class vehicle
    pred[43:, :20] = 2  # the model also calls the ego body a vehicle
    pred[42:, 20:] = 0  # train class road
    import hybrid_av.perception.segmentation_torch as st

    cfgs = []
    monkeypatch.setattr(st, "build", lambda cfg: cfgs.append(cfg) or (lambda rgb: pred))
    _mod().run(tmp_path, Path("none.pth"), cells=100)
    return Pack(tmp_path), cfgs


def test_evidence_seg_fills_l3(tmp_path, monkeypatch):
    p, cfgs = _setup(tmp_path, monkeypatch)
    assert p.image("out", "cam_F", 2).shape == (45, 80)
    assert p.get("costmap", 2).shape == (100, 100) and p.get("bev_gt", 2).shape == (100, 100)
    summ = json.loads((tmp_path / "metrics.json").read_text())["summary"]
    assert 0 < summ["seg_miou"] < 1 and {f"seg_miou_{c}" for c in SURROUND_CAMS} <= set(summ)
    assert cfgs[0]["input_hw"] == [48, 80]  # camera size rounded to 8, not the config's 720x1280 upscale
    assert 0 < summ["bev_iou_road"] <= 1
    texts = render_frame(p, "L3", p.ticks()[-1])[1]
    assert not any("NOT RECORDED" in t for _, t in texts)
    shown = [float(m) for _, t in texts for m in re.findall(r"mean (\d\.\d{3})", t) if t.startswith("mIoU")]
    assert shown and all(abs(s - summ["seg_miou_cam_F"]) < 1e-3 for s in shown[:1])
    assert any(t.startswith("road IoU") and f"mean {summ['bev_iou_road']:.3f}" in t for _, t in texts)


def test_ego_mask_is_the_always_vehicle_pixels(tmp_path, monkeypatch):
    p, _ = _setup(tmp_path, monkeypatch)
    m = np.array(Image.open(tmp_path / "outputs/ego_mask_cam_F.png")) > 0
    assert m[43:, :20].all() and m.sum() == m[43:, :20].sum()  # the moving car is not in it
    assert p.ego_mask("cam_F").shape == (45, 80) and p.ego_mask("none") is None
    # tick 4 has the car (half predicted: vehicle IoU 0.5); the ego body, agreed on by pred and GT, must not lift it
    conf = json.loads((tmp_path / "outputs/seg_confusion.json").read_text())["cam_F"]
    assert conf[2][2] < sum(conf[2])  # vehicle row: ego pixels excluded, missed car pixels still counted


def test_objects_come_from_3d_boxes_not_ipm(tmp_path, monkeypatch):
    p, _ = _setup(tmp_path, monkeypatch)
    # synth tick 2: GT car at (17, 1), detection 0.2 m off; cells are 1 m, row 0 = +x, col 0 = +y
    r, c = int(50 - 17.2), int(50 - 1.2)
    assert p.get("costmap", 2)[r, c] == 1 and p.get("bev_gt", 2)[r, c] == 1
    assert p.get("costmap", 2)[50, 50] == 0  # ego footprint
    assert p.at("iou_Car", 2) > 0.5 and p.at("iou_Pedestrian", 2) > 0


def test_without_detections_object_rows_say_needs_evidence_det(tmp_path, monkeypatch):
    p, _ = _setup(tmp_path, monkeypatch, streams=_KEEP - {"detections"})
    assert np.isnan(p.at("iou_Car", 2)) and "bev_iou_Car" not in p.metrics_summary()
    texts = render_frame(p, "L3", 2)[1]
    assert any("needs evidence_det" in t for _, t in texts)
