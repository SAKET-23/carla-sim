import importlib.util
import json
from pathlib import Path

import numpy as np

from hybrid_av.perception.base import Box3D
from hybrid_av.types import ObjectClass
from hybrid_av.viz.evidence.draw import STATIC
from hybrid_av.viz.evidence.pack import Pack
from hybrid_av.viz.evidence.render import render_frame
from tests.viz.evidence.synth import make_pack

_S = Path(__file__).resolve().parents[2] / "scripts/evidence_det.py"
_KEEP = {"ego", "lidar", "radar", "actors"}
_OC = (1, 2, 4, 3)  # CLASSES index -> ObjectClass


def _mod():
    spec = importlib.util.spec_from_file_location("evidence_det", _S)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _pack(tmp_path):
    make_pack(tmp_path, streams=_KEEP)
    p = Pack(tmp_path)
    gt = {t: p.get("actors", t) for t in p.ticks()}
    return gt


def test_gt_detector_gives_all_tp_and_l2_shows_it(tmp_path):
    gt = _pack(tmp_path)
    nxt = iter(gt[t] for t in sorted(gt))

    def det(points):
        return [Box3D(*a[2:9], ObjectClass(_OC[int(a[1])]), 0.9) for a in next(nxt)]

    _mod().run(tmp_path, det)
    summ = json.loads((tmp_path / "metrics.json").read_text())["summary"]
    n = sum(len(a) for a in gt.values())
    assert (summ["tp"], summ["fp"], summ["fn"]) == (n, 0, 0)
    assert summ["ap_r40_Car"] == 1.0
    p = Pack(tmp_path)
    assert p.get("detections", 2).shape == (2, 9)
    texts = render_frame(p, "L2", p.ticks()[-1])[1]
    assert not [t for _, t in texts if "NOT RECORDED" in t and "detections" in t]
    assert not any("detections: not recorded" in t for _, t in texts)
    assert any(t.startswith("running: TP") and f"TP {n} " in t for _, t in texts)
    assert any("Car 1.000" in t for _, t in texts)


def test_misses_and_false_positives_are_counted(tmp_path):
    _pack(tmp_path)
    ghost = Box3D(0.0, 30.0, 0.0, 4.0, 2.0, 1.5, 0.0, ObjectClass.CAR, 0.9)
    _mod().run(tmp_path, lambda pts: [ghost])
    summ = json.loads((tmp_path / "metrics.json").read_text())["summary"]
    assert summ["tp"] == 0 and summ["fp"] == len(Pack(tmp_path).ticks()) and summ["fn"] > 0


def test_radar_zero_doppler_is_grey(tmp_path):
    make_pack(tmp_path, streams={"ego", "radar"})
    p = Pack(tmp_path)
    t = p.ticks()[0]
    p.get("radar", t)[:, 3] = 0.0
    img, texts = render_frame(p, "L2", t)
    assert any("static/zero (grey) 2" in s for _, s in texts)
    assert STATIC in {tuple(c) for c in np.asarray(img).reshape(-1, 3)[::7]}


def test_per_class_thresholds_filter_and_are_recorded(tmp_path):
    _pack(tmp_path)
    car = Box3D(0.0, 30.0, 0.0, 4.0, 2.0, 1.5, 0.0, ObjectClass.CAR, 0.5)
    ped = Box3D(0.0, 20.0, 0.0, 0.8, 0.6, 1.7, 0.0, ObjectClass.PEDESTRIAN, 0.5)
    _mod().run(tmp_path, lambda pts: [car, ped], thresholds={"Car": 0.4, "Pedestrian": 0.6})
    mj = json.loads((tmp_path / "metrics.json").read_text())
    n = len(Pack(tmp_path).ticks())
    assert mj["det_thresholds"] == {"Car": 0.4, "Cyclist": 0.3, "Pedestrian": 0.6}
    assert mj["summary"]["fp"] == n  # the car passes, the pedestrian (0.5 < 0.6) is dropped
    assert Pack(tmp_path).get("detections", 2).shape == (1, 9)


def test_hidden_gt_is_dont_care_and_counts_match_render(tmp_path):
    make_pack(tmp_path, streams=_KEEP, hide=(7,))  # the car has no LiDAR points, the pedestrian does
    p = Pack(tmp_path)
    gt = {t: p.get("actors", t) for t in p.ticks()}
    ped_only = iter(gt[t][1:] for t in sorted(gt))
    _mod().run(
        tmp_path, lambda pts: [Box3D(*a[2:9], ObjectClass(_OC[int(a[1])]), 0.9) for a in next(ped_only)]
    )
    summ = json.loads((tmp_path / "metrics.json").read_text())["summary"]
    n = len(gt)
    assert (summ["tp"], summ["fp"], summ["fn"]) == (n, 0, 0)  # the hidden car is not an FN
    assert (summ["gt_visible"], summ["gt_hidden"]) == (n, n)
    # a detection on the hidden car is not an FP either
    both = iter(gt[t] for t in sorted(gt))
    _mod().run(tmp_path, lambda pts: [Box3D(*a[2:9], ObjectClass(_OC[int(a[1])]), 0.9) for a in next(both)])
    summ = json.loads((tmp_path / "metrics.json").read_text())["summary"]
    assert (summ["tp"], summ["fp"], summ["fn"]) == (n, 0, 0)
    p = Pack(tmp_path)
    texts = render_frame(p, "L2", p.ticks()[-1])[1]
    assert any(t == f"GT visible 1 / hidden 1 (pack: {n} / {n})" for _, t in texts)
