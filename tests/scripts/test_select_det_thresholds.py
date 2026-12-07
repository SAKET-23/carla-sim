import importlib.util
import sys
from pathlib import Path

from hybrid_av.perception.base import Box3D
from hybrid_av.types import ObjectClass as OC

_SD = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(_SD))
_spec = importlib.util.spec_from_file_location("select_det_thresholds", _SD / "select_det_thresholds.py")
sel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sel)


def _box(cls, x, score=1.0):
    return Box3D(x, 0.0, 0.0, 4.0, 2.0, 1.5, 0.0, cls, score)


def _frames(cls, n_gt, tp_scores, fp_scores):
    """One frame per GT; true positives sit on a GT box, false positives far from any."""
    gts = [[_box(cls, 5.0 + i)] for i in range(n_gt)]
    dets = [[_box(cls, 5.0 + i, s)] for i, s in enumerate(tp_scores)]
    dets[0] += [_box(cls, 40.0, s) for s in fp_scores]
    return gts, dets


def test_f1_optimum_is_between_fp_and_tp_scores():
    # 20 TPs at 0.9, 20 FPs at 0.5: any t in (0.5, 0.9] gives F1 1.0; lowest such t on the 0.01 grid is 0.51
    gts, dets = _frames(OC.CAR, 20, [0.9] * 20, [0.5] * 20)
    r = sel.select(gts, dets)["classes"]["Car"]
    assert r["threshold"] == 0.51 and r["f1"] == 1.0 and r["n_gt"] == 20 and r["source"] == "val max-F1"


def test_few_gt_classes_use_class_with_most_data_and_never_go_below_floor():
    gts, dets = _frames(OC.CAR, 20, [0.9] * 20, [0.5] * 20)
    g2, d2 = _frames(OC.PEDESTRIAN, 3, [0.35] * 3, [])
    out = sel.select(
        [a + b for a, b in zip(gts[:3], g2)] + gts[3:], [a + b for a, b in zip(dets[:3], d2)] + dets[3:]
    )
    assert out["thresholds"] == {"Car": 0.51, "Pedestrian": 0.51, "Cyclist": 0.51}
    assert (
        "fallback" in out["classes"]["Pedestrian"]["source"] and "Car" in out["classes"]["Cyclist"]["source"]
    )


def test_no_class_with_enough_gt_falls_back_to_floor():
    gts, dets = _frames(OC.CAR, 5, [0.9] * 5, [0.5] * 5)
    out = sel.select(gts, dets)
    assert set(out["thresholds"].values()) == {0.3}
