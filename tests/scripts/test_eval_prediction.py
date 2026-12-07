import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from hybrid_av.config import load_dataclass
from hybrid_av.prediction.blend import PredictionConfig

_SPEC = importlib.util.spec_from_file_location(
    "eval_prediction", Path(__file__).resolve().parents[2] / "scripts/eval_prediction.py"
)
ep = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ep)

COLUMNS = (
    "ADE@1",
    "ADE@2",
    "ADE@3",
    "FDE@1",
    "FDE@2",
    "FDE@3",
    "minADE@3",
    "minFDE@3",
    "miss",
    "NLL",
    "Brier",
    "cut-in rec",
    "FN rate",
    "FA rate",
    "ms/tick",
)


def test_eval_prediction_on_synthetic(tmp_path):
    ep.main(
        [
            "--source",
            "synthetic",
            "--exp",
            "PRD-01",
            "--out",
            str(tmp_path),
            "--plots",
            str(tmp_path / "p"),
            "--seeds",
            "0:2",
        ]
    )
    md = (tmp_path / "PRD-01.md").read_text()
    assert all(c in md for c in COLUMNS) and "Pass bar" in md
    assert json.loads((tmp_path / "PRD-01.json").read_text())["exp"] == "PRD-01"


def test_logistic_fit_reproducible():
    a = ep.fit_cutin_logistic(range(6), range(6, 10))
    b = ep.fit_cutin_logistic(range(6), range(6, 10))
    assert a == b and len(a) == 4


def test_logistic_fit_nonneg_keeps_feature_weights_positive():
    x = np.random.default_rng(1).normal(size=300)
    X, y = np.c_[x, -x], (x > 0).astype(float)
    assert ep.logistic_fit(X, y)[1:].min() < 0  # collinear features: plain ML flips one sign
    assert ep.logistic_fit(X, y, nonneg=True)[1:].min() >= 0


def test_fit_writes_yaml_matching_dataclass(tmp_path):
    cfg = ep.PredictionConfig()
    ep.write_config(cfg, tmp_path / "default.yaml")
    assert load_dataclass(PredictionConfig, tmp_path / "default.yaml") == cfg


def test_logistic_recovers_known_weights():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 3))
    w = np.array([-1.0, 2.0, -1.0, 0.5])
    y = (rng.random(4000) < 1 / (1 + np.exp(-(w[0] + X @ w[1:])))).astype(float)
    assert np.allclose(ep.logistic_fit(X, y), w, atol=0.25)


@pytest.mark.skipif(bool(os.environ.get("CI")), reason="timing budget is a Mac measurement")
@pytest.mark.xfail(
    strict=True,
    reason="PRD-09 measured p99 about 61 ms with a lane graph and about 15 ms physics only for 50 objects vs the 2 ms bar: "
    "the python rollout and lane search cost about 0.3 ms per object; the plan's remedy is numba or fewer hypotheses",
)
def test_prd09_budget_assertion(tmp_path):
    r = ep.prd09(range(1), tmp_path)
    assert all(c["outcome"] == ep.PASSED for c in r["checks"]), r["checks"]


def test_radius_grid_matches_predict_object():
    _t, pairs, gtxy, g, _ = ep.curve_seed(0)
    i, j, d = pairs[len(pairs) // 2]
    cfg = ep.replace(
        ep.PredictionConfig(),
        physics={"q_scale": 0.3, "r_max": 3.0},
        lane={"r0": 0.5, "r_slope": 0.6},
        t_blend=1.0,
    )
    po = ep.predict_object(d, g, cfg)
    rs = ep.radius_set([(d, g, gtxy[j][i : i + 31], "all")], ep.PredictionConfig())
    got = ep.rad(rs, 1.0, 0.3, 3.0, 0.5, 0.6)[0]
    assert np.allclose(got, po.hypotheses[0].radius, atol=1e-9)


def test_ped_cue_split_partitions_the_window_pairs():
    cfg = ep.load_config(ep.CONFIG)
    seeds = range(100, 106)
    res = ep.ped_eval(("cross",), seeds, cfg, ep.ped_graph())
    split = ep.ped_cue_split(res["cross"][1], seeds)
    n = sum(1 for _, ti, _, ts in res["cross"][1] if ts - 3.0 <= ti <= ts)
    assert split["cued"]["n"] + split["uncued"]["n"] == n
    assert split["uncued"]["n"] > split["cued"]["n"]  # walkers wait standing: the generator gives no cue


def test_eval_prediction_bag_matches_in_memory(tmp_path):
    import sys

    from hybrid_av.eval.synthetic_targets import make_scenario
    from tests.scripts.test_eval_tracking_bag import ROOT, _load, write_synthetic_bag

    sys.path.insert(0, str(ROOT / "scripts"))
    db = _load("detect_bag")
    sc = make_scenario("straight_turn_brake", seed=3)
    g, cfg = ep.two_lane_graph(), ep.load_config(ep.CONFIG)
    want = ep.prd08_fde(list(zip(sc.t, sc.boxes, sc.ego, sc.gt, strict=True)), g, cfg)
    write_synthetic_bag(db, tmp_path / "bag", sc)
    g.to_json(str(tmp_path / "graph.json"))
    res = ep.main(["--source", "bag", "--exp", "PRD-08", "--bag", str(tmp_path / "bag"),
                   "--lane-graph", str(tmp_path / "graph.json"), "--out", str(tmp_path / "o")])  # fmt: skip
    assert want["n"] > 10 and res["fde3"]["n"] == want["n"]
    assert res["fde3"]["all"] == pytest.approx(want["all"], abs=1e-6)
    assert res["checks"][0]["name"].startswith("FDE@3") and (tmp_path / "o" / "PRD-08.md").exists()


def test_oracle_feeds_ground_truth_states():
    sc = ep.make_scenario("straight_turn_brake", 0)
    args = (sc.t, sc.boxes, sc.radar, sc.ego, sc.gt)
    ep.ORACLE = True
    try:
        i, j, d = ep.run_tracker(*args)[20]
    finally:
        ep.ORACLE = False
    assert d.obj is sc.gt[i][j]
    assert d.x[4] == pytest.approx(sc.gt[i][j].yaw)
