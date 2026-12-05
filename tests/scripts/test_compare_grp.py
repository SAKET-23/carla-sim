import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from tests.sim.fake_carla_map import FakeMap, FakeWp

ROOT = Path(__file__).resolve().parents[2]
FIELDS = {
    "town",
    "n",
    "n_both",
    "n_ours_none",
    "n_grp_none",
    "length_ratio_median",
    "length_ratio_p90",
    "lane_changes_ours_mean",
}


def _load():
    spec = importlib.util.spec_from_file_location("compare_grp", ROOT / "scripts" / "compare_grp.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_compare_grp_help_and_fields(tmp_path):
    r = subprocess.run([sys.executable, "scripts/compare_grp.py", "--help"], check=False, capture_output=True)
    assert r.returncode == 0
    from hybrid_av.sim.carla_backend.lane_graph import lane_graph_from_carla

    m = _load()
    fm = FakeMap()
    graph = lane_graph_from_carla(fm)
    # spawn points: lane -1 of road 1 start, goal at the end of road 3; the "grp" walks the lane via next()
    spawn = [FakeWp((1, 0, -1), 0.0).transform, FakeWp((3, 0, -1), 50.0).transform]

    def grp(a, b):
        w, out = FakeWp((1, 0, -1), 0.0), []
        while w is not None and w.x < max(a.location.x, b.location.x):
            out.append(w)
            w = (w.next(2.0) or [None])[0]
        return out

    res = m.compare("FakeTown", spawn, graph, grp, n=2, seed=0)
    assert FIELDS <= res.keys()
    assert res["n"] == 2
    out = tmp_path / "o.json"
    out.write_text(json.dumps({"FakeTown": res}))
