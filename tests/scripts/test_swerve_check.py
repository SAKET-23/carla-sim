import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "swerve_check", Path(__file__).resolve().parents[2] / "scripts/swerve_check.py"
)
sc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sc)

FIELDS = {
    "seed", "max_lateral_deviation", "min_distance_to_object", "collisions", "slack_obstacle_max",
    "driving_score", "cross_track_rmse", "route_completion",
}  # fmt: skip


def test_script_writes_all_fields(tmp_path):
    out = tmp_path / "r.json"
    cfg = Path(__file__).resolve().parents[2] / "configs/mpc/spec.yaml"
    sc.main(
        [
            "--family",
            "cross_red",
            "--seeds",
            "0-1",
            "--mpc-config",
            str(cfg),
            "--out",
            str(out),
            "--workers",
            "1",
        ]
    )
    d = json.loads(out.read_text())
    assert [r["seed"] for r in d["rows"]] == [0, 1] and all(set(r) == FIELDS for r in d["rows"])
    assert d["summary"]["n"] == 2
