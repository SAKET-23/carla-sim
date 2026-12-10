import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "heldout_carla_report", Path(__file__).parents[2] / "scripts" / "heldout_carla_report.py"
)
rep = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rep)


def _run(root, name, completion, ds, inf=None, tries=1):
    d = root / name
    for t in range(1, tries + 1):
        (d / f"try{t}").mkdir(parents=True)
    m = {"route_completion": completion, "driving_score": ds, "infractions": inf or {}}
    (d / f"try{tries}" / "20261210T000000Z_x").mkdir()
    (d / f"try{tries}" / "20261210T000000Z_x" / "metrics.json").write_text(json.dumps(m))
    (d / "video.mp4").write_bytes(b"x")


def test_report_counts_last_try_pairs_and_no_result(tmp_path):
    runs = tmp_path / "runs"
    for seed in (100000, 100001):
        _run(runs, f"town01_policy_{seed}", 1.0, 100.0)
        _run(runs, f"town01_expert_{seed}", 1.0, 100.0, tries=2)  # crash on try1, result on try2
    _run(runs, "town01_constant_100000", 0.4, 23.9, {"collision_vehicle": 1})
    (runs / "town01_constant_100001" / "try1").mkdir(parents=True)  # crashed twice: no result
    rows = {f"{r['route']}_{r['source']}_{r['seed']}": r for r in rep.load(runs)}
    assert rows["town01_expert_100001"]["status"] == "PASSED" and rows["town01_expert_100001"]["tries"] == 2
    assert rows["town01_constant_100000"]["status"] == "FAILED"
    assert rows["town01_constant_100001"]["status"] == "NO RESULT"
    pc = next(
        p
        for p in rep.paired(list(rows.values()))
        if p["pair"] == "policy vs constant" and p["scope"] == "town01"
    )
    assert (pc["n"], pc["a_only"], pc["b_only"]) == (1, 1, 0)  # the no-result seed is dropped from the pair
    rep.main([str(runs), "--out", str(tmp_path / "out")])
    md = (tmp_path / "out" / "README.md").read_text()
    assert "| town01 | 2/2" in md and "town01_constant_100001 | NO RESULT" in md
