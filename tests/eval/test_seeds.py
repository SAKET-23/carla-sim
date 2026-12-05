import csv
import json

import pytest

from hybrid_av.eval.seeds import check_seed_isolation


def write_run(d, seeds):
    (d / "attempts/iter_1").mkdir(parents=True)
    with open(d / "rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed"])
        w.writerows([["m", s] for s in seeds])
    (d / "attempts/iter_1/result.json").write_text(json.dumps({"seed": seeds[-1]}))  # ROS bridge result
    (d / "config.json").write_text(json.dumps({"args": {"seed": 5}, "gate_ood_seeds": [50000, seeds[-1]]}))
    (d / "summary.json").write_text(json.dumps({"episodes": [{"seed": s} for s in seeds]}))


def test_check_seed_isolation_flags_100000(tmp_path):
    write_run(tmp_path / "g", seeds=[50010, 100000])
    assert "100000" in check_seed_isolation([tmp_path / "g"])[0]


def test_check_seed_isolation_passes_dev_and_validation(tmp_path):
    write_run(tmp_path / "v", seeds=[50000, 60049])
    assert check_seed_isolation([tmp_path / "v"]) == []


def test_check_seed_isolation_allow_by_dir_name(tmp_path):
    write_run(tmp_path / "heldout_a", seeds=[100000])
    assert check_seed_isolation([tmp_path / "heldout_a"])
    assert check_seed_isolation([tmp_path / "heldout_a"], allow=("heldout_a",)) == []


def test_check_seed_isolation_real_formats_each_flagged(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    (d / "a.json").write_text(json.dumps({"seed": 100000}))
    (d / "b.json").write_text(json.dumps({"bundle_seeds": [50000, 100009]}))
    (d / "c.json").write_text(json.dumps({"args": {"seed": 100001}}))
    (d / "e.json").write_text(json.dumps({"episodes": [{"seed": 100002}]}))
    (d / "f.json").write_text(json.dumps({"x_seeds": [0, 99999], "seed": 7}))
    bad = check_seed_isolation([d])
    assert sorted(b.split("/")[-1].split(":")[0] for b in bad) == ["a.json", "b.json", "c.json", "e.json"]


def test_eval_policy_check_seeds_exit_code(tmp_path):
    import subprocess
    import sys

    write_run(tmp_path / "g", seeds=[100000])
    write_run(tmp_path / "ok", seeds=[60000])
    run = lambda d: subprocess.run(
        [sys.executable, "scripts/eval_policy.py", "--check-seeds", str(d)], check=False
    )
    assert run(tmp_path / "g").returncode == 1 and run(tmp_path / "ok").returncode == 0


def write_messages(d, seeds):
    """messages.jsonl in the edit loop's format: run_rollout tool_use input, and its tool_result as a JSON string."""
    d.mkdir()
    lines = [
        {"type": "request", "messages": [{"role": "user", "content": "go"}]},
        {
            "type": "response",
            "content": [{"type": "tool_use", "name": "run_rollout", "input": {"seeds": seeds}}],
        },
        {
            "type": "request",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "content": json.dumps([{"seed": s, "success": True} for s in seeds]),
                        }
                    ],
                }
            ],
        },
    ]
    (d / "messages.jsonl").write_text("not json\n" + "".join(json.dumps(m) + "\n" for m in lines))


def test_check_seed_isolation_scans_edit_loop_messages_jsonl(tmp_path):
    write_messages(tmp_path / "bad", [100003])
    assert any("100003" in m and "messages.jsonl" in m for m in check_seed_isolation([tmp_path / "bad"]))
    write_messages(tmp_path / "ok", list(range(50000, 50010)))
    assert check_seed_isolation([tmp_path / "ok"]) == []


def test_heldout_requires_flag(tmp_path):
    from hybrid_av.eval.seeds import HeldoutSeedError, guard_seeds, is_heldout

    led = tmp_path / "l.jsonl"
    with pytest.raises(HeldoutSeedError):
        guard_seeds(range(100000, 100050), heldout_ok=False, ledger_path=led)
    for r in (range(50), range(50000, 50050), range(60000, 60050)):
        guard_seeds(r, heldout_ok=False, ledger_path=led)
    assert is_heldout([5, 100000]) and not is_heldout(range(60000, 60050)) and not led.exists()


def test_ledger_records_every_use(tmp_path):
    from hybrid_av.eval.seeds import guard_seeds

    led = tmp_path / "l.jsonl"
    for _ in range(2):
        guard_seeds(range(100000, 100050), heldout_ok=True, ledger_path=led, purpose="p")
    rows = [json.loads(x) for x in led.read_text().splitlines()]
    assert len(rows) == 2 and all(r["seed_min"] == 100000 and r["seed_max"] == 100049 for r in rows)
    assert rows[0]["purpose"] == "p" and {"time", "config_sha256", "git_sha", "tag"} <= set(rows[0])


def _freeze(tmp_path, tag, git_tag, monkeypatch):
    from hybrid_av.eval import seeds

    f = tmp_path / "FREEZE.json"
    if tag:
        f.write_text(json.dumps({"tag": tag}))
    monkeypatch.setattr(seeds, "_git", lambda *a: git_tag if a[0] == "describe" else "sha")
    return f


def test_final_requires_freeze_tag(tmp_path, monkeypatch):
    from hybrid_av.eval.seeds import HeldoutSeedError, guard_seeds

    led, kw = tmp_path / "l.jsonl", {"heldout_ok": True, "final": True, "ledger_path": tmp_path / "l.jsonl"}
    with pytest.raises(HeldoutSeedError):
        guard_seeds([100000], freeze_path=_freeze(tmp_path, None, "bench-a", monkeypatch), **kw)
    with pytest.raises(HeldoutSeedError):
        guard_seeds([100000], freeze_path=_freeze(tmp_path, "bench-x", "bench-a", monkeypatch), **kw)
    assert not led.exists()
    guard_seeds([100000], freeze_path=_freeze(tmp_path, "bench-a", "bench-a", monkeypatch), **kw)
    assert json.loads(led.read_text())["final"] is True


def test_second_freeze_refused(tmp_path, monkeypatch):
    from hybrid_av.eval.seeds import HeldoutSeedError, guard_seeds

    led = tmp_path / "l.jsonl"
    led.write_text(json.dumps({"tag": "bench-a", "final": True}) + "\n")
    kw = {"heldout_ok": True, "final": True, "ledger_path": led}
    with pytest.raises(HeldoutSeedError):
        guard_seeds([100000], freeze_path=_freeze(tmp_path, "bench-b", "bench-b", monkeypatch), **kw)
    guard_seeds([100000], freeze_path=_freeze(tmp_path, "bench-a", "bench-a", monkeypatch), **kw)
    assert len(led.read_text().splitlines()) == 2


def test_x1_litesim_entry_does_not_block_x8(tmp_path, monkeypatch):
    from hybrid_av.eval.seeds import guard_seeds

    led = tmp_path / "l.jsonl"
    led.write_text(json.dumps({"tag": "bench-litesim-x", "final": False}) + "\n")
    f = _freeze(tmp_path, "bench-a", "bench-a", monkeypatch)
    guard_seeds([100000], heldout_ok=True, final=True, freeze_path=f, ledger_path=led)
