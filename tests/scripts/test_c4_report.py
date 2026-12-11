import numpy as np

from scripts.c4_report import table


def _run(d, status, solve, tick, thr):
    (d / "run").mkdir(parents=True)
    np.savez(d / "run" / "trace.npz", mpc_status=np.array(status, np.int8), solve_ms=np.array(solve), tick_ms=np.array(tick))
    (d / "cpu_stat_before.txt").write_text("usage_usec 5\nnr_throttled 2\nthrottled_usec 1000\n")
    (d / "cpu_stat_after.txt").write_text(f"usage_usec 9\nnr_throttled {2 + thr}\nthrottled_usec {1000 + thr * 500}\n")


def test_table(tmp_path):
    _run(tmp_path / "cameras" / "s1", [0, 0, 4, 2], [10.0, 30.0, 0.1, 0.0], [np.nan, 50.0, 50.0, 50.0], 3)
    out = table(tmp_path).splitlines()
    assert len(out) == 3  # header, rule, one load (absent loads are skipped)
    c = [x.strip() for x in out[2].split("|")[1:-1]]
    # hold tick (0.1 ms) is out of the solve percentiles: p50 of [10, 30, 0.0] = 10
    assert c[:2] == ["cameras", "4"] and c[2] == "10.0" and c[4] == "50.0"
    assert c[5] == "25.0%" and c[6] == "25.0%" and c[7] == "3" and c[8] == "2"
