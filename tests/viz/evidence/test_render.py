import json

import numpy as np
import pytest

from hybrid_av.viz.evidence.pack import Pack
from hybrid_av.viz.evidence.render import LAYOUTS, PALETTE, critical_tick, render_frame
from tests.viz.evidence.synth import N, make_pack


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    return Pack(make_pack(tmp_path_factory.mktemp("full")))


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_layout_renders_1080p_and_panes_share_the_tick(pack, layout):
    k = 4
    img, texts = render_frame(pack, layout, k)
    assert img.size == (1920, 1080) and np.asarray(img).std() > 5
    fr = pack.frame(k)
    panes = {p for p, _ in texts}
    assert len(panes) >= 3
    for pane in panes:  # frame id + sim time + tick on every pane
        mine = [t for p, t in texts if p == pane]
        assert any(
            f"frame {fr['frame_id']}" in t and f"tick {k}" in t and f"t={fr['sim_time']:.2f}s" in t
            for t in mine
        ), pane


def test_numbers_drawn_equal_metrics_per_tick(pack):
    k = 6
    texts = [t for _, t in render_frame(pack, "L1", k)[1]]
    blob = " | ".join(texts)
    for col, spec in (("speed", ".2f"), ("cross_track", ".2f"), ("heading_err", ".2f"), ("solve_ms", ".1f")):
        assert f"{pack.at(col, k):{spec}}" in blob, col
    assert f"{pack.at('driving_score', k):.1f}" in blob


def test_final_tick_numbers_equal_metrics_json(pack, tmp_path):
    ms = json.loads((pack.root / "metrics.json").read_text())["summary"]
    k = N - 1
    s = pack.summary(k)
    assert s == pytest.approx(ms) or all(
        np.isclose(s[key], ms[key]) for key in ms if isinstance(ms[key], float)
    )
    blob = " | ".join(t for _, t in render_frame(pack, "L1", k - k % 2)[1])
    assert f"{pack.summary(k - k % 2)['cross_track_rmse']:.3f}" in blob


def test_l2_counters_and_l3_iou_bars_use_csv_numbers(pack):
    k = 4
    blob2 = " | ".join(t for _, t in render_frame(pack, "L2", k)[1])
    assert f"TP {int(pack.at('tp', k))}" in blob2 and f"FP {int(pack.at('fp', k))}" in blob2
    blob3 = " | ".join(t for _, t in render_frame(pack, "L3", k)[1])
    assert f"{pack.at('iou_Car', k):.3f}" in blob3 and "bar 0.50" in blob3


def test_missing_streams_render_labelled_not_recorded_panes(tmp_path):
    p = Pack(make_pack(tmp_path, streams={"ego", "mpc", "actors"}))
    for layout, what in (("L2", "lidar"), ("L2", "radar"), ("L3", "segmentation"), ("L4", "pose")):
        texts = render_frame(p, layout, 2)[1]
        assert any("NOT RECORDED" in t and what in t for _, t in texts), (layout, what)
    for layout in LAYOUTS:  # never crashes on an absent stream
        assert render_frame(p, layout, 2)[0].size == (1920, 1080)


def test_class_palette_and_critical_tick(pack):
    assert PALETTE["Car"] == (0x2B, 0x6C, 0xB0) and PALETTE["Truck"] == (0x7B, 0x4F, 0xA3)
    assert PALETTE["Cyclist"] == (0xC0, 0x56, 0x21) and PALETTE["Pedestrian"] == (0xC5, 0x30, 0x30)
    assert critical_tick(pack) == N - 1 - (N - 1) % 2  # largest cross-track error, snapped to a recorded tick


def test_litesim_pack_marks_carla_only_panes_not_available(tmp_path):
    import json as j

    p = Pack(make_pack(tmp_path, streams={"ego", "mpc", "actors"}))
    m = j.loads((tmp_path / "manifest.json").read_text())
    (tmp_path / "manifest.json").write_text(j.dumps({**m, "backend": "litesim", "host": "mac"}))
    texts = [t for _, t in render_frame(Pack(tmp_path), "L2", 2)[1]]
    assert any("not available on mac: needs CARLA (pod)" in t for t in texts) and p
