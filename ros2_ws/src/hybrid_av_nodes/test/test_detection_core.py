from hybrid_av_nodes.detection_core import pillars_cfg_with_threshold


def test_score_thresh_override():
    cfg = {"backend": "torch", "pillars": {"score_thresh": 0.3, "max_det": 5}}
    out = pillars_cfg_with_threshold(cfg, 0.2)
    assert out["pillars"] == {"score_thresh": 0.2, "max_det": 5} and cfg["pillars"]["score_thresh"] == 0.3


def test_score_thresh_negative_is_noop():
    cfg = {"pillars": {"score_thresh": 0.3}}
    assert pillars_cfg_with_threshold(cfg, -1.0) == cfg
    assert pillars_cfg_with_threshold({}, -1.0) == {}
