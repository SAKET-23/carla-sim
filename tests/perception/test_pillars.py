import numpy as np
import pytest
import torch

from hybrid_av.perception.pillars import (
    PillarConfig,
    PointPillarsNet,
    decode_boxes,
    encode_boxes,
    load_openpcdet_state_dict,
    make_anchors,
    postprocess,
    voxelize,
    widen_checkpoint,
    widen_input_layer,
)

CFG = PillarConfig(
    pc_range=(0, -40, -3, 70.4, 40, 1),
    voxel=(0.16, 0.16, 4.0),
    max_points=32,
    max_pillars=16000,
    anchors=((3.9, 1.6, 1.56, -1.78),),
    rotations=(0.0, np.pi / 2),
    score_thresh=0.3,
    nms_iou=0.01,
    max_det=100,
)


def test_voxelize_single_pillar_features():
    pts = np.array([[1.0, 1.0, 0.0, 0.5], [1.1, 1.05, 0.2, 0.7]], np.float32)
    f, c, n = voxelize(pts, CFG)
    assert f.shape == (1, 32, 10) and n.tolist() == [2]
    ix, iy = int(1.0 / 0.16), int((1.0 + 40) / 0.16)
    assert c.tolist() == [[iy, ix]]
    np.testing.assert_allclose(f[0, 0, 4:7], [1.0 - 1.05, 1.0 - 1.025, 0.0 - 0.1], atol=1e-6)
    np.testing.assert_allclose(f[0, 0, 7], 1.0 - (ix + 0.5) * 0.16, atol=1e-6)
    assert np.all(f[0, 2:] == 0)


def test_voxelize_drops_out_of_range_and_caps():
    pts = np.array([[-1, 0, 0, 0], [80, 0, 0, 0], [5, 0, 5, 0]], np.float32)
    assert voxelize(pts, CFG)[0].shape[0] == 0
    many = np.tile(np.array([[1.0, 1.0, 0.0, 0.0]], np.float32), (100, 1))
    assert voxelize(many, CFG)[2].tolist() == [32]


def test_voxelize_empty_cloud():
    f, c, n = voxelize(np.zeros((0, 4), np.float32), CFG)
    assert f.shape == (0, 32, 10) and c.shape == (0, 2) and n.shape == (0,)


def test_encode_decode_roundtrip():
    anchors = make_anchors(CFG, grid_hw=(4, 4))
    assert anchors.shape == (4 * 4 * 2, 7)
    rng = np.random.default_rng(0)
    boxes = anchors + rng.normal(scale=[0.3, 0.3, 0.1, 0.2, 0.1, 0.1, 0.2], size=anchors.shape)
    np.testing.assert_allclose(decode_boxes(encode_boxes(boxes, anchors), anchors), boxes, atol=1e-5)


def test_box_coding_matches_openpcdet_residual_coder():
    anchor = np.array([[10.0, 2.0, 0.78, 3.9, 1.6, 1.56, 0.0]])
    box = decode_boxes(np.array([[0.1, 0.2, 0.5, 0.0, 0.0, np.log(2.0), 0.0]]), anchor)[0]
    assert box[2] == pytest.approx(0.5 * 1.56 + 0.78)  # zg = zt * ha + za
    assert box[5] == pytest.approx(3.12)


def test_postprocess_nms_keeps_best_of_overlapping():
    anchors = np.array(
        [
            [10, 0, -1, 3.9, 1.6, 1.56, 0.0],
            [10.2, 0, -1, 3.9, 1.6, 1.56, 0.0],
            [30, 5, -1, 3.9, 1.6, 1.56, 0.0],
        ]
    )
    cls = np.array([[3.0], [1.0], [-5.0]])  # sigmoid 0.95, 0.73, 0.007
    out = postprocess(cls, np.zeros((3, 7)), np.array([[1.0, 0.0]] * 3), anchors, CFG)
    assert len(out) == 1 and out[0].x == pytest.approx(10.0)
    assert out[0].score == pytest.approx(1 / (1 + np.exp(-3)))


EXTRA = 9
SMALL = PillarConfig(pc_range=(-5.12, -5.12, -1, 5.12, 5.12, 5), voxel=(0.16, 0.16, 6.0), max_points=8)
SMALL9 = PillarConfig(**{**SMALL.__dict__, "extra_channels": EXTRA})


def test_voxelize_extra_channels_shape():
    pts = np.random.default_rng(0).uniform(-4, 4, (50, 13)).astype(np.float32)
    pts[:, 2] = 0.0
    assert voxelize(pts, SMALL9)[0].shape[1:] == (8, 19)
    f4 = voxelize(pts[:, :4], SMALL)[0]
    assert f4.shape[2] == 10


def test_voxelize_column_order():
    pt = np.array([[1.0, 1.0, 0.0, 0.5, *range(1, 10)]], np.float32)
    f = voxelize(pt, SMALL9)[0]
    np.testing.assert_allclose(f[0, 0, 4:13], np.arange(1, 10))
    np.testing.assert_allclose(f[0, 0, 13:16], 0, atol=1e-6)  # one point: offset to the pillar mean is 0
    ix = int((1.0 + 5.12) / 0.16)
    np.testing.assert_allclose(f[0, 0, 16], 1.0 - (-5.12 + (ix + 0.5) * 0.16), atol=1e-6)
    np.testing.assert_allclose(f[0, 0, 18], 0.0 - (-1.0 + 3.0), atol=1e-6)


def test_voxelize_pads_missing_paint():
    pts = np.random.default_rng(1).uniform(-4, 4, (60, 4)).astype(np.float32)
    f0 = voxelize(pts, SMALL)[0]
    f9 = voxelize(pts, SMALL9)[0]
    assert f9.shape == (f0.shape[0], 8, 19)
    assert np.all(f9[..., 4:13] == 0)
    np.testing.assert_array_equal(f9[..., :4], f0[..., :4])
    np.testing.assert_array_equal(f9[..., 13:], f0[..., 4:])


def _net(cfg, seed=0):
    torch.manual_seed(seed)
    net = PointPillarsNet(cfg)
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm1d | torch.nn.BatchNorm2d):
            m.running_mean.normal_(0, 0.3)
            m.running_var.uniform_(0.5, 1.5)
    return net.eval()


def _run(net, pts, cfg):
    f, c, n = voxelize(pts, cfg)
    with torch.no_grad():
        return net(torch.from_numpy(f), torch.from_numpy(c), torch.from_numpy(n))


def _cloud():
    rng = np.random.default_rng(2)
    pts = rng.uniform(-4, 4, (400, 13)).astype(np.float32)
    pts[:, 2] = rng.uniform(-0.5, 2, 400)
    return pts


def _max_diff(a, b):
    return max(float((x - y).abs().max()) for x, y in zip(a, b))


def test_widen_input_layer_is_identity():
    net = _net(SMALL)
    pts = _cloud()
    ref = _run(net, pts[:, :4], SMALL)
    widen_input_layer(net, EXTRA)
    assert _max_diff(ref, _run(net, pts, SMALL9)) < 1e-5


def test_widen_input_layer_wrong_position_fails():
    net = _net(SMALL)
    pts = _cloud()
    ref = _run(net, pts[:, :4], SMALL)
    pfn = net.vfe.pfn_layers[0]
    w = pfn.linear.weight.data
    pfn.linear = torch.nn.Linear(10 + EXTRA, 64, bias=False)
    pfn.linear.weight.data = torch.cat([w, torch.zeros(64, EXTRA)], 1)  # appended at the end: wrong
    assert _max_diff(ref, _run(net, pts, SMALL9)) > 1e-3


def _save_ckpt(path, net):
    torch.save({"model_state": net.state_dict(), "optimizer_state": {"state": {}, "param_groups": []}}, path)


def test_widen_checkpoint_roundtrip(tmp_path):
    net = _net(SMALL)
    _save_ckpt(tmp_path / "a.pth", net)
    widen_checkpoint(tmp_path / "a.pth", tmp_path / "b.pth", EXTRA)
    net9 = PointPillarsNet(SMALL9).eval()
    load_openpcdet_state_dict(net9, tmp_path / "b.pth")
    pts = _cloud()
    assert _max_diff(_run(net, pts[:, :4], SMALL), _run(net9, pts, SMALL9)) < 1e-5
    w0, w9 = net.vfe.pfn_layers[0].linear.weight, net9.vfe.pfn_layers[0].linear.weight
    assert torch.equal(w9[:, :4], w0[:, :4]) and torch.equal(w9[:, 13:], w0[:, 4:])
    assert torch.count_nonzero(w9[:, 4:13]) == 0


def test_widen_checkpoint_drops_optimizer_state(tmp_path):
    _save_ckpt(tmp_path / "a.pth", _net(SMALL))
    widen_checkpoint(tmp_path / "a.pth", tmp_path / "b.pth", EXTRA)
    assert set(torch.load(tmp_path / "b.pth")) == {"model_state"}


def test_widen_checkpoint_missing_key_raises(tmp_path):
    sd = _net(SMALL).state_dict()
    del sd["vfe.pfn_layers.0.linear.weight"]
    torch.save({"model_state": sd}, tmp_path / "a.pth")
    with pytest.raises(KeyError, match="vfe.pfn_layers.0.linear.weight"):
        widen_checkpoint(tmp_path / "a.pth", tmp_path / "b.pth", EXTRA)
