import importlib.util
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from hybrid_av.perception.pidnet.pidnet import PIDNet

_S = Path(__file__).resolve().parents[2] / "scripts"
CFG = Path(__file__).resolve().parents[2] / "configs/perception/segmentation.yaml"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _S / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_viz_segmentation(tmp_path):
    d = tmp_path / "d"
    (d / "images").mkdir(parents=True)
    (d / "labels").mkdir()
    rng = np.random.default_rng(0)
    for i in range(3):
        Image.fromarray(rng.integers(0, 255, (64, 128, 3), dtype=np.uint8)).save(d / f"images/{i:06d}.png")
        Image.fromarray(rng.integers(0, 8, (64, 128), dtype=np.uint8)).save(d / f"labels/{i:06d}.png")
    ck = tmp_path / "seg.pth"
    m = PIDNet(m=2, n=3, num_classes=8, planes=32, ppm_planes=96, head_planes=128, augment=False)
    torch.save(m.state_dict(), ck)
    out = tmp_path / "o"
    _load("viz_segmentation").main(["--config", str(CFG), "--checkpoint", str(ck), "--data", str(d),
                                    "--split", "test", "--ids", "all", "--out", str(out)])  # fmt: skip
    assert sorted(p.name for p in (out / "frames").iterdir()) == ["000000.jpg", "000001.jpg", "000002.jpg"]
    assert Image.open(out / "frames/000000.jpg").width == 1920
    assert len((out / "per_frame_iou.csv").read_text().splitlines()) == 4
    assert all((out / f"{n}.jpg").exists() for n in ("best", "median", "worst"))
    assert '"frames": 3' in (out / "summary.json").read_text()


def test_viz_detection(tmp_path):
    pts, lab, pred = tmp_path / "points", tmp_path / "labels", tmp_path / "pred"
    for p in (pts, lab, pred):
        p.mkdir()
    for i in ("a", "b", "c"):
        np.save(pts / f"{i}.npy", np.random.default_rng(0).uniform(-40, 40, (50, 4)).astype(np.float32))
        (lab / f"{i}.txt").write_text("10 5 0 4 2 1.5 0.3 Car\n")
        (pred / f"{i}.txt").write_text("10.5 5 0 4 2 1.5 0.2 Car 0.912\n")
    out = tmp_path / "o"
    _load("viz_detection").main(["--pred", str(pred), "--labels", str(lab), "--points", str(pts),
                                 "--ids", "a", "b", "c", "--out", str(out)])  # fmt: skip
    assert len(list((out / "frames").iterdir())) == 3
    assert Image.open(out / "montage.jpg").size == (1000, 1000)
    img = np.array(Image.open(out / "frames/000000.jpg"))
    assert (img[..., 1] > 180).any() and (img[..., 0] > 200).any()  # green and orange boxes drawn


def test_parsers_and_plot(tmp_path):
    pp = _load("plot_training")
    loss, val = pp.parse_pidnet(
        "epoch 4/120 loss 0.9000\nval mIoU 0.5000\nepoch 5/120 loss 0.8\nval epoch 5 miou 0.6000\n"
    )
    assert loss == {4: 0.9, 5: 0.8} and val == {4: 0.5, 5: 0.6}
    line = "2026 INFO  Train:   25/80 ( 31%) [ 349/800 ( 44%)]  Loss: {} (0.305)  LR: 2.645e-03  Time cost: 1"
    ls, lr = pp.parse_pcdet(line.format("0.3") + "\n" + line.format("0.5") + "\nnoise\n")
    assert abs(ls[25] - 0.4) < 1e-9 and lr[25] == 2.645e-3
    pp.plot("t", loss, None, tmp_path / "a.png", val)
    pp.plot("t", ls, lr, tmp_path / "b.png")
    assert (tmp_path / "a.png").stat().st_size > 0 and (tmp_path / "b.png").stat().st_size > 0
