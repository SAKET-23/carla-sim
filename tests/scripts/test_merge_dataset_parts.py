import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).parents[2] / "scripts/merge_dataset_parts.py"


def run(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)], check=False, capture_output=True, text=True
    )


def det_part(root, town, split, n, tag):
    for d in ("points", "labels", "ImageSets"):
        (root / d).mkdir(parents=True)
    rows = ["idx,town,split"]
    for i in range(n):
        (root / f"points/{i:06d}.npy").write_text(f"{tag}{i}")
        (root / f"labels/{i:06d}.txt").write_text(f"0 0 0 1 1 1 0 {'Car' if i % 2 else 'Pedestrian'}\n")
        rows.append(f"{i},{town},{split}")
    (root / "meta.csv").write_text("\n".join(rows) + "\n")
    (root / f"ImageSets/{split}.txt").write_text("".join(f"{i:06d}\n" for i in range(n)))
    (root / "render_check").mkdir()
    (root / "render_check/000000.png").write_text("x")


def seg_part(root, town, split, n, tag, hist):
    for d in ("images", "labels"):
        (root / d).mkdir(parents=True)
    rows = ["idx,town,split"]
    for i in range(n):
        (root / f"images/{i:06d}.png").write_text(f"img{tag}{i}")
        (root / f"labels/{i:06d}.png").write_text(f"lab{tag}{i}")
        rows.append(f"{i},{town},{split}")
    (root / "meta.csv").write_text("\n".join(rows) + "\n")
    (root / f"{split}.txt").write_text("".join(f"{i:06d}\n" for i in range(n)))
    (root / f"hist_{split}.json").write_text(json.dumps(hist))


def test_det_merge(tmp_path):
    a, b, c, out = (tmp_path / x for x in "abco")
    det_part(a, "Town01_Opt", "train", 2, "a")
    det_part(b, "Town04_Opt", "val", 2, "b")
    det_part(c, "Town10HD_Opt", "test", 1, "c")
    r = run("--kind", "det", "--parts", a, b, c, "--out", out)
    assert r.returncode == 0, r.stderr
    assert (out / "points/000002.npy").read_text() == "b0"
    assert (out / "labels/000003.txt").read_text().endswith("Car\n")  # b1, odd
    assert (out / "labels/000002.txt").read_text().endswith("Pedestrian\n")  # follows its points
    assert (out / "points/000004.npy").read_text() == "c0"
    assert (out / "ImageSets/train.txt").read_text() == "000000\n000001\n"
    assert (out / "ImageSets/val.txt").read_text() == "000002\n000003\n"
    assert (out / "ImageSets/test.txt").read_text() == "000004\n"
    assert (out / "meta.csv").read_text().splitlines() == [
        "idx,town,split", "0,Town01_Opt,train", "1,Town01_Opt,train", "2,Town04_Opt,val",
        "3,Town04_Opt,val", "4,Town10HD_Opt,test",
    ]  # fmt: skip
    assert not (out / "render_check").exists()
    assert "Car" in r.stdout and "train" in r.stdout
    assert run("--kind", "det", "--parts", a, "--out", out).returncode != 0  # non-empty out
    assert run("--kind", "det", "--parts", a, "--out", out, "--force").returncode == 0


def test_town10_in_train_fails(tmp_path):
    a = tmp_path / "a"
    det_part(a, "Town10HD_Opt", "train", 1, "a")
    r = run("--kind", "det", "--parts", a, "--out", tmp_path / "o")
    assert r.returncode != 0 and "Town10HD" in r.stderr


def test_id_in_two_splits_fails(tmp_path):
    a = tmp_path / "a"
    det_part(a, "Town01_Opt", "train", 1, "a")
    (a / "ImageSets/val.txt").write_text("000000\n")
    r = run("--kind", "det", "--parts", a, "--out", tmp_path / "o")
    assert r.returncode != 0 and "two splits" in r.stderr


def test_seg_merge(tmp_path):
    a, b, out = tmp_path / "a", tmp_path / "b", tmp_path / "o"
    seg_part(a, "Town01", "train", 2, "a", {"0": 5, "1": 2})
    seg_part(b, "Town03", "train", 1, "b", {"0": 3, "255": 4})
    r = run("--kind", "seg", "--parts", a, b, "--out", out, "--link")
    assert r.returncode == 0, r.stderr
    assert (out / "images/000002.png").read_text() == "imgb0"
    assert (out / "labels/000002.png").read_text() == "labb0"
    assert (out / "train.txt").read_text() == "000000\n000001\n000002\n"
    assert json.loads((out / "hist_train.json").read_text()) == {"0": 8, "1": 2, "255": 4}
    assert (out / "meta.csv").read_text().splitlines()[-1] == "2,Town03,train"
