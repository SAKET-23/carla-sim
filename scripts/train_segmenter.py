"""Fine-tune PIDNet-S on the CARLA segmentation dataset (segmentation.md §4) and evaluate it.

train_segmenter.py --config configs/perception/segmentation.yaml --data /workspace/datasets/seg --out /workspace/models/pidnet_s
train_segmenter.py ... --eval --split test        # per-class IoU + mIoU to OUT/eval_<split>.json

--aug strong adds blur, random erasing, hue/saturation jitter and "rail bars" (dark vertical bars, labels unchanged)
on top of the basic scale/crop/flip/brightness augmentation.

--init PATH loads matching tensors of an ImageNet/Cityscapes PIDNet checkpoint (mismatched classifier keys are
dropped); --init none trains from scratch (default: the fetch_pidnet_weights.sh file if present, else none).
OUT/seg.pth is the best-validation checkpoint without the aux heads, loadable by segmentation_torch.
Simplification vs. upstream: loss is OHEM CE on the final output plus 0.4 x CE on the P aux head; no boundary loss.
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from hybrid_av.perception.classes import IGNORE_ID, TRAIN_CLASSES
from hybrid_av.perception.pidnet.pidnet import PIDNet

DEFAULT_INIT = Path("/workspace/models/pretrained/PIDNet_S_ImageNet.pth.tar")
_AUX = ("seghead_p", "seghead_d")
RAIL_P = 0.3  # probability of rail bars in --aug strong (proposed)
ERASE_P = 0.5


def gaussian_blur(img: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma < 0.05:
        return img
    r = math.ceil(3 * sigma)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1) / sigma) ** 2)
    k = (k / k.sum()).to(img)
    x = F.pad(img[None], (r, r, r, r), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3)
    return F.conv2d(x, k.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)[0]


def color_jitter(img: torch.Tensor, max_hue_deg: float = 20.0, sat=(0.7, 1.3)) -> torch.Tensor:
    """Hue rotation in YIQ space and saturation scaling around the grey level."""
    a = math.radians(random.uniform(-max_hue_deg, max_hue_deg))
    yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
    rot = torch.tensor([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    out = (torch.linalg.inv(yiq) @ rot @ yiq @ img.reshape(3, -1)).reshape(img.shape)
    grey = out.mean(0, keepdim=True)
    return (grey + (out - grey) * random.uniform(*sat)).clamp(0, 1)


def random_erasing(img: torch.Tensor) -> torch.Tensor:
    img = img.clone()
    for _ in range(random.randint(1, 3)):
        h = round(img.shape[1] * random.uniform(0.1, 0.3))
        w = round(img.shape[2] * random.uniform(0.1, 0.3))
        y, x = random.randint(0, img.shape[1] - h), random.randint(0, img.shape[2] - w)
        img[:, y : y + h, x : x + w] = torch.tensor([random.random() for _ in range(3)]).view(3, 1, 1)
    return img


def rail_bars(img: torch.Tensor) -> torch.Tensor:
    """2-6 full-height vertical bars, 8-40 px wide, darkened (stand-ins for elevated rails; labels stay as they are)."""
    img = img.clone()
    for _ in range(random.randint(2, 6)):
        w = random.randint(8, 40)
        x = random.randint(0, max(img.shape[2] - w, 0))
        img[:, :, x : x + w] *= random.uniform(0.15, 0.4)
    return img


def split_ids(root: Path, split: str) -> list[str]:
    f = root / "ImageSets" / f"{split}.txt"
    return f.read_text().split() if f.exists() else sorted(p.stem for p in (root / "images").glob("*.png"))


class SegData(Dataset):
    def __init__(self, root: Path, split: str, mean, std, crop=None, aug: str = "basic") -> None:
        self.root, self.ids, self.crop, self.aug = root, split_ids(root, split), crop, aug
        self.mean, self.std = torch.tensor(mean).view(3, 1, 1), torch.tensor(std).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        img = torch.from_numpy(
            np.array(Image.open(self.root / "images" / f"{self.ids[i]}.png").convert("RGB"))
        )
        lab = torch.from_numpy(np.array(Image.open(self.root / "labels" / f"{self.ids[i]}.png")))
        img, lab = img.permute(2, 0, 1).float() / 255.0, lab.long()
        if self.crop:  # random scale 0.75-1.25, crop (padded with ignore), flip, brightness/contrast jitter
            s = random.uniform(0.75, 1.25)
            size = (round(img.shape[1] * s), round(img.shape[2] * s))
            img = F.interpolate(img[None], size=size, mode="bilinear", align_corners=False)[0]
            lab = F.interpolate(lab[None, None].float(), size=size, mode="nearest")[0, 0].long()
            ch, cw = self.crop
            ph, pw = max(ch - size[0], 0), max(cw - size[1], 0)
            img, lab = F.pad(img, (0, pw, 0, ph)), F.pad(lab, (0, pw, 0, ph), value=IGNORE_ID)
            y, x = random.randint(0, img.shape[1] - ch), random.randint(0, img.shape[2] - cw)
            img, lab = img[:, y : y + ch, x : x + cw], lab[y : y + ch, x : x + cw]
            if random.random() < 0.5:
                img, lab = img.flip(-1), lab.flip(-1)
            img = ((img - 0.5) * random.uniform(0.8, 1.2) + 0.5) * random.uniform(0.8, 1.2)
            img = img.clamp(0, 1)
            if self.aug == "strong":  # after every geometric step, so labels are untouched by all of these
                img = gaussian_blur(img, random.uniform(0.0, 1.5))
                if random.random() < ERASE_P:
                    img = random_erasing(img)
                img = color_jitter(img)
                if random.random() < RAIL_P:
                    img = rail_bars(img)
        return (img - self.mean) / self.std, lab


def ohem_ce(logits, target, thresh=0.9, min_kept=131072):
    loss = F.cross_entropy(logits, target, ignore_index=IGNORE_ID, reduction="none").flatten()
    loss = loss[target.flatten() != IGNORE_ID]
    if loss.numel() == 0:
        return logits.sum() * 0.0
    hard = loss[loss > -math.log(thresh)]
    return hard.mean() if hard.numel() >= min_kept else loss.topk(min(min_kept, loss.numel()))[0].mean()


def build_model(augment: bool) -> PIDNet:
    return PIDNet(
        m=2, n=3, num_classes=len(TRAIN_CLASSES), planes=32, ppm_planes=96, head_planes=128, augment=augment
    )


def load_init(model: PIDNet, path: Path) -> int:
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("state_dict", sd)
    sd = {k.removeprefix("model.").removeprefix("module."): v for k, v in sd.items()}
    own = model.state_dict()
    keep = {k: v for k, v in sd.items() if k in own and v.shape == own[k].shape}
    if not keep:
        raise SystemExit(f"{path}: no tensor matches PIDNet-S")
    model.load_state_dict(keep, strict=False)
    return len(keep)


def train_step(model, opt, scaler, img, lab, device) -> float:
    with torch.autocast(device, enabled=device == "cuda"):
        p, final, _ = model(img)
    up = lambda t: F.interpolate(t.float(), size=lab.shape[-2:], mode="bilinear", align_corners=False)
    loss = ohem_ce(up(final), lab) + 0.4 * F.cross_entropy(up(p), lab, ignore_index=IGNORE_ID)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    return float(loss.detach())


@torch.no_grad()
def evaluate(model: PIDNet, data: SegData, device: str) -> dict:
    model.eval()
    k = len(TRAIN_CLASSES)
    conf = torch.zeros(k, k, dtype=torch.long)
    for img, lab in DataLoader(data, batch_size=1):
        with torch.autocast(device, enabled=device == "cuda"):
            out = model(img.to(device))
        pred = (
            F.interpolate(out.float(), size=lab.shape[-2:], mode="bilinear", align_corners=False)
            .argmax(1)
            .cpu()
        )
        m = lab != IGNORE_ID
        conf += torch.bincount(lab[m] * k + pred[m], minlength=k * k).view(k, k)
    inter, union = conf.diag().float(), (conf.sum(0) + conf.sum(1) - conf.diag()).float()
    iou = torch.where(union > 0, inter / union.clamp(min=1), torch.tensor(float("nan")))
    return {
        "iou": dict(zip(TRAIN_CLASSES, iou.tolist())),
        "miou": float(iou[~iou.isnan()].mean()),
        "confusion": conf.tolist(),  # rows ground truth, columns prediction
    }


def save(model: PIDNet, path: Path) -> None:
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith(_AUX)}, path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", default=None, help="checkpoint path or 'none'")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--crop", type=int, nargs=2, default=(576, 1024), metavar=("H", "W"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-every", type=int, default=5, help="epochs between validation runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--aug", choices=("basic", "strong"), default="basic")
    ap.add_argument("--eval", action="store_true", help="evaluate OUT/seg.pth on --split instead of training")
    ap.add_argument("--split", default="test")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    mk = lambda split, crop=None, aug="basic": SegData(a.data, split, cfg["mean"], cfg["std"], crop, aug=aug)

    if a.eval:
        model = build_model(augment=False)
        model.load_state_dict(torch.load(a.out / "seg.pth", map_location="cpu"))
        res = {"split": a.split, **evaluate(model.to(a.device), mk(a.split), a.device)}
        (a.out / f"eval_{a.split}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res))
        return

    model = build_model(augment=True)
    init = a.init if a.init is not None else (str(DEFAULT_INIT) if DEFAULT_INIT.exists() else "none")
    if init != "none":
        print(f"init {init}: {load_init(model, Path(init))} tensors loaded")
    else:
        print("training from scratch")
    model.to(a.device).train()
    loader = DataLoader(mk("train", tuple(a.crop), a.aug), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                        drop_last=True, persistent_workers=a.workers > 0)  # fmt: skip
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=5e-4)
    scaler = torch.amp.GradScaler(enabled=a.device == "cuda")
    total, it, best = a.epochs * len(loader), 0, -1.0
    has_val = (a.data / "ImageSets" / "val.txt").exists()
    for epoch in range(a.epochs):
        model.train()
        for img, lab in loader:
            for g in opt.param_groups:
                g["lr"] = a.lr * (1 - it / total) ** 0.9
            loss = train_step(model, opt, scaler, img.to(a.device), lab.to(a.device), a.device)
            it += 1
        print(f"epoch {epoch + 1}/{a.epochs} loss {loss:.4f}", flush=True)
        if (epoch + 1) % a.val_every == 0 or epoch + 1 == a.epochs:
            miou = -1.0
            if has_val:
                eval_model = build_model(augment=False).to(a.device)
                eval_model.load_state_dict(
                    {k: v for k, v in model.state_dict().items() if not k.startswith(_AUX)}
                )
                miou = evaluate(eval_model, mk("val"), a.device)["miou"]
                print(f"val epoch {epoch + 1} miou {miou:.4f}", flush=True)
            if miou >= best:  # no val set: the latest checkpoint wins
                best = miou
                save(model, a.out / "seg.pth")


if __name__ == "__main__":
    main()
