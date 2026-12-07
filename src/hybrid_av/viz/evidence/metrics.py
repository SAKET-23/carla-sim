"""Per-tick metrics shared by the pack writer (metrics.json, metrics_per_tick.csv); the compositor only reads them."""

import numpy as np

CLASSES = ("Car", "Truck", "Cyclist", "Pedestrian")
SURROUND_CAMS = ("cam_F", "cam_FL", "cam_FR", "cam_R", "cam_RL", "cam_RR")
MATCH_M = 2.0  # BEV centre distance for a detection to hit a GT box of the same class


def perception_counts(gt: np.ndarray, det: np.ndarray) -> dict[str, int]:
    """TP/FP/FN overall and per class. gt rows [id, cls, x, y, ...], det rows [x, y, z, l, w, h, yaw, score, cls]."""
    out = {f"{k}_{c}": 0 for k in ("tp", "fp", "fn") for c in CLASSES}
    free = np.ones(len(gt), bool)
    for d in det[np.argsort(-det[:, 7])] if len(det) else []:
        dist = np.hypot(gt[:, 2] - d[0], gt[:, 3] - d[1]) if len(gt) else np.empty(0)
        ok = free & (gt[:, 1] == d[8]) & (dist <= MATCH_M) if len(gt) else free
        i = int(np.argmin(np.where(ok, dist, np.inf))) if ok.any() else -1
        key = ("tp" if i >= 0 else "fp") + "_" + CLASSES[int(d[8])]
        out[key] += 1
        if i >= 0:
            free[i] = False
    for g in gt[free] if len(gt) else []:
        out["fn_" + CLASSES[int(g[1])]] += 1
    for k in ("tp", "fp", "fn"):
        out[k] = sum(out[f"{k}_{c}"] for c in CLASSES)
    return out


def seg_iou(pred: np.ndarray, gt: np.ndarray, n: int) -> np.ndarray:
    """IoU per class id 0..n-1; NaN where the class is in neither map."""
    iou = np.full(n, np.nan)
    for c in range(n):
        u = np.sum((pred == c) | (gt == c))
        if u:
            iou[c] = np.sum((pred == c) & (gt == c)) / u
    return iou


def bar_met(value: float, bar) -> bool:
    """A bar is a number (value >= bar) or {"op": "<=" | ">=", "value": x}."""
    op, x = (bar["op"], bar["value"]) if isinstance(bar, dict) else (">=", bar)
    return bool(value <= x) if op == "<=" else bool(value >= x)
