from hybrid_av.types import Costmap


def costmap_iou(a: Costmap, b: Costmap, thresh: int = 128) -> float:
    """IoU of the cells with cost >= thresh; 1.0 if both are empty."""
    ma, mb = a.cost >= thresh, b.cost >= thresh
    union = (ma | mb).sum()
    return 1.0 if union == 0 else float((ma & mb).sum() / union)
