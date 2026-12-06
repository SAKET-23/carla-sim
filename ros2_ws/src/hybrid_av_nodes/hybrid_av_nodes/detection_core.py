"""Pure helpers of detection_node (no rclpy)."""


def pillars_cfg_with_threshold(cfg: dict, thresh: float) -> dict:
    """Detector config with `pillars.score_thresh` replaced; unchanged when thresh is negative."""
    if thresh < 0:
        return cfg
    return {**cfg, "pillars": {**cfg.get("pillars", {}), "score_thresh": thresh}}
