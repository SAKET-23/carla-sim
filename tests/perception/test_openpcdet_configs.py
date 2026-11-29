from pathlib import Path

import numpy as np
import yaml

from hybrid_av.perception.pillars import PillarConfig

CFGS = Path(__file__).resolve().parents[2] / "configs/perception"


def _load(p):
    return yaml.safe_load((CFGS / p).read_text())


def test_openpcdet_configs_match_pillar_config():
    ds, model = _load("openpcdet/custom_dataset.yaml"), _load("openpcdet/pointpillar_carla.yaml")
    pc = PillarConfig.from_dict(_load("detection3d.yaml")["pillars"])
    assert pc == PillarConfig()  # yaml equals the dataclass defaults
    assert tuple(ds["POINT_CLOUD_RANGE"]) == pc.pc_range
    vox = next(p for p in ds["DATA_PROCESSOR"] if p["NAME"] == "transform_points_to_voxels")
    assert tuple(vox["VOXEL_SIZE"]) == pc.voxel and vox["MAX_POINTS_PER_VOXEL"] == pc.max_points
    assert vox["MAX_NUMBER_OF_VOXELS"] == {"train": pc.max_pillars, "test": pc.max_pillars}
    assert model["CLASS_NAMES"] == ["Car", "Pedestrian", "Cyclist"]
    assert ds["DATA_PATH"] == "/workspace/datasets/det"
    anchors = model["MODEL"]["DENSE_HEAD"]["ANCHOR_GENERATOR_CONFIG"]
    assert [a["class_name"] for a in anchors] == model["CLASS_NAMES"]
    for a, (l, w, h, zc) in zip(anchors, pc.anchors):
        assert a["anchor_sizes"] == [[l, w, h]] and a["align_center"] is True and a["feature_map_stride"] == 2
        assert np.allclose(a["anchor_rotations"], pc.rotations)
        assert abs(a["anchor_bottom_heights"][0] + h / 2 - zc) < 1e-6
    assert 4 <= model["OPTIMIZATION"]["BATCH_SIZE_PER_GPU"] <= 8
