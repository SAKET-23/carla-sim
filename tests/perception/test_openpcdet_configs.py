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


def test_painted_config_matches_pillar_config():
    ds, model = _load("openpcdet/custom_dataset_painted.yaml"), _load("openpcdet/pointpillar_painted.yaml")
    base_ds, base_model = _load("openpcdet/custom_dataset.yaml"), _load("openpcdet/pointpillar_carla.yaml")
    names = ["x", "y", "z", "intensity", *[f"s{i}" for i in range(8)], "painted"]
    enc = ds["POINT_FEATURE_ENCODING"]
    assert enc["used_feature_list"] == names and enc["src_feature_list"] == names
    aug = [a["NAME"] for a in ds["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"]]
    assert aug.index("paint_dropout") > aug.index("gt_sampling")
    gt = next(a for a in ds["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"] if a["NAME"] == "gt_sampling")
    assert gt["NUM_POINT_FEATURES"] == 13
    drop = next(a for a in ds["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"] if a["NAME"] == "paint_dropout")
    assert drop["PROB"] == 0.2 and drop["PAINT_COLUMNS"] == [4, 12]
    pc = PillarConfig()
    assert tuple(ds["POINT_CLOUD_RANGE"]) == pc.pc_range == tuple(base_ds["POINT_CLOUD_RANGE"])
    assert ds["DATA_PROCESSOR"] == base_ds["DATA_PROCESSOR"]
    assert ds["DATA_PATH"] != base_ds["DATA_PATH"]
    for key in ("VFE", "MAP_TO_BEV", "BACKBONE_2D", "DENSE_HEAD", "POST_PROCESSING"):
        assert model["MODEL"][key] == base_model["MODEL"][key]
    assert model["DATA_CONFIG"]["_BASE_CONFIG_"] == "configs/perception/openpcdet/custom_dataset_painted.yaml"
    assert model["OPTIMIZATION"]["NUM_EPOCHS"] == 20
