"""Write one LIO program's own config (X4 A6).

usage: make_lio_config.py --program fast_lio2 (--rig configs/sensors/slam_capture.yaml | --kitti-imu-calib calib_imu_to_velo.txt) --out FILE
--rig: extrinsic = lidar mount minus IMU mount (same orientation, rig v1/v2 mounts have no rotation), 20 Hz sweeps in 5 ms physics.
--kitti-imu-calib: the IMU stream is pre-rotated into the LiDAR axes by make_kitti07_bag.py, so R = I and T = -t of the IMU->velo calibration.
"""

import argparse
from pathlib import Path

import yaml

EYE = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]  # all floats: ROS 2 rejects mixed int/double arrays

# LIO-SAM ros2 src/imageProjection.cpp: velodyne `time` is a float in seconds from the scan start (timeScanEnd = start + points.back().time).
LIO_SAM_TIME_UNIT = "seconds from scan start, float field `time`"

# FAST_LIO_ROS2 src/preprocess.cpp: `time_unit` SEC -> scale 1e3 (its curvature is in ms), so a 'time' field in seconds is timestamp_unit 0.
FAST_LIO_TIME_UNIT = 0


def _rig(path) -> tuple[list[float], int, int]:
    rig = yaml.safe_load(Path(path).read_text())
    mounts = {s["id"]: s["mount"] for s in rig["sensors"]}
    t = [mounts["lidar"][a] - mounts["imu"][a] for a in "xyz"]
    lidar = next(s for s in rig["sensors"] if s["id"] == "lidar")["attributes"]
    return t, int(lidar["channels"]), int(float(lidar["rotation_frequency"]))


def _kitti(path) -> tuple[list[float], int, int]:
    t = next(ln for ln in Path(path).read_text().splitlines() if ln.startswith("T:")).split()[1:]
    return [-float(v) for v in t], 64, 10


def make(program: str, *, rig=None, kitti_imu_calib=None) -> dict:
    T, lines, rate = _rig(rig) if rig else _kitti(kitti_imu_calib)
    if program == "lio_sam":
        # LIO-SAM imuPreintegration: imu2Lidar = Pose3(I, +extrinsicTrans), a point at the IMU origin sits at extrinsicTrans in the lidar frame
        return {"/**": {"ros__parameters": {
            "pointCloudTopic": "/velodyne_points", "imuTopic": "/imu", "odomTopic": "odometry/imu", "gpsTopic": "odometry/gpsz",
            "lidarFrame": "velodyne", "baselinkFrame": "velodyne", "odometryFrame": "odom", "mapFrame": "map",
            "useImuHeadingInitialization": False, "useGpsElevation": False, "gpsCovThreshold": 2.0, "poseCovThreshold": 25.0,
            "savePCD": True, "savePCDDirectory": "/lio/", "sensor": "velodyne", "N_SCAN": lines,
            "Horizon_SCAN": 2000 if lines == 64 else 1800, "downsampleRate": 1, "lidarMinRange": 1.0, "lidarMaxRange": 80.0,
            "imuAccNoise": 3.9939570888238808e-03, "imuGyrNoise": 1.5636343949698187e-03,
            "imuAccBiasN": 6.4356659353532566e-05, "imuGyrBiasN": 3.5640318696367613e-05,
            "imuGravity": 9.80511, "imuRPYWeight": 0.01,
            "extrinsicTrans": [-v for v in T], "extrinsicRot": list(EYE),
            "extrinsicRPY": list(EYE),
            "edgeThreshold": 1.0, "surfThreshold": 0.1, "edgeFeatureMinValidNum": 10, "surfFeatureMinValidNum": 100,
            "odometrySurfLeafSize": 0.4, "mappingCornerLeafSize": 0.2, "mappingSurfLeafSize": 0.4,
            "z_tollerance": 1000.0, "rotation_tollerance": 1000.0, "numberOfCores": 4,
            "mappingProcessInterval": 0.0,  # every scan gets a pose (default 0.15 s skips half of the 10 Hz scans)
            "surroundingkeyframeAddingDistThreshold": 1.0, "surroundingkeyframeAddingAngleThreshold": 0.2,
            "surroundingKeyframeDensity": 2.0, "surroundingKeyframeSearchRadius": 50.0,
            "loopClosureEnableFlag": True, "loopClosureFrequency": 1.0, "surroundingKeyframeSize": 50,
            "historyKeyframeSearchRadius": 15.0, "historyKeyframeSearchTimeDiff": 30.0, "historyKeyframeSearchNum": 25,
            "historyKeyframeFitnessScore": 0.3, "globalMapVisualizationSearchRadius": 1000.0,
            "globalMapVisualizationPoseDensity": 10.0, "globalMapVisualizationLeafSize": 1.0,
        }}}  # fmt: skip
    if program != "fast_lio2":
        raise ValueError(f"no config writer for {program}")
    return {"/**": {"ros__parameters": {
        "feature_extract_enable": False, "point_filter_num": 4, "max_iteration": 3, "filter_size_surf": 0.5,
        "filter_size_map": 0.5, "cube_side_length": 1000.0, "runtime_pos_log_enable": False,
        "common": {"lid_topic": "/velodyne_points", "imu_topic": "/imu", "time_sync_en": False, "time_offset_lidar_to_imu": 0.0},
        "preprocess": {"lidar_type": 2, "scan_line": lines, "scan_rate": rate, "timestamp_unit": FAST_LIO_TIME_UNIT, "blind": 1.0},
        "mapping": {"acc_cov": 0.1, "gyr_cov": 0.1, "b_acc_cov": 0.0001, "b_gyr_cov": 0.0001, "fov_degree": 360.0,
                    "det_range": 100.0, "extrinsic_est_en": False, "extrinsic_T": T, "extrinsic_R": list(EYE)},
        "publish": {"path_en": False, "scan_publish_en": True, "dense_publish_en": False, "scan_bodyframe_pub_en": False},  # /cloud_registered feeds tum_recorder's PLY
        "pcd_save": {"pcd_save_en": False, "interval": -1},
    }}}  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", required=True)
    ap.add_argument("--rig")
    ap.add_argument("--kitti-imu-calib")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).write_text(yaml.safe_dump(make(a.program, rig=a.rig, kitti_imu_calib=a.kitti_imu_calib)))
