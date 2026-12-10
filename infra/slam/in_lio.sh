#!/usr/bin/env bash
# Runs inside carla-sim-slam-lio: in_lio.sh METHOD  (bag at /bag, infra/slam at /opt/slam, results to /out)
# shellcheck disable=SC1091,SC2046,SC2086  # ROS setup files exist only in the image; flag lists ($MAP, $PLAY, ...) are split on purpose
set -euo pipefail
set +u  # ROS setup scripts read unset variables
source /opt/ros/humble/setup.bash
source /ws/install/setup.bash
set -u
M=$1; R=${RATE:-1.0}
cpu() { awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat; }
case $M in
  fast_lio2)
    python3 /opt/slam/make_lio_config.py --program fast_lio2 --kitti-imu-calib /bag/calib_imu_to_velo.txt --out /out/fast_lio2.yaml
    ros2 run fast_lio fastlio_mapping --ros-args --params-file /out/fast_lio2.yaml -p use_sim_time:=true > /out/lio.log 2>&1 &
    python3 /opt/slam/tum_recorder.py /out/raw.tum --odom /Odometry --cloud /cloud_registered --ply /out/map_raw.ply --sim-time &
    REC=$!
    ;;
  lio_sam)
    export HOME=/out/home; mkdir -p $HOME  # LIO-SAM writes its map under $HOME + destination
    python3 /opt/slam/make_lio_config.py --program lio_sam --kitti-imu-calib /bag/calib_imu_to_velo.txt --out /out/lio_sam.yaml
    ros2 run tf2_ros static_transform_publisher 0 0 0 0 0 0 map odom --ros-args -p use_sim_time:=true > /out/tf.log 2>&1 &
    for n in imuPreintegration imageProjection featureExtraction mapOptimization; do
      ros2 run lio_sam lio_sam_$n --ros-args --params-file /out/lio_sam.yaml -p use_sim_time:=true > /out/$n.log 2>&1 &
    done
    python3 /opt/slam/tum_recorder.py /out/raw.tum --odom /lio_sam/mapping/odometry --sim-time &
    ;;
  *) echo "unknown method $M"; exit 2;;
esac
sleep 12  # nodes must be up before the first scan (a late start would make the rebased origin a later scan)
T0=$(cpu)
ros2 bag play /bag -d 5 --clock --rate $R --topics /velodyne_points /imu > /out/play.log 2>&1
sleep 3
T1=$(cpu)
N=$(wc -l < /out/raw.tum)
echo "cpu_s $(( (T1 - T0) / 1000000 )) scans $N" > /out/cpu.txt
case $M in
  fast_lio2) kill -INT $REC; sleep 8; MAP="--ply /out/map_raw.ply /out/map.ply"; SHIFT=0.0057;;  # FAST-LIO stamps a pose at header + time of the last point in cloud order (0.0443 s in KITTI order): GT stamp is header + 0.05
  lio_sam)
    ros2 service call /lio_sam/save_map lio_sam/srv/SaveMap "{resolution: 0.4, destination: /lio/}" > /out/save.log 2>&1 || true
    MAP="--ply /out/home/lio/GlobalMap.pcd /out/map.ply"; SHIFT=0.05;;  # sweep start -> mid-sweep ground-truth stamp
esac
kill $(jobs -p) 2>/dev/null || true
python3 /opt/slam/rebase_tum.py /out/raw.tum /out/traj.tum --anchor /bag/gt.tum --shift $(awk "BEGIN{print ${SHIFT:-0} - $(cat /bag/stamp_offset.txt)}") $MAP
