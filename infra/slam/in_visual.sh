#!/usr/bin/env bash
# Runs inside carla-sim-slam-visual: in_visual.sh METHOD  (bag at /bag, infra/slam at /opt/slam, results to /out)
# shellcheck disable=SC1091,SC2046,SC2086  # ROS setup files exist only in the image; flag lists ($MAP, $PLAY, ...) are split on purpose
set -euo pipefail
set +u  # ROS setup scripts read unset variables
source /opt/ros/humble/setup.bash
set -u
export HOME=/out/home; mkdir -p $HOME  # rtabmap keeps its database in ~/.ros/rtabmap.db
M=$1; R=${RATE:-1.0}; C=/opt/slam/conf
cpu() { awk '/usage_usec/{print $2}' /sys/fs/cgroup/cpu.stat; }
case $M in
  slam_toolbox)
    python3 /opt/slam/cloud_to_scan.py -1.0 0.5 > /out/scan.log 2>&1 &
    ros2 run slam_toolbox sync_slam_toolbox_node --ros-args --params-file $C/slam_toolbox.yaml > /out/slam.log 2>&1 &
    python3 /opt/slam/tum_recorder.py /out/raw.tum --tf map velodyne --on /scan --on-type scan --sim-time &
    REBASE="--keep-origin"  # map = odom = first-scan frame (the bag's dead reckoning starts at scan 0)
    ;;
  rtabmap_stereo)
    ros2 launch /opt/slam/conf/rtabmap_stereo.launch.py > /out/rtabmap.log 2>&1 &
    python3 /opt/slam/tum_recorder.py /out/raw.tum --tf map cam0 --on /left/camera_info --on-type info --sim-time &
    python3 /opt/slam/tum_recorder.py /out/raw_vo.tum --tf odom cam0 --on /left/camera_info --on-type info --sim-time &
    PLAY="/left/image_raw /right/image_raw /left/camera_info /right/camera_info"; EXPORT=""; MAXR=40; REBASE="--calib /bag/calib.txt"; SHIFT=0  # stereo stamps are already the ground-truth stamps
    ;;
  rtabmap_lidar)
    ros2 launch rtabmap_examples lidar3d.launch.py use_sim_time:=true frame_id:=velodyne lidar_topic:=/velodyne_points deskewing:=false \
      voxel_size:=0.5 expected_update_rate:=15.0 > /out/rtabmap.log 2>&1 &
    python3 /opt/slam/tum_recorder.py /out/raw.tum --tf new_map velodyne --on /velodyne_points --sim-time &
    python3 /opt/slam/tum_recorder.py /out/raw_vo.tum --tf icp_odom velodyne --on /velodyne_points --sim-time &
    PLAY="/velodyne_points"; EXPORT=--scan  # the db holds LiDAR scans, no depth or stereo cloud
    ;;
  *) echo "unknown method $M"; exit 2;;
esac
sleep 12  # nodes must be up before the first scan (a late start would make the rebased origin a later scan)
T0=$(cpu)
ros2 bag play /bag -d 5 --clock --rate $R --topics ${PLAY:-/velodyne_points /tf} > /out/play.log 2>&1
sleep 3
T1=$(cpu)
N=$(wc -l < /out/raw.tum)
echo "cpu_s $(( (T1 - T0) / 1000000 )) scans $N" > /out/cpu.txt
case $M in rtabmap_*) sleep 5; kill -INT $(pgrep -f "launch.py|rtabmap_slam/rtabmap") 2>/dev/null; sleep 8; cd /out && rtabmap-export --cloud $EXPORT --voxel 0.25 --max_range ${MAXR:-0} --output map --output_dir /out $HOME/.ros/rtabmap.db > export.log 2>&1 || true;; esac
case $M in slam_toolbox) ros2 service call /slam_toolbox/save_map slam_toolbox/srv/SaveMap "{name: {data: /out/map}}" > /out/save.log 2>&1 || true;; esac
kill $(jobs -p) 2>/dev/null || true
PLY=""; [ -f /out/map_cloud.ply ] && PLY="--ply /out/map_cloud.ply /out/map.ply"
python3 /opt/slam/rebase_tum.py /out/raw.tum /out/traj.tum --anchor /bag/gt.tum --shift $(awk "BEGIN{print ${SHIFT:-0.05} - $(cat /bag/stamp_offset.txt)}") ${REBASE:-} $PLY
[ -f /out/raw_vo.tum ] && python3 /opt/slam/rebase_tum.py /out/raw_vo.tum /out/traj_vo.tum --anchor /bag/gt.tum --shift $(awk "BEGIN{print ${SHIFT:-0.05} - $(cat /bag/stamp_offset.txt)}") ${REBASE:-} || true
