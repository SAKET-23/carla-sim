# Public-dataset SLAM results (X4 A5, SL-E02 / SL-E03)

Tests the technique, not our rig. Mac host (Apple silicon), project venv, `slam` extra: `kiss-icp==1.3.0`, `kiss-slam==0.0.2`, `map-closures==2.0.2`
(2.2.0 needs numpy>=2.1, the project pins numpy<2; kiss-slam accepts >=2.0.2). Default configs, deskew off (these bags carry no per-point time; the 1.3 default deskew=True gives NaN poses on zero time).
Command: `python scripts/slam_benchmark.py --method {kiss_icp,kiss_slam} --bag BAG --gt GT.tum --out results/slam/public/<seq>_<method>`; each dir holds `metrics.json`, `traj.tum`, `log.txt`, `diagnose_anchor.json` (KISS-ICP) or `extra.json` (KISS-SLAM closures).
Ground truth is in the first-scan LiDAR frame (KITTI: `kitti_to_bag.py` Tr-converted poses; Spires: `gt-tum.txt` base pose x T_base_lidar, rebased to the first scan with a matching GT stamp). ATE unaligned is in that start frame; RPE is over 100 m segments (KITTI's own metric uses 100-800 m, so it is not identical).

| Dataset | Seq | Method | ATE unal. m | ATE SE(3)-al. m | RPE % /100 m | RPE deg/100 m | drift %/km | ms/scan | Outcome |
|---|---|---|---|---|---|---|---|---|---|
| KITTI | 00 | KISS-ICP | 13.07 | 4.08 | 0.90 | 0.67 | 2.77 | 10.3 | ok |
| KITTI | 00 | KISS-SLAM | 10.84 | 1.69 | 0.92 | 0.66 | 0.82 | 13.2 | PASSED: 7 closures, 0 false; loop-closed ATE < odometry ATE |
| KITTI | 05 | KISS-ICP | 5.09 | 1.77 | 0.68 | 0.55 | 6.13 | 10.7 | ok |
| KITTI | 05 | KISS-SLAM | 3.36 | 1.24 | 0.84 | 0.75 | 3.86 | 14.9 | PASSED: 5 closures, 0 false; loop-closed ATE < odometry ATE |
| KITTI | 07 | KISS-ICP | 0.80 | 0.35 | 0.62 | 0.47 | 0.68 | 14.0 | ok |
| Spires | keble-college-03 | KISS-ICP | 47.38 | 11.77 | 32.4 | 42.2 | 157.6 | 61.4 | FAILED: odometry diverges from scan ~1000 |
| Spires | keble-college-03 | KISS-SLAM | 47.38 | 11.77 | 32.4 | 42.2 | 157.6 | 31.4 | FAILED: 0 closures, same trajectory as KISS-ICP |
| Spires | blenheim-palace-05 | KISS-ICP | 2.11 | 1.51 | 2.02 | 2.10 | 13.5 | 23.1 | ok (poor) |
| Spires | blenheim-palace-05 | KISS-SLAM | 6.27 | 4.58 | 3.04 | 3.99 | 40.3 | 19.0 | FAILED: 0 closures, so no gain; worse than KISS-ICP |

- **Paper check (SL-E02).** KISS-ICP paper (arXiv 2209.15397, Table II, KITTI sequences 00-10): 0.50 % average relative translation error, motion compensation disabled for KISS-ICP (Sec. IV-B). Our 100 m RPE on 00/05/07 is 0.62 to 0.90 %: same order of magnitude, as the plan requires; not the same metric (100 m here, 100-800 m in KITTI) and per-sequence paper values are not in the paper.
- **Real time.** All runs are below the 100 ms sweep period (10 to 61 ms/scan).
- **False loops.** Closures are between local maps (100 m each). A closure is false when the two maps never come within 3 m in ground truth (min distance over their ground-truth samples; `extra.json`). KITTI 00/05: 12 closures, min GT distances 0.01 to 0.33 m, 0 false.
- **Spires loops.** Not listed by the dataset. From the ground truth: keble-college-03 starts and ends 0.4 m apart, blenheim-palace-05 4.3 m apart; both revisit places after >60 s. Neither run found a closure: keble-03 because KISS-ICP odometry diverged (handheld, no deskew; the Spires PCDs carry a per-point `timestamp` that the XYZI bag drops, so deskew was not tried), blenheim-05 for an unexplained reason (4 local maps only). SL-E03 on Spires is therefore FAILED, not a pass. KISS-SLAM on keble-03 reproducing KISS-ICP exactly was not investigated.
- **A1 tool check.** `scripts/diagnose_anchor.py --npz-est/--npz-gt --dt 0.1` ran on every KISS-ICP run (`diagnose_anchor.json`; class yaw on 05/07, pos on 00, none on Spires). A check that the tool runs, not a CARLA diagnosis.
- **Scan Context comparison skipped (SL-Q3).** The `gisbi-kim/scancontext` repository declares no licence (GitHub licence API 404, no LICENSE file), so it is not usable here.
- **Not verified.** The Newer College reader (`convert_dataset.py ncd`): the download is behind a request form asking for contact details, not fetched.
- Data: KITTI odometry velodyne fetched by HTTP range requests from the official zip (sequences 00, 05, 07 only: 8.8 + 5.5 + 2.1 GB); Spires keble-college-03 and blenheim-palace-05 from the HuggingFace dataset (2.0 + 1.9 GB zips). Raw data and bags were deleted after each run.

## X4 A6 to A8: slam_toolbox, FAST-LIO2, LIO-SAM, RTAB-Map in Docker (KITTI odometry seq 07, first 280 frames)

Mac, Docker Desktop (Apple silicon, 12 CPU, 8 GB), images `carla-sim-slam-visual` and `carla-sim-slam-lio`, both built `linux/arm64` from `infra/slam/Dockerfile.{visual,lio}`; each program is external (GPL or BSD code never imported by our package).
Data: 280 of the 1101 frames (28.9 s, 185 m; the first 280 only because the network to the KITTI bucket gave about 100 KB/s): odometry velodyne, gray image_0/image_1, and raw drive 2011_09_30_drive_0027 (the same route) OXTS at 100 Hz as the IMU, rotated into the LiDAR axes with the raw calibration. Built into one ROS 2 bag by `infra/slam/make_kitti07_bag.py`; run with `python scripts/slam_benchmark.py --method M --bag BAG --gt kitti07.tum --out results/slam/public/kitti07_M` (`infra/slam/run_M.sh` starts the container).
Same scoring as above (unaligned and SE(3)-aligned ATE, RPE over 100 m). Every estimate is expressed in the first-scan LiDAR frame; a program that misses the first scans (FAST-LIO2 starts at scan 4, RTAB-Map LiDAR at 13, RTAB-Map stereo at 6, LIO-SAM at 10) starts at the ground-truth pose of its first stamp, so the unaligned ATE of those rows does not include the lost start; slam_toolbox (first pose at scan 5) starts from its own dead-reckoned odom, which is the first-scan frame. ms/scan is the CPU time of the whole container (bag player and recorder included) divided by the scans that got a pose, replay at real time.

| Method | Input | Poses of 280 | ATE unal. m | ATE SE(3)-al. m | RPE % /100 m | RPE deg/100 m | ms/scan (CPU) | Outcome |
|---|---|---|---|---|---|---|---|---|
| KISS-ICP (reference, host) | LiDAR | 280 | 0.41 | 0.15 | 0.71 | 0.58 | not timed (10 to 14 on the full sequence) | ok |
| slam_toolbox | 2D slice of the LiDAR (z -1.0 to 0.5 m from the sensor) + OXTS dead reckoning as odom | 275 | 0.43 | 0.14 | 1.31 | 1.44 | 80 | PASSED: runs real time; 2D occupancy map |
| FAST-LIO2 | LiDAR + 100 Hz IMU | 265 | 1.10 | 0.50 | 1.74 | 0.73 | 49 | PASSED: runs real time; worse than KISS-ICP here (cause not found) |
| LIO-SAM | LiDAR + 100 Hz IMU with 9-axis attitude | 122 | 41.6 | 25.7 | 46.0 | 2.63 | 344 | FAILED: tracking lost at 6 s, the estimate stops advancing while the car accelerates; cause not found |
| RTAB-Map LiDAR (icp_odometry + rtabmap) | LiDAR | 252 | 0.91 | 0.15 | 0.93 | 0.83 | 135 | PASSED: 90 % of scans got a pose at 1x, 135 ms CPU per scan over several cores; odometry alone 0.89 / 0.15 / 0.92 |
| RTAB-Map stereo (stereo_odometry + rtabmap) | gray stereo pair | 273 | 0.94 | 0.17 | 0.72 | 0.59 | 62 | PASSED: runs real time; odometry alone 0.97 / 0.17 / 0.72 |
| ORB-SLAM3 stereo | gray stereo pair | none | | | | | | NOT RUN: needs a Pangolin build and source patches; out of time |

- **Builds on arm64.** `ros-humble-slam-toolbox`, `ros-humble-rtabmap-ros` (apt, arm64 packages exist), FAST_LIO_ROS2 (commit 2fffc57, colcon, no SIMD flag problem; a message-only stand-in for `livox_ros_driver2` because it includes the Livox header even for Velodyne input), LIO-SAM ros2 branch (commit 237878d) with `ros-humble-gtsam` 4.2.0 (the plan assumed 4.1; it builds and runs). LIO-SAM's `mapOptimization` needs `MAKEFLAGS=-j1` to fit 8 GB. No amd64 pod needed for these four.
- **Timing conventions that decided results.** A sweep is recorded 20 ms after it ends (LIO-SAM drops a scan whose IMU does not cover the whole sweep: with the cloud recorded at its end about half the scans were lost). Cloud header = sweep start (ground-truth stamp minus 0.05 s), per-point `time` from azimuth measured from behind the car (KITTI sweeps start there; the rotation direction is assumed), `ring` from the HDL-64E angle table. The KITTI odometry clouds are already motion-compensated, so IMU deskew in FAST-LIO2 and LIO-SAM compensates twice; not measured.
- **Per program time units** (read from source, `infra/slam/make_lio_config.py`): FAST_LIO_ROS2 `timestamp_unit: 0` (seconds), LIO-SAM velodyne `time` float seconds from scan start.
- **FAST-LIO2 pose stamps** are header + time of the last point in cloud order (0.0443 s on KITTI), which the run script maps back to the ground-truth stamp.
- **slam_toolbox odom** is the dead reckoning of OXTS forward speed and yaw rate (the wheel-odometry stand-in), not a LiDAR odometry; `pointcloud_to_laserscan` was dropped because it publishes best-effort only and slam_toolbox never received the scans, so `infra/slam/cloud_to_scan.py` makes the slice.
- **LIO-SAM** things tried: scan-end record time (122 to 182 poses), HDL-64E ring table instead of a uniform ring (no change), replay at 0.2x and 0.3x (not better: not a compute limit). Runs vary (ATE aligned 5.7 to 25.7 m over repeated runs).
- **Not done.** One short subsequence on one route; no loop in these 29 s, so no loop closure was exercised (RTAB-Map and slam_toolbox loop closing on). GenZ-LIO/GenZ-ICP, RTAB-Map RGB-D and the Newer College set were not part of this pass. IMU is the OXTS INS output (100 Hz, filtered), not a raw MEMS part.
- Data fetched: 0.72 GB (velodyne 0.58 GB, gray stereo 0.16 GB, OXTS and calibration 0.02 GB) by HTTP range requests with `infra/slam/fetch_kitti07.py`. Evidence (trajectories, maps, cards): `runs/evidence/x4_slam/<method>_kitti07/`.
