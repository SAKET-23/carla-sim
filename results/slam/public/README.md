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
