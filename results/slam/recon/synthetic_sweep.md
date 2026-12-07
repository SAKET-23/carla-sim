# X4 A17 TSDF on the synthetic street (numpy TSDF, no Open3D, no vdbfusion on the Mac)

Scene: ground, two walls (y = +-6 m), facade at x = 40 m, 4 m high; 10 camera frames 2 m apart, 320x240, f = 200 px,
`depth_max` 30 m, `sdf_trunc` = 3 x voxel. Error = vertex distance to the analytic planes. Script: `scripts/reconstruct.py`.

| depth | voxel (m) | vertices | mean err (m) | p95 err (m) | within 0.1 m | build (s) | fps |
|---|---|---|---|---|---|---|---|
| camera | 0.20 | 19786 | 0.0087 | 0.0215 | 99.9 % | 0.14 | 73 |
| camera | 0.10 | 71922 | 0.0062 | 0.0166 | 100 % | 0.80 | 12.5 |
| camera | 0.05 | 283335 | 0.0093 | 0.0382 | 100 % | 5.4 | 1.8 |
| stereo (SGBM, B = 0.5 m) | 0.10 | 110238 | 0.883 | 4.12 | 37 % | 1.4 | 7.2 |

M3-E3 knee: 0.10 m (accuracy flat from 0.2 to 0.05; 0.05 costs 7x the time for no gain on this scene). Chosen: voxel 0.1, `sdf_trunc` 0.3.
M3-E2 (about 5 fps at voxel 0.05): numpy path 1.8 fps, bar missed; it is an Open3D bar and Open3D is not installed, so it stays open for the pod image.
Stereo: synthetic plane at 10 m is within 5 % (unit test); on the full street the far walls (disparity under 5 px) and the texture seams dominate the error.
M3-E1 (KITTI 00, vdbfusion): pod-deferred (Linux x86-64 wheels only).
