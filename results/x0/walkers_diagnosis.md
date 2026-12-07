# Why the detection set has almost no pedestrian labels

Evidence (Town02_Opt val, 300 frames, defaults): `CAR 989/3819/592, CYCLIST 439/2718/443, PEDESTRIAN 194/32/11769` (kept/range/points).

- Range is not the cause: only 32 walker candidates were out of range. 194+11769+32 = 11995 = 40 of the 50 walkers per frame, so nearly all walkers sit inside 70 m. Their points-in-box count is below 5.
- The count logic is not the cause. `convert.object_from_actor` places walker boxes exactly as car boxes (actor transform plus the bbox location rotated into the actor frame, z = actor z + bbox z, then minus ego z); `points_in_box` uses the same frame as `lidar_in_base`. Test `test_walker_with_body_points_counts_them` (CARLA fake) shows a walker with 5 body points is kept; the existing z-offset test covers cars. A frame bug would also have cost cyclists.
- The LiDAR is not the cause. 64 channels over -30..+10 deg and 1024 azimuth columns give about 30 points on an unoccluded 0.5 x 1.8 m pedestrian at 20 m and about 6 at 45 m, above the floor of 5 over the whole 8-45 m ring.
- Cause: spawn placement ignores line of sight. `refresh_walkers` picks navmesh points by Euclidean distance only (ring 8-45 m), and the 50 initial walkers are spread over the whole town. In Town02's dense blocks most of that disc is sidewalks behind buildings, walls and parked cars. Walkers there are in range and in the snapshot but have no LiDAR returns. Cars score 26 % and cyclists 16 % kept for the same reason (they drive on the road the ego sees); pedestrians are on the sidewalks behind the blocks (1.6 %).
- Not checked against a live server (no CARLA on this machine): the occlusion share is inferred from the numbers above, not measured. The pod A/B run below measures it.

Fix: `refresh_walkers` casts a ray (`world.cast_ray`, from the LiDAR height to chest height at the point, stopping 1 m short) and (a) only accepts ring candidates with a clear ray, (b) treats an existing walker with a blocked ray like a far walker, so it is respawned onto a visible point. Casts run only when some walker is stale; at most `MAX_RESPAWN` (20) walkers move per refresh. Static parked-car GT and per-class `MIN_POINTS` are unchanged.

Pod A/B (200 frames, Town10HD_Opt, same seed; bar: pedestrian kept >= 5x old, every kept box >= 3 points, which `POINTS_FLOOR` guarantees):

    NEW=$(git rev-parse HEAD); OLD=$(git rev-parse HEAD~1)
    for v in old new; do
      c=$([ $v = old ] && echo $OLD || echo $NEW)
      git worktree add -f /tmp/ab_$v $c >/dev/null
      (cd /tmp/ab_$v && uv run python scripts/gen_detection_dataset.py --towns Town10HD_Opt --frames-per-town 200 \
        --split val --out /tmp/ab_$v/out --seed 0 2>&1 | grep "candidates (kept/range/points)" | sed "s/^/$v: /")
    done
    git worktree remove --force /tmp/ab_old; git worktree remove --force /tmp/ab_new

Compare the `PEDESTRIAN kept/...` numbers of the `old:` and `new:` lines.
