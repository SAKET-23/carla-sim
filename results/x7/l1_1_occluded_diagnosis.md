# L1-1 occluded_pedestrian: diagnosis (LiteSim, shipped policy, route planner, supervisor + AEB, flag off)

Reproduced with `scripts/run_x7_matrix.py --only occluded_pedestrian --seeds <s> 1 --policy results/litesim/phase3/actor_final.pt`:
50005 and 50026 at-fault (50012 is the one unavoidable collision, not in scope). Trace rows at the first tick the pedestrian
is in line of sight (`sim/litesim/occlusion.first_visible_t`), a_dec = `aeb_decel(1.0)` = 5.0 m/s2 (the plant delivered 4.5):

| seed | first visible t | ego v | ego x | distance to crossing (CG) | v^2/(2*5.0) | + 0.2 s delay | at 4.5 m/s2 + 0.2 s | collision |
|---|---|---|---|---|---|---|---|---|
| 50005 | 6.2 s | 13.77 m/s | 82.0 | 18.0 m | 19.0 m | 21.7 m | 23.8 m | t 7.10 s, 10.5 m/s |
| 50026 | 6.3 s | 13.74 m/s | 78.6 | 21.4 m | 18.9 m | 21.6 m | 23.7 m | t 7.45 s, 9.4 m/s |

The crossing distance is measured to the CG; the nose is 1.2 m (a) closer to the crossing, so the true gap is about 1.2 m shorter still.
Cause confirmed: the car cruises at about 13.8 m/s (limit 13.89) past two parked cars, the pedestrian appears when the remaining
distance is at or below the stopping distance (50005 even at the ideal 5 m/s2 with no delay; 50026 once the 0.2 s oracle delay is
counted), and AEB brakes only for what it detects. Braking was already at 0.85 of full from the first visible tick in both.
The parked cars themselves are visible in `obs.objects` long before, so the hazard is observable without the pedestrian's position.
