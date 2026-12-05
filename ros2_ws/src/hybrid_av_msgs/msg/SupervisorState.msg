std_msgs/Header header
string mode           # l3 or l4
string state          # NOMINAL DEGRADED TOR MANUAL MRM MRM_IMMEDIATE STOPPED
string cause          # every active cause, sorted, comma-separated
float32 tor_remaining # s
string mrm_variant    # "", pull_over, in_lane_stop
float32 speed_scale
float32 headway_scale
