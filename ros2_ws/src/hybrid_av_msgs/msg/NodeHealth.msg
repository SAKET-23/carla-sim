std_msgs/Header header      # stamp = sim stamp of the input being processed
string node
float32 period_ms           # since the previous call started; NaN on the first call
float32 compute_ms          # this call, waits excluded
uint32 deadline_misses      # cumulative since the node started
