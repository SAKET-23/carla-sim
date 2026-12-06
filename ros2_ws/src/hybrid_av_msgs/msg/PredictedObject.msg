uint32 track_id
uint8 cls
geometry_msgs/Vector3 size
float32[] prob      # one per hypothesis, sums to 1
# Hypothesis-major flattening, 31 samples per hypothesis at 0.1 s spacing: index h * 31 + k.
float32[] x
float32[] y
float32[] psi
float32[] radius    # position uncertainty inflation, m (along-heading semi-axis; across-axis is not published)
