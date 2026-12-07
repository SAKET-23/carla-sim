uint32 id
uint8 cls
geometry_msgs/Point position
float32 yaw
geometry_msgs/Vector3 size
geometry_msgs/Vector3 velocity
float32[4] pos_cov
float32 yaw_rate
float32 accel
float32[3] model_probs  # over [CV, CA, CTRV]
float32[49] cov  # row-major 7x7 over [x, y, z, |v|, yaw, yaw_rate, accel]
float32 score
bool coasting
