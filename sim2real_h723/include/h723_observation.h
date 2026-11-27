#ifndef H723_OBSERVATION_H
#define H723_OBSERVATION_H
#include "h723_types.h"
typedef struct {
    float action_reference[4];
    float observation_reference[4];
} H723TaskSpec;
typedef struct {
    uint64_t sampled_us, imu_us;
    uint32_t frame_id;
    /* 机构native坐标；Actor右轮符号只在观测层转换。 */
    float motor_q[6], motor_dq[6];
    float virtual_q[4], virtual_dq[6];
    /* IMU已校准到MJCF几何base坐标，观测层转换到Actor control坐标。 */
    float gravity_down[3], gyro[3];
    bool imu_valid, encoders_valid;
} H723SensorFrame;
typedef struct {
    H723TaskSpec recovery, walking;
    float recovery_history[110], walking_history[125];
    uint32_t last_frame;
    bool primed;
} H723Observations;
H723Result h723_observations_init(H723Observations *state,
    const H723TaskSpec *recovery,const H723TaskSpec *walking);
H723Result h723_observations_update(H723Observations *state,
    const H723SensorFrame *sensor,const float command[3],const float *previous_blended_targets);
H723Result h723_targets_decode(const float action[6],const H723TaskSpec *spec,float out[6]);
H723Result h723_targets_encode(const float targets[6],const H723TaskSpec *spec,float out[6]);
#endif
