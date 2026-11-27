#ifndef H723_CONTROLLER_H
#define H723_CONTROLLER_H
#include "h723_observation.h"
typedef enum {
    H723_RECOVERY=0,H723_TRANSFER,H723_WALK_STAND,H723_WALK,H723_FAILED
} H723Phase;
typedef enum {
    H723_FAILURE_NONE=0,H723_FAILURE_RECOVERY_TIMEOUT,H723_FAILURE_HANDOFF,
    H723_FAILURE_STAND_TIMEOUT,H723_FAILURE_WALK_FALL,H723_FAILURE_SENSOR,H723_FAILURE_HEALTH
} H723Failure;
typedef struct {
    float height_m, tilt_rad, speed_m_s, angular_speed_rad_s;
    float height_difference_m, nonwheel_clearance_m, velocity_disagreement_m_s;
    bool valid, consistent, support_assumed, ready;
} H723Estimate;
typedef struct {
    H723SwitchMode mode;
    H723Phase phase;
    H723Failure failure;
    uint32_t phase_steps,hold_steps,bad_steps,last_frame;
    bool pending,has_frame,manual_transfer;
    float blended_targets[6];
} H723Controller;
void h723_controller_init(H723Controller *controller,H723SwitchMode mode);
H723Result h723_controller_command(const H723Controller *controller,
    const H723RemoteRequests *requests,float out[3]);
H723Result h723_controller_request(H723Controller *controller,H723ModeRequest request);
H723Result h723_controller_act(H723Controller *controller,uint32_t frame_id,
    const float recovery_action[6],const float walking_action[6],
    const H723TaskSpec *recovery,const H723TaskSpec *walking,float *walking_weight);
H723Result h723_controller_commit(H723Controller *controller,
    const H723Estimate *estimate,H723Failure external_failure);
#endif
