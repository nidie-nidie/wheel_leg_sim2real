#ifndef H723_HEALTH_H
#define H723_HEALTH_H
#include "h723_types.h"

typedef struct {
    uint32_t feedback_max_age_us[6];
    uint32_t imu_max_age_us, remote_max_age_us;
    uint32_t policy_deadline_us, control_lateness_us;
    uint16_t dm_healthy_states, dm_enabled_states, dm_disabled_states;
    bool verified;
} H723HealthConfig;

typedef struct {
    uint32_t stale_axes, unhealthy_axes;
    bool imu_stale, remote_stale;
} H723HealthEvidence;

H723Result h723_health_config_validate(const H723HealthConfig *);
H723Result h723_health_check(const H723HealthConfig *,
    const H723NativeMotorFeedback feedback[6], const H723RcFrame *,
    uint64_t imu_us, bool imu_valid, uint64_t now_us, H723HealthEvidence *);
#endif
