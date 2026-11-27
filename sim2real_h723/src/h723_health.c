#include "h723_health.h"
#include <math.h>
#include <string.h>

static bool fresh(uint64_t sample,uint64_t now,uint32_t maximum)
{ return sample<=now && now-sample<=maximum; }

H723Result h723_health_config_validate(const H723HealthConfig *c)
{
    if(!c || !c->verified || !c->imu_max_age_us || !c->remote_max_age_us ||
        !c->policy_deadline_us || c->policy_deadline_us>=5000 || !c->control_lateness_us ||
        !c->dm_healthy_states || !c->dm_enabled_states || !c->dm_disabled_states ||
        (c->dm_enabled_states&c->dm_disabled_states) ||
        ((c->dm_enabled_states|c->dm_disabled_states)&(uint16_t)~c->dm_healthy_states)) return H723_INVALID;
    for(unsigned i=0;i<6;i++) if(!c->feedback_max_age_us[i]) return H723_INVALID;
    return H723_OK;
}

H723Result h723_health_check(const H723HealthConfig *c,const H723NativeMotorFeedback f[6],
    const H723RcFrame *rc,uint64_t imu_us,bool imu_valid,uint64_t now,H723HealthEvidence *out)
{
    if(h723_health_config_validate(c)!=H723_OK || !f || !rc || !out) return H723_INVALID;
    H723HealthEvidence e={0};
    for(unsigned i=0;i<6;i++) {
        const uint32_t required=H723_FEEDBACK_POSITION|H723_FEEDBACK_VELOCITY;
        if(f[i].axis!=(H723AxisId)i || !f[i].rx_seq ||
            (f[i].fields_valid_mask&required)!=required || !fresh(f[i].rx_us,now,c->feedback_max_age_us[i]))
            e.stale_axes|=1u<<i;
        if(!isfinite(f[i].q_protocol_rad) || !isfinite(f[i].dq_protocol_rad_s)) e.unhealthy_axes|=1u<<i;
        if(i<4 && (!(f[i].fields_valid_mask&H723_FEEDBACK_DRIVE_STATUS) || f[i].raw_status>15 ||
            !(c->dm_healthy_states&(1u<<f[i].raw_status)))) e.unhealthy_axes|=1u<<i;
    }
    e.imu_stale=!imu_valid || !fresh(imu_us,now,c->imu_max_age_us);
    e.remote_stale=!rc->valid || !rc->rx_seq || !fresh(rc->rx_us,now,c->remote_max_age_us);
    *out=e;
    return e.stale_axes || e.unhealthy_axes || e.imu_stale || e.remote_stale?H723_STALE:H723_OK;
}
