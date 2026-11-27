#include "h723_geometry.h"
#include "h723_response.h"
#include "h723_observation.h"
#include "h723_controller.h"
#include "h723_health.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

int main(void)
{
    float q[6]={.33367157f,-.33366918f,.33367112f,-.33366817f,0,0};
    H723Geometry g; assert(h723_geometry_forward(q,&g)==H723_OK);
    float dq[6]={.2f,-.3f,.4f,-.5f,2.f,-3.f},tv[6]={1,-2,3,-4,5,-6},dv[6],tm[6];
    assert(h723_geometry_velocity(&g,dq,dv)==H723_OK);
    assert(h723_geometry_torque(&g,tv,tm)==H723_OK);
    double pv=0,pm=0;
    for(unsigned i=0;i<6;i++) {pv+=(double)tv[i]*dv[i];pm+=(double)tm[i]*dq[i];}
    assert(fabs(pv-pm)<2e-6*(1+fabs(pv)+fabs(pm)));
    for(unsigned j=0;j<4;j++) {
        float plus[4],minus[4]; memcpy(plus,q,16); memcpy(minus,q,16);
        plus[j]+=.001f;minus[j]-=.001f;
        H723Geometry a,b; assert(h723_geometry_forward(plus,&a)==H723_OK); assert(h723_geometry_forward(minus,&b)==H723_OK);
        for(unsigned i=0;i<4;i++) assert(fabsf((a.virtual_q[i]-b.virtual_q[i])/.002f-g.jacobian[i][j])<.002f);
    }
    float invalid[4]={NAN,0,0,0};assert(h723_geometry_forward(invalid,&g)==H723_NONFINITE);
    H723Response proxy={0}; float zero[6]={0};
    assert(h723_response_compute(&proxy,zero,zero,zero)==H723_INVALID);
    assert(h723_response_prime(&proxy,zero)==H723_OK);
    assert(h723_response_compute(&proxy,zero,zero,zero)==H723_OK);
    assert(proxy.quantized[0]<0.f && proxy.quantized[0]>-.001f);
    H723TaskSpec r={{.1f,-.2f,.3f,-.4f},{.31f,-.32f,.33f,.34f}},w=r;
    float action[6]={2,-2,3,-3,4,-4},targets[6],encoded[6];
    assert(h723_targets_decode(action,&r,targets)==H723_OK);
    assert(targets[4]==100.f); assert(h723_targets_encode(targets,&r,encoded)==H723_OK);
    for(unsigned i=0;i<6;i++) assert(fabsf(action[i]-encoded[i])<1e-6f);
    H723Observations observations; H723SensorFrame sensor={0};float command[3]={0,0,.2f};
    sensor.imu_valid=sensor.encoders_valid=true;sensor.gravity_down[2]=-1.f;
    assert(h723_observations_init(&observations,&r,&w)==H723_OK);
    assert(h723_observations_update(&observations,&sensor,command,NULL)==H723_OK);
    for(unsigned i=1;i<5;i++) assert(memcmp(observations.recovery_history,observations.recovery_history+22*i,22*sizeof(float))==0);
    assert(h723_observations_update(&observations,&sensor,command,targets)==H723_INVALID);
    sensor.frame_id=1;assert(h723_observations_update(&observations,&sensor,command,targets)==H723_OK);
    assert(observations.recovery_history[88+20]==4.f);
    H723Controller controller;H723Estimate ready={0};float weight;
    ready.valid=ready.consistent=ready.ready=true; ready.height_m=.2f;
    h723_controller_init(&controller,H723_SENSOR_AUTO);
    for(unsigned i=0;i<50;i++) {
        assert(h723_controller_act(&controller,i,zero,zero,&r,&w,&weight)==H723_OK);
        assert(h723_controller_commit(&controller,&ready,H723_FAILURE_NONE)==H723_OK);
    }
    assert(controller.phase==H723_TRANSFER);
    for(unsigned i=50;i<75;i++) {
        assert(h723_controller_act(&controller,i,zero,zero,&r,&w,&weight)==H723_OK);
        assert(h723_controller_commit(&controller,&ready,H723_FAILURE_NONE)==H723_OK);
    }
    assert(weight==1.f && controller.phase==H723_WALK_STAND);
    for(unsigned i=75;i<175;i++) {
        assert(h723_controller_act(&controller,i,zero,zero,&r,&w,&weight)==H723_OK);
        assert(h723_controller_commit(&controller,&ready,H723_FAILURE_NONE)==H723_OK);
    }
    assert(controller.phase==H723_WALK);
    h723_controller_init(&controller,H723_SENSOR_AUTO);ready.ready=false;
    for(unsigned i=0;i<400;i++) {
        assert(h723_controller_act(&controller,i,zero,zero,&r,&w,&weight)==H723_OK);
        assert(h723_controller_commit(&controller,&ready,H723_FAILURE_NONE)==H723_OK);
    }
    assert(controller.failure==H723_FAILURE_RECOVERY_TIMEOUT);
    h723_controller_init(&controller,H723_REMOTE_MANUAL);
    assert(h723_controller_request(&controller,H723_MODE_WALK)==H723_OK);
    for(unsigned i=0;i<125;i++) {
        assert(h723_controller_act(&controller,i,zero,zero,&r,&w,&weight)==H723_OK);
        assert(h723_controller_commit(&controller,&ready,H723_FAILURE_NONE)==H723_OK);
    }
    assert(controller.phase==H723_WALK);
    assert(h723_controller_request(&controller,H723_MODE_RECOVERY)==H723_OK);
    assert(controller.phase==H723_RECOVERY && controller.last_frame==124);
    H723HealthConfig hc={0};H723HealthEvidence he;H723NativeMotorFeedback fb[6]={0};H723RcFrame rc={0};
    assert(h723_health_config_validate(&hc)==H723_INVALID);
    hc.verified=true;hc.imu_max_age_us=1000;hc.remote_max_age_us=10000;
    hc.policy_deadline_us=4000;hc.control_lateness_us=100;
    hc.dm_healthy_states=3;hc.dm_enabled_states=2;hc.dm_disabled_states=1;
    for(unsigned i=0;i<6;i++) {
        hc.feedback_max_age_us[i]=2000;fb[i].axis=(H723AxisId)i;fb[i].rx_seq=1;fb[i].rx_us=10000;
        fb[i].fields_valid_mask=H723_FEEDBACK_POSITION|H723_FEEDBACK_VELOCITY|H723_FEEDBACK_DRIVE_STATUS;
    }
    rc.valid=true;rc.rx_seq=1;rc.rx_us=10000;
    assert(h723_health_check(&hc,fb,&rc,10000,true,10000,&he)==H723_OK);
    fb[2].raw_status=9;assert(h723_health_check(&hc,fb,&rc,10000,true,10000,&he)==H723_STALE && he.unhealthy_axes==4);
    fb[2].raw_status=0;fb[0].rx_us=10001;
    assert(h723_health_check(&hc,fb,&rc,10000,true,10000,&he)==H723_STALE && he.stale_axes==1);
    fb[0].rx_us=10000;fb[5].dq_protocol_rad_s=NAN;
    assert(h723_health_check(&hc,fb,&rc,10000,true,10000,&he)==H723_STALE && he.unhealthy_axes==32);
    fb[5].dq_protocol_rad_s=0;hc.policy_deadline_us=5000;
    assert(h723_health_config_validate(&hc)==H723_INVALID);
    puts("numeric production invariants passed");return 0;
}
