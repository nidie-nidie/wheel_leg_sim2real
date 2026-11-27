#include "h723_geometry.h"
#include "h723_response.h"
#include "h723_observation.h"
#include "h723_estimator.h"
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

API int numeric_geometry(const float q[4],float out[20])
{
    H723Geometry g; H723Result r=h723_geometry_forward(q,&g);
    if(r!=H723_OK) return r;
    memcpy(out,g.virtual_q,4*sizeof(float)); memcpy(out+4,g.jacobian,16*sizeof(float)); return H723_OK;
}
API size_t numeric_response_size(void) { return sizeof(H723Response); }
API int numeric_prime(void *s,const float q[6]) { return h723_response_prime(s,q); }
API int numeric_response(void *s,const float target[6],const float q[6],const float dq[6],float out[18])
{
    H723Response *response=s; H723Result r=h723_response_compute(response,target,q,dq);
    if(r!=H723_OK) return r;
    memcpy(out,response->quantized,6*sizeof(float)); memcpy(out+6,response->delayed,6*sizeof(float));
    memcpy(out+12,response->effort,6*sizeof(float)); return H723_OK;
}
API int numeric_estimate(const uint8_t *blob,size_t bytes,const float q[6],const float dq[6],
    const float gravity[3],const float gyro[3],float out[10])
{
    H723SensorGeometry g; H723Result r=h723_estimator_load(&g,blob,bytes);
    if(r!=H723_OK) return r;
    H723SensorFrame s={0}; H723Estimate estimate;
    memcpy(s.virtual_q,q,4*sizeof(float)); memcpy(s.motor_q,q,6*sizeof(float));
    memcpy(s.virtual_dq,dq,6*sizeof(float)); memcpy(s.gravity_down,gravity,3*sizeof(float));
    memcpy(s.gyro,gyro,3*sizeof(float)); s.imu_valid=true; s.encoders_valid=true;
    r=h723_estimate(&g,&s,&estimate); if(r!=H723_OK) return r;
    out[0]=estimate.height_m; out[1]=estimate.tilt_rad; out[2]=estimate.speed_m_s;
    out[3]=estimate.angular_speed_rad_s; out[4]=estimate.height_difference_m;
    out[5]=estimate.nonwheel_clearance_m; out[6]=estimate.velocity_disagreement_m_s;
    out[7]=estimate.valid; out[8]=estimate.consistent; out[9]=estimate.ready;
    return H723_OK;
}
API size_t numeric_observation_size(void) { return sizeof(H723Observations); }
API int numeric_observation_init(void *state,const float refs[16])
{
    H723TaskSpec r,w;
    memcpy(r.action_reference,refs,16); memcpy(r.observation_reference,refs+4,16);
    memcpy(w.action_reference,refs+8,16); memcpy(w.observation_reference,refs+12,16);
    return h723_observations_init(state,&r,&w);
}
API int numeric_observation(void *state,uint32_t frame,const float q[4],const float dq[6],
    const float gyro[3],const float gravity[3],const float command[3],const float *previous,float out[235])
{
    H723SensorFrame s={0}; H723Observations *observations=state;
    s.frame_id=frame; s.encoders_valid=true; s.imu_valid=true;
    memcpy(s.virtual_q,q,16); memcpy(s.virtual_dq,dq,24); memcpy(s.gyro,gyro,12); memcpy(s.gravity_down,gravity,12);
    H723Result r=h723_observations_update(observations,&s,command,previous);
    if(r!=H723_OK) return r;
    memcpy(out,observations->recovery_history,110*sizeof(float));
    memcpy(out+110,observations->walking_history,125*sizeof(float)); return H723_OK;
}
