#include "h723_observation.h"
#include <math.h>
#include <string.h>

static float clip(float x,float bound) { return fmaxf(-bound,fminf(bound,x)); }
static bool spec_valid(const H723TaskSpec *s)
{
    if (!s) return false;
    for (unsigned i=0;i<4;i++) if (!isfinite(s->action_reference[i]) || !isfinite(s->observation_reference[i])) return false;
    return true;
}
H723Result h723_targets_decode(const float a[6],const H723TaskSpec *s,float out[6])
{
    if (!a || !out || !spec_valid(s)) return H723_INVALID;
    float result[6];
    for (unsigned i=0;i<6;i++) {
        if (!isfinite(a[i])) return H723_NONFINITE;
        result[i]=i<4?s->action_reference[i]+.35f*a[i]:25.f*a[i];
        if (!isfinite(result[i])) return H723_NONFINITE;
    }
    memcpy(out,result,sizeof(result)); return H723_OK;
}
H723Result h723_targets_encode(const float targets[6],const H723TaskSpec *s,float out[6])
{
    if (!targets || !out || !spec_valid(s)) return H723_INVALID;
    float result[6];
    for (unsigned i=0;i<6;i++) {
        if (!isfinite(targets[i])) return H723_NONFINITE;
        result[i]=i<4?(targets[i]-s->action_reference[i])/.35f:targets[i]/25.f;
        if (!isfinite(result[i])) return H723_NONFINITE;
    }
    memcpy(out,result,sizeof(result)); return H723_OK;
}
H723Result h723_observations_init(H723Observations *s,const H723TaskSpec *r,const H723TaskSpec *w)
{
    if (!s || !spec_valid(r) || !spec_valid(w)) return H723_INVALID;
    memset(s,0,sizeof(*s)); s->recovery=*r; s->walking=*w; return H723_OK;
}
H723Result h723_observations_update(H723Observations *s,const H723SensorFrame *f,
    const float command[3],const float *previous)
{
    if (!s || !f || !command || !f->imu_valid || !f->encoders_valid) return H723_INVALID;
    if ((s->primed && (s->last_frame==UINT32_MAX || f->frame_id!=s->last_frame+1 || !previous))
        || (!s->primed && previous)) return H723_INVALID;
    float r[22]={0},w[25]={0},pr[6]={0},pw[6]={0};
    if (previous) {
        H723Result status=h723_targets_encode(previous,&s->recovery,pr);
        if (status!=H723_OK) return status;
        status=h723_targets_encode(previous,&s->walking,pw);
        if (status!=H723_OK) return status;
    }
    float norm=0.f;
    for (unsigned i=0;i<3;i++) {
        if (!isfinite(f->gyro[i]) || !isfinite(f->gravity_down[i]) || !isfinite(command[i])) return H723_NONFINITE;
        norm+=f->gravity_down[i]*f->gravity_down[i];
        float gyro=i==0?-f->gyro[1]:i==1?f->gyro[0]:f->gyro[2];
        float gravity=i==0?-f->gravity_down[1]:i==1?f->gravity_down[0]:f->gravity_down[2];
        r[i]=w[i]=clip(gyro*.25f,5.f);
        r[i+3]=w[i+3]=clip(gravity,1.f);
    }
    if (fabsf(norm-1.f)>2e-5f) return H723_INVALID;
    w[6]=clip(command[0]/1.5f,1.f); w[7]=clip(command[1],1.f);
    w[8]=clip((command[2]-.2f)/.04f,1.f);
    for (unsigned i=0;i<4;i++) {
        if (!isfinite(f->virtual_q[i])) return H723_NONFINITE;
        r[6+i]=clip(f->virtual_q[i]-s->recovery.observation_reference[i],1.5f);
        w[9+i]=clip(f->virtual_q[i]-s->walking.observation_reference[i],1.5f);
    }
    for (unsigned i=0;i<6;i++) {
        if (!isfinite(f->virtual_dq[i])) return H723_NONFINITE;
        float policy_velocity=i==5?-f->virtual_dq[i]:f->virtual_dq[i];
        r[10+i]=w[13+i]=clip(policy_velocity*.05f,5.f);
        r[16+i]=pr[i]; w[19+i]=pw[i];
    }
    if (!s->primed) {
        for (unsigned i=0;i<5;i++) {
            memcpy(&s->recovery_history[i*22],r,sizeof(r));
            memcpy(&s->walking_history[i*25],w,sizeof(w));
        }
    } else {
        memmove(s->recovery_history,s->recovery_history+22,88*sizeof(float));
        memmove(s->walking_history,s->walking_history+25,100*sizeof(float));
        memcpy(s->recovery_history+88,r,sizeof(r)); memcpy(s->walking_history+100,w,sizeof(w));
    }
    s->primed=true; s->last_frame=f->frame_id; return H723_OK;
}
