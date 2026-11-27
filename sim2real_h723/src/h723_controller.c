#include "h723_controller.h"
#include <math.h>
#include <string.h>

void h723_controller_init(H723Controller *s,H723SwitchMode mode)
{
    if (!s) return;
    memset(s,0,sizeof(*s)); s->mode=mode; s->phase=H723_RECOVERY;
}
H723Result h723_controller_command(const H723Controller *s,const H723RemoteRequests *rc,float out[3])
{
    if (!s || !rc || !out) return H723_INVALID;
    out[0]=0.f; out[1]=0.f; out[2]=.2f;
    if (s->phase==H723_FAILED || !rc->rc_valid) return H723_STALE;
    if (s->phase==H723_WALK) {
        if (!isfinite(rc->command_vx_m_s) || !isfinite(rc->command_yaw_rad_s)) return H723_NONFINITE;
        out[0]=rc->command_vx_m_s; out[1]=rc->command_yaw_rad_s;
    }
    return H723_OK;
}
static void phase_change(H723Controller *s,H723Phase phase,bool preserve_bad)
{
    s->phase=phase; s->phase_steps=0; s->hold_steps=0;
    if (!preserve_bad) s->bad_steps=0;
}
H723Result h723_controller_request(H723Controller *s,H723ModeRequest request)
{
    if (!s || s->pending || s->phase==H723_FAILED) return H723_INVALID;
    if (request==H723_MODE_NONE || s->mode==H723_SENSOR_AUTO) return H723_OK;
    if (s->mode!=H723_REMOTE_MANUAL) return H723_INVALID;
    if (request==H723_MODE_RECOVERY) { phase_change(s,H723_RECOVERY,false); s->manual_transfer=false; }
    else if (request==H723_MODE_WALK && s->phase==H723_RECOVERY) {
        phase_change(s,H723_TRANSFER,false); s->manual_transfer=true;
    } else if (request!=H723_MODE_WALK) return H723_INVALID;
    return H723_OK;
}
H723Result h723_controller_act(H723Controller *s,uint32_t frame,
    const float ra[6],const float wa[6],const H723TaskSpec *r,const H723TaskSpec *w,float *weight)
{
    if (!s || !weight || s->pending || s->phase==H723_FAILED ||
        (s->has_frame && (s->last_frame==UINT32_MAX || frame!=s->last_frame+1))) return H723_INVALID;
    float rt[6],wt[6],target[6];
    H723Result status=h723_targets_decode(ra,r,rt);
    if (status!=H723_OK) return status;
    status=h723_targets_decode(wa,w,wt);
    if (status!=H723_OK) return status;
    float alpha=s->phase==H723_RECOVERY?0.f:s->phase==H723_TRANSFER?(float)(s->phase_steps+1)/25.f:1.f;
    for (unsigned i=0;i<6;i++) {
        target[i]=alpha==0.f?rt[i]:alpha==1.f?wt[i]:rt[i]*(1.f-alpha)+wt[i]*alpha;
        if (!isfinite(target[i])) return H723_NONFINITE;
    }
    memcpy(s->blended_targets,target,sizeof(target));
    *weight=alpha; s->last_frame=frame; s->pending=true; s->has_frame=true; return H723_OK;
}
H723Result h723_controller_commit(H723Controller *s,const H723Estimate *e,H723Failure failure)
{
    if (!s || !e || !s->pending) return H723_INVALID;
    s->pending=false;
    if (failure==H723_FAILURE_NONE && (!e->valid || !isfinite(e->height_m) || !isfinite(e->tilt_rad))) failure=H723_FAILURE_SENSOR;
    if (s->phase_steps==UINT32_MAX) failure=H723_FAILURE_HEALTH;
    if (failure!=H723_FAILURE_NONE) { s->phase=H723_FAILED; s->failure=failure; return H723_OK; }
    s->phase_steps++;
    switch (s->phase) {
    case H723_RECOVERY:
        s->hold_steps=e->ready?s->hold_steps+1:0;
        if (s->phase_steps>=400) failure=H723_FAILURE_RECOVERY_TIMEOUT;
        else if (s->mode==H723_SENSOR_AUTO && s->hold_steps>=50) phase_change(s,H723_TRANSFER,false);
        break;
    case H723_TRANSFER:
    case H723_WALK_STAND: {
        bool bad=e->height_m<.12f || e->height_m>.32f || e->tilt_rad>.3490658503988659f;
        s->bad_steps=bad?s->bad_steps+1:0;
        if (s->bad_steps>=10) failure=H723_FAILURE_HANDOFF;
        else if (s->phase==H723_TRANSFER && s->phase_steps>=25) phase_change(s,H723_WALK_STAND,true);
        else if (s->phase==H723_WALK_STAND) {
            s->hold_steps=e->ready?s->hold_steps+1:0;
            if ((s->mode==H723_REMOTE_MANUAL && s->phase_steps>=100) ||
                (s->mode==H723_SENSOR_AUTO && s->hold_steps>=100)) phase_change(s,H723_WALK,false);
            else if (s->phase_steps>=250) failure=H723_FAILURE_STAND_TIMEOUT;
        }
        break;
    }
    case H723_WALK:
        s->bad_steps=(e->height_m<.1f || e->tilt_rad>.7853981633974483f)?s->bad_steps+1:0;
        if (s->bad_steps>=10) failure=H723_FAILURE_WALK_FALL;
        break;
    default: return H723_INVALID;
    }
    if (failure!=H723_FAILURE_NONE) { s->phase=H723_FAILED; s->failure=failure; }
    return H723_OK;
}
