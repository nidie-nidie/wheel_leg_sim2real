#include "h723_response.h"
#include <math.h>
#include <string.h>

const char h723_pace_source_sha256[65] =
    "eed84e538375a41239246503868b5398eb138e020079ce5c2a829d01a284e8b4";
static const float gain[4]={1.017995009161065f,.9987515917691222f,1.0066396625974245f,1.0138539675303853f};
static const float bias[4]={-.02275409576396784f,-.023366485771600366f,-.024574808599295533f,-.02585993537498328f};
static const float wheel_a[2]={.8749402012951399f,.913371759114129f};
static const float wheel_b[2]={.03283024080821449f,.013287272260212037f};
static const float wheel_c[2]={.0007748690013614736f,-.0004835026261808751f};
static const unsigned delay_steps[6]={2,2,2,2,0,1};
static const float alpha[6]={.4f,.4f,.4f,.4f,0.f,.6f};

H723Result h723_response_quantize_targets(const float targets[6],float out[6])
{
    if (!targets || !out) return H723_INVALID;
    float result[6];
    for (unsigned i=0;i<6;i++) if (!isfinite(targets[i])) return H723_NONFINITE;
    for (unsigned i=0;i<4;i++) {
        float q=fmaxf(-12.5f,fminf(12.5f,targets[i]));
        float code=truncf(((q+12.5f)*65535.f)/25.f);
        result[i]=(code*25.f)/65535.f-12.5f;
    }
    for (unsigned i=4;i<6;i++) {
        float degree=targets[i]*57.295780181884766f;
        float scaled=degree*100.f;
        double bounded=fmax(-2147483648.,fmin(2147483647.,(double)scaled));
        result[i]=(float)(trunc(bounded)*(3.14159265358979323846/18000.));
    }
    memcpy(out,result,sizeof(result));
    return H723_OK;
}

H723Result h723_response_prime(H723Response *s,const float position[6])
{
    if (!s || !position) return H723_INVALID;
    float initial[6];
    for (unsigned i=0;i<6;i++) {
        if (!isfinite(position[i])) return H723_NONFINITE;
        initial[i]=i<4?position[i]:0.f;
    }
    H723Result status=h723_response_quantize_targets(initial,initial);
    if (status!=H723_OK) return status;
    memset(s,0,sizeof(*s)); s->pointer=-1;
    for (unsigned i=0;i<H723_RESPONSE_HISTORY;i++) memcpy(s->history[i],initial,sizeof(initial));
    memcpy(s->quantized,initial,sizeof(initial)); memcpy(s->delayed,initial,sizeof(initial));
    s->primed=true; return H723_OK;
}

H723Result h723_response_compute(H723Response *s,const float target[6],const float q[6],const float dq[6])
{
    if (!s || !s->primed || !q || !dq) return H723_INVALID;
    for (unsigned i=0;i<6;i++) if (!isfinite(q[i]) || !isfinite(dq[i])) return H723_NONFINITE;
    H723Response next=*s;
    H723Result status=h723_response_quantize_targets(target,next.quantized);
    if (status!=H723_OK) return status;
    next.pointer=(next.pointer+1)%H723_RESPONSE_HISTORY;
    memcpy(next.history[next.pointer],next.quantized,sizeof(next.quantized));
    for (unsigned i=0;i<6;i++) {
        unsigned recent=((unsigned)next.pointer+H723_RESPONSE_HISTORY-delay_steps[i])%H723_RESPONSE_HISTORY;
        unsigned older=(recent+H723_RESPONSE_HISTORY-1)%H723_RESPONSE_HISTORY;
        next.delayed[i]=(1.f-alpha[i])*next.history[recent][i]+alpha[i]*next.history[older][i];
    }
    for (unsigned i=0;i<4;i++) {
        float proportional=19.902319902319903f*(next.delayed[i]-q[i]);
        float damping=.5995115995115995f*(-.010989010989014503f-dq[i]);
        next.mit_effort[i]=(proportional+damping)-.01318681318681314f;
        next.effort[i]=gain[i]*next.mit_effort[i]+bias[i];
    }
    for (unsigned i=0;i<2;i++) {
        next.wheel_state[i]=(wheel_a[i]*next.wheel_state[i]+wheel_b[i]*(next.delayed[i+4]-dq[i+4]))+wheel_c[i];
        next.effort[i+4]=next.wheel_state[i];
    }
    for (unsigned i=0;i<6;i++) if (!isfinite(next.effort[i])) return H723_NONFINITE;
    *s=next; return H723_OK;
}
