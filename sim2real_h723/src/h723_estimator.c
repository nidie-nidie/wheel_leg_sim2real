#include "h723_estimator.h"
#include <math.h>
#include <string.h>

static uint32_t u32(const uint8_t *p)
{ return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24); }
static float f32(const uint8_t *p) { uint32_t raw=u32(p); float value; memcpy(&value,&raw,4); return value; }
static uint32_t crc(const uint8_t *p,size_t n)
{
    uint32_t state=UINT32_MAX;
    while(n--) { state^=*p++; for(unsigned b=0;b<8;b++) state=(state>>1)^(0xedb88320u&(0u-(state&1u))); }
    return state^UINT32_MAX;
}
static float dot(const float a[3],const float b[3]) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
static void cross(const float a[3],const float b[3],float out[3])
{
    float v[3]={a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};
    memcpy(out,v,sizeof(v));
}
static void mv(const float r[9],const float v[3],float out[3])
{ for(unsigned i=0;i<3;i++) out[i]=r[3*i]*v[0]+r[3*i+1]*v[1]+r[3*i+2]*v[2]; }
static void mm(const float a[9],const float b[9],float out[9])
{
    float r[9]={0}; for(unsigned i=0;i<3;i++) for(unsigned j=0;j<3;j++) for(unsigned k=0;k<3;k++) r[3*i+j]+=a[3*i+k]*b[3*k+j];
    memcpy(out,r,sizeof(r));
}
static void rotation(const float axis[3],float angle,float out[9])
{
    float c=cosf(angle),s=sinf(angle),v=1.f-c,x=axis[0],y=axis[1],z=axis[2];
    float r[9]={c+x*x*v,x*y*v-z*s,x*z*v+y*s,y*x*v+z*s,c+y*y*v,y*z*v-x*s,
        z*x*v-y*s,z*y*v+x*s,c+z*z*v}; memcpy(out,r,sizeof(r));
}
static H723Result read_view(H723PointView *view,const uint8_t **cursor,const uint8_t *end,unsigned width)
{
    if ((size_t)(end-*cursor)<4) return H723_INVALID;
    uint32_t count=u32(*cursor); *cursor+=4;
    if (!count || count>4096 || (size_t)(end-*cursor)/(width*4)<count) return H723_INVALID;
    view->count=count; view->bytes=*cursor;
    for(uint32_t i=0;i<count*width;i++) if (!isfinite(f32(*cursor+4*i))) return H723_NONFINITE;
    *cursor+=count*width*4; return H723_OK;
}
H723Result h723_estimator_load(H723SensorGeometry *out,const uint8_t *blob,size_t length)
{
    if (!out || !blob || length<16 || length>65536 || memcmp(blob,"H723SG01",8) || u32(blob+8)!=length
        || crc(blob+16,length-16)!=u32(blob+12)) return H723_INVALID;
    H723SensorGeometry g={0}; const uint8_t *p=blob+16,*end=blob+length;
    if ((size_t)(end-p)<93*4) return H723_INVALID;
    for(unsigned i=0;i<3;i++,p+=4) { g.nominal_com[i]=f32(p); if(!isfinite(g.nominal_com[i])) return H723_NONFINITE; }
    for(unsigned j=0;j<6;j++) {
        H723SensorJoint *joint=&g.joints[j];
        for(unsigned i=0;i<3;i++,p+=4) joint->position[i]=f32(p);
        for(unsigned i=0;i<9;i++,p+=4) joint->rotation[i]=f32(p);
        for(unsigned i=0;i<3;i++,p+=4) joint->axis[i]=f32(p);
        for(unsigned i=0;i<3;i++) if(!isfinite(joint->position[i]) || !isfinite(joint->axis[i])) return H723_NONFINITE;
        if(fabsf(dot(joint->axis,joint->axis)-1.f)>1e-5f) return H723_INVALID;
        for(unsigned i=0;i<9;i++) if(!isfinite(joint->rotation[i])) return H723_NONFINITE;
        for(unsigned i=0;i<3;i++) for(unsigned k=0;k<3;k++) {
            float product=0.f; for(unsigned l=0;l<3;l++) product+=joint->rotation[3*i+l]*joint->rotation[3*k+l];
            if(fabsf(product-(i==k?1.f:0.f))>1e-5f) return H723_INVALID;
        }
        const float *r=joint->rotation;
        float determinant=r[0]*(r[4]*r[8]-r[5]*r[7])-r[1]*(r[3]*r[8]-r[5]*r[6])+r[2]*(r[3]*r[7]-r[4]*r[6]);
        if(fabsf(determinant-1.f)>1e-5f) return H723_INVALID;
    }
    for(unsigned j=0;j<2;j++) {
        H723Result r=read_view(&g.wheel_envelopes[j],&p,end,2); if(r!=H723_OK) return r;
        for(uint32_t i=0;i<g.wheel_envelopes[j].count;i++) if(f32(g.wheel_envelopes[j].bytes+8*i+4)<0.f) return H723_INVALID;
    }
    for(unsigned n=0;n<5;n++) {
        if ((size_t)(end-p)<4) return H723_INVALID;
        unsigned body=u32(p); p+=4;
        if(body>=7 || body==3 || body==6 || g.colliders[body].count) return H723_INVALID;
        H723Result r=read_view(&g.colliders[body],&p,end,3); if(r!=H723_OK) return r;
    }
    if(p!=end) return H723_INVALID;
    g.valid=true; *out=g; return H723_OK;
}

H723Result h723_estimate(const H723SensorGeometry *g,const H723SensorFrame *s,H723Estimate *out)
{
    if(!g || !s || !out || !g->valid || !s->imu_valid || !s->encoders_valid) return H723_INVALID;
    const float identity[9]={1,0,0,0,1,0,0,0,1};
    float rot[7][9]={{0}},pos[7][3]={{0}},height[2],velocity[2][3],up[3];
    float q[6]={s->virtual_q[0],s->virtual_q[1],s->motor_q[4],s->virtual_q[2],s->virtual_q[3],s->motor_q[5]};
    float dq[6]={s->virtual_dq[0],s->virtual_dq[1],s->virtual_dq[4],s->virtual_dq[2],s->virtual_dq[3],s->virtual_dq[5]};
    for(unsigned i=0;i<6;i++) if(!isfinite(q[i]) || !isfinite(dq[i])) return H723_NONFINITE;
    for(unsigned i=0;i<3;i++) {
        if(!isfinite(s->gyro[i]) || !isfinite(s->gravity_down[i])) return H723_NONFINITE;
        up[i]=-s->gravity_down[i];
    }
    if(fabsf(dot(up,up)-1.f)>2e-5f) return H723_INVALID;
    memcpy(rot[0],identity,sizeof(identity));
    float com_projection=dot(up,g->nominal_com); bool axes_ok=true;
    for(unsigned side=0;side<2;side++) {
        unsigned first=side*3; float axes[3][3],anchors[3][3];
        for(unsigned j=0;j<3;j++) {
            unsigned index=first+j,body=index+1,parent=j?body-1:0;
            const H723SensorJoint *joint=&g->joints[index]; float offset[3],reference[9],motion[9];
            mv(rot[parent],joint->position,offset);
            for(unsigned i=0;i<3;i++) anchors[j][i]=pos[body][i]=pos[parent][i]+offset[i];
            mm(rot[parent],joint->rotation,reference); mv(reference,joint->axis,axes[j]);
            rotation(joint->axis,q[index],motion); mm(reference,motion,rot[body]);
        }
        unsigned wheel=first+3; float center_velocity[3]={0},angular[3]={0};
        for(unsigned j=0;j<3;j++) {
            float arm[3],term[3]; for(unsigned i=0;i<3;i++) arm[i]=pos[wheel][i]-anchors[j][i];
            cross(axes[j],arm,term);
            for(unsigned i=0;i<3;i++) {center_velocity[i]+=term[i]*dq[first+j]; angular[i]+=axes[j][i]*dq[first+j];}
        }
        float axial_up=dot(up,axes[2]),radial[3];
        for(unsigned i=0;i<3;i++) radial[i]=up[i]-axial_up*axes[2][i];
        float radial_norm=sqrtf(dot(radial,radial));
        for(unsigned i=0;i<3;i++) radial[i]/=fmaxf(radial_norm,1e-12f);
        H723PointView env=g->wheel_envelopes[side]; float minimum=INFINITY,axial=0.f,radius=0.f;
        for(uint32_t i=0;i<env.count;i++) {
            float a=f32(env.bytes+8*i),r=f32(env.bytes+8*i+4),v=axial_up*a-radial_norm*r;
            if(v<minimum) { minimum=v; axial=a; radius=r; }
        }
        float offset[3],bottom[3],arm[3],rotational[3],wheel_rotation[3],omega[3];
        for(unsigned i=0;i<3;i++) {
            offset[i]=axial*axes[2][i]-radius*radial[i]; bottom[i]=pos[wheel][i]+offset[i];
            arm[i]=pos[wheel][i]-g->nominal_com[i]; omega[i]=s->gyro[i]+angular[i];
        }
        height[side]=com_projection-dot(up,bottom);
        cross(s->gyro,arm,rotational); cross(omega,offset,wheel_rotation);
        for(unsigned i=0;i<3;i++) velocity[side][i]=-(center_velocity[i]+rotational[i]+wheel_rotation[i]);
        float vertical=dot(velocity[side],up);
        for(unsigned i=0;i<3;i++) velocity[side][i]-=vertical*up[i];
        axes_ok=axes_ok && fabsf(axial_up)<.9f;
    }
    H723Estimate e={0}; e.support_assumed=true;
    e.height_m=(height[0]+height[1])*.5f; e.height_difference_m=fabsf(height[0]-height[1]);
    e.nonwheel_clearance_m=INFINITY;
    for(unsigned body=0;body<7;body++) {
        H723PointView view=g->colliders[body];
        for(uint32_t k=0;k<view.count;k++) {
            float v[3],world[3]; for(unsigned i=0;i<3;i++) v[i]=f32(view.bytes+12*k+4*i);
            mv(rot[body],v,world); for(unsigned i=0;i<3;i++) world[i]+=pos[body][i];
            float clearance=dot(up,world)+e.height_m-com_projection;
            e.nonwheel_clearance_m=fminf(e.nonwheel_clearance_m,clearance);
        }
    }
    float mean[3],difference[3];
    for(unsigned i=0;i<3;i++) {mean[i]=(velocity[0][i]+velocity[1][i])*.5f; difference[i]=velocity[0][i]-velocity[1][i];}
    e.speed_m_s=sqrtf(dot(mean,mean)); e.velocity_disagreement_m_s=sqrtf(dot(difference,difference));
    e.angular_speed_rad_s=sqrtf(dot(s->gyro,s->gyro)); e.tilt_rad=acosf(fmaxf(-1.f,fminf(1.f,up[2])));
    e.valid=isfinite(e.height_m) && isfinite(e.speed_m_s) && isfinite(e.nonwheel_clearance_m);
    e.consistent=e.valid && e.height_difference_m<=.015f && e.nonwheel_clearance_m>=.003f && e.velocity_disagreement_m_s<=.1f && axes_ok;
    e.ready=e.consistent && fabsf(e.height_m-.2f)<=.02f && e.tilt_rad<=.17453292519943295f && e.speed_m_s<=.1f && e.angular_speed_rad_s<=.5f;
    if(!e.valid) return H723_NONFINITE;
    *out=e; return H723_OK;
}
