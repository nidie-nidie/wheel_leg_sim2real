#include "h723_geometry.h"
#include <math.h>
#include <string.h>

const char h723_geometry_source_sha256[65] =
    "107b1f7123973dd6d7a9abd3e08d1a842908f15a7ccf5e6b7c38c1d569d8e2c0";

typedef struct { float p[2]; float d[2][2]; } Point;
enum { IJ, IL, IP, JM, ML, MK, KN, PN };
static const float vectors[2][8][2] = {
    {{.0967494f,.00674587f},{-.09635476022958755f,.01094099972397089f},
     {-.213571f,.0245218f},{-.0979082f,-.060324f},
     {-.09519576281309128f,.064519003033638f},{-.132583f,.116217f},
     {-.11721500009298325f,.01358100026845932f},
     {-.03738599270582199f,.051697999238967896f}},
    {{.0967491f,.00674587f},{-.09635493904352188f,.010941003449261189f},
     {-.213571f,.0245218f},{-.0979082f,-.060324f},
     {-.09519600123167038f,.064519003033638f},{-.132583f,.116217f},
     {-.11721599847078323f,.01358100026845932f},
     {-.037386007606983185f,.051697999238967896f}}
};

static float norm(const float v[2]) { return sqrtf(v[0]*v[0]+v[1]*v[1]); }
static Point rotate(float angle, const float v[2], unsigned column)
{
    Point out = {{0},{{0}}};
    float c=cosf(angle), s=sinf(angle);
    out.p[0]=c*v[0]-s*v[1]; out.p[1]=s*v[0]+c*v[1];
    out.d[0][column]=-out.p[1]; out.d[1][column]=out.p[0];
    return out;
}

static H723Result circle(const Point *a, float ra, const Point *b, float rb,
    float branch, Point *out, float *det_out)
{
    float dx=b->p[0]-a->p[0], dz=b->p[1]-a->p[1];
    float distance=sqrtf(dx*dx+dz*dz);
    if (!isfinite(distance) || distance<=1e-8f) return H723_OUT_OF_RANGE;
    float along=(ra*ra-rb*rb+distance*distance)/(2.f*distance);
    float height_sq=ra*ra-along*along;
    if (!isfinite(height_sq) || height_sq<=0.f) return H723_OUT_OF_RANGE;
    float height=sqrtf(height_sq), ux=dx/distance, uz=dz/distance;
    out->p[0]=a->p[0]+along*ux-branch*height*uz;
    out->p[1]=a->p[1]+along*uz+branch*height*ux;
    float u[2]={out->p[0]-a->p[0],out->p[1]-a->p[1]};
    float v[2]={out->p[0]-b->p[0],out->p[1]-b->p[1]};
    float determinant=u[0]*v[1]-u[1]*v[0];
    if (!isfinite(determinant) || fabsf(determinant)<=1e-8f) return H723_OUT_OF_RANGE;
    for (unsigned j=0;j<2;j++) {
        float aa=u[0]*a->d[0][j]+u[1]*a->d[1][j];
        float bb=v[0]*b->d[0][j]+v[1]*b->d[1][j];
        out->d[0][j]=(v[1]*aa-u[1]*bb)/determinant;
        out->d[1][j]=(-v[0]*aa+u[0]*bb)/determinant;
    }
    *det_out=determinant;
    return H723_OK;
}

static H723Result rigid_target(const Point *anchor, const Point *direction,
    const float reference[2], const float target[2], Point *out, float derivative[2])
{
    float x=direction->p[0]-anchor->p[0], z=direction->p[1]-anchor->p[1];
    float n=x*x+z*z;
    if (!isfinite(n) || n<=1e-12f) return H723_OUT_OF_RANGE;
    float angle=atan2f(z,x)-atan2f(reference[1],reference[0]);
    Point arm=rotate(angle,target,0);
    for (unsigned j=0;j<2;j++) {
        float dx=direction->d[0][j]-anchor->d[0][j];
        float dz=direction->d[1][j]-anchor->d[1][j];
        derivative[j]=(x*dz-z*dx)/n;
        out->d[0][j]=anchor->d[0][j]-arm.p[1]*derivative[j];
        out->d[1][j]=anchor->d[1][j]+arm.p[0]*derivative[j];
    }
    out->p[0]=anchor->p[0]+arm.p[0]; out->p[1]=anchor->p[1]+arm.p[1];
    return H723_OK;
}

H723Result h723_geometry_forward(const float q[4], H723Geometry *out)
{
    if (!q || !out) return H723_INVALID;
    for (unsigned i=0;i<4;i++) if (!isfinite(q[i])) return H723_NONFINITE;
    H723Geometry result={0};
    for (unsigned side=0;side<2;side++) {
        const float (*v)[2]=vectors[side]; unsigned start=side*2;
        Point j=rotate(q[start+1],v[IJ],1), l=rotate(q[start],v[IL],0);
        Point p=rotate(q[start],v[IP],0), m,k,n,unused;
        float derivative[2];
        H723Result status=circle(&j,norm(v[JM]),&l,norm(v[ML]),1.f,&m,
            &result.intersection_determinants[side][0]);
        if (status!=H723_OK) return status;
        status=rigid_target(&m,&l,v[ML],v[MK],&k,derivative);
        if (status!=H723_OK) return status;
        status=circle(&k,norm(v[KN]),&p,norm(v[PN]),-1.f,&n,
            &result.intersection_determinants[side][1]);
        if (status!=H723_OK) return status;
        status=rigid_target(&p,&n,v[PN],v[PN],&unused,derivative);
        if (status!=H723_OK) return status;
        float beta=atan2f(n.p[1]-p.p[1],n.p[0]-p.p[0])-atan2f(v[PN][1],v[PN][0]);
        float angle=beta-q[start], sign=side==0?1.f:-1.f;
        result.virtual_q[start]=q[start];
        result.virtual_q[start+1]=sign*atan2f(sinf(angle),cosf(angle));
        result.jacobian[start][start]=1.f;
        result.jacobian[start+1][start]=sign*(derivative[0]-1.f);
        result.jacobian[start+1][start+1]=sign*derivative[1];
    }
    for (unsigned i=0;i<4;i++) {
        if (!isfinite(result.virtual_q[i])) return H723_NONFINITE;
        for (unsigned j=0;j<4;j++) if (!isfinite(result.jacobian[i][j])) return H723_NONFINITE;
    }
    *out=result;
    return H723_OK;
}

static H723Result multiply(const H723Geometry *g, const float in[6], float out[6], bool transpose)
{
    if (!g || !in || !out) return H723_INVALID;
    float result[6]={0};
    for (unsigned i=0;i<6;i++) if (!isfinite(in[i])) return H723_NONFINITE;
    for (unsigned i=0;i<4;i++) {
        for (unsigned j=0;j<4;j++) result[i]+=(transpose?g->jacobian[j][i]:g->jacobian[i][j])*in[j];
        if (!isfinite(result[i])) return H723_NONFINITE;
    }
    result[4]=in[4]; result[5]=in[5]; memcpy(out,result,sizeof(result));
    return H723_OK;
}
H723Result h723_geometry_velocity(const H723Geometry *g,const float in[6],float out[6])
{ return multiply(g,in,out,false); }
H723Result h723_geometry_torque(const H723Geometry *g,const float in[6],float out[6])
{ return multiply(g,in,out,true); }
