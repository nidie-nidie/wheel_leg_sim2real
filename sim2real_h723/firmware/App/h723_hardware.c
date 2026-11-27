#include "h723_hardware.h"
#include "h723_axis_map.h"
#include <math.h>
/* 轴参数沿用旧Sim2Real的软件默认；实机标定状态仅作为来源信息保存。
 * INS已采用ControlFrameV1方向，进入几何估计器前转为USD根link坐标。 */
const H723Hardware H723_HARDWARE={
    .axes={
        {.sign=1,.zero_protocol_rad=0.f,.protocol_rad_per_model_rad=1.f,
            .position_basis=H723_PROTOCOL_OUTPUT_SHAFT,.torque_basis=H723_PROTOCOL_OUTPUT_SHAFT,.verified_mask=0},
        {.sign=1,.zero_protocol_rad=0.f,.protocol_rad_per_model_rad=1.f,
            .position_basis=H723_PROTOCOL_OUTPUT_SHAFT,.torque_basis=H723_PROTOCOL_OUTPUT_SHAFT,.verified_mask=0},
        {.sign=1,.zero_protocol_rad=0.f,.protocol_rad_per_model_rad=1.f,
            .position_basis=H723_PROTOCOL_OUTPUT_SHAFT,.torque_basis=H723_PROTOCOL_OUTPUT_SHAFT,.verified_mask=0},
        {.sign=1,.zero_protocol_rad=0.f,.protocol_rad_per_model_rad=1.f,
            .position_basis=H723_PROTOCOL_OUTPUT_SHAFT,.torque_basis=H723_PROTOCOL_OUTPUT_SHAFT,.verified_mask=0},
        {.sign=1,.zero_protocol_rad=0.f,.protocol_rad_per_model_rad=1.f,
            .position_basis=H723_PROTOCOL_OUTPUT_SHAFT,.torque_basis=H723_PROTOCOL_OUTPUT_SHAFT,.verified_mask=0},
        {.sign=1,.zero_protocol_rad=0.f,.protocol_rad_per_model_rad=1.f,
            .position_basis=H723_PROTOCOL_OUTPUT_SHAFT,.torque_basis=H723_PROTOCOL_OUTPUT_SHAFT,.verified_mask=0}
    },
    .imu_to_model={0.f,1.f,0.f,-1.f,0.f,0.f,0.f,0.f,1.f},
    .physical_calibration_verified=false,
    .identity="DEV_REFERENCE_AXES_V1",
    .axes_source="rm_test local Sim2Real.c software defaults: sign=1,zero=0,output-shaft scale=1",
    .imu_source="ControlFrameV1: R_control_from_IMU=I; INS-to-USD-base=(y,-x,z)"
};

H723Result H723_HardwareValidate(const H723Hardware *c)
{
    if(!c || !c->identity || !*c->identity || !c->axes_source || !*c->axes_source ||
        !c->imu_source || !*c->imu_source) return H723_INVALID;
    H723Result result=h723_axis_map_validate(c->axes);
    if(result!=H723_OK) return result;
    for(unsigned i=0;i<9;i++) if(!isfinite(c->imu_to_model[i])) return H723_NONFINITE;
    for(unsigned i=0;i<3;i++) {
        for(unsigned j=0;j<3;j++) {
            float dot=0.f; for(unsigned k=0;k<3;k++) dot+=c->imu_to_model[3*i+k]*c->imu_to_model[3*j+k];
            if(fabsf(dot-(i==j?1.f:0.f))>1e-5f) return H723_INVALID;
        }
    }
    const float *r=c->imu_to_model;
    float det=r[0]*(r[4]*r[8]-r[5]*r[7])-r[1]*(r[3]*r[8]-r[5]*r[6])+r[2]*(r[3]*r[7]-r[4]*r[6]);
    if(fabsf(det-1.f)>1e-5f) return H723_INVALID;
    return H723_OK;
}
