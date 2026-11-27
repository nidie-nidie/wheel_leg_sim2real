#include "h723_axis_map.h"
#include <math.h>

static H723Result valid_calibration(const H723AxisCalibration *cal)
{
    if (!cal || (cal->sign != -1 && cal->sign != 1)) return H723_INVALID;
    if (!isfinite(cal->zero_protocol_rad) || !isfinite(cal->protocol_rad_per_model_rad))
        return H723_NONFINITE;
    if (cal->protocol_rad_per_model_rad <= 0.f) return H723_OUT_OF_RANGE;
    if ((cal->position_basis != H723_PROTOCOL_OUTPUT_SHAFT &&
         cal->position_basis != H723_PROTOCOL_ROTOR_SHAFT) ||
        cal->torque_basis != cal->position_basis) return H723_UNSUPPORTED;
    if (cal->position_basis == H723_PROTOCOL_OUTPUT_SHAFT &&
        cal->protocol_rad_per_model_rad != 1.f) return H723_INVALID;
    return H723_OK;
}

H723Result h723_axis_map_validate(const H723AxisCalibration cal[H723_AXIS_COUNT])
{
    size_t i;
    if (!cal) return H723_INVALID;
    for (i = 0; i < H723_AXIS_COUNT; ++i) {
        H723Result result = valid_calibration(&cal[i]);
        if (result != H723_OK) return result;
    }
    return H723_OK;
}

H723Result h723_axis_feedback_to_model(const H723AxisCalibration *cal,
    float q, float dq, float tau, float *q_out, float *dq_out, float *tau_out)
{
    float oq, odq, otau;
    H723Result result = valid_calibration(cal);
    if (result != H723_OK) return result;
    if (!q_out || !dq_out || !tau_out) return H723_INVALID;
    if (!isfinite(q) || !isfinite(dq) || !isfinite(tau)) return H723_NONFINITE;
    oq = (float)cal->sign * (q - cal->zero_protocol_rad) / cal->protocol_rad_per_model_rad;
    odq = (float)cal->sign * dq / cal->protocol_rad_per_model_rad;
    otau = (float)cal->sign * tau * cal->protocol_rad_per_model_rad;
    if (!isfinite(oq) || !isfinite(odq) || !isfinite(otau)) return H723_NONFINITE;
    *q_out = oq; *dq_out = odq; *tau_out = otau;
    return H723_OK;
}

H723Result h723_axis_targets_to_protocol(const H723AxisCalibration *cal,
    float q, float dq, float tau, float *q_out, float *dq_out, float *tau_out)
{
    float oq, odq, otau;
    H723Result result = valid_calibration(cal);
    if (result != H723_OK) return result;
    if (!q_out || !dq_out || !tau_out) return H723_INVALID;
    if (!isfinite(q) || !isfinite(dq) || !isfinite(tau)) return H723_NONFINITE;
    oq = cal->zero_protocol_rad + (float)cal->sign * cal->protocol_rad_per_model_rad * q;
    odq = (float)cal->sign * cal->protocol_rad_per_model_rad * dq;
    otau = (float)cal->sign * tau / cal->protocol_rad_per_model_rad;
    if (!isfinite(oq) || !isfinite(odq) || !isfinite(otau)) return H723_NONFINITE;
    *q_out = oq; *dq_out = odq; *tau_out = otau;
    return H723_OK;
}

H723Result h723_axis_gains_to_protocol(const H723AxisCalibration *cal,
    float kp, float kd, float *kp_out, float *kd_out)
{
    double squared;
    float okp, okd;
    H723Result result = valid_calibration(cal);
    if (result != H723_OK) return result;
    if (!kp_out || !kd_out) return H723_INVALID;
    if (!isfinite(kp) || !isfinite(kd)) return H723_NONFINITE;
    if (kp < 0.f || kd < 0.f) return H723_OUT_OF_RANGE;
    squared = (double)cal->protocol_rad_per_model_rad * cal->protocol_rad_per_model_rad;
    okp = (float)((double)kp / squared); okd = (float)((double)kd / squared);
    if (!isfinite(okp) || !isfinite(okd)) return H723_NONFINITE;
    *kp_out = okp; *kd_out = okd;
    return H723_OK;
}
