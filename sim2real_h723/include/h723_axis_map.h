#ifndef H723_AXIS_MAP_H
#define H723_AXIS_MAP_H
#include "h723_types.h"

H723Result h723_axis_map_validate(const H723AxisCalibration cal[H723_AXIS_COUNT]);
H723Result h723_axis_feedback_to_model(const H723AxisCalibration *cal,
    float q_protocol, float dq_protocol, float tau_protocol,
    float *q_model, float *dq_model, float *tau_model);
H723Result h723_axis_targets_to_protocol(const H723AxisCalibration *cal,
    float q_model, float dq_model, float tau_model,
    float *q_protocol, float *dq_protocol, float *tau_protocol);
H723Result h723_axis_gains_to_protocol(const H723AxisCalibration *cal,
    float kp_model, float kd_model, float *kp_protocol, float *kd_protocol);
#endif
