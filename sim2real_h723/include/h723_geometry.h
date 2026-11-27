#ifndef H723_GEOMETRY_H
#define H723_GEOMETRY_H
#include "h723_types.h"

typedef struct {
    float virtual_q[4];
    float jacobian[4][4];
    float intersection_determinants[2][2];
} H723Geometry;

extern const char h723_geometry_source_sha256[65];
H723Result h723_geometry_forward(const float motor_q[4], H723Geometry *out);
H723Result h723_geometry_velocity(const H723Geometry *geometry,
    const float motor_dq[6], float virtual_dq[6]);
H723Result h723_geometry_torque(const H723Geometry *geometry,
    const float virtual_torque[6], float motor_torque[6]);
#endif
