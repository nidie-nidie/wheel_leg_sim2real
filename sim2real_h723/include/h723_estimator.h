#ifndef H723_ESTIMATOR_H
#define H723_ESTIMATOR_H
#include "h723_controller.h"
typedef struct {
    float position[3],rotation[9],axis[3];
} H723SensorJoint;
typedef struct { const uint8_t *bytes; uint32_t count; } H723PointView;
typedef struct {
    float nominal_com[3];
    H723SensorJoint joints[6];
    H723PointView wheel_envelopes[2],colliders[7];
    bool valid;
} H723SensorGeometry;
H723Result h723_estimator_load(H723SensorGeometry *geometry,const uint8_t *blob,size_t length);
H723Result h723_estimate(const H723SensorGeometry *geometry,const H723SensorFrame *sensor,H723Estimate *out);
#endif
