#ifndef H723_HARDWARE_H
#define H723_HARDWARE_H
#include "h723_types.h"

typedef struct {
    H723AxisCalibration axes[6];
    float imu_to_model[9];
    bool physical_calibration_verified;
    const char *identity;
    const char *axes_source;
    const char *imu_source;
} H723Hardware;

extern const H723Hardware H723_HARDWARE;
H723Result H723_HardwareValidate(const H723Hardware *);
#endif
