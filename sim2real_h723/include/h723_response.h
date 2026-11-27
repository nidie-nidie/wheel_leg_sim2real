#ifndef H723_RESPONSE_H
#define H723_RESPONSE_H
#include "h723_types.h"
enum { H723_RESPONSE_HISTORY = 4 };
typedef struct {
    float history[H723_RESPONSE_HISTORY][6];
    float wheel_state[2];
    float quantized[6], delayed[6], mit_effort[4], effort[6];
    int pointer;
    bool primed;
} H723Response;
extern const char h723_pace_source_sha256[65];
H723Result h723_response_quantize_targets(const float targets[6],float out[6]);
H723Result h723_response_prime(H723Response *response,const float virtual_position[6]);
H723Result h723_response_compute(H723Response *response,const float targets[6],
    const float virtual_position[6],const float virtual_velocity[6]);
#endif
