#ifndef H723_AI_H
#define H723_AI_H
#include "h723_types.h"
H723Result H723_AI_Init(void);
H723Result H723_AI_Run(const float recovery[110],const float walking[125],
    float recovery_action[6],float walking_action[6]);
#endif
