#ifndef H723_BOARD_H
#define H723_BOARD_H
#include "h723_hardware.h"
#include "h723_w25.h"

typedef struct {
    H723NativeMotorFeedback motors[6];
    H723RcFrame rc;
    float gyro[3], gravity_down[3];
    uint64_t imu_us;
    bool imu_valid;
    uint32_t can_errors, can_rx_lost, can_faults;
} H723BoardSnapshot;

uint64_t H723_NowUS(void);
void H723_BoardInit(void);
void H723_BoardSnapshot(H723BoardSnapshot *);
void H723_BoardLeftTask(void const *);
void H723_BoardRightTask(void const *);
void H723_BoardRemoteTask(void const *);
void H723_BoardMotorReceived(uint32_t, const uint8_t[8]);
void H723_BoardINSUpdated(void);
H723Result H723_BoardFlashInit(H723W25 *);
#endif
