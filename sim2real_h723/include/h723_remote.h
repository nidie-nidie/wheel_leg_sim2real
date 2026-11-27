#ifndef H723_REMOTE_H
#define H723_REMOTE_H
#include "h723_types.h"

enum {
    H723_PSB_START = 4, H723_PSB_UP = 5, H723_PSB_RIGHT = 6,
    H723_PSB_DOWN = 7, H723_PSB_LEFT = 8,
    H723_PSB_TRIANGLE = 13, H723_PSB_CIRCLE = 14
};

typedef struct {
    bool have_baseline;
    uint16_t last_buttons;
    uint32_t last_seq;
    uint64_t last_us;
} H723RemoteState;

typedef struct {
    H723SwitchMode switch_mode;
    float forward_m_s;
    float turn_rad_s;
    float height_m;
} H723RemoteConfig;

typedef struct {
    H723ModeRequest request;
    uint32_t session_epoch;
} H723RemotePending;

H723Result h723_ps2_decode(const uint8_t packet[9], uint64_t rx_us,
    uint32_t rx_seq, H723RcFrame *out);
void h723_remote_reset(H723RemoteState *state);
H723Result h723_remote_update(H723RemoteState *state, const H723RcFrame *frame,
    const H723RemoteConfig *config, H723RemoteRequests *out);
/* 调用方在同一临界区提供当前 START 状态及会话编号。 */
H723Result h723_remote_pending_offer(H723RemotePending *pending, bool running,
    uint32_t session_epoch, const H723RemoteRequests *request);
H723Result h723_remote_pending_take(H723RemotePending *pending, bool running,
    uint32_t session_epoch, uint32_t consumer_epoch, H723ModeRequest *out);
#endif
