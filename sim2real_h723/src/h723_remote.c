#include "h723_remote.h"
#include <math.h>
#include <string.h>

static uint16_t button(unsigned index) { return (uint16_t)(1u << (index - 1u)); }

H723Result h723_ps2_decode(const uint8_t packet[9], uint64_t rx_us,
    uint32_t seq, H723RcFrame *out)
{
    H723RcFrame frame;
    if (!packet || !out) return H723_INVALID;
    memset(&frame, 0, sizeof(frame));
    frame.rx_seq = seq; frame.rx_us = rx_us; frame.raw_mode = packet[1];
    frame.analog_rx = packet[5]; frame.analog_ry = packet[6];
    frame.analog_lx = packet[7]; frame.analog_ly = packet[8];
    frame.pressed_buttons = (uint16_t)~((uint16_t)packet[3] | ((uint16_t)packet[4] << 8));
    frame.valid = packet[1] == 0x73 && packet[2] == 0x5a;
    *out = frame;
    return frame.valid ? H723_OK : H723_INVALID;
}

void h723_remote_reset(H723RemoteState *state)
{ if (state) memset(state, 0, sizeof(*state)); }

H723Result h723_remote_update(H723RemoteState *state, const H723RcFrame *frame,
    const H723RemoteConfig *config, H723RemoteRequests *out)
{
    H723RemoteRequests request;
    uint16_t edges;
    uint32_t delta;
    bool up, down, left, right;
    if (!state || !frame || !config || !out) return H723_INVALID;
    memset(&request, 0, sizeof(request)); request.command_height_m = config->height_m;
    *out = request;
    if (!isfinite(config->forward_m_s) || !isfinite(config->turn_rad_s) ||
        !isfinite(config->height_m)) return H723_NONFINITE;
    if (config->forward_m_s < 0.f || config->turn_rad_s < 0.f ||
        (config->switch_mode != H723_SENSOR_AUTO && config->switch_mode != H723_REMOTE_MANUAL))
        return H723_INVALID;
    if (!frame->valid) return H723_INVALID;
    if (state->have_baseline) {
        delta = frame->rx_seq - state->last_seq;
        if (delta == 0 || delta >= 0x80000000u || frame->rx_us <= state->last_us)
            return H723_STALE;
    }
    edges = state->have_baseline ? (uint16_t)(frame->pressed_buttons & ~state->last_buttons) : frame->pressed_buttons;
    state->have_baseline = true; state->last_buttons = frame->pressed_buttons;
    state->last_seq = frame->rx_seq; state->last_us = frame->rx_us;
    request.source_seq = frame->rx_seq; request.source_us = frame->rx_us; request.rc_valid = true;
    request.start_toggle_edge = (edges & button(H723_PSB_START)) != 0;
    if (config->switch_mode == H723_REMOTE_MANUAL && !request.start_toggle_edge) {
        if (edges & button(H723_PSB_TRIANGLE)) request.policy_request = H723_MODE_RECOVERY;
        else if (edges & button(H723_PSB_CIRCLE)) request.policy_request = H723_MODE_WALK;
    }
    up = (frame->pressed_buttons & button(H723_PSB_UP)) != 0;
    down = (frame->pressed_buttons & button(H723_PSB_DOWN)) != 0;
    left = (frame->pressed_buttons & button(H723_PSB_LEFT)) != 0;
    right = (frame->pressed_buttons & button(H723_PSB_RIGHT)) != 0;
    request.command_vx_m_s = up == down ? 0.f : (up ? config->forward_m_s : -config->forward_m_s);
    request.command_yaw_rad_s = left == right ? 0.f : (left ? config->turn_rad_s : -config->turn_rad_s);
    *out = request;
    return H723_OK;
}

H723Result h723_remote_pending_offer(H723RemotePending *pending, bool running,
    uint32_t session_epoch, const H723RemoteRequests *request)
{
    if (!pending || !request) return H723_INVALID;
    if (!request->rc_valid) return H723_STALE;
    if (request->policy_request != H723_MODE_NONE &&
        request->policy_request != H723_MODE_RECOVERY &&
        request->policy_request != H723_MODE_WALK) return H723_INVALID;
    if (request->start_toggle_edge || !running || pending->session_epoch != session_epoch)
        pending->request = H723_MODE_NONE;
    pending->session_epoch = session_epoch;
    if (running && !request->start_toggle_edge && request->policy_request != H723_MODE_NONE)
        pending->request = request->policy_request;
    return H723_OK;
}

H723Result h723_remote_pending_take(H723RemotePending *pending, bool running,
    uint32_t session_epoch, uint32_t consumer_epoch, H723ModeRequest *out)
{
    if (!pending || !out) return H723_INVALID;
    *out = H723_MODE_NONE;
    /* 旧周期不能消费或清理当前会话的新请求。 */
    if (!running || session_epoch != consumer_epoch) return H723_OK;
    if (pending->session_epoch == session_epoch) *out = pending->request;
    pending->request = H723_MODE_NONE;
    pending->session_epoch = session_epoch;
    return H723_OK;
}
