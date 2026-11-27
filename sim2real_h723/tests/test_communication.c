#include "h723_axis_map.h"
#include "h723_can_owner.h"
#include "h723_remote.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static unsigned checks;
#define CHECK(x) do { assert(x); ++checks; } while (0)
static bool near(float a, float b) { return fabsf(a - b) < 1e-5f; }

static void test_axis(void)
{
    H723AxisCalibration c = {-1, .2f, 3.f,
        H723_PROTOCOL_ROTOR_SHAFT, H723_PROTOCOL_ROTOR_SHAFT, 0u};
    float q, dq, tau, qp, dqp, tp, kp, kd;
    CHECK(h723_axis_feedback_to_model(&c, 1.4f, -6.f, 2.f,
        &q, &dq, &tau) == H723_OK);
    CHECK(near(q, -.4f) && near(dq, 2.f) && near(tau, -6.f));
    CHECK(near(dq * tau, -6.f * 2.f));
    CHECK(h723_axis_targets_to_protocol(&c, q, dq, tau,
        &qp, &dqp, &tp) == H723_OK);
    CHECK(near(qp, 1.4f) && near(dqp, -6.f) && near(tp, 2.f));
    CHECK(h723_axis_gains_to_protocol(&c, 120.f, 4.f, &kp, &kd) == H723_OK);
    CHECK(near(kp, 120.f / 9.f) && near(kd, 4.f / 9.f));
    c.sign = 0;
    CHECK(h723_axis_targets_to_protocol(&c, 0, 0, 0, &qp, &dqp, &tp) != H723_OK);
    c.sign = 1; c.position_basis = H723_PROTOCOL_OUTPUT_SHAFT;
    CHECK(h723_axis_targets_to_protocol(&c, 0, 0, 0, &qp, &dqp, &tp) != H723_OK);
    c.protocol_rad_per_model_rad = 1.f; c.torque_basis = H723_PROTOCOL_OUTPUT_SHAFT;
    CHECK(h723_axis_targets_to_protocol(&c, NAN, 0, 0, &qp, &dqp, &tp) == H723_NONFINITE);
}

static void test_wire(void)
{
    H723NativeMotorCommand cmd;
    H723QuantizationEvidence e;
    H723NativeMotorFeedback f;
    H723CanFrame frame;
    const uint8_t midpoint[8] = {0x7f,0xff,0x7f,0xf0,0x00,0x00,0x07,0xff};
    size_t i;
    CHECK(h723_crc32("123456789", 9) == UINT32_C(0xcbf43926));
    memset(&cmd, 0, sizeof(cmd)); cmd.axis = H723_AXIS_JIO; cmd.mode = H723_DM_MIT;
    CHECK(h723_protocol_encode_motor(&cmd, &H723_PROTOCOL_DEV, &e) == H723_OK);
    CHECK(e.wire.standard_id == 2 && memcmp(e.wire.data, midpoint, 8) == 0);
    cmd.kp_protocol_nm_per_rad = 20.f; cmd.kd_protocol_nm_s_per_rad = .6f;
    CHECK(h723_protocol_encode_motor(&cmd, &H723_PROTOCOL_DEV, &e) == H723_OK);
    CHECK(e.encoded_codes[3] == 163u && e.encoded_codes[4] == 491u);
    CHECK(near(e.represented_kp, 19.902319f) && near(e.represented_kd, .5995116f));
    cmd.kp_protocol_nm_per_rad = 500.f; cmd.kd_protocol_nm_s_per_rad = 5.f;
    cmd.dq_protocol_target_rad_s = 45.f; cmd.torque_protocol_ff_nm = 54.f;
    CHECK(h723_protocol_encode_motor(&cmd, &H723_PROTOCOL_DEV, &e) == H723_OK);
    CHECK(e.encoded_codes[1] == 4095u && e.encoded_codes[2] == 4095u &&
        e.encoded_codes[3] == 4095u && e.encoded_codes[4] == 4095u);
    cmd.dq_protocol_target_rad_s = -45.f; cmd.torque_protocol_ff_nm = -54.f;
    CHECK(h723_protocol_encode_motor(&cmd, &H723_PROTOCOL_DEV, &e) == H723_OK);
    CHECK(e.encoded_codes[1] == 0u && e.encoded_codes[2] == 0u);
    cmd.dq_protocol_target_rad_s = 0.f; cmd.torque_protocol_ff_nm = 0.f;
    H723QuantizationEvidence unchanged = e;
    cmd.q_protocol_target_rad = 15.f;
    CHECK(h723_protocol_encode_motor(&cmd, &H723_PROTOCOL_DEV, &e) == H723_OUT_OF_RANGE);
    CHECK(memcmp(&e, &unchanged, sizeof(e)) == 0);
    cmd.q_protocol_target_rad = -15.f;
    CHECK(h723_protocol_encode_motor(&cmd, &H723_PROTOCOL_DEV, &e) == H723_OUT_OF_RANGE);
    CHECK(memcmp(&e, &unchanged, sizeof(e)) == 0);
    cmd.q_protocol_target_rad = 0.f;
    cmd.torque_protocol_ff_nm = 55.f;
    CHECK(h723_protocol_encode_motor(&cmd, &H723_PROTOCOL_DEV, &e) == H723_OUT_OF_RANGE);
    cmd.torque_protocol_ff_nm = NAN;
    CHECK(h723_protocol_encode_motor(&cmd, &H723_PROTOCOL_DEV, &e) == H723_NONFINITE);
    for (i = 0; i < H723_AXIS_COUNT; ++i) {
        CHECK(h723_protocol_encode_enable((H723AxisId)i, &frame) == H723_OK);
        CHECK(frame.standard_id == H723_COMMAND_IDS[i] && frame.dlc == 8u);
        CHECK(frame.data[i < H723_LEG_COUNT ? 7 : 0] == (i < H723_LEG_COUNT ? 0xfc : 0x88));
        CHECK(h723_protocol_encode_disable((H723AxisId)i, &frame) == H723_OK);
        CHECK(frame.data[i < H723_LEG_COUNT ? 7 : 0] == (i < H723_LEG_COUNT ? 0xfd : 0x80));
    }
    memset(&frame, 0, sizeof(frame)); frame.standard_id = 0x12; frame.dlc = 8;
    frame.data[0] = 0x12; frame.data[1] = 0x80; frame.data[2] = 0;
    frame.data[3] = 0x80; frame.data[4] = 8; frame.data[5] = 0;
    frame.data[6] = 28; frame.data[7] = 24;
    CHECK(h723_protocol_decode_motor(&frame, 4000, 7, &f) == H723_OK);
    CHECK(f.axis == H723_AXIS_JIO && f.raw_status == 1 && f.rx_us == 4000 && f.rx_seq == 7);
    CHECK((f.fields_valid_mask & H723_FEEDBACK_TORQUE_REPORTED) != 0u && f.mos_temperature_c == 28.f);
    frame.data[0] = 0x91;
    CHECK(h723_protocol_decode_motor(&frame, 4001, 8, &f) == H723_INVALID);
    frame.data[0] = 0x92;
    CHECK(h723_protocol_decode_motor(&frame, 4002, 9, &f) == H723_OK && f.raw_status == 9);
    frame.standard_id = 0x144; frame.data[0] = 0xa2;
    frame.data[2] = 0; frame.data[3] = 0xfc; /* -1024 current codes */
    frame.data[4] = 0x18; frame.data[5] = 0xfc; /* -1000 deg/s */
    frame.data[6] = 0; frame.data[7] = 0x80;
    CHECK(h723_protocol_decode_motor(&frame, 8000, 2, &f) == H723_OK);
    CHECK(near(f.dq_protocol_rad_s, -1000.f * H723_PROTOCOL_DEV.lk_degree_to_rad));
    CHECK(near(f.current_reported_a, -8.25f) && fabsf(f.q_protocol_rad) < .001f);
    CHECK((f.fields_valid_mask & H723_FEEDBACK_TORQUE_REPORTED) == 0u);
    {
        H723ProtocolConfig custom = H723_PROTOCOL_DEV;
        custom.lk_amp_per_code *= .5f;
        CHECK(h723_protocol_decode_motor_config(&frame, &custom, 8001, 3, &f) == H723_OK);
        CHECK(near(f.current_reported_a, -4.125f));
    }
    frame.data[0] = 0x80;
    CHECK(h723_protocol_decode_motor(&frame, 9000, 3, &f) == H723_UNSUPPORTED);
    memset(&cmd, 0, sizeof(cmd)); cmd.axis = H723_AXIS_LEFT_WHEEL;
    cmd.mode = H723_LK_A1_TORQUE; cmd.torque_protocol_ff_nm = 2.42f;
    CHECK(h723_protocol_encode_motor(&cmd, &H723_PROTOCOL_DEV, &e) == H723_OK);
    CHECK(e.clipped_fields_mask == 0u && e.represented_torque_nm > 2.41f);
    cmd.torque_protocol_ff_nm = -2.42f;
    CHECK(h723_protocol_encode_motor(&cmd, &H723_PROTOCOL_DEV, &e) == H723_OK);
    CHECK(e.wire.data[5] == 0xfc && e.represented_torque_nm < -2.41f);
    cmd.mode = H723_LK_A2_VELOCITY; cmd.dq_protocol_target_rad_s = -1.f;
    CHECK(h723_protocol_encode_motor(&cmd, &H723_PROTOCOL_DEV, &e) == H723_OK);
    CHECK(e.encoded_codes[1] == (uint32_t)(int32_t)-5729 && e.wire.data[7] == 0xff);
    unchanged = e;
    cmd.dq_protocol_target_rad_s = 1e30f;
    CHECK(h723_protocol_encode_motor(&cmd, &H723_PROTOCOL_DEV, &e) == H723_OUT_OF_RANGE);
    CHECK(memcmp(&e, &unchanged, sizeof(e)) == 0);
    cmd.dq_protocol_target_rad_s = -1e30f;
    CHECK(h723_protocol_encode_motor(&cmd, &H723_PROTOCOL_DEV, &e) == H723_OUT_OF_RANGE);
    CHECK(memcmp(&e, &unchanged, sizeof(e)) == 0);
}

static void test_remote(void)
{
    H723RemoteState s;
    H723RcFrame f;
    H723RemoteRequests r;
    H723RemoteConfig c = {H723_REMOTE_MANUAL, .35f, .5f, .2f};
    uint8_t p[9] = {0,0x73,0x5a,0xff,0xff,128,128,128,128};
    h723_remote_reset(&s);
    p[3] = 0xf7u;
    CHECK(h723_ps2_decode(p, 100, 1, &f) == H723_OK);
    CHECK(h723_remote_update(&s, &f, &c, &r) == H723_OK && r.start_toggle_edge);
    p[2] = 0;
    CHECK(h723_ps2_decode(p, 101, 2, &f) == H723_INVALID && !f.valid);
    CHECK(h723_remote_update(&s, &f, &c, &r) == H723_INVALID && s.last_seq == 1);
    p[2] = 0x5a;
    CHECK(h723_ps2_decode(p, 100, 1, &f) == H723_OK);
    CHECK(h723_remote_update(&s, &f, &c, &r) == H723_STALE && !r.rc_valid);
    f.rx_seq++; f.rx_us++; f.pressed_buttons = 0;
    CHECK(h723_remote_update(&s, &f, &c, &r) == H723_OK);
    f.rx_seq++; f.rx_us++; f.pressed_buttons = (1u << 3) | (1u << 4) | (1u << 7) | (1u << 12) | (1u << 13);
    CHECK(h723_remote_update(&s, &f, &c, &r) == H723_OK);
    CHECK(r.start_toggle_edge && r.policy_request == H723_MODE_NONE);
    CHECK(r.command_vx_m_s == .35f && r.command_yaw_rad_s == .5f);
    f.rx_seq++; f.rx_us++; f.pressed_buttons = 0;
    CHECK(h723_remote_update(&s, &f, &c, &r) == H723_OK && r.command_vx_m_s == 0 && r.command_yaw_rad_s == 0);
    f.rx_seq++; f.rx_us++; f.pressed_buttons = (1u << 4) | (1u << 6) | (1u << 5) | (1u << 7);
    CHECK(h723_remote_update(&s, &f, &c, &r) == H723_OK && r.command_vx_m_s == 0 && r.command_yaw_rad_s == 0);
    f.rx_seq++; f.rx_us++; f.pressed_buttons = (1u << 12); c.switch_mode = H723_SENSOR_AUTO;
    CHECK(h723_remote_update(&s, &f, &c, &r) == H723_OK && r.policy_request == H723_MODE_NONE);
    f.valid = false; f.rx_seq++; f.rx_us++;
    CHECK(h723_remote_update(&s, &f, &c, &r) == H723_INVALID && s.last_seq != f.rx_seq);
}

static H723RemoteRequests remote_sample(H723RemoteState *state, uint16_t buttons)
{
    H723RemoteConfig config = {H723_REMOTE_MANUAL, .35f, .5f, .2f};
    H723RcFrame frame;
    H723RemoteRequests request;
    uint8_t packet[9] = {0,0x73,0x5a,0xff,0xff,128,128,128,128};
    uint16_t wire_buttons = (uint16_t)~buttons;
    packet[3] = (uint8_t)wire_buttons; packet[4] = (uint8_t)(wire_buttons >> 8);
    CHECK(h723_ps2_decode(packet, state->last_us + 10000u, state->last_seq + 1u, &frame) == H723_OK);
    CHECK(h723_remote_update(state, &frame, &config, &request) == H723_OK);
    return request;
}

static void test_remote_sessions(void)
{
    H723RemoteState state;
    H723RemotePending pending = {H723_MODE_NONE, 0};
    H723RemoteRequests request;
    H723ModeRequest taken;
    const uint16_t start = 1u << (H723_PSB_START - 1);
    const uint16_t triangle = 1u << (H723_PSB_TRIANGLE - 1);
    const uint16_t circle = 1u << (H723_PSB_CIRCLE - 1);
    h723_remote_reset(&state);

    request = remote_sample(&state, circle);
    CHECK(request.policy_request == H723_MODE_WALK);
    CHECK(h723_remote_pending_offer(&pending, false, 0, &request) == H723_OK);
    CHECK(pending.request == H723_MODE_NONE);
    request = remote_sample(&state, start | circle);
    CHECK(request.start_toggle_edge && request.policy_request == H723_MODE_NONE);
    CHECK(h723_remote_pending_offer(&pending, false, 0, &request) == H723_OK);
    CHECK(h723_remote_pending_take(&pending, true, 1, 1, &taken) == H723_OK && taken == H723_MODE_NONE);
    request = remote_sample(&state, circle);
    CHECK(!request.start_toggle_edge && request.policy_request == H723_MODE_NONE);
    CHECK(h723_remote_pending_offer(&pending, true, 1, &request) == H723_OK);
    CHECK(pending.request == H723_MODE_NONE);

    request = remote_sample(&state, 0);
    CHECK(h723_remote_pending_offer(&pending, true, 1, &request) == H723_OK);
    request = remote_sample(&state, circle);
    CHECK(request.policy_request == H723_MODE_WALK);
    CHECK(h723_remote_pending_offer(&pending, true, 1, &request) == H723_OK);
    request = remote_sample(&state, 0);
    CHECK(h723_remote_pending_offer(&pending, true, 1, &request) == H723_OK);
    CHECK(h723_remote_pending_take(&pending, true, 1, 1, &taken) == H723_OK && taken == H723_MODE_WALK);
    CHECK(h723_remote_pending_take(&pending, true, 1, 1, &taken) == H723_OK && taken == H723_MODE_NONE);

    request = remote_sample(&state, triangle);
    CHECK(h723_remote_pending_offer(&pending, true, 1, &request) == H723_OK);
    CHECK(pending.request == H723_MODE_RECOVERY);
    request = remote_sample(&state, start | circle);
    CHECK(request.start_toggle_edge && request.policy_request == H723_MODE_NONE);
    CHECK(h723_remote_pending_offer(&pending, true, 1, &request) == H723_OK);
    CHECK(pending.request == H723_MODE_NONE);
    CHECK(h723_remote_pending_take(&pending, false, 1, 1, &taken) == H723_OK && taken == H723_MODE_NONE);

    request = remote_sample(&state, 0);
    CHECK(h723_remote_pending_offer(&pending, false, 1, &request) == H723_OK);
    request = remote_sample(&state, start | triangle | circle);
    CHECK(request.start_toggle_edge && request.policy_request == H723_MODE_NONE);
    CHECK(h723_remote_pending_offer(&pending, false, 1, &request) == H723_OK);
    request = remote_sample(&state, triangle | circle);
    CHECK(request.policy_request == H723_MODE_NONE);
    CHECK(h723_remote_pending_offer(&pending, true, 2, &request) == H723_OK);
    CHECK(h723_remote_pending_take(&pending, true, 2, 2, &taken) == H723_OK && taken == H723_MODE_NONE);

    request = remote_sample(&state, 0);
    CHECK(h723_remote_pending_offer(&pending, true, 2, &request) == H723_OK);
    request = remote_sample(&state, circle);
    CHECK(h723_remote_pending_offer(&pending, true, 2, &request) == H723_OK);
    CHECK(pending.request == H723_MODE_WALK && pending.session_epoch == 2);
    CHECK(h723_remote_pending_take(&pending, true, 2, 1, &taken) == H723_OK && taken == H723_MODE_NONE);
    CHECK(pending.request == H723_MODE_WALK && pending.session_epoch == 2);
    CHECK(h723_remote_pending_take(&pending, false, 2, 2, &taken) == H723_OK && taken == H723_MODE_NONE);
    CHECK(pending.request == H723_MODE_WALK);
    CHECK(h723_remote_pending_take(&pending, true, 2, 2, &taken) == H723_OK && taken == H723_MODE_WALK);

    request = remote_sample(&state, 0);
    CHECK(h723_remote_pending_offer(&pending, true, 2, &request) == H723_OK);
    request = remote_sample(&state, triangle | circle);
    CHECK(request.policy_request == H723_MODE_RECOVERY);
    CHECK(h723_remote_pending_offer(&pending, true, 2, &request) == H723_OK);
    H723RemotePending saved = pending;
    request.rc_valid = false;
    CHECK(h723_remote_pending_offer(&pending, true, 2, &request) == H723_STALE);
    CHECK(memcmp(&pending, &saved, sizeof(pending)) == 0);
    request.rc_valid = true; request.policy_request = (H723ModeRequest)99;
    CHECK(h723_remote_pending_offer(&pending, true, 2, &request) == H723_INVALID);
    CHECK(memcmp(&pending, &saved, sizeof(pending)) == 0);
    CHECK(h723_remote_pending_offer(NULL, true, 2, &request) == H723_INVALID);
    CHECK(h723_remote_pending_take(NULL, true, 2, 2, &taken) == H723_INVALID);
    CHECK(h723_remote_pending_take(&pending, true, 3, 3, &taken) == H723_OK && taken == H723_MODE_NONE);
    CHECK(pending.request == H723_MODE_NONE && pending.session_epoch == 3);
}

/* Directly exercising the production transition API; no HAL implementation,
 * bus emulation, driver fake, hardware or execution timing is used here. */
static void finish_power(H723CanOwner *o, bool enabled, uint64_t *now)
{
    unsigned axis;
    for (axis = 0; axis < H723_AXIS_COUNT; ++axis) {
        H723CanAction a;
        *now += o->config.slot_us;
        CHECK(h723_can_owner_next_action(o, *now, &a) == H723_OK);
        CHECK(a.kind == H723_CAN_SEND_FRAME && a.purpose ==
            (enabled ? H723_CAN_PURPOSE_ENABLE : H723_CAN_PURPOSE_DISABLE));
        CHECK(h723_can_owner_report_result(o, a.token, H723_TX_ACCEPTED, *now) == H723_OK);
        CHECK(h723_can_owner_confirm_power(o, a.axis, enabled, *now, o->epoch) == H723_OK);
    }
}

static void test_owner(void)
{
    H723CanOwner o;
    H723CanOwnerConfig c = {100, 10000, 20000, {0}};
    H723CanAction a;
    H723MotorBatch b;
    uint64_t now = 0;
    uint32_t stale_token;
    unsigned axis;
    c.protocol = H723_PROTOCOL_DEV;
    CHECK(h723_can_owner_init(&o, &c) == H723_OK);
    CHECK(h723_can_owner_request_enable(&o, 1, now) == H723_BUSY);
    CHECK(h723_can_owner_next_action(&o, now, &a) == H723_OK && a.kind == H723_CAN_CANCEL_PENDING);
    CHECK(h723_can_owner_report_result(&o, a.token, H723_TX_ACCEPTED, now) == H723_OK);
    finish_power(&o, false, &now);
    CHECK(o.power_state == H723_CAN_STOPPED);
    CHECK(h723_can_owner_request_enable(&o, 1, now) == H723_OK);
    finish_power(&o, true, &now);
    CHECK(o.power_state == H723_CAN_ENABLED);
    memset(&b, 0, sizeof(b)); b.session_epoch = 1; b.control_version = 1;
    for (axis = 0; axis < H723_AXIS_COUNT; ++axis) {
        b.axes[axis].axis = (H723AxisId)axis;
        b.axes[axis].mode = axis < H723_LEG_COUNT ? H723_DM_MIT : H723_LK_A2_VELOCITY;
    }
    CHECK(h723_can_owner_publish(&o, &b) == H723_OK);
    CHECK(h723_can_owner_publish(&o, &b) == H723_STALE);
    b.control_version = 2; b.axes[3].q_protocol_target_rad = NAN;
    CHECK(h723_can_owner_publish(&o, &b) == H723_NONFINITE);
    CHECK(o.latest_batch.control_version == 1);
    now += 100;
    CHECK(h723_can_owner_next_action(&o, now, &a) == H723_OK && a.purpose == H723_CAN_PURPOSE_CONTROL);
    stale_token = a.token;
    h723_can_owner_request_stop(&o, now);
    CHECK(!o.have_batch && o.cancel_required);
    CHECK(h723_can_owner_report_result(&o, stale_token, H723_TX_ACCEPTED, now) == H723_STALE);
    CHECK(h723_can_owner_publish(&o, &b) == H723_BUSY);
    CHECK(h723_can_owner_next_action(&o, now, &a) == H723_OK && a.kind == H723_CAN_CANCEL_PENDING);
    CHECK(h723_can_owner_report_result(&o, a.token, H723_TX_ERROR, now) == H723_OK);
    now += 100;
    CHECK(h723_can_owner_next_action(&o, now, &a) == H723_OK && a.purpose == H723_CAN_PURPOSE_DISABLE);
    CHECK(h723_can_owner_report_result(&o, a.token, H723_TX_BUSY, now) == H723_OK);
    now += 30000;
    CHECK(h723_can_owner_next_action(&o, now, &a) == H723_OK && a.kind == H723_CAN_CANCEL_PENDING);
    CHECK(o.stop_deadline_exceeded && o.power_state == H723_CAN_STOPPING);
    CHECK(h723_can_owner_report_result(&o, a.token, H723_TX_ACCEPTED, now) == H723_OK);
    finish_power(&o, false, &now);
    CHECK(o.power_state == H723_CAN_STOPPED && o.stop_deadline_exceeded);
    CHECK(h723_can_owner_request_enable(&o, 1, now) == H723_STALE);
    CHECK(h723_can_owner_request_enable(&o, 2, now) == H723_OK);
    CHECK(h723_can_owner_confirm_power(&o, H723_AXIS_JIO, true, 0, 1) == H723_STALE);
}

/* Timestamped calls into the real owner: ideal 100us releases and immediate
 * transport submission results are an explicit input trace, not a HAL/bus
 * implementation or evidence of real delivery/MCU execution time. */
static unsigned replay_control_versions(uint32_t slot_us, bool torque_wheels)
{
    H723CanOwner o;
    H723CanOwnerConfig c = {slot_us, 100000, 2000000, {0}};
    H723CanAction a;
    H723MotorBatch b;
    uint32_t coverage[20] = {0};
    uint64_t previous[H723_AXIS_COUNT] = {0};
    uint64_t now = 0, start, max_interval = 0;
    unsigned axis, missing = 0;
    c.protocol = H723_PROTOCOL_DEV;
    CHECK(h723_can_owner_init(&o, &c) == H723_OK);
    CHECK(h723_can_owner_next_action(&o, now, &a) == H723_OK && a.kind == H723_CAN_CANCEL_PENDING);
    CHECK(h723_can_owner_report_result(&o, a.token, H723_TX_ACCEPTED, now) == H723_OK);
    finish_power(&o, false, &now);
    CHECK(h723_can_owner_request_enable(&o, 1, now) == H723_OK);
    finish_power(&o, true, &now);
    CHECK(o.power_state == H723_CAN_ENABLED);
    memset(&b, 0, sizeof(b)); b.session_epoch = 1;
    for (axis = 0; axis < H723_AXIS_COUNT; ++axis) {
        b.axes[axis].axis = (H723AxisId)axis;
        b.axes[axis].mode = axis < H723_LEG_COUNT ? H723_DM_MIT :
            torque_wheels ? H723_LK_A1_TORQUE : H723_LK_A2_VELOCITY;
    }
    start = now;
    for (uint64_t elapsed = 0; elapsed < 100000; elapsed += 100) {
        now = start + elapsed;
        if (elapsed % 5000 == 0) {
            b.control_version++;
            for (axis = 0; axis < H723_AXIS_COUNT; ++axis) {
                b.axes[axis].q_protocol_target_rad = .01f * (float)b.control_version;
                b.axes[axis].dq_protocol_target_rad_s = .02f * (float)b.control_version;
                b.axes[axis].torque_protocol_ff_nm = .001f * (float)b.control_version;
            }
            CHECK(h723_can_owner_publish(&o, &b) == H723_OK);
        }
        CHECK(h723_can_owner_next_action(&o, now, &a) == H723_OK);
        if (a.kind == H723_CAN_ACTION_NONE) continue;
        CHECK(a.kind == H723_CAN_SEND_FRAME && a.purpose == H723_CAN_PURPOSE_CONTROL);
        CHECK(a.control_version == b.control_version && a.session_epoch == 1);
        CHECK(a.frame.standard_id == o.latest_wire[a.axis].wire.standard_id &&
            memcmp(a.frame.data, o.latest_wire[a.axis].wire.data, 8) == 0);
        if (previous[a.axis]) {
            uint64_t interval = now - previous[a.axis];
            if (interval > max_interval) max_interval = interval;
        }
        previous[a.axis] = now;
        coverage[a.control_version - 1u] |= UINT32_C(1) << (unsigned)a.axis;
        CHECK(h723_can_owner_report_result(&o, a.token, H723_TX_ACCEPTED, now) == H723_OK);
    }
    for (unsigned version = 0; version < 20; ++version) {
        if (coverage[version] != H723_ALL_AXES) missing++;
        if (slot_us == 500u) CHECK(coverage[version] == H723_ALL_AXES);
    }
    CHECK(max_interval == (uint64_t)H723_AXIS_COUNT * slot_us);
    printf("owner trace slot=%u us wheel=%s: incomplete_versions=%u/20, max_axis_interval=%llu us\n",
        (unsigned)slot_us, torque_wheels ? "A1" : "A2", missing,
        (unsigned long long)max_interval);

    /* A BUSY is neither a transport acceptance nor a power confirmation.
     * STOP interrupts an outstanding control token before the next slot. */
    now += slot_us;
    CHECK(h723_can_owner_next_action(&o, now, &a) == H723_OK && a.purpose == H723_CAN_PURPOSE_CONTROL);
    uint64_t accepted = o.accepted_submissions, busy = o.busy_submissions;
    CHECK(h723_can_owner_report_result(&o, a.token, H723_TX_BUSY, now) == H723_OK);
    CHECK(o.accepted_submissions == accepted && o.busy_submissions == busy + 1u);
    now += slot_us;
    CHECK(h723_can_owner_next_action(&o, now, &a) == H723_OK && a.purpose == H723_CAN_PURPOSE_CONTROL);
    uint32_t stale = a.token;
    h723_can_owner_request_stop(&o, now);
    CHECK(!o.have_batch && o.cancel_required && o.power_submitted_mask == 0u);
    CHECK(h723_can_owner_report_result(&o, stale, H723_TX_ACCEPTED, now) == H723_STALE);
    CHECK(h723_can_owner_next_action(&o, now, &a) == H723_OK && a.kind == H723_CAN_CANCEL_PENDING);
    CHECK(h723_can_owner_report_result(&o, a.token, H723_TX_ACCEPTED, now) == H723_OK);
    CHECK(h723_can_owner_next_action(&o, now, &a) == H723_OK && a.purpose == H723_CAN_PURPOSE_DISABLE);
    H723AxisId stopped_axis = a.axis;
    accepted = o.accepted_submissions;
    CHECK(h723_can_owner_report_result(&o, a.token, H723_TX_BUSY, now) == H723_OK);
    CHECK(o.accepted_submissions == accepted && o.power_submitted_mask == 0u &&
        o.disabled_confirmed_mask == 0u);
    CHECK(h723_can_owner_confirm_power(&o, stopped_axis, false, now, o.epoch) == H723_STALE);
    return missing;
}

static void test_owner_control_timing(void)
{
    CHECK(replay_control_versions(1000, false) > 0u);
    CHECK(replay_control_versions(500, false) == 0u);
    CHECK(replay_control_versions(500, true) == 0u);
}

int main(void)
{
    test_axis(); test_wire(); test_remote(); test_remote_sessions(); test_owner(); test_owner_control_timing();
    printf("communication production checks: %u passed\n", checks);
    return 0;
}
