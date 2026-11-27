#include "h723_protocol.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <string.h>

const uint32_t H723_COMMAND_IDS[H723_AXIS_COUNT] = {2, 1, 3, 6, 0x144, 0x145};
const uint32_t H723_FEEDBACK_IDS[H723_AXIS_COUNT] = {0x12, 0x11, 0x13, 0x16, 0x144, 0x145};
const H723ProtocolConfig H723_PROTOCOL_DEV = {
    .32f, 124.1212121212121f, .008056640625f, 57.2957795131f, .0174532925f
};

H723Result h723_protocol_config_validate(const H723ProtocolConfig *c)
{
    if (!c) return H723_INVALID;
    if (!isfinite(c->lk_nm_per_amp) || !isfinite(c->lk_codes_per_amp) ||
        !isfinite(c->lk_amp_per_code) || !isfinite(c->lk_rad_to_degree) ||
        !isfinite(c->lk_degree_to_rad)) return H723_NONFINITE;
    if (c->lk_nm_per_amp <= 0.f || c->lk_codes_per_amp <= 0.f ||
        c->lk_amp_per_code <= 0.f || c->lk_rad_to_degree <= 0.f ||
        c->lk_degree_to_rad <= 0.f) return H723_OUT_OF_RANGE;
    return H723_OK;
}

static float decode_unsigned(uint32_t code, float lo, float hi, uint32_t maximum)
{
    return (float)code * (hi - lo) / (float)maximum + lo;
}

static int32_t signed_word(uint8_t low, uint8_t high)
{
    uint32_t word = (uint32_t)low | ((uint32_t)high << 8);
    return word >= 32768u ? (int32_t)word - 65536 : (int32_t)word;
}

H723Result h723_protocol_decode_motor_config(const H723CanFrame *frame,
    const H723ProtocolConfig *config, uint64_t rx_us, uint32_t seq,
    H723NativeMotorFeedback *out)
{
    H723NativeMotorFeedback decoded;
    H723Result validity = h723_protocol_config_validate(config);
    size_t i;
    const uint8_t *b;
    if (validity != H723_OK) return validity;
    if (!frame || !out || frame->dlc != 8 || frame->standard_id > 0x7ffu)
        return H723_INVALID;
    for (i = 0; i < H723_AXIS_COUNT && H723_FEEDBACK_IDS[i] != frame->standard_id; ++i) {}
    if (i == H723_AXIS_COUNT) return H723_UNSUPPORTED;
    memset(&decoded, 0, sizeof(decoded));
    decoded.axis = (H723AxisId)i; decoded.can_id = frame->standard_id;
    decoded.rx_seq = seq; decoded.rx_us = rx_us;
    memcpy(decoded.raw_bytes, frame->data, 8); b = frame->data;
    if (i < H723_LEG_COUNT) {
        if ((b[0] & 15u) != H723_COMMAND_IDS[i]) return H723_INVALID;
        uint32_t p = ((uint32_t)b[1] << 8) | b[2];
        uint32_t v = ((uint32_t)b[3] << 4) | (b[4] >> 4);
        uint32_t t = ((uint32_t)(b[4] & 15u) << 8) | b[5];
        decoded.raw_status = b[0] >> 4;
        decoded.q_protocol_rad = decode_unsigned(p, -12.5f, 12.5f, 65535);
        decoded.dq_protocol_rad_s = decode_unsigned(v, -45.f, 45.f, 4095);
        decoded.torque_reported_nm = decode_unsigned(t, -54.f, 54.f, 4095);
        decoded.mos_temperature_c = (float)b[6]; decoded.rotor_temperature_c = (float)b[7];
        decoded.fields_valid_mask = H723_FEEDBACK_POSITION | H723_FEEDBACK_VELOCITY |
            H723_FEEDBACK_TORQUE_REPORTED | H723_FEEDBACK_MOS_TEMPERATURE |
            H723_FEEDBACK_ROTOR_TEMPERATURE | H723_FEEDBACK_DRIVE_STATUS;
    } else {
        uint32_t encoder;
        /* 0x80/0x88 acknowledgements are not motion feedback. */
        if (b[0] != 0xa1u && b[0] != 0xa2u && b[0] != 0x9cu) return H723_UNSUPPORTED;
        encoder = (uint32_t)b[6] | ((uint32_t)b[7] << 8);
        decoded.raw_mode = b[0];
        decoded.q_protocol_rad = decode_unsigned(encoder, -3.14159265358979323846f,
                                                  3.14159265358979323846f, 65535);
        decoded.dq_protocol_rad_s = (float)signed_word(b[4], b[5]) * config->lk_degree_to_rad;
        decoded.current_reported_a = (float)signed_word(b[2], b[3]) * config->lk_amp_per_code;
        decoded.mos_temperature_c = (float)b[1];
        decoded.fields_valid_mask = H723_FEEDBACK_POSITION | H723_FEEDBACK_VELOCITY |
            H723_FEEDBACK_CURRENT_REPORTED | H723_FEEDBACK_MOS_TEMPERATURE;
    }
    *out = decoded;
    return H723_OK;
}

H723Result h723_protocol_decode_motor(const H723CanFrame *frame,
    uint64_t rx_us, uint32_t seq, H723NativeMotorFeedback *out)
{
    return h723_protocol_decode_motor_config(frame, &H723_PROTOCOL_DEV, rx_us, seq, out);
}

static uint32_t encode_unsigned(float value, float lo, float hi, uint32_t maximum)
{
    /* Float32 multiply before division, matching the source firmware. */
    return (uint32_t)((value - lo) * (float)maximum / (hi - lo));
}

static void put_u32_le(uint8_t *dst, uint32_t value)
{
    unsigned i;
    for (i = 0; i < 4; ++i) dst[i] = (uint8_t)(value >> (8u * i));
}

static bool finite_command(const H723NativeMotorCommand *c)
{
    return isfinite(c->q_protocol_target_rad) && isfinite(c->dq_protocol_target_rad_s) &&
        isfinite(c->torque_protocol_ff_nm) && isfinite(c->kp_protocol_nm_per_rad) &&
        isfinite(c->kd_protocol_nm_s_per_rad);
}

static H723Result validate_command(const H723NativeMotorCommand *c,
    const H723ProtocolConfig *config,bool source_target)
{
    H723Result result=h723_protocol_config_validate(config);
    if(result!=H723_OK) return result;
    if(!c || (unsigned)c->axis>=H723_AXIS_COUNT) return H723_INVALID;
    if(!finite_command(c)) return H723_NONFINITE;
    if((unsigned)c->axis<H723_LEG_COUNT) {
        if(c->mode!=H723_DM_MIT) return H723_UNSUPPORTED;
        if((!source_target && (c->q_protocol_target_rad < -12.5f || c->q_protocol_target_rad > 12.5f)) ||
            c->dq_protocol_target_rad_s < -45.f || c->dq_protocol_target_rad_s > 45.f ||
            c->torque_protocol_ff_nm < -54.f || c->torque_protocol_ff_nm > 54.f ||
            c->kp_protocol_nm_per_rad < 0.f || c->kp_protocol_nm_per_rad > 500.f ||
            c->kd_protocol_nm_s_per_rad < 0.f || c->kd_protocol_nm_s_per_rad > 5.f)
            return H723_OUT_OF_RANGE;
    } else if(c->mode==H723_LK_A2_VELOCITY) {
        float raw=(c->dq_protocol_target_rad_s*config->lk_rad_to_degree)*100.f;
        if(!source_target && (!isfinite(raw) || (double)raw < -2147483648. || (double)raw > 2147483647.))
            return H723_OUT_OF_RANGE;
    } else if(c->mode==H723_LK_A1_TORQUE) {
        float raw=(c->torque_protocol_ff_nm/config->lk_nm_per_amp)*config->lk_codes_per_amp;
        if(!isfinite(raw) || raw < -2048.f || raw > 2048.f) return H723_OUT_OF_RANGE;
    } else return H723_UNSUPPORTED;
    return H723_OK;
}

H723Result h723_protocol_validate_motor_command(const H723NativeMotorCommand *c,
    const H723ProtocolConfig *config)
{ return validate_command(c,config,false); }

static H723Result encode_motor(const H723NativeMotorCommand *c,
    const H723ProtocolConfig *config,H723QuantizationEvidence *out,bool source_target)
{
    H723QuantizationEvidence e;
    H723Result result = validate_command(c,config,source_target);
    uint8_t *b;
    if (result != H723_OK) return result;
    if (!out) return H723_INVALID;
    memset(&e, 0, sizeof(e)); e.axis = c->axis;
    e.wire.standard_id = H723_COMMAND_IDS[c->axis]; e.wire.dlc = 8; b = e.wire.data;
    if ((unsigned)c->axis < H723_LEG_COUNT) {
        uint32_t p, v, t, kp, kd;
        float q = c->q_protocol_target_rad;
        if(source_target) {
            q=fmaxf(-12.5f,fminf(12.5f,q));
            if(q!=c->q_protocol_target_rad) e.clipped_fields_mask|=H723_QUANT_POSITION;
        }
        p = encode_unsigned(q, -12.5f, 12.5f, 65535);
        v = encode_unsigned(c->dq_protocol_target_rad_s, -45.f, 45.f, 4095);
        t = encode_unsigned(c->torque_protocol_ff_nm, -54.f, 54.f, 4095);
        kp = encode_unsigned(c->kp_protocol_nm_per_rad, 0.f, 500.f, 4095);
        kd = encode_unsigned(c->kd_protocol_nm_s_per_rad, 0.f, 5.f, 4095);
        b[0] = (uint8_t)(p >> 8); b[1] = (uint8_t)p;
        b[2] = (uint8_t)(v >> 4); b[3] = (uint8_t)((v & 15u) << 4) | (uint8_t)(kp >> 8);
        b[4] = (uint8_t)kp; b[5] = (uint8_t)(kd >> 4);
        b[6] = (uint8_t)((kd & 15u) << 4) | (uint8_t)(t >> 8); b[7] = (uint8_t)t;
        e.encoded_codes[0] = p; e.encoded_codes[1] = v; e.encoded_codes[2] = t;
        e.encoded_codes[3] = kp; e.encoded_codes[4] = kd;
        e.represented_q_rad = decode_unsigned(p, -12.5f, 12.5f, 65535);
        e.represented_dq_rad_s = decode_unsigned(v, -45.f, 45.f, 4095);
        e.represented_torque_nm = decode_unsigned(t, -54.f, 54.f, 4095);
        e.represented_kp = decode_unsigned(kp, 0.f, 500.f, 4095);
        e.represented_kd = decode_unsigned(kd, 0.f, 5.f, 4095);
    } else if (c->mode == H723_LK_A2_VELOCITY) {
        float raw_float = (c->dq_protocol_target_rad_s * config->lk_rad_to_degree) * 100.f;
        double raw = (double)raw_float;
        int32_t code;
        if(source_target) {
            double bounded=fmax(-2147483648.,fmin(2147483647.,raw));
            if(bounded!=raw) e.clipped_fields_mask|=H723_QUANT_VELOCITY;
            raw=bounded;
        }
        code = (int32_t)raw;
        b[0] = 0xa2; put_u32_le(&b[4], (uint32_t)code);
        e.encoded_codes[1] = (uint32_t)code;
        e.represented_dq_rad_s = (float)((double)code * (3.14159265358979323846 / 18000.));
    } else if (c->mode == H723_LK_A1_TORQUE) {
        float raw = (c->torque_protocol_ff_nm / config->lk_nm_per_amp) * config->lk_codes_per_amp;
        int32_t code;
        code = (int32_t)raw;
        b[0] = 0xa1; b[4] = (uint8_t)(uint32_t)code; b[5] = (uint8_t)((uint32_t)code >> 8);
        e.encoded_codes[2] = (uint32_t)code;
        e.represented_torque_nm = (float)code * config->lk_amp_per_code * config->lk_nm_per_amp;
    } else return H723_UNSUPPORTED;
    *out = e;
    return H723_OK;
}

H723Result h723_protocol_encode_motor(const H723NativeMotorCommand *c,
    const H723ProtocolConfig *config,H723QuantizationEvidence *out)
{ return encode_motor(c,config,out,false); }

H723Result h723_protocol_encode_source_target(const H723NativeMotorCommand *c,
    const H723ProtocolConfig *config,H723QuantizationEvidence *out)
{ return encode_motor(c,config,out,true); }

static H723Result encode_power(H723AxisId axis, bool enable, H723CanFrame *out)
{
    H723CanFrame frame;
    if (!out || (unsigned)axis >= H723_AXIS_COUNT) return H723_INVALID;
    memset(&frame, 0, sizeof(frame)); frame.standard_id = H723_COMMAND_IDS[axis]; frame.dlc = 8;
    if ((unsigned)axis < H723_LEG_COUNT) {
        memset(frame.data, 0xff, 7); frame.data[7] = enable ? 0xfc : 0xfd;
    } else frame.data[0] = enable ? 0x88 : 0x80;
    *out = frame;
    return H723_OK;
}

H723Result h723_protocol_encode_enable(H723AxisId axis, H723CanFrame *out)
{ return encode_power(axis, true, out); }
H723Result h723_protocol_encode_disable(H723AxisId axis, H723CanFrame *out)
{ return encode_power(axis, false, out); }

uint32_t h723_crc32(const void *bytes, size_t length)
{
    const uint8_t *p = (const uint8_t *)bytes;
    uint32_t crc = UINT32_MAX;
    size_t i;
    if (!p && length) return 0;
    for (i = 0; i < length; ++i) {
        unsigned bit;
        crc ^= p[i];
        for (bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xedb88320u & (uint32_t)-(int32_t)(crc & 1u));
    }
    return crc ^ UINT32_MAX;
}
