#ifndef H723_PROTOCOL_H
#define H723_PROTOCOL_H
#include "h723_types.h"

typedef struct {
    float lk_nm_per_amp;
    float lk_codes_per_amp;
    float lk_amp_per_code;
    float lk_rad_to_degree;
    float lk_degree_to_rad;
} H723ProtocolConfig;

extern const H723ProtocolConfig H723_PROTOCOL_DEV;
extern const uint32_t H723_COMMAND_IDS[H723_AXIS_COUNT];
extern const uint32_t H723_FEEDBACK_IDS[H723_AXIS_COUNT];

H723Result h723_protocol_config_validate(const H723ProtocolConfig *config);
H723Result h723_protocol_validate_motor_command(const H723NativeMotorCommand *command,
    const H723ProtocolConfig *config);
H723Result h723_protocol_decode_motor(const H723CanFrame *frame,
    uint64_t rx_us, uint32_t axis_rx_seq, H723NativeMotorFeedback *out);
H723Result h723_protocol_decode_motor_config(const H723CanFrame *frame,
    const H723ProtocolConfig *config, uint64_t rx_us, uint32_t axis_rx_seq,
    H723NativeMotorFeedback *out);
H723Result h723_protocol_encode_motor(const H723NativeMotorCommand *command,
    const H723ProtocolConfig *config, H723QuantizationEvidence *out);
/* Source target entry: retain only trained MIT position / LK A2 int32 saturation. */
H723Result h723_protocol_encode_source_target(const H723NativeMotorCommand *command,
    const H723ProtocolConfig *config, H723QuantizationEvidence *out);
H723Result h723_protocol_encode_enable(H723AxisId axis, H723CanFrame *out);
H723Result h723_protocol_encode_disable(H723AxisId axis, H723CanFrame *out);
uint32_t h723_crc32(const void *bytes, size_t length);
#endif
