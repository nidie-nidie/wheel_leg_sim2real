#ifndef H723_TYPES_H
#define H723_TYPES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { H723_AXIS_COUNT = 6, H723_LEG_COUNT = 4, H723_ALL_AXES = 0x3f };

typedef enum {
    H723_AXIS_JIO = 0, H723_AXIS_JIJ, H723_AXIS_JAG,
    H723_AXIS_JAB, H723_AXIS_LEFT_WHEEL, H723_AXIS_RIGHT_WHEEL
} H723AxisId;

typedef enum { H723_FAMILY_FUDAN = 0, H723_FAMILY_SCUT = 1 } H723Family;
typedef enum { H723_SENSOR_AUTO = 0, H723_REMOTE_MANUAL = 1 } H723SwitchMode;
typedef enum {
    H723_OK = 0, H723_INVALID, H723_NONFINITE, H723_OUT_OF_RANGE,
    H723_UNSUPPORTED, H723_STALE, H723_BUSY, H723_IO_ERROR
} H723Result;

typedef struct {
    uint32_t standard_id;
    uint8_t dlc;
    uint8_t data[8];
} H723CanFrame;

typedef enum {
    H723_PROTOCOL_OUTPUT_SHAFT = 0, H723_PROTOCOL_ROTOR_SHAFT = 1
} H723ProtocolBasis;

typedef struct {
    int8_t sign;
    float zero_protocol_rad;
    float protocol_rad_per_model_rad;
    H723ProtocolBasis position_basis;
    H723ProtocolBasis torque_basis;
    uint32_t verified_mask;
} H723AxisCalibration;

enum {
    H723_FEEDBACK_POSITION = 1u << 0,
    H723_FEEDBACK_VELOCITY = 1u << 1,
    H723_FEEDBACK_TORQUE_REPORTED = 1u << 2,
    H723_FEEDBACK_CURRENT_REPORTED = 1u << 3,
    H723_FEEDBACK_MOS_TEMPERATURE = 1u << 4,
    H723_FEEDBACK_ROTOR_TEMPERATURE = 1u << 5,
    H723_FEEDBACK_DRIVE_STATUS = 1u << 6
};

typedef struct {
    H723AxisId axis;
    uint32_t can_id;
    uint32_t rx_seq;
    uint64_t rx_us;
    uint32_t fields_valid_mask;
    uint8_t raw_status;
    uint8_t raw_mode;
    uint8_t raw_bytes[8];
    float q_protocol_rad;
    float dq_protocol_rad_s;
    float torque_reported_nm;
    float current_reported_a;
    float mos_temperature_c;
    float rotor_temperature_c;
} H723NativeMotorFeedback;

typedef struct {
    uint32_t rx_seq;
    uint64_t rx_us;
    uint16_t pressed_buttons;
    uint8_t analog_rx, analog_ry, analog_lx, analog_ly;
    uint8_t raw_mode;
    bool valid;
} H723RcFrame;

typedef enum {
    H723_MODE_NONE = 0, H723_MODE_RECOVERY = 1, H723_MODE_WALK = 2
} H723ModeRequest;

typedef struct {
    uint32_t source_seq;
    uint64_t source_us;
    bool start_toggle_edge;
    H723ModeRequest policy_request;
    float command_vx_m_s;
    float command_yaw_rad_s;
    float command_height_m;
    bool rc_valid;
} H723RemoteRequests;

typedef enum {
    H723_DM_MIT = 0, H723_LK_A1_TORQUE = 1, H723_LK_A2_VELOCITY = 2
} H723NativeControlMode;

/* All fields are native protocol coordinates, after the explicit axis map. */
typedef struct {
    H723AxisId axis;
    H723NativeControlMode mode;
    float q_protocol_target_rad;
    float dq_protocol_target_rad_s;
    float torque_protocol_ff_nm;
    float kp_protocol_nm_per_rad;
    float kd_protocol_nm_s_per_rad;
} H723NativeMotorCommand;

typedef struct {
    uint32_t session_epoch;
    uint32_t control_version;
    uint64_t prepared_us;
    H723NativeMotorCommand axes[H723_AXIS_COUNT];
} H723MotorBatch;

enum {
    H723_QUANT_POSITION = 1u << 0,
    H723_QUANT_VELOCITY = 1u << 1,
    H723_QUANT_TORQUE = 1u << 2,
    H723_QUANT_KP = 1u << 3,
    H723_QUANT_KD = 1u << 4
};

typedef struct {
    H723AxisId axis;
    uint32_t clipped_fields_mask;
    uint32_t encoded_codes[5];
    float represented_q_rad;
    float represented_dq_rad_s;
    float represented_torque_nm;
    float represented_kp;
    float represented_kd;
    H723CanFrame wire;
} H723QuantizationEvidence;

/* ACCEPTED only means accepted by the transport. It never proves execution. */
typedef enum {
    H723_TX_ACCEPTED = 0, H723_TX_BUSY = 1, H723_TX_ERROR = 2
} H723TransportResult;

#ifdef __cplusplus
}
#endif
#endif
