#ifndef H723_CAN_OWNER_H
#define H723_CAN_OWNER_H
#include "h723_protocol.h"

typedef enum {
    H723_CAN_STOPPED = 0, H723_CAN_ENABLING, H723_CAN_ENABLED, H723_CAN_STOPPING
} H723CanPowerState;
typedef enum {
    H723_CAN_ACTION_NONE = 0, H723_CAN_CANCEL_PENDING, H723_CAN_SEND_FRAME
} H723CanActionKind;
typedef enum {
    H723_CAN_PURPOSE_NONE = 0, H723_CAN_PURPOSE_ENABLE,
    H723_CAN_PURPOSE_DISABLE, H723_CAN_PURPOSE_CONTROL
} H723CanPurpose;
typedef struct {
    uint32_t slot_us;
    uint32_t power_retry_us;
    uint32_t stop_deadline_us;
    H723ProtocolConfig protocol;
} H723CanOwnerConfig;
typedef struct {
    H723CanActionKind kind;
    H723CanPurpose purpose;
    uint32_t token;
    uint32_t session_epoch;
    uint32_t control_version;
    H723AxisId axis;
    H723CanFrame frame;
} H723CanAction;
/* Single-owner production state. All APIs run in one task/critical section. */
typedef struct {
    H723CanOwnerConfig config;
    H723CanPowerState power_state;
    uint32_t epoch;
    uint32_t generation;
    uint32_t token_counter;
    uint32_t enabled_confirmed_mask;
    uint32_t disabled_confirmed_mask;
    uint32_t power_submitted_mask;
    uint32_t next_axis;
    uint64_t request_us;
    uint64_t next_slot_us;
    uint64_t next_power_us[H723_AXIS_COUNT];
    uint64_t cancel_retry_us;
    uint64_t accepted_submissions;
    uint64_t busy_submissions;
    uint64_t failed_submissions;
    bool cancel_required;
    bool cancel_submitted;
    bool stop_deadline_exceeded;
    bool have_batch;
    bool action_pending;
    H723MotorBatch latest_batch;
    H723QuantizationEvidence latest_wire[H723_AXIS_COUNT];
    H723CanAction pending;
} H723CanOwner;

H723Result h723_can_owner_init(H723CanOwner *owner,
    const H723CanOwnerConfig *config);
H723Result h723_can_owner_request_enable(H723CanOwner *owner,
    uint32_t new_epoch, uint64_t now_us);
void h723_can_owner_request_stop(H723CanOwner *owner, uint64_t now_us);
H723Result h723_can_owner_publish(H723CanOwner *owner,
    const H723MotorBatch *batch);
/* A transport submission is not motor power confirmation. This API accepts
 * only independently decoded, current feedback/ACK evidence from the adapter. */
H723Result h723_can_owner_confirm_power(H723CanOwner *owner, H723AxisId axis,
    bool enabled, uint64_t evidence_us, uint32_t session_epoch);
H723Result h723_can_owner_next_action(H723CanOwner *owner, uint64_t now_us,
    H723CanAction *out);
H723Result h723_can_owner_report_result(H723CanOwner *owner, uint32_t token,
    H723TransportResult result, uint64_t now_us);
#endif
