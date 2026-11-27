#include "h723_can_owner.h"
#include <string.h>

static bool sequence_after(uint32_t next, uint32_t previous)
{
    uint32_t delta = next - previous;
    return delta != 0u && delta < UINT32_C(0x80000000);
}

H723Result h723_can_owner_init(H723CanOwner *owner,
    const H723CanOwnerConfig *config)
{
    if (owner == NULL || config == NULL || config->slot_us == 0u ||
        config->power_retry_us == 0u || config->stop_deadline_us == 0u ||
        h723_protocol_config_validate(&config->protocol) != H723_OK)
        return H723_INVALID;
    memset(owner, 0, sizeof(*owner));
    owner->config = *config;
    /* Startup is unconfirmed STOPPING, never an assumed hardware disable. */
    owner->power_state = H723_CAN_STOPPING;
    owner->cancel_required = true;
    return H723_OK;
}

H723Result h723_can_owner_request_enable(H723CanOwner *owner,
    uint32_t new_epoch, uint64_t now_us)
{
    if (owner == NULL) return H723_INVALID;
    if (owner->power_state != H723_CAN_STOPPED || owner->cancel_required ||
        owner->action_pending || owner->disabled_confirmed_mask != H723_ALL_AXES)
        return H723_BUSY;
    if (!sequence_after(new_epoch, owner->epoch)) return H723_STALE;
    owner->epoch = new_epoch;
    owner->generation++;
    owner->power_state = H723_CAN_ENABLING;
    owner->request_us = now_us;
    owner->enabled_confirmed_mask = 0u;
    owner->disabled_confirmed_mask = 0u;
    owner->power_submitted_mask = 0u;
    owner->have_batch = false;
    owner->next_axis = 0u;
    owner->next_slot_us = now_us;
    owner->stop_deadline_exceeded = false;
    memset(owner->next_power_us, 0, sizeof(owner->next_power_us));
    return H723_OK;
}

void h723_can_owner_request_stop(H723CanOwner *owner, uint64_t now_us)
{
    if (owner == NULL) return;
    if (owner->power_state == H723_CAN_STOPPING) return;
    owner->generation++;
    owner->power_state = H723_CAN_STOPPING;
    owner->request_us = now_us;
    owner->enabled_confirmed_mask = 0u;
    owner->disabled_confirmed_mask = 0u;
    owner->power_submitted_mask = 0u;
    owner->have_batch = false;
    owner->action_pending = false;
    owner->cancel_required = true;
    owner->cancel_submitted = false;
    owner->cancel_retry_us = now_us;
    owner->next_slot_us = now_us;
    owner->stop_deadline_exceeded = false;
    memset(owner->next_power_us, 0, sizeof(owner->next_power_us));
}

H723Result h723_can_owner_publish(H723CanOwner *owner,
    const H723MotorBatch *batch)
{
    H723QuantizationEvidence wire[H723_AXIS_COUNT];
    size_t axis;
    if (owner == NULL || batch == NULL) return H723_INVALID;
    if (owner->power_state != H723_CAN_ENABLED) return H723_BUSY;
    if (batch->session_epoch != owner->epoch) return H723_STALE;
    if (owner->have_batch &&
        !sequence_after(batch->control_version, owner->latest_batch.control_version))
        return H723_STALE;
    for (axis = 0; axis < H723_AXIS_COUNT; ++axis) {
        H723Result result;
        if (batch->axes[axis].axis != (H723AxisId)axis) return H723_INVALID;
        result = h723_protocol_encode_motor(&batch->axes[axis],
            &owner->config.protocol, &wire[axis]);
        if (result != H723_OK) return result;
    }
    owner->latest_batch = *batch;
    memcpy(owner->latest_wire, wire, sizeof(wire));
    owner->have_batch = true;
    return H723_OK;
}

H723Result h723_can_owner_confirm_power(H723CanOwner *owner, H723AxisId axis,
    bool enabled, uint64_t evidence_us, uint32_t session_epoch)
{
    uint32_t bit;
    if (owner == NULL || (unsigned)axis >= H723_AXIS_COUNT) return H723_INVALID;
    if (session_epoch != owner->epoch || evidence_us < owner->request_us)
        return H723_STALE;
    bit = UINT32_C(1) << (unsigned)axis;
    if ((owner->power_submitted_mask & bit) == 0u) return H723_STALE;
    if (enabled && owner->power_state == H723_CAN_ENABLING) {
        owner->enabled_confirmed_mask |= bit;
        if (owner->enabled_confirmed_mask == H723_ALL_AXES)
            owner->power_state = H723_CAN_ENABLED;
    } else if (!enabled && owner->power_state == H723_CAN_STOPPING) {
        owner->disabled_confirmed_mask |= bit;
        if (owner->disabled_confirmed_mask == H723_ALL_AXES &&
            !owner->cancel_required) owner->power_state = H723_CAN_STOPPED;
    } else return H723_INVALID;
    return H723_OK;
}

static void start_action(H723CanOwner *owner, H723CanAction *action,
    H723CanAction *out)
{
    owner->token_counter++;
    if (owner->token_counter == 0u) owner->token_counter++;
    action->token = owner->token_counter;
    action->session_epoch = owner->epoch;
    owner->pending = *action;
    owner->action_pending = true;
    *out = *action;
}

H723Result h723_can_owner_next_action(H723CanOwner *owner, uint64_t now_us,
    H723CanAction *out)
{
    H723CanAction action;
    uint32_t offset;
    if (owner == NULL || out == NULL) return H723_INVALID;
    memset(out, 0, sizeof(*out));
    if (owner->power_state == H723_CAN_STOPPING &&
        now_us >= owner->request_us &&
        now_us - owner->request_us >= owner->config.stop_deadline_us)
        owner->stop_deadline_exceeded = true;
    if (owner->action_pending) return H723_BUSY;
    memset(&action, 0, sizeof(action));
    if (owner->cancel_required && now_us >= owner->cancel_retry_us) {
        action.kind = H723_CAN_CANCEL_PENDING;
        start_action(owner, &action, out);
        return H723_OK;
    }
    if (now_us < owner->next_slot_us) return H723_OK;
    if (owner->power_state == H723_CAN_STOPPING ||
        owner->power_state == H723_CAN_ENABLING) {
        const bool enabling = owner->power_state == H723_CAN_ENABLING;
        uint32_t confirmed = enabling ? owner->enabled_confirmed_mask :
            owner->disabled_confirmed_mask;
        for (offset = 0; offset < H723_AXIS_COUNT; ++offset) {
            uint32_t axis = (owner->next_axis + offset) % H723_AXIS_COUNT;
            if ((confirmed & (UINT32_C(1) << axis)) != 0u ||
                now_us < owner->next_power_us[axis]) continue;
            action.kind = H723_CAN_SEND_FRAME;
            action.axis = (H723AxisId)axis;
            action.purpose = enabling ? H723_CAN_PURPOSE_ENABLE :
                H723_CAN_PURPOSE_DISABLE;
            if (enabling) h723_protocol_encode_enable(action.axis, &action.frame);
            else h723_protocol_encode_disable(action.axis, &action.frame);
            start_action(owner, &action, out);
            return H723_OK;
        }
    } else if (owner->power_state == H723_CAN_ENABLED && owner->have_batch) {
        action.kind = H723_CAN_SEND_FRAME;
        action.purpose = H723_CAN_PURPOSE_CONTROL;
        action.axis = (H723AxisId)owner->next_axis;
        action.control_version = owner->latest_batch.control_version;
        action.frame = owner->latest_wire[owner->next_axis].wire;
        start_action(owner, &action, out);
    }
    return H723_OK;
}

H723Result h723_can_owner_report_result(H723CanOwner *owner, uint32_t token,
    H723TransportResult result, uint64_t now_us)
{
    H723CanAction action;
    if (owner == NULL || (unsigned)result > H723_TX_ERROR) return H723_INVALID;
    if (!owner->action_pending || token != owner->pending.token) return H723_STALE;
    action = owner->pending;
    owner->action_pending = false;
    if (result == H723_TX_ACCEPTED) owner->accepted_submissions++;
    else if (result == H723_TX_BUSY) owner->busy_submissions++;
    else owner->failed_submissions++;
    if (action.kind == H723_CAN_CANCEL_PENDING) {
        owner->cancel_submitted = result == H723_TX_ACCEPTED;
        /* Adapter ACCEPTED here must mean all prior queued TX requests were
         * actually canceled/quiesced, not merely an asynchronous abort call. */
        if (result == H723_TX_ACCEPTED) {
            owner->cancel_required = false;
            if (owner->disabled_confirmed_mask == H723_ALL_AXES)
                owner->power_state = H723_CAN_STOPPED;
        } else owner->cancel_retry_us = now_us + owner->config.power_retry_us;
    } else {
        owner->next_slot_us = now_us + owner->config.slot_us;
        owner->next_axis = ((uint32_t)action.axis + 1u) % H723_AXIS_COUNT;
        if (action.purpose != H723_CAN_PURPOSE_CONTROL) {
            owner->next_power_us[action.axis] = now_us + owner->config.power_retry_us;
            if (result == H723_TX_ACCEPTED)
                owner->power_submitted_mask |= UINT32_C(1) << (unsigned)action.axis;
        }
    }
    return H723_OK;
}
