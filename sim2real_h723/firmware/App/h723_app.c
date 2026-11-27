#include "h723_app.h"
#include "h723_ai.h"
#include "h723_board.h"
#include "h723_remote.h"
#include "h723_geometry.h"
#include "h723_response.h"
#include "h723_observation.h"
#include "h723_estimator.h"
#include "h723_axis_map.h"
#include "h723_model_contract.h"
#include "h723_usb.h"
#include "usbd_cdc_if.h"
#include "usb_device.h"
#include "main.h"
#include "FreeRTOS.h"
#include "task.h"
#include <math.h>
#include <stdatomic.h>
#include <string.h>

#ifndef H723_BUILD_FAMILY
#error Missing build family
#endif
#ifndef H723_BUILD_SWITCH_MODE
#error Missing build switch mode
#endif

extern const uint8_t H723_SensorGeometryStart[],H723_SensorGeometryEnd[];
extern const uint8_t H723_ManifestStart[],H723_ManifestEnd[];
static H723RemoteState remote_state;
static H723RemoteRequests remote_requests;
static H723RemotePending pending_policy_request;
static H723MotorBatch mailbox;
static uint32_t start_epoch;
static bool start_flag,mailbox_ready;
static _Atomic(bool) control_fault,usb_ready,log_recording;
static TaskHandle_t log_task_handle;
static H723Observations observations;
static H723Response response;
static H723Controller controller;
static H723SensorGeometry sensor_geometry;
static H723W25 flash;
/* 日志及队列不占用推理arena；物理分区由scatter和实际map检查。 */
static hlog_store_t store;
static H723Usb usb;
static uint8_t log_queue[128*120];
static uint32_t log_sequence;
static _Atomic(uint32_t) log_generation;

bool H723_AppRunning(void)
{
    taskENTER_CRITICAL();bool running=start_flag;taskEXIT_CRITICAL();
    return running;
}
void H723_AppRemoteFrame(const H723RcFrame *frame)
{
    const H723RemoteConfig config={(H723SwitchMode)H723_BUILD_SWITCH_MODE,.35f,.5f,.2f};
    H723RemoteRequests next;
    if(h723_remote_update(&remote_state,frame,&config,&next)!=H723_OK) return;
    taskENTER_CRITICAL();
    if(h723_remote_pending_offer(&pending_policy_request,start_flag,start_epoch,&next)!=H723_OK) {
        taskEXIT_CRITICAL();return;
    }
    remote_requests=next;
    if(next.start_toggle_edge) {
        start_flag=!start_flag;mailbox_ready=false;
        if(start_flag) {start_epoch++;atomic_store(&control_fault,false);}
    }
    taskEXIT_CRITICAL();
}
bool H723_AppControlBatch(H723MotorBatch *out)
{
    taskENTER_CRITICAL();bool available=start_flag && mailbox_ready;
    if(available) *out=mailbox;
    taskEXIT_CRITICAL();return available;
}
void H723_LOG_IO_IRQ(void)
{
    BaseType_t wake=pdFALSE;
    if(log_task_handle) vTaskNotifyGiveFromISR(log_task_handle,&wake);
    portYIELD_FROM_ISR(wake);
}

static H723Result sensors(const H723BoardSnapshot *b,uint32_t frame,H723SensorFrame *s,H723Geometry *g)
{
    memset(s,0,sizeof(*s));s->sampled_us=H723_NowUS();s->imu_us=b->imu_us;s->frame_id=frame;
    for(unsigned i=0;i<6;i++) {
        float unused;
        /* Actor 只消费 q/dq，辅助转矩参数不消费遥测；未知轮转矩仍保留在原始快照。 */
        H723Result r=h723_axis_feedback_to_model(&H723_HARDWARE.axes[i],b->motors[i].q_protocol_rad,
            b->motors[i].dq_protocol_rad_s,0.f,
            s->motor_q+i,s->motor_dq+i,&unused);
        if(r!=H723_OK) return r;
    }
    H723Result r=h723_geometry_forward(s->motor_q,g);if(r!=H723_OK) return r;
    memcpy(s->virtual_q,g->virtual_q,sizeof(s->virtual_q));
    r=h723_geometry_velocity(g,s->motor_dq,s->virtual_dq);if(r!=H723_OK) return r;
    memcpy(s->gyro,b->gyro,sizeof(s->gyro));memcpy(s->gravity_down,b->gravity_down,sizeof(s->gravity_down));
    s->imu_valid=b->imu_valid;s->encoders_valid=true;return H723_OK;
}

static H723Result make_batch(const H723SensorFrame *s,const H723Geometry *g,uint32_t epoch,uint32_t version,H723MotorBatch *batch)
{
    float effort[6]={0},native_targets[6];memcpy(native_targets,controller.blended_targets,sizeof(native_targets));
    native_targets[5]=-native_targets[5];
    if(H723_BUILD_FAMILY==H723_FAMILY_FUDAN) {
        float q[6];memcpy(q,s->virtual_q,16);q[4]=s->motor_q[4];q[5]=s->motor_q[5];
        H723Result r=h723_response_compute(&response,native_targets,q,s->virtual_dq);if(r!=H723_OK) return r;
        r=h723_geometry_torque(g,response.effort,effort);if(r!=H723_OK) return r;
        for(unsigned i=0;i<6;i++) {float limit=i<4?18.f:2.42f;effort[i]=fmaxf(-limit,fminf(limit,effort[i]));}
    }
    memset(batch,0,sizeof(*batch));batch->session_epoch=epoch;batch->control_version=version;batch->prepared_us=H723_NowUS();
    for(unsigned i=0;i<6;i++) {
        H723NativeMotorCommand *c=&batch->axes[i];c->axis=(H723AxisId)i;
        c->mode=i<4?H723_DM_MIT:H723_BUILD_FAMILY==H723_FAMILY_FUDAN?H723_LK_A1_TORQUE:H723_LK_A2_VELOCITY;
        float q=H723_BUILD_FAMILY==H723_FAMILY_SCUT && i<4?native_targets[i]:0.f;
        float dq=H723_BUILD_FAMILY==H723_FAMILY_SCUT && i>=4?native_targets[i]:0.f;
        H723Result r=h723_axis_targets_to_protocol(&H723_HARDWARE.axes[i],q,dq,effort[i],
            &c->q_protocol_target_rad,&c->dq_protocol_target_rad_s,&c->torque_protocol_ff_nm);
        if(r!=H723_OK) return r;
        if(i<4 && H723_BUILD_FAMILY==H723_FAMILY_SCUT) {
            r=h723_axis_gains_to_protocol(&H723_HARDWARE.axes[i],20.f,.6f,
                &c->kp_protocol_nm_per_rad,&c->kd_protocol_nm_s_per_rad);if(r!=H723_OK) return r;
        }
    }
    return H723_OK;
}

static void snapshot_log(const H723BoardSnapshot *b,const H723SensorFrame *s)
{
    static uint32_t generation;
    if(!atomic_load(&log_recording)) return;
    uint32_t next=atomic_load(&log_generation);
    if(generation!=next) {generation=next;log_sequence=0;}
    hlog_snapshot_t record={0};record.seq=log_sequence++;record.snapshot_us=s->sampled_us;
    record.rc_seq=b->rc.rx_seq;record.rc_rx_us=b->rc.rx_us;
    record.rc_channels[0]=b->rc.analog_rx;record.rc_channels[1]=b->rc.analog_ry;
    record.rc_channels[2]=b->rc.analog_lx;record.rc_channels[3]=b->rc.analog_ly;
    memcpy(record.rc_channels+4,&b->rc.pressed_buttons,2);record.rc_channels[5]=b->rc.raw_mode;
    record.enable=1;record.phase=(uint8_t)controller.phase;record.valid_mask=63;
    record.status=(uint8_t)((b->imu_valid?1:0)|(atomic_load(&control_fault)?2:0)|
        (b->can_faults?4:0)|(b->can_rx_lost?8:0)|(b->can_errors?16:0));
    memcpy(record.q,s->motor_q,24);memcpy(record.dq,s->motor_dq,24);
    for(unsigned i=0;i<6;i++) {
        uint64_t age=s->sampled_us>=b->motors[i].rx_us?s->sampled_us-b->motors[i].rx_us:UINT64_MAX;
        if(age>65535u) {record.rx_age_us[i]=65535;record.valid_mask&=(uint8_t)~(1u<<i);}
        else record.rx_age_us[i]=(uint16_t)age;
        record.rx_seq[i]=(uint16_t)b->motors[i].rx_seq;
    }
    uint8_t bytes[120];if(hlog_snapshot_encode(bytes,&record)==HLOG_OK) (void)hlog_store_enqueue(&store,bytes);
}

void H723_ControlTask(void const *argument)
{
    (void)argument;
    H723Result initialized=H723_AI_Init();
    if(initialized==H723_OK) initialized=h723_estimator_load(&sensor_geometry,H723_SensorGeometryStart,
        (size_t)(H723_SensorGeometryEnd-H723_SensorGeometryStart));
    TickType_t release=xTaskGetTickCount();uint32_t local_epoch=0,frame=0,version=0,substep=0;
    bool primed=false;
    for(;;) {
        bool running;uint32_t epoch;H723RemoteRequests rc;
        taskENTER_CRITICAL();running=start_flag;epoch=start_epoch;rc=remote_requests;taskEXIT_CRITICAL();
        if(!running) primed=false;
        else {
            H723BoardSnapshot b;H723SensorFrame sensor;H723Geometry geometry;H723_BoardSnapshot(&b);
            H723Result result=initialized;
            if(result==H723_OK) result=sensors(&b,frame,&sensor,&geometry);
            if(result==H723_OK && (!primed || local_epoch!=epoch)) {
                result=h723_observations_init(&observations,&H723_RECOVERY_SPEC,&H723_WALKING_SPEC);
                h723_controller_init(&controller,(H723SwitchMode)H723_BUILD_SWITCH_MODE);
                float q[6];memcpy(q,sensor.virtual_q,16);q[4]=sensor.motor_q[4];q[5]=sensor.motor_q[5];
                if(result==H723_OK) result=h723_response_prime(&response,q);
                if(result==H723_OK) {
                    local_epoch=epoch;frame=version=substep=0;primed=true;
                }
            }
            if(result==H723_OK && primed) {
                if(substep==0) {
                    H723Estimate estimate;result=h723_estimate(&sensor_geometry,&sensor,&estimate);
                    if(result==H723_OK && controller.pending) result=h723_controller_commit(&controller,&estimate,H723_FAILURE_NONE);
                    if(result==H723_OK) {
                        H723ModeRequest request;
                        taskENTER_CRITICAL();
                        result=h723_remote_pending_take(&pending_policy_request,start_flag,start_epoch,epoch,&request);
                        taskEXIT_CRITICAL();
                        if(result==H723_OK) result=h723_controller_request(&controller,request);
                    }
                    float command[3],ra[6],wa[6],weight;
                    if(result==H723_OK) result=h723_controller_command(&controller,&rc,command);
                    sensor.frame_id=frame;
                    if(result==H723_OK) result=h723_observations_update(&observations,&sensor,command,
                        frame?controller.blended_targets:NULL);
                    if(result==H723_OK) result=H723_AI_Run(observations.recovery_history,observations.walking_history,ra,wa);
                    if(result==H723_OK) result=h723_controller_act(&controller,frame,ra,wa,&H723_RECOVERY_SPEC,&H723_WALKING_SPEC,&weight);
                    if(result==H723_OK) frame++;
                }
                H723MotorBatch batch;
                if(result==H723_OK) result=make_batch(&sensor,&geometry,epoch,++version,&batch);
                if(result==H723_OK) {
                    taskENTER_CRITICAL();
                    if(start_flag && start_epoch==epoch) {mailbox=batch;mailbox_ready=true;}
                    taskEXIT_CRITICAL();
                    snapshot_log(&b,&sensor);substep=(substep+1)%4;
                }
            }
            atomic_store(&control_fault,result!=H723_OK);
            if(result!=H723_OK) {
                taskENTER_CRITICAL();mailbox_ready=false;taskEXIT_CRITICAL();primed=false;
            }
        }
        /* 调度延迟后从当前周期继续，不补算积压动作。 */
        if((TickType_t)(xTaskGetTickCount()-release)>=pdMS_TO_TICKS(5)) release=xTaskGetTickCount();
        vTaskDelayUntil(&release,pdMS_TO_TICKS(5));
    }
}

static hlog_result_t usb_transmit(void *context,const uint8_t *data,size_t bytes)
{
    (void)context;if(bytes>UINT16_MAX) return HLOG_BAD_ARGUMENT;
    uint8_t status=CDC_Transmit_HS((uint8_t *)data,(uint16_t)bytes);
    return status==USBD_OK?HLOG_OK:status==USBD_BUSY?HLOG_BUSY:HLOG_IO_ERROR;
}
static hlog_result_t manifest_validate(void *context,const uint8_t *data,size_t bytes,const uint8_t session[16])
{
    (void)context;(void)session;
    size_t expected=(size_t)(H723_ManifestEnd-H723_ManifestStart);
    return bytes==expected && memcmp(data,H723_ManifestStart,bytes)==0?HLOG_OK:HLOG_CONFLICT;
}
static void prepare_next_session(uint64_t now)
{
    if(store.status.state!=HLOG_STORE_READY || store.pending || store.export_owned ||
        (usb.manifest_total && usb.manifest_used<usb.manifest_total)) return;
    uint8_t identity[52],sha[32];
    uint32_t uid[3]={HAL_GetUIDw0(),HAL_GetUIDw1(),HAL_GetUIDw2()};
    memcpy(identity,uid,12);memcpy(identity+12,store.directory.partition_epoch,16);
    memcpy(identity+28,&store.directory.generation,8);memcpy(identity+36,&now,8);
    memset(identity+44,0,8);hlog_sha256(identity,sizeof(identity),sha);
    (void)hlog_store_prepare(&store,sha,H723_ManifestStart,(size_t)(H723_ManifestEnd-H723_ManifestStart));
}
void H723_LogTask(void const *argument)
{
    (void)argument;log_task_handle=xTaskGetCurrentTaskHandle();
    hlog_flash_ops_t operations=h723_w25_operations(&flash);
    hlog_result_t storage=hlog_store_init(&store,&operations,log_queue,sizeof(log_queue),3000000);
    H723UsbPort port={NULL,usb_transmit,manifest_validate};
    if(h723_usb_init(&usb,&store,&port)!=HLOG_OK) for(;;) vTaskDelay(10);
    h723_usb_storage_error(&usb,storage==HLOG_OK?HLOG_NOT_READY:storage);
    atomic_store(&usb_ready,true);
    if(storage==HLOG_OK) {
        storage=H723_BoardFlashInit(&flash)==H723_OK?h723_w25_probe(&flash,H723_NowUS()):HLOG_IO_ERROR;
        if(storage==HLOG_OK) {
            do {
                vTaskDelay(1);storage=h723_w25_poll(&flash,H723_NowUS());
                h723_usb_service(&usb,H723_NowUS(),!H723_AppRunning());
            } while(storage==HLOG_BUSY);
        }
        if(storage==HLOG_OK) storage=hlog_store_mount(&store);
    }
    h723_usb_storage_error(&usb,storage);
    bool recording=false;uint32_t recording_epoch=0;
    for(;;) {
        bool running;uint32_t epoch;
        taskENTER_CRITICAL();running=start_flag;epoch=start_epoch;taskEXIT_CRITICAL();
        if(recording && (!running || recording_epoch!=epoch)) {
            atomic_store(&log_recording,false);hlog_store_stop(&store,H723_NowUS(),1u);recording=false;
        }
        if(running && !recording && hlog_store_ready(&store) && hlog_store_start(&store,H723_NowUS())==HLOG_OK) {
            atomic_fetch_add(&log_generation,1);atomic_store(&log_recording,true);recording=true;recording_epoch=epoch;
        }
        if(storage==HLOG_OK) for(unsigned advance=0;advance<4;advance++)
            hlog_store_service(&store,H723_NowUS(),!H723_AppRunning());
        bool idle=!H723_AppRunning();
        h723_usb_service(&usb,H723_NowUS(),idle);
        if(idle&&storage==HLOG_OK) prepare_next_session(H723_NowUS());
        (void)ulTaskNotifyTake(pdTRUE,1);
    }
}
void H723_USB_Receive(const uint8_t *data,size_t bytes)
{ if(atomic_load(&usb_ready)) h723_usb_receive(&usb,data,bytes); }
void H723_USB_TransmitComplete(void)
{ if(atomic_load(&usb_ready)) h723_usb_tx_complete(&usb); }
void H723_USB_Disconnected(void)
{ if(atomic_load(&usb_ready)) h723_usb_disconnected(&usb); }
