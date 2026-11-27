#include "h723_board.h"
#include "h723_app.h"
#include "h723_remote.h"
#include "spi.h"
#include "fdcan.h"
#include "Motor.h"
#include "INS_Task.h"
#include "PS2_Task.h"
#include "bsp_can.h"
#include "bsp_gpio.h"
#include "bsp_pwm.h"
#include "FreeRTOS.h"
#include "task.h"
#include <math.h>
#include <string.h>

static H723BoardSnapshot latest;
static uint32_t ps2_sequence;
static OSPI_HandleTypeDef flash_hal;
static H723W25 *flash_driver;

uint64_t H723_NowUS(void)
{
    static uint32_t previous;
    static uint64_t cycles;
    uint32_t saved=__get_PRIMASK(); __disable_irq();
    uint32_t now=DWT->CYCCNT;
    cycles+=(uint32_t)(now-previous); previous=now;
    uint64_t result=cycles/(SystemCoreClock/1000000u);
    __set_PRIMASK(saved); return result;
}

void H723_BoardSnapshot(H723BoardSnapshot *out)
{
    taskENTER_CRITICAL(); *out=latest; taskEXIT_CRITICAL();
    BSP_CAN_Diagnostics diagnostics;BSP_CAN_GetDiagnostics(&diagnostics);
    out->can_faults=diagnostics.hal_error_code;
    out->can_errors=diagnostics.init_failures+diagnostics.tx_rejected+diagnostics.tx_invalid+
        diagnostics.rx_invalid+diagnostics.rx_read_errors;
    out->can_rx_lost=diagnostics.rx_fifo_lost_events;
}

void H723_BoardInit(void)
{
    BSP_PWM_Init();
    BSP_GPIO_Init();
    (void)BSP_FDCAN3_Init();
    while(BMI088_init(&hspi2,0)!=BMI088_NO_ERROR) {}
}

void H723_BoardMotorReceived(uint32_t identifier,const uint8_t bytes[8])
{
    static const uint32_t ids[6]={0x12,0x11,0x13,0x16,0x144,0x145};
    static const unsigned dm_indices[4]={1,0,2,3};
    unsigned axis;
    for(axis=0;axis<6 && ids[axis]!=identifier;axis++) {}
    if(axis==6) return;
    H723NativeMotorFeedback *out=&latest.motors[axis];
    out->axis=(H723AxisId)axis;out->can_id=identifier;
    out->rx_seq++;out->rx_us=H723_NowUS();memcpy(out->raw_bytes,bytes,8);
    if(axis<4) {
        const DM_Motor_Data_Typedef *data=&DM_8009_Motor[dm_indices[axis]].Data;
        out->fields_valid_mask=H723_FEEDBACK_POSITION|H723_FEEDBACK_VELOCITY|
            H723_FEEDBACK_TORQUE_REPORTED|H723_FEEDBACK_MOS_TEMPERATURE|
            H723_FEEDBACK_ROTOR_TEMPERATURE|H723_FEEDBACK_DRIVE_STATUS;
        out->raw_status=data->State;out->raw_mode=H723_DM_MIT;
        out->q_protocol_rad=data->Position;out->dq_protocol_rad_s=data->Velocity;
        out->torque_reported_nm=data->Torque;out->current_reported_a=NAN;
        out->mos_temperature_c=data->Temperature_MOS;out->rotor_temperature_c=data->Temperature_Rotor;
    } else {
        const LK_Motor_Data_Typedef *data=&LK_9025_Motor[axis-4].Data;
        out->fields_valid_mask=H723_FEEDBACK_POSITION|H723_FEEDBACK_VELOCITY|
            H723_FEEDBACK_CURRENT_REPORTED|H723_FEEDBACK_MOS_TEMPERATURE;
        out->raw_status=0;out->raw_mode=bytes[0];
        out->q_protocol_rad=data->Position;out->dq_protocol_rad_s=data->Velocity;
        out->torque_reported_nm=NAN;out->current_reported_a=data->Current;
        out->mos_temperature_c=data->Temperature;out->rotor_temperature_c=NAN;
    }
}

void H723_BoardINSUpdated(void)
{
    float inertial_down[3]={0,0,-1},local_down[3],gyro[3]={0},down[3]={0};
    EarthFrameToBodyFrame(inertial_down,local_down,INS.q);
    for(unsigned i=0;i<3;i++) for(unsigned j=0;j<3;j++) {
        gyro[i]+=H723_HARDWARE.imu_to_model[3*i+j]*INS.Gyro[j];
        down[i]+=H723_HARDWARE.imu_to_model[3*i+j]*local_down[j];
    }
    uint64_t now=H723_NowUS();
    taskENTER_CRITICAL();
    memcpy(latest.gyro,gyro,sizeof(gyro));memcpy(latest.gravity_down,down,sizeof(down));
    latest.imu_us=now;latest.imu_valid=INS.ins_flag!=0;
    taskEXIT_CRITICAL();
}

static void send_axis(FDCAN_TxFrame_TypeDef *frame,unsigned axis,const H723MotorBatch *batch)
{
    static const unsigned dm_indices[4]={1,0,2,3};
    if(axis<4) {
        DM_Motor_Info_Typedef *motor=&DM_8009_Motor[dm_indices[axis]];
        if(batch) {
            const H723NativeMotorCommand *command=&batch->axes[axis];
            DM_Motor_CAN_TxMessage(frame,motor,command->q_protocol_target_rad,
                command->dq_protocol_target_rad_s,command->kp_protocol_nm_per_rad,
                command->kd_protocol_nm_s_per_rad,command->torque_protocol_ff_nm);
        } else DM_Motor_CAN_TxMessage(frame,motor,0,0,0,0,0);
    } else {
        LK_Motor_Info_Typedef *motor=&LK_9025_Motor[axis-4];
        if(batch) {
            const H723NativeMotorCommand *command=&batch->axes[axis];
            motor->Control_Mode=command->mode==H723_LK_A2_VELOCITY?LK_VELOCITY:LK_TORQUE;
            LK_Motor_CAN_TxMessage(frame,motor,command->dq_protocol_target_rad_s,
                command->torque_protocol_ff_nm);
        } else {
            motor->Control_Mode=LK_TORQUE;
            LK_Motor_CAN_TxMessage(frame,motor,0,0);
        }
    }
}

static void motor_task(const unsigned axes[3])
{
    static const unsigned dm_indices[4]={1,0,2,3};
    /* 两个任务各自持有打包帧，BSP串行提交完整HAL事务。 */
    FDCAN_TxFrame_TypeDef frame=FDCAN3_TxFrame;
    while(INS.ins_flag==0) osDelay(1);
    for(unsigned slot=0;slot<3;slot++) for(unsigned count=0;count<10;count++) {
        unsigned axis=axes[slot];
        if(axis<4) DM_Motor_Command(&frame,&DM_8009_Motor[dm_indices[axis]],DM_Motor_Enable);
        else LK_Motor_Command(&frame,&LK_9025_Motor[axis-4],LK_Motor_Enable);
        osDelay(1);
    }
    for(;;) {
        H723MotorBatch batch;
        bool running=H723_AppRunning() && H723_AppControlBatch(&batch);
        for(unsigned slot=0;slot<3;slot++) {
            send_axis(&frame,axes[slot],running?&batch:NULL);
            osDelay(1);
        }
    }
}

void H723_BoardLeftTask(void const *argument)
{
    static const unsigned axes[3]={1,0,4};
    (void)argument;motor_task(axes);
}

void H723_BoardRightTask(void const *argument)
{
    static const unsigned axes[3]={2,3,5};
    (void)argument;motor_task(axes);
}

void H723_BoardRemoteTask(void const *argument)
{
    (void)argument;
    while(INS.ins_flag==0) osDelay(1);
    PS2_SetInit();
    for(;;) {
        if(Data[1]!=PS2_MODE_ANALOG) PS2_SetInit();
        PS2_ClearData();PS2_ReadData();
        H723RcFrame rc;
        (void)h723_ps2_decode(Data,H723_NowUS(),++ps2_sequence,&rc);
        taskENTER_CRITICAL();latest.rc=rc;taskEXIT_CRITICAL();
        H723_AppRemoteFrame(&rc);osDelay(10);
    }
}

H723Result H723_BoardFlashInit(H723W25 *driver)
{
    RCC_PeriphCLKInitTypeDef clock={0};clock.PeriphClockSelection=RCC_PERIPHCLK_OSPI;
    clock.OspiClockSelection=RCC_OSPICLKSOURCE_D1HCLK;
    if(HAL_RCCEx_PeriphCLKConfig(&clock)!=HAL_OK) return H723_IO_ERROR;
    __HAL_RCC_OCTOSPIM_CLK_ENABLE();__HAL_RCC_OSPI2_CLK_ENABLE();
    __HAL_RCC_GPIOA_CLK_ENABLE();__HAL_RCC_GPIOB_CLK_ENABLE();__HAL_RCC_GPIOD_CLK_ENABLE();__HAL_RCC_GPIOE_CLK_ENABLE();
    const uint16_t pins[6]={GPIO_PIN_1,GPIO_PIN_3,GPIO_PIN_0,GPIO_PIN_2,GPIO_PIN_11,GPIO_PIN_11};
    GPIO_TypeDef *ports[6]={GPIOA,GPIOA,GPIOB,GPIOB,GPIOE,GPIOD};
    const uint32_t af[6]={GPIO_AF9_OCTOSPIM_P1,GPIO_AF6_OCTOSPIM_P1,GPIO_AF4_OCTOSPIM_P1,
        GPIO_AF9_OCTOSPIM_P1,GPIO_AF11_OCTOSPIM_P1,GPIO_AF9_OCTOSPIM_P1};
    for(unsigned i=0;i<6;i++) {
        GPIO_InitTypeDef gpio={0};gpio.Pin=pins[i];gpio.Mode=GPIO_MODE_AF_PP;gpio.Pull=GPIO_NOPULL;
        gpio.Speed=GPIO_SPEED_FREQ_VERY_HIGH;gpio.Alternate=af[i];HAL_GPIO_Init(ports[i],&gpio);
    }
    flash_hal.Instance=OCTOSPI2;flash_hal.Init.FifoThreshold=4;flash_hal.Init.DeviceSize=23;
    flash_hal.Init.MemoryType=HAL_OSPI_MEMTYPE_MICRON;flash_hal.Init.ChipSelectHighTime=2;
    flash_hal.Init.ClockMode=HAL_OSPI_CLOCK_MODE_0;flash_hal.Init.ClockPrescaler=20;
    flash_hal.Init.DelayBlockBypass=HAL_OSPI_DELAY_BLOCK_BYPASSED;
    OSPIM_CfgTypeDef manager={0};manager.ClkPort=1;manager.NCSPort=1;manager.IOLowPort=HAL_OSPIM_IOPORT_1_LOW;
    if(HAL_OSPI_Init(&flash_hal)!=HAL_OK || HAL_OSPIM_Config(&flash_hal,&manager,10)!=HAL_OK) return H723_IO_ERROR;
    flash_driver=driver;HAL_NVIC_SetPriority(OCTOSPI2_IRQn,6,0);HAL_NVIC_EnableIRQ(OCTOSPI2_IRQn);
    return h723_w25_init(driver,&flash_hal)==HLOG_OK?H723_OK:H723_IO_ERROR;
}
void OCTOSPI2_IRQHandler(void) { HAL_OSPI_IRQHandler(&flash_hal); }
void HAL_OSPI_CmdCpltCallback(OSPI_HandleTypeDef *h) {h723_w25_irq(flash_driver,h,H723_W25_IRQ_COMMAND);H723_LOG_IO_IRQ();}
void HAL_OSPI_RxCpltCallback(OSPI_HandleTypeDef *h) {h723_w25_irq(flash_driver,h,H723_W25_IRQ_RX);H723_LOG_IO_IRQ();}
void HAL_OSPI_TxCpltCallback(OSPI_HandleTypeDef *h) {h723_w25_irq(flash_driver,h,H723_W25_IRQ_TX);H723_LOG_IO_IRQ();}
void HAL_OSPI_ErrorCallback(OSPI_HandleTypeDef *h) {h723_w25_irq(flash_driver,h,H723_W25_IRQ_ERROR);H723_LOG_IO_IRQ();}
