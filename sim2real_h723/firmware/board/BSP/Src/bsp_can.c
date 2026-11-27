/* USER CODE BEGIN Header */
/**
 ******************************************************************************
 * @file           : bsp_can.c
 * @brief          : bsp can functions
 * @author         : GrassFan Wang
 * @date           : 2025/01/22
 * @version        : v1.0
 ******************************************************************************
 * @attention      : Pay attention to enable the fdcan filter
 ******************************************************************************
 */
/* USER CODE END Header */

/* Includes ------------------------------------------------------------------*/
#include "fdcan.h"
#include "bsp_can.h"
#include "Motor.h"
#include "h723_board.h"
#include "h723_protocol.h"
#include <string.h>

static BSP_CAN_Diagnostics diagnostics;

static uint32_t irq_save(void)
{
    uint32_t saved=__get_PRIMASK();
    __disable_irq();
    return saved;
}

static void irq_restore(uint32_t saved)
{
    __DMB();
    __set_PRIMASK(saved);
}

/* 只消费已观察到的粘滞事件；硬件可能合并多次丢失，故计数是下界。 */
static void sample_fifo_events(void)
{
    if(!hfdcan3.Instance) return;
    uint32_t flags=hfdcan3.Instance->IR &
        (FDCAN_FLAG_RX_FIFO0_MESSAGE_LOST|FDCAN_FLAG_RX_FIFO1_MESSAGE_LOST|
         FDCAN_FLAG_RX_FIFO0_FULL|FDCAN_FLAG_RX_FIFO1_FULL);
    if(flags&(FDCAN_FLAG_RX_FIFO0_MESSAGE_LOST|FDCAN_FLAG_RX_FIFO1_MESSAGE_LOST))
        diagnostics.rx_fifo_lost_events++;
    if(flags&(FDCAN_FLAG_RX_FIFO0_FULL|FDCAN_FLAG_RX_FIFO1_FULL))
        diagnostics.rx_fifo_full_events++;
    if(flags) __HAL_FDCAN_CLEAR_FLAG(&hfdcan3,flags);
}

void BSP_CAN_GetDiagnostics(BSP_CAN_Diagnostics *out)
{
    if(!out) return;
    uint32_t saved=irq_save();
    sample_fifo_events();
    *out=diagnostics;
    out->hal_error_code=hfdcan3.ErrorCode;
    irq_restore(saved);
}

void BSP_CAN_RecordInvalidTx(void)
{
    uint32_t saved=irq_save();
    diagnostics.tx_invalid++;
    irq_restore(saved);
}

static void init_result(HAL_StatusTypeDef status,uint32_t step)
{
    uint32_t saved=irq_save();
    if(status!=HAL_OK) {
        diagnostics.init_failures++;
        diagnostics.init_failed_steps|=step;
    }
    irq_restore(saved);
}

/**
 * @brief The structure that contains the Information of FDCAN1 and FDCAN2 Receive.
 */
FDCAN_RxFrame_TypeDef FDCAN_RxFIFO0Frame;
FDCAN_RxFrame_TypeDef FDCAN_RxFIFO1Frame;

/**
 * @brief The structure that contains the Information of FDCAN1 Transmit(CLASSIC_CAN).
 */
FDCAN_TxFrame_TypeDef FDCAN1_TxFrame = {
	.hcan = &hfdcan1,
	.Header.IdType = FDCAN_STANDARD_ID,
	.Header.TxFrameType = FDCAN_DATA_FRAME,
	.Header.DataLength = 8,
	.Header.ErrorStateIndicator = FDCAN_ESI_ACTIVE,
	.Header.BitRateSwitch = FDCAN_BRS_OFF,
	.Header.FDFormat = FDCAN_CLASSIC_CAN,
	.Header.TxEventFifoControl = FDCAN_NO_TX_EVENTS,
	.Header.MessageMarker = 0,
};

/**
 * @brief The structure that contains the Information of FDCAN2 Transmit(FDCAN).
 */
FDCAN_TxFrame_TypeDef FDCAN2_TxFrame = {
	.hcan = &hfdcan2,
	.Header.IdType = FDCAN_STANDARD_ID,
	.Header.TxFrameType = FDCAN_DATA_FRAME,
	.Header.DataLength = 8,
	.Header.ErrorStateIndicator = FDCAN_ESI_ACTIVE,
	.Header.BitRateSwitch = FDCAN_BRS_ON,
	.Header.FDFormat = FDCAN_FD_CAN,
	.Header.TxEventFifoControl = FDCAN_NO_TX_EVENTS,
	.Header.MessageMarker = 0,
};

/**
 * @brief The structure that contains the Information of FDCAN3 Transmit(CLASSIC_CAN).
 */
FDCAN_TxFrame_TypeDef FDCAN3_TxFrame = {
	.hcan = &hfdcan3,
	.Header.IdType = FDCAN_STANDARD_ID,
	.Header.TxFrameType = FDCAN_DATA_FRAME,
	.Header.DataLength = 8,
	.Header.ErrorStateIndicator = FDCAN_ESI_ACTIVE,
	.Header.BitRateSwitch = FDCAN_BRS_OFF,
	.Header.FDFormat = FDCAN_CLASSIC_CAN,
	.Header.TxEventFifoControl = FDCAN_NO_TX_EVENTS,
	.Header.MessageMarker = 0,
};

/**
  * @brief  Configures the FDCAN Filter.
			FDCAN1:CLASSIC_CAN  FDCAN2:FDCAN  FDCAN3:CLASSIC_CAN
  * @param  None
  * @retval None
  */
void BSP_FDCAN_Init(void)
{

	FDCAN_FilterTypeDef FDCAN1_FilterConfig;

	FDCAN1_FilterConfig.IdType = FDCAN_STANDARD_ID;				// 选择ID类型：标准ID (Standard ID)
	FDCAN1_FilterConfig.FilterIndex = 0;						// 当前FDCAN过滤器编号，如果有多个过滤器，需要设置不同的编号，例如0，1，2...
	FDCAN1_FilterConfig.FilterType = FDCAN_FILTER_MASK;			// 过滤器Mask模式，配合FilterID1和FilterID2使用
	FDCAN1_FilterConfig.FilterConfig = FDCAN_FILTER_TO_RXFIFO0; // 选择将过滤后的数据放入哪个FIFO接收，如果在CubeMX配置了FIFO1则改为FDCAN_FILTER_TO_RXFIFO1
	FDCAN1_FilterConfig.FilterID1 = 0x00000000;					// 过滤器ID：只要ID2设置为0x00000000就不需要匹配任何ID
	FDCAN1_FilterConfig.FilterID2 = 0x00000000;					// 过滤器掩码 (Mask)：每个位设置为0，即不过滤任何ID（接收所有）

	HAL_FDCAN_ConfigFilter(&hfdcan1, &FDCAN1_FilterConfig); // 配置参数应用到CAN1

	// 配置CAN1全局过滤器：拒绝不匹配的报文（REJECT），这也是通常的设置
	HAL_FDCAN_ConfigGlobalFilter(&hfdcan1, FDCAN_REJECT, FDCAN_REJECT, FDCAN_FILTER_REMOTE, FDCAN_FILTER_REMOTE);

	HAL_FDCAN_ActivateNotification(&hfdcan1, FDCAN_IT_RX_FIFO0_NEW_MESSAGE, 0); // 开启FIFO0收到新数据的中断

	HAL_FDCAN_Start(&hfdcan1); // 使能CAN1

	FDCAN_FilterTypeDef FDCAN2_FilterConfig; // FDCAN2过滤器结构体

	FDCAN2_FilterConfig.IdType = FDCAN_STANDARD_ID;				// 过滤器过滤ID类型
	FDCAN2_FilterConfig.FilterIndex = 0;						// 过滤器编号0
	FDCAN2_FilterConfig.FilterType = FDCAN_FILTER_MASK;			// 过滤器类型：经典位屏蔽过滤器
	FDCAN2_FilterConfig.FilterConfig = FDCAN_FILTER_TO_RXFIFO1; // 过滤后进入FIFO1区
	FDCAN2_FilterConfig.FilterID1 = 0x00000000;					// 消息ID过滤器
	FDCAN2_FilterConfig.FilterID2 = 0x00000000;					// 过滤器屏蔽 每个位均设置0，即不过滤任何ID

	HAL_FDCAN_ConfigFilter(&hfdcan2, &FDCAN2_FilterConfig); // 根据过滤器结构体中指定的参数配置FDCAN接收过滤器

	// 配置 FDCAN 全局过滤器
	HAL_FDCAN_ConfigGlobalFilter(&hfdcan2, FDCAN_REJECT, FDCAN_REJECT, FDCAN_FILTER_REMOTE, FDCAN_FILTER_REMOTE);

	HAL_FDCAN_ActivateNotification(&hfdcan2, FDCAN_IT_RX_FIFO1_NEW_MESSAGE, 0); // 使能中断，FIFO1新消息中断

	HAL_FDCAN_EnableTxDelayCompensation(&hfdcan2); // 使能FDCAN发送延时补偿

	HAL_FDCAN_ConfigTxDelayCompensation(&hfdcan2, 14, 14); // FDCAN发送延时补偿时间设置

	HAL_FDCAN_Start(&hfdcan2); // FDCAN开始工作

	BSP_FDCAN3_Init();
}

HAL_StatusTypeDef BSP_FDCAN3_Init(void)
{
	uint32_t saved=irq_save();
	diagnostics.init_calls++;
	irq_restore(saved);
	HAL_StatusTypeDef result=HAL_OK,status;
	FDCAN_FilterTypeDef FDCAN3_FilterConfig;

	FDCAN3_FilterConfig.IdType = FDCAN_STANDARD_ID;
	FDCAN3_FilterConfig.FilterIndex = 0;
	FDCAN3_FilterConfig.FilterType = FDCAN_FILTER_MASK;
	FDCAN3_FilterConfig.FilterConfig = FDCAN_FILTER_TO_RXFIFO0;
	FDCAN3_FilterConfig.FilterID1 = 0x00000000;
	FDCAN3_FilterConfig.FilterID2 = 0x00000000;

	status=HAL_FDCAN_ConfigFilter(&hfdcan3, &FDCAN3_FilterConfig);
	init_result(status,1u);if(status!=HAL_OK) result=status;

	status=HAL_FDCAN_ConfigGlobalFilter(&hfdcan3, FDCAN_REJECT, FDCAN_REJECT, FDCAN_FILTER_REMOTE, FDCAN_FILTER_REMOTE);
	init_result(status,2u);if(status!=HAL_OK) result=status;

	status=HAL_FDCAN_ActivateNotification(&hfdcan3, FDCAN_IT_RX_FIFO0_NEW_MESSAGE, 0);
	init_result(status,4u);if(status!=HAL_OK) result=status;

	status=HAL_FDCAN_Start(&hfdcan3);
	init_result(status,8u);if(status!=HAL_OK) result=status;
	saved=irq_save();diagnostics.last_init_status=(uint32_t)result;irq_restore(saved);
	return result;
}

/**
 * @brief  Function to transmit the FDCAN message.
 * @param  *FDCAN_TxFrame :the structure that contains the Information of FDCAN
 * @retval None
 */
HAL_StatusTypeDef USER_FDCAN_AddMessageToTxFifoQ(FDCAN_TxFrame_TypeDef *FDCAN_TxFrame)
{
	if(!FDCAN_TxFrame || !FDCAN_TxFrame->hcan) {
		BSP_CAN_RecordInvalidTx();
		return HAL_ERROR;
	}
	if(FDCAN_TxFrame->Header.DataLength>FDCAN_DLC_BYTES_8 ||
		(FDCAN_TxFrame->hcan==&hfdcan3 &&
		 (FDCAN_TxFrame->Header.IdType!=FDCAN_STANDARD_ID ||
		  FDCAN_TxFrame->Header.Identifier>0x7ffu ||
		  FDCAN_TxFrame->Header.TxFrameType!=FDCAN_DATA_FRAME ||
		  FDCAN_TxFrame->Header.FDFormat!=FDCAN_CLASSIC_CAN ||
		  FDCAN_TxFrame->Header.DataLength!=FDCAN_DLC_BYTES_8))) {
		BSP_CAN_RecordInvalidTx();return HAL_ERROR;
	}
	/* HAL 读取 PutIndex、写入消息 RAM、提交 TXBAR 必须作为一个事务。 */
	uint32_t saved=irq_save();
	HAL_StatusTypeDef status=HAL_FDCAN_AddMessageToTxFifoQ(FDCAN_TxFrame->hcan,
		&FDCAN_TxFrame->Header,FDCAN_TxFrame->Data);
	if(FDCAN_TxFrame->hcan==&hfdcan3) {
		diagnostics.tx_calls++;diagnostics.last_tx_status=(uint32_t)status;
		if(status==HAL_OK) diagnostics.tx_accepted++;
		else diagnostics.tx_rejected++;
	}
	irq_restore(saved);
	return status;
}

/**
 * @brief  Function to converting the FDCAN1 received message to Fifo0.
 * @param  Identifier: Received the identifier.
 * @param  Data: Array that contains the received massage.
 * @retval None
 */
static void FDCAN1_RxFifo0RxHandler(uint32_t *Identifier, uint8_t Data[8])
{

	// DJI_Motor_Info_Update(Identifier, Data, &Chassis_Motor[0]);
	// DJI_Motor_Info_Update(Identifier, Data, &Chassis_Motor[1]);
	// DJI_Motor_Info_Update(Identifier, Data, &Chassis_Motor[2]);
	// DJI_Motor_Info_Update(Identifier, Data, &Chassis_Motor[3]);
}

/**
 * @brief  Function to converting the FDCAN3 received message to Fifo0.
 * @param  Identifier: Received the identifier.
 * @param  Data: Array that contains the received massage.
 * @retval None
 */
static void FDCAN3_RxFifo0RxHandler(uint32_t *Identifier, uint8_t Data[8])
{
	DM_Motor_Info_Update(Identifier, Data, &DM_8009_Motor[0]);
	DM_Motor_Info_Update(Identifier, Data, &DM_8009_Motor[1]);
	DM_Motor_Info_Update(Identifier, Data, &DM_8009_Motor[2]);
	DM_Motor_Info_Update(Identifier, Data, &DM_8009_Motor[3]);

	LK_Motor_Info_Update(Identifier, Data, &LK_9025_Motor[0]);
	LK_Motor_Info_Update(Identifier, Data, &LK_9025_Motor[1]);
	H723_BoardMotorReceived(*Identifier, Data);
}

/**
 * @brief  Function to converting the FDCAN2 received message to Fifo1.
 * @param  Identifier: Received the identifier.
 * @param  Data: Array that contains the received massage.
 * @retval None
 */
static void FDCAN2_RxFifo1RxHandler(uint32_t *Identifier, uint8_t Data[8])
{

	// DM_Motor_Info_Update(Identifier, Data, &DM_8009_Motor[0]);
	// DM_Motor_Info_Update(Identifier, Data, &DM_8009_Motor[1]);
	// DM_Motor_Info_Update(Identifier, Data, &DM_8009_Motor[2]);
	// DM_Motor_Info_Update(Identifier, Data, &DM_8009_Motor[3]);

	// LK_Motor_Info_Update(Identifier, Data, &LK_9025_Motor[0]);
	// LK_Motor_Info_Update(Identifier, Data, &LK_9025_Motor[1]);
}

static void drain_receive_fifo(FDCAN_HandleTypeDef *hfdcan,uint32_t fifo)
{
    FDCAN_RxHeaderTypeDef header;
    /* HAL 按报文 DLC 复制；使用完整最大长度接收区，再检查本车八字节合同。 */
    uint8_t data[64];
    if(hfdcan==&hfdcan3) {
        uint32_t saved=irq_save();sample_fifo_events();irq_restore(saved);
    }
    uint32_t pending=HAL_FDCAN_GetRxFifoFillLevel(hfdcan,fifo);
    for(uint32_t received=0;received<pending;received++) {
        HAL_StatusTypeDef status=HAL_FDCAN_GetRxMessage(hfdcan,fifo,&header,data);
        uint32_t saved=irq_save();
        if(hfdcan==&hfdcan3) {
            diagnostics.last_rx_status=(uint32_t)status;
            if(status!=HAL_OK) diagnostics.rx_read_errors++;
            else diagnostics.rx_frames++;
        }
        irq_restore(saved);
        if(status!=HAL_OK) break;
        if(header.IdType!=FDCAN_STANDARD_ID || header.RxFrameType!=FDCAN_DATA_FRAME ||
            header.FDFormat!=FDCAN_CLASSIC_CAN || header.DataLength!=FDCAN_DLC_BYTES_8) {
            if(hfdcan==&hfdcan3) {
                saved=irq_save();diagnostics.rx_invalid++;irq_restore(saved);
            }
            continue;
        }
        if(hfdcan==&hfdcan3) {
            H723CanFrame frame={0};H723NativeMotorFeedback decoded;
            frame.standard_id=header.Identifier;frame.dlc=8;
            memcpy(frame.data,data,8);
            H723Result result=h723_protocol_decode_motor(&frame,0,0,&decoded);
            if(result!=H723_OK) {
                saved=irq_save();
                if(result==H723_UNSUPPORTED) diagnostics.rx_ignored++;
                else diagnostics.rx_invalid++;
                irq_restore(saved);
                continue;
            }
            FDCAN3_RxFifo0RxHandler(&header.Identifier,data);
            saved=irq_save();diagnostics.rx_motor_updates++;irq_restore(saved);
        } else if(hfdcan==&hfdcan1) FDCAN1_RxFifo0RxHandler(&header.Identifier,data);
        else if(hfdcan==&hfdcan2) FDCAN2_RxFifo1RxHandler(&header.Identifier,data);
    }
}

/**
 * @brief  Rx FIFO 0 callback.
 * @param  hfdcan pointer to an FDCAN_HandleTypeDef structure that contains
 *         the configuration information for the specified FDCAN.
 * @param  RxFifo0ITs indicates which Rx FIFO 0 interrupts are signaled.
 *         This parameter can be any combination of @arg FDCAN_Rx_Fifo0_Interrupts.
 * @retval None
 */
void HAL_FDCAN_RxFifo0Callback(FDCAN_HandleTypeDef *hfdcan, uint32_t RxFifo0ITs)
{
    (void)RxFifo0ITs;
    drain_receive_fifo(hfdcan,FDCAN_RX_FIFO0);
}

/**
 * @brief  Rx FIFO 1 callback.
 * @param  hfdcan pointer to an FDCAN_HandleTypeDef structure that contains
 *         the configuration information for the specified FDCAN.
 * @param  RxFifo1ITs indicates which Rx FIFO 1 interrupts are signaled.
 *         This parameter can be any combination of @arg FDCAN_Rx_Fifo1_Interrupts.
 * @retval None
 */
void HAL_FDCAN_RxFifo1Callback(FDCAN_HandleTypeDef *hfdcan, uint32_t RxFifo0ITs)
{
    (void)RxFifo0ITs;
    drain_receive_fifo(hfdcan,FDCAN_RX_FIFO1);
}
