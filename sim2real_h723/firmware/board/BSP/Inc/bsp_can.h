/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : bsp_can.h
  * @brief          : The header file of bsp_can.c 
  * @author         : GrassFan Wang
  * @date           : 2025/01/22
  * @version        : v1.0
  ******************************************************************************
  * @attention      : Pay attention to extern the functions and structure
  ******************************************************************************
  */
/* USER CODE END Header */

/* Define to prevent recursive inclusion -------------------------------------*/
#ifndef BSP_CAN_H
#define BSP_CAN_H

#ifdef __cplusplus
extern "C" {
#endif


/* Includes ------------------------------------------------------------------*/
#include "stm32h7xx.h"

/**
 * @brief The structure that contains the Information of FDCAN Transmit.
 */
typedef struct{
		FDCAN_HandleTypeDef *hcan;
    FDCAN_TxHeaderTypeDef Header;
    uint8_t				Data[8];
}FDCAN_TxFrame_TypeDef;

/**
 * @brief The structure that contains the Information of FDCAN Receive.
 */
typedef struct {
		FDCAN_HandleTypeDef *hcan;
    FDCAN_RxHeaderTypeDef Header;
    uint8_t 			Data[8];
}FDCAN_RxFrame_TypeDef;

/* Externs ------------------------------------------------------------------*/
extern  FDCAN_TxFrame_TypeDef   FDCAN1_TxFrame;
extern  FDCAN_TxFrame_TypeDef   FDCAN2_TxFrame;
extern  FDCAN_TxFrame_TypeDef   FDCAN3_TxFrame;
typedef struct {
    uint32_t init_calls, init_failures, init_failed_steps;
    uint32_t tx_calls, tx_accepted, tx_rejected, tx_invalid;
    uint32_t rx_frames, rx_motor_updates, rx_invalid, rx_ignored, rx_read_errors;
    /* 硬件粘滞事件的观察次数，不等同精确丢帧数量。 */
    uint32_t rx_fifo_lost_events, rx_fifo_full_events;
    uint32_t hal_error_code, last_init_status, last_tx_status, last_rx_status;
} BSP_CAN_Diagnostics;

extern HAL_StatusTypeDef USER_FDCAN_AddMessageToTxFifoQ(FDCAN_TxFrame_TypeDef *FDCAN_TxFrame);
extern void BSP_FDCAN_Init(void);
extern HAL_StatusTypeDef BSP_FDCAN3_Init(void);
extern void BSP_CAN_GetDiagnostics(BSP_CAN_Diagnostics *out);
extern void BSP_CAN_RecordInvalidTx(void);

#ifdef __cplusplus
}
#endif
#endif
