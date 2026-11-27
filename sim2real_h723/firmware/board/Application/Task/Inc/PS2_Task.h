#ifndef __PSTWO_TASK_H
#define __PSTWO_TASK_H

#include "main.h"
#include "ps2_typedef.h"

// These are our button constants
#define PSB_SELECT 1
#define PSB_L3 2
#define PSB_R3 3
#define PSB_START 4
#define PSB_PAD_UP 5
#define PSB_PAD_RIGHT 6
#define PSB_PAD_DOWN 7
#define PSB_PAD_LEFT 8
#define PSB_L2 9
#define PSB_R2 10
#define PSB_L1 11
#define PSB_R1 12
#define PSB_GREEN 13
#define PSB_RED 14
#define PSB_BLUE 15
#define PSB_PINK 16

#define PSB_TRIANGLE 13
#define PSB_CIRCLE 14
#define PSB_CROSS 15
#define PSB_SQUARE 16

// #define WHAMMY_BAR		8

// These are stick values
#define PSS_RX 5 // 右摇杆X轴数据
#define PSS_RY 6
#define PSS_LX 7
#define PSS_LY 8

extern uint8_t Data[9];
extern uint16_t MASK[16];
extern uint16_t Handkey;

uint8_t PS2_RedLight(void);							// 判断是否为红灯模式
void PS2_ReadData(void);							// 读手柄数据
void PS2_Cmd(uint8_t CMD);							// 向手柄发送命令
uint8_t PS2_DataKey(void);							// 按键值读取
uint8_t PS2_AnologData(uint8_t button);				// 得到一个摇杆的模拟量
void PS2_ClearData(void);							// 清除数据缓冲区
void PS2_Vibration(uint8_t motor1, uint8_t motor2); // 震动电机motor1 0xFF开启右侧小马达，motor2 0x40~0xFF控制左侧大马达

void PS2_EnterConfing(void);	 // 进入配置
void PS2_TurnOnAnalogMode(void); // 开启模拟量
void PS2_VibrationMode(void);	 // 开启震动
void PS2_ExitConfing(void);		 // 退出配置
void PS2_SetInit(void);			 // 设置初始化

#endif
