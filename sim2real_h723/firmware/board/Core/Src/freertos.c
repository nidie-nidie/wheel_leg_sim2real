#include "FreeRTOS.h"
#include "task.h"
#include "cmsis_os.h"
#include "main.h"
#include "h723_app.h"
#include "h723_board.h"
#include "INS_Task.h"
#include "usb_device.h"

static StaticTask_t idle_tcb;
static StackType_t idle_stack[configMINIMAL_STACK_SIZE];
static osStaticThreadDef_t ins_tcb, left_tcb, right_tcb;
static osStaticThreadDef_t remote_tcb, control_tcb, log_tcb;
static uint32_t ins_stack[1024], left_stack[512], right_stack[512];
static uint32_t remote_stack[512], control_stack[2048], log_stack[1536];

void vApplicationGetIdleTaskMemory(StaticTask_t **tcb, StackType_t **stack,
    uint32_t *words)
{
    *tcb = &idle_tcb;
    *stack = idle_stack;
    *words = configMINIMAL_STACK_SIZE;
}

static void log_entry(void const *argument)
{
    /* Device setup runs after the scheduler starts, outside motor control. */
    MX_USB_DEVICE_Init();
    H723_LogTask(argument);
    Error_Handler();
}

static void ins_entry(void const *argument)
{
    (void)argument;
    INS_task();
    Error_Handler();
}

void MX_FREERTOS_Init(void)
{
    osThreadStaticDef(H723_INS, ins_entry, osPriorityRealtime, 0,
        1024, ins_stack, &ins_tcb);
    osThreadStaticDef(H723_LEFT, H723_BoardLeftTask, osPriorityAboveNormal, 0,
        512, left_stack, &left_tcb);
    osThreadStaticDef(H723_RIGHT, H723_BoardRightTask, osPriorityAboveNormal, 0,
        512, right_stack, &right_tcb);
    osThreadStaticDef(H723_REMOTE, H723_BoardRemoteTask, osPriorityAboveNormal, 0,
        512, remote_stack, &remote_tcb);
    osThreadStaticDef(H723_CONTROL, H723_ControlTask, osPriorityAboveNormal, 0,
        2048, control_stack, &control_tcb);
    osThreadStaticDef(H723_LOG, log_entry, osPriorityLow, 0,
        1536, log_stack, &log_tcb);
    if (osThreadCreate(osThread(H723_INS), NULL) == NULL ||
        osThreadCreate(osThread(H723_LEFT), NULL) == NULL ||
        osThreadCreate(osThread(H723_RIGHT), NULL) == NULL ||
        osThreadCreate(osThread(H723_REMOTE), NULL) == NULL ||
        osThreadCreate(osThread(H723_CONTROL), NULL) == NULL ||
        osThreadCreate(osThread(H723_LOG), NULL) == NULL)
        Error_Handler();
}
