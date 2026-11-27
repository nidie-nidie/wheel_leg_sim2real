#ifndef H723_W25_H
#define H723_W25_H
#include "hlog_store.h"
#include "stm32h7xx_hal.h"
#include "stm32h7xx_hal_ospi.h"

enum { H723_W25_IRQ_COMMAND=1, H723_W25_IRQ_RX=2, H723_W25_IRQ_TX=4, H723_W25_IRQ_ERROR=8 };
typedef struct {
    OSPI_HandleTypeDef *hal;
    _Atomic(uint32_t) events;
    uint32_t operation, stage, address, verify_offset;
    uint64_t deadline_us, next_poll_us;
    uint8_t jedec[3], status_registers[3], scratch[256];
    uint8_t program_data[256];
    uint8_t *destination;
    size_t bytes;
    hlog_result_t result;
    bool identified;
} H723W25;

/* BSP负责OCTOSPI2时钟/GPIO/IRQ；本层不配置DMA、不写QE、不使用memory-mapped。 */
hlog_result_t h723_w25_init(H723W25 *,OSPI_HandleTypeDef *);
hlog_result_t h723_w25_probe(H723W25 *,uint64_t now_us);
hlog_result_t h723_w25_poll(H723W25 *,uint64_t now_us);
/* 仅后台检查；任何超时/错误或未知WIP保持占有，不能据此放行使能。 */
bool h723_w25_quiescent(const H723W25 *);
void h723_w25_irq(H723W25 *,OSPI_HandleTypeDef *,uint32_t event);
hlog_flash_ops_t h723_w25_operations(H723W25 *);
#endif
