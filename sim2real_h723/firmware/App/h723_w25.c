#include "h723_w25.h"
#include <string.h>

/* 只有日志后台调用HAL。IRQ只发布事件，buffer在poll完成前始终由驱动占有。 */
enum { OP_NONE, OP_PROBE, OP_READ, OP_PROGRAM, OP_ERASE };
enum { S_IDLE, S_ID, S_SR1, S_SR2, S_SR3, S_READ, S_BLANK, S_WREN,
    S_WEL, S_PROGRAM, S_ERASE, S_BUSY, S_VERIFY };

static hlog_result_t hal_result(HAL_StatusTypeDef r){return r==HAL_OK?HLOG_OK:(r==HAL_BUSY?HLOG_BUSY:HLOG_IO_ERROR);}
static bool available(const H723W25 *d)
{
    return d->hal->State==HAL_OSPI_STATE_READY&&!__HAL_OSPI_GET_FLAG(d->hal,HAL_OSPI_FLAG_BUSY);
}
static hlog_result_t command(H723W25 *d,uint8_t instruction,uint32_t address,bool addressed,uint8_t *data,size_t bytes,bool transmit)
{
    OSPI_RegularCmdTypeDef c;HAL_StatusTypeDef r;
    if(!available(d))return HLOG_BUSY;
    memset(&c,0,sizeof(c));c.OperationType=HAL_OSPI_OPTYPE_COMMON_CFG;c.FlashId=HAL_OSPI_FLASH_ID_1;
    c.Instruction=instruction;c.InstructionMode=HAL_OSPI_INSTRUCTION_1_LINE;c.InstructionSize=HAL_OSPI_INSTRUCTION_8_BITS;c.InstructionDtrMode=HAL_OSPI_INSTRUCTION_DTR_DISABLE;
    c.Address=address;c.AddressMode=addressed?HAL_OSPI_ADDRESS_1_LINE:HAL_OSPI_ADDRESS_NONE;c.AddressSize=HAL_OSPI_ADDRESS_24_BITS;c.AddressDtrMode=HAL_OSPI_ADDRESS_DTR_DISABLE;
    c.AlternateBytesMode=HAL_OSPI_ALTERNATE_BYTES_NONE;c.DataMode=bytes?HAL_OSPI_DATA_1_LINE:HAL_OSPI_DATA_NONE;c.DataDtrMode=HAL_OSPI_DATA_DTR_DISABLE;c.NbData=(uint32_t)bytes;c.DQSMode=HAL_OSPI_DQS_DISABLE;c.SIOOMode=HAL_OSPI_SIOO_INST_EVERY_CMD;
    atomic_store_explicit(&d->events,0,memory_order_release);
    if(!bytes)return hal_result(HAL_OSPI_Command_IT(d->hal,&c));
    /* 此HAL的Command_IT仅支持无数据指令。Command只配置寄存器，BUSY预检且Timeout=0；实际数据全部IT。 */
    r=HAL_OSPI_Command(d->hal,&c,0);if(r!=HAL_OK)return hal_result(r);
    return hal_result(transmit?HAL_OSPI_Transmit_IT(d->hal,data):HAL_OSPI_Receive_IT(d->hal,data));
}
static hlog_result_t begin(H723W25 *d,uint32_t op,uint64_t now,uint64_t timeout)
{
    if(!d||!d->hal)return HLOG_BAD_ARGUMENT;
    if(d->operation!=OP_NONE||!available(d))return HLOG_BUSY;
    if(op!=OP_PROBE&&!d->identified)return HLOG_NOT_READY;
    d->operation=op;d->stage=S_IDLE;d->verify_offset=0;d->result=HLOG_BUSY;d->deadline_us=now+timeout;d->next_poll_us=now;return HLOG_OK;
}
hlog_result_t h723_w25_init(H723W25 *d,OSPI_HandleTypeDef *hal)
{
    if(!d||!hal||hal->Instance!=OCTOSPI2)return HLOG_BAD_ARGUMENT;
    memset(d,0,sizeof(*d));d->hal=hal;atomic_init(&d->events,0);return HLOG_OK;
}
hlog_result_t h723_w25_probe(H723W25 *d,uint64_t now){return begin(d,OP_PROBE,now,20000);}
bool h723_w25_quiescent(const H723W25 *d)
{
    return d&&d->hal&&d->identified&&d->operation==OP_NONE&&d->result==HLOG_OK&&available(d);
}
static hlog_result_t read_start(void *context,uint32_t address,uint8_t *data,size_t bytes,uint64_t now)
{
    H723W25 *d=context;hlog_result_t r;
    if(!data||!bytes||bytes>4096||address>HLOG_FLASH_BYTES||bytes>HLOG_FLASH_BYTES-address)return HLOG_BAD_ARGUMENT;
    r=begin(d,OP_READ,now,20000);if(r)return r;d->address=address;d->destination=data;d->bytes=bytes;return HLOG_OK;
}
static hlog_result_t program_start(void *context,uint32_t address,const uint8_t *data,size_t bytes,uint64_t now)
{
    H723W25 *d=context;hlog_result_t r;
    if(!data||!bytes||bytes>256||address>=HLOG_FLASH_BYTES||bytes>HLOG_FLASH_BYTES-address||(address&255u)+bytes>256)return HLOG_BAD_ARGUMENT;
    r=begin(d,OP_PROGRAM,now,20000);if(r)return r;d->address=address;d->bytes=bytes;memcpy(d->program_data,data,bytes);return HLOG_OK;
}
static hlog_result_t erase_start(void *context,uint32_t address,bool disabled,uint64_t now)
{
    H723W25 *d=context;hlog_result_t r;if(!disabled||address>=HLOG_FLASH_BYTES||(address&4095u))return HLOG_BAD_ARGUMENT;
    r=begin(d,OP_ERASE,now,450000);if(r)return r;d->address=address;d->bytes=4096;d->verify_offset=0;return HLOG_OK;
}
void h723_w25_irq(H723W25 *d,OSPI_HandleTypeDef *hal,uint32_t event)
{
    if(d&&hal==d->hal)atomic_fetch_or_explicit(&d->events,event,memory_order_release);
}
static hlog_result_t done(H723W25 *d,hlog_result_t r)
{
    d->result=r;
    /* 超时/错误锁住驱动，不能重用可能仍被硬件占有的buffer。复位后重新probe。 */
    if(r==HLOG_OK){d->operation=OP_NONE;d->stage=S_IDLE;}return r;
}
hlog_result_t h723_w25_poll(H723W25 *d,uint64_t now)
{
    uint32_t event;hlog_result_t r;uint32_t next;uint8_t instruction=0;uint8_t *buffer=NULL;size_t bytes=0;bool addr=false,tx=false;uint32_t address=d?d->address:0;
    if(!d)return HLOG_BAD_ARGUMENT;if(d->operation==OP_NONE)return d->result;
    if(d->result!=HLOG_BUSY)return d->result;
    if(now>=d->deadline_us)return done(d,HLOG_IO_ERROR);
    event=atomic_exchange_explicit(&d->events,0,memory_order_acquire);
    if(event&H723_W25_IRQ_ERROR)return done(d,HLOG_IO_ERROR);
    if(d->stage!=S_IDLE&&!event)return HLOG_BUSY;
    next=d->stage;
    switch(d->stage){
    case S_IDLE:
        if(d->operation==OP_PROBE){instruction=0x9f;buffer=d->jedec;bytes=3;next=S_ID;}
        else if(d->operation==OP_READ){instruction=3;buffer=d->destination;bytes=d->bytes;addr=true;next=S_READ;}
        else if(d->operation==OP_PROGRAM){instruction=3;buffer=d->scratch;bytes=d->bytes;addr=true;next=S_BLANK;}
        else {instruction=6;next=S_WREN;}break;
    case S_ID:
        if(d->jedec[0]!=0xef||(d->jedec[1]!=0x40&&d->jedec[1]!=0x70)||d->jedec[2]!=0x17)return done(d,HLOG_NOT_READY);
        instruction=5;buffer=d->status_registers;bytes=1;next=S_SR1;break;
    case S_SR1:instruction=0x35;buffer=d->status_registers+1;bytes=1;next=S_SR2;break;
    case S_SR2:instruction=0x15;buffer=d->status_registers+2;bytes=1;next=S_SR3;break;
    case S_SR3:
        if(d->status_registers[0]&1u)return done(d,HLOG_NOT_READY);
        d->identified=true;return done(d,HLOG_OK);
    case S_READ:return done(d,HLOG_OK);
    case S_BLANK:
        if(!hlog_blank(d->scratch,d->bytes))return done(d,HLOG_CONFLICT);
        instruction=6;next=S_WREN;break;
    case S_WREN:instruction=5;buffer=d->scratch;bytes=1;next=S_WEL;break;
    case S_WEL:
        if((d->scratch[0]&3u)!=2u)return done(d,HLOG_NOT_READY);
        addr=true;
        if(d->operation==OP_PROGRAM){instruction=2;buffer=d->program_data;bytes=d->bytes;tx=true;next=S_PROGRAM;}
        else {instruction=0x20;next=S_ERASE;}break;
    case S_PROGRAM:case S_ERASE:instruction=5;buffer=d->scratch;bytes=1;next=S_BUSY;break;
    case S_BUSY:
        if(d->scratch[0]&1u){
            /* 不在IRQ中轮询，不使用HAL阻塞AutoPolling。 */
            if(now<d->next_poll_us){atomic_fetch_or(&d->events,H723_W25_IRQ_RX);return HLOG_BUSY;}
            d->next_poll_us=now+100;instruction=5;buffer=d->scratch;bytes=1;next=S_BUSY;
        }else {instruction=3;buffer=d->scratch;bytes=d->operation==OP_ERASE?256:d->bytes;addr=true;address=d->address+d->verify_offset;next=S_VERIFY;}break;
    case S_VERIFY:
        if(d->operation==OP_PROGRAM)return done(d,memcmp(d->scratch,d->program_data,d->bytes)?HLOG_BAD_CRC:HLOG_OK);
        if(!hlog_blank(d->scratch,256))return done(d,HLOG_BAD_CRC);
        d->verify_offset+=256;if(d->verify_offset==4096)return done(d,HLOG_OK);
        instruction=3;buffer=d->scratch;bytes=256;addr=true;address=d->address+d->verify_offset;next=S_VERIFY;break;
    default:return done(d,HLOG_BAD_ORDER);
    }
    r=command(d,instruction,address,addr,buffer,bytes,tx);
    if(r==HLOG_BUSY){if(event)atomic_fetch_or_explicit(&d->events,event,memory_order_release);return HLOG_BUSY;}
    if(r)return done(d,r);d->stage=next;return HLOG_BUSY;
}
static hlog_result_t poll_adapter(void *d,uint64_t now){return h723_w25_poll(d,now);}
hlog_flash_ops_t h723_w25_operations(H723W25 *d)
{
    hlog_flash_ops_t io={d,read_start,program_start,erase_start,poll_adapter};return io;
}
