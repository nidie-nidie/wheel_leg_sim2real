#ifndef H723_USB_H
#define H723_USB_H
#include "hlog_store.h"

#define H723_USB_LOG_MAGIC 0x31554c48u
#define H723_USB_LOG_HEADER 64u
#define H723_USB_LOG_PAYLOAD 512u
enum { H723_USB_INFO=1,H723_USB_LIST,H723_USB_READ,H723_USB_CONFIG,H723_USB_ERASE };
typedef struct {
    void *context;
    /* 成功后buffer保持不变直至tx_complete；BUSY表示未取得buffer所有权。 */
    hlog_result_t (*transmit)(void *,const uint8_t *,size_t);
    /* 验证本固件/模型/轴/控制身份；未提供时CONFIG明确不支持。 */
    hlog_result_t (*validate_manifest)(void *,const uint8_t *,size_t,const uint8_t[16]);
} H723UsbPort;
typedef struct {
    hlog_store_t *store;
    H723UsbPort port;
    uint8_t rx_ring[2048],request[576],response[576],data[512],manifest[4096];
    _Atomic(uint32_t) rx_head,rx_tail,rx_dropped;
    _Atomic(bool) tx_inflight,disconnect_requested;
    size_t request_used,response_bytes,manifest_used,manifest_total;
    uint8_t manifest_session[16];
    uint32_t read_address,read_bytes,read_offset,job;
    hlog_result_t storage_error;
    uint64_t transmit_deadline;
    bool pending,lease,response_ready,abandoned;
    hlog_sha256_t hash;
} H723Usb;
hlog_result_t h723_usb_init(H723Usb *,hlog_store_t *,const H723UsbPort *);
/* 由唯一后台更新；存储未就绪时INFO仍返回原因，其余操作不访问Flash。 */
void h723_usb_storage_error(H723Usb *,hlog_result_t);
/* receive只入RAM环；service与store共用唯一后台；不在IRQ解析或读Flash。 */
void h723_usb_receive(H723Usb *,const uint8_t *,size_t);
void h723_usb_tx_complete(H723Usb *);
void h723_usb_service(H723Usb *,uint64_t now_us,bool motor_disabled);
/* USB栈已取消底层传输之后调用；绝不因此擦除或改变电机状态。 */
void h723_usb_disconnected(H723Usb *);
#endif
