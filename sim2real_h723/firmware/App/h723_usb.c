#include "h723_usb.h"
#include <string.h>

static uint16_t u16(const uint8_t *p){return (uint16_t)(p[0]|(uint16_t)p[1]<<8);}
static uint32_t u32(const uint8_t *p){return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;}
static void p32(uint8_t *p,uint32_t v){unsigned i;for(i=0;i<4;++i)p[i]=(uint8_t)(v>>(8*i));}
static bool zero(const uint8_t *p,size_t n){size_t i;for(i=0;i<n;++i)if(p[i])return false;return true;}
static uint32_t frame_crc(const uint8_t *frame,size_t n)
{
    uint32_t c=hlog_crc32_update(0xffffffffu,frame,60);return hlog_crc32_update(c,frame+64,n)^0xffffffffu;
}
static void reply(H723Usb *u,hlog_result_t status,const uint8_t *data,size_t bytes,uint32_t total,uint64_t now)
{
    memcpy(u->response,u->request,64);p32(u->response+12,(uint32_t)status);p32(u->response+36,total);p32(u->response+40,(uint32_t)bytes);memset(u->response+48,0,12);
    if(bytes)memcpy(u->response+64,data,bytes);p32(u->response+60,frame_crc(u->response,bytes));u->response_bytes=64+bytes;u->response_ready=true;u->transmit_deadline=now+2000000;u->request_used=0;
}
hlog_result_t h723_usb_init(H723Usb *u,hlog_store_t *s,const H723UsbPort *port)
{
    if(!u||!s||!port||!port->transmit)return HLOG_BAD_ARGUMENT;memset(u,0,sizeof(*u));u->store=s;u->port=*port;atomic_init(&u->rx_head,0);atomic_init(&u->rx_tail,0);atomic_init(&u->rx_dropped,0);atomic_init(&u->tx_inflight,false);atomic_init(&u->disconnect_requested,false);return HLOG_OK;
}
void h723_usb_storage_error(H723Usb *u,hlog_result_t error)
{ if(u)u->storage_error=error; }
void h723_usb_receive(H723Usb *u,const uint8_t *data,size_t n)
{
    size_t i;uint32_t head,tail;if(!u||!data)return;head=atomic_load_explicit(&u->rx_head,memory_order_relaxed);tail=atomic_load_explicit(&u->rx_tail,memory_order_acquire);
    if(n>2048u-(uint32_t)(head-tail)){atomic_fetch_add(&u->rx_dropped,(uint32_t)n);return;}
    for(i=0;i<n;++i)u->rx_ring[(head+(uint32_t)i)&2047u]=data[i];atomic_store_explicit(&u->rx_head,head+(uint32_t)n,memory_order_release);
}
void h723_usb_tx_complete(H723Usb *u){if(u)atomic_store_explicit(&u->tx_inflight,false,memory_order_release);}
void h723_usb_disconnected(H723Usb *u)
{
    if(u)atomic_store_explicit(&u->disconnect_requested,true,memory_order_release);
}
static void release(H723Usb *u){if(u->lease)hlog_store_export_end(u->store);u->lease=false;u->job=0;u->pending=false;}
static hlog_entry_t *entry(H723Usb *u)
{
    unsigned i;for(i=0;i<u->store->directory.count;++i)if(!memcmp(u->request+16,u->store->directory.entries[i].session_id,16))return u->store->directory.entries+i;return NULL;
}
static void entry_bytes(uint8_t out[64],const hlog_entry_t *e)
{
    memcpy(out,e->session_id,16);p32(out+16,e->start_page);p32(out+20,e->page_count);out[24]=e->state;memset(out+25,0,7);memcpy(out+32,e->manifest_sha256,32);
}
static void dispatch(H723Usb *u,uint64_t now,bool disabled)
{
    uint32_t op=u16(u->request+6),offset=u32(u->request+32),length=u32(u->request+36),bytes=u32(u->request+40),flags=u32(u->request+44);hlog_result_t r=HLOG_OK;hlog_entry_t *e;hlog_store_status_t status;unsigned i;
    if(!disabled){reply(u,HLOG_NOT_READY,NULL,0,0,now);return;}
    if(u32(u->request+12)||!zero(u->request+48,12)){reply(u,HLOG_BAD_ARGUMENT,NULL,0,0,now);return;}
    if(op!=H723_USB_INFO&&u->storage_error!=HLOG_OK){reply(u,HLOG_NOT_READY,NULL,0,0,now);return;}
    switch(op){
    case H723_USB_INFO:
        if(bytes||offset||length||flags||!zero(u->request+16,16)){r=HLOG_BAD_ARGUMENT;break;}
        hlog_store_status(u->store,&status);
        if(u->storage_error!=HLOG_OK){status.state=u->storage_error==HLOG_NOT_READY?HLOG_STORE_IDLE:HLOG_STORE_FAILED;status.error=u->storage_error;}
        p32(u->data,HLOG_FLASH_BYTES);p32(u->data+4,HLOG_DATA_PAGES);p32(u->data+8,(uint32_t)status.state);p32(u->data+12,u->store->directory.count);p32(u->data+16,status.next_page);p32(u->data+20,u->store->scan.orphan_pages);p32(u->data+24,(uint32_t)status.error);p32(u->data+28,0);reply(u,HLOG_OK,u->data,32,32,now);return;
    case H723_USB_LIST:
        if(bytes||flags||!zero(u->request+16,16)||!length||length>8||offset>u->store->directory.count||length>u->store->directory.count-offset){r=HLOG_BAD_ARGUMENT;break;}
        for(i=0;i<length;++i)entry_bytes(u->data+64*i,u->store->directory.entries+offset+i);reply(u,HLOG_OK,u->data,length*64,length,now);return;
    case H723_USB_READ:
        e=entry(u);if(!e||e->state==HLOG_SESSION_OPEN||!e->page_count||bytes||flags>1){r=HLOG_NOT_READY;break;}
        u->read_bytes=e->page_count*256;u->read_address=8192+e->start_page*256;u->read_offset=offset;
        if(flags==1){if(offset||length){r=HLOG_BAD_ARGUMENT;break;}u->job=2;hlog_sha256_init(&u->hash);}
        else {if(!length||length>512||offset>u->read_bytes||length>u->read_bytes-offset){r=HLOG_BAD_ARGUMENT;break;}u->job=1;}
        r=hlog_store_export_begin(u->store,true);if(r){u->job=0;break;}u->lease=true;return;
    case H723_USB_CONFIG:
        if(flags||!bytes||!length||length>4096||offset>length||bytes>length-offset||!u->port.validate_manifest){r=HLOG_BAD_ARGUMENT;break;}
        if(offset==0){u->manifest_used=0;u->manifest_total=length;memcpy(u->manifest_session,u->request+16,16);}
        if(offset!=u->manifest_used||length!=u->manifest_total||memcmp(u->manifest_session,u->request+16,16)){r=HLOG_BAD_ORDER;break;}
        memcpy(u->manifest+offset,u->request+64,bytes);u->manifest_used+=bytes;
        if(u->manifest_used==length){r=u->port.validate_manifest(u->port.context,u->manifest,length,u->manifest_session);if(!r)r=hlog_store_prepare(u->store,u->manifest_session,u->manifest,length);}
        reply(u,r,NULL,0,(uint32_t)u->manifest_used,now);return;
    case H723_USB_ERASE:
        if(flags||offset||length||bytes!=56||memcmp(u->request+64+48,"ERASELOG",8)){r=HLOG_BAD_ARGUMENT;break;}
        r=hlog_store_format(u->store,u->request+64,u->request+80,true);break;
    default:r=HLOG_BAD_ARGUMENT;break;
    }
    reply(u,r,NULL,0,0,now);
}
static void service_read(H723Usb *u,uint64_t now,bool disabled)
{
    hlog_result_t r;size_t bytes;
    if(u->pending){
        r=u->store->flash.poll(u->store->flash.context,now);if(r==HLOG_BUSY)return;u->pending=false;
        if(r||!disabled||u->abandoned){release(u);if(!u->abandoned)reply(u,r?r:HLOG_NOT_READY,NULL,0,0,now);u->abandoned=false;return;}
        if(u->job==1){bytes=u32(u->request+36);release(u);reply(u,HLOG_OK,u->data,bytes,u->read_bytes,now);return;}
        bytes=u->read_bytes-u->read_offset;if(bytes>512)bytes=512;hlog_sha256_update(&u->hash,u->data,bytes);u->read_offset+=(uint32_t)bytes;
        if(u->read_offset==u->read_bytes){hlog_sha256_final(&u->hash,u->data);release(u);reply(u,HLOG_OK,u->data,32,u->read_bytes,now);return;}
    }
    if(!disabled||u->abandoned){release(u);u->abandoned=false;return;}
    bytes=u->job==1?u32(u->request+36):u->read_bytes-u->read_offset;if(bytes>512)bytes=512;
    r=u->store->flash.read(u->store->flash.context,u->read_address+u->read_offset,u->data,bytes,now);
    if(r==HLOG_OK)u->pending=true;else if(r!=HLOG_BUSY){release(u);reply(u,r,NULL,0,0,now);}
}
void h723_usb_service(H723Usb *u,uint64_t now,bool disabled)
{
    uint32_t head,tail,bytes;hlog_result_t r;size_t n;
    if(!u)return;
    if(atomic_exchange_explicit(&u->disconnect_requested,false,memory_order_acquire)){
        atomic_store(&u->tx_inflight,false);u->response_ready=false;u->request_used=0;
        atomic_store(&u->rx_tail,atomic_load(&u->rx_head));u->abandoned=true;
        u->manifest_used=0;u->manifest_total=0;
    }
    if(u->job){service_read(u,now,disabled);return;}
    if(atomic_load_explicit(&u->tx_inflight,memory_order_acquire))return;
    if(u->response_ready){
        if(now>=u->transmit_deadline){u->response_ready=false;return;}
        /* 先发布占有标志，允许USB完成回调在transmit返回前发生。 */
        atomic_store(&u->tx_inflight,true);r=u->port.transmit(u->port.context,u->response,u->response_bytes);
        if(r==HLOG_OK)u->response_ready=false;else {atomic_store(&u->tx_inflight,false);if(r!=HLOG_BUSY)u->response_ready=false;}return;
    }
    u->abandoned=false;head=atomic_load_explicit(&u->rx_head,memory_order_acquire);tail=atomic_load_explicit(&u->rx_tail,memory_order_relaxed);
    for(n=0;n<576&&tail!=head;++n){
        u->request[u->request_used++]=u->rx_ring[tail++&2047u];
        if(u->request_used>=4&&u32(u->request)!=H723_USB_LOG_MAGIC){memmove(u->request,u->request+1,--u->request_used);continue;}
        if(u->request_used<64)continue;bytes=u32(u->request+40);
        if(u16(u->request+4)!=1||bytes>512){u->request_used=0;continue;}
        if(u->request_used==64+bytes){atomic_store_explicit(&u->rx_tail,tail,memory_order_release);if(u32(u->request+60)!=frame_crc(u->request,bytes))reply(u,HLOG_BAD_CRC,NULL,0,0,now);else dispatch(u,now,disabled);return;}
    }
    atomic_store_explicit(&u->rx_tail,tail,memory_order_release);
}
