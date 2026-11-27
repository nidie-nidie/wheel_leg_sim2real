#include "hlog_store.h"
#include <limits.h>
#include <stdatomic.h>
#include <string.h>

/* flash只有后台service拥有；队列单生产者/单消费者，发布索引前完成数据复制。 */
enum { JOB_NONE, JOB_READ_A, JOB_READ_B, JOB_SCAN, JOB_PAGE_WRITE,
    JOB_PAGE_VERIFY, JOB_DIR_ERASE, JOB_DIR_WRITE, JOB_DIR_VERIFY, JOB_FORMAT_ERASE };
enum { AFTER_PREPARE=1, AFTER_CLOSE=2, AFTER_FORMAT=3, AFTER_RECOVER=4 };
static void state(hlog_store_t *s,hlog_store_state_t value){s->status.state=value;atomic_store_explicit(&s->producer_state,(uint32_t)value,memory_order_release);}
static void fail(hlog_store_t *s,hlog_result_t r){s->status.error=r;s->job=JOB_NONE;state(s,HLOG_STORE_FAILED);}
static uint32_t address(uint32_t page){return HLOG_DATA_ADDRESS+page*256u;}
static void commit(hlog_store_t *s,uint32_t after)
{
    if(s->directory.generation==UINT64_MAX){fail(s,HLOG_FULL);return;}
    ++s->directory.generation;s->target_slot=(uint8_t)(1u-s->selected_slot);
    if(hlog_directory_encode(s->image,&s->directory)!=HLOG_OK){fail(s,HLOG_BAD_ORDER);return;}
    s->continuation=after;s->cursor=0;s->job=JOB_DIR_ERASE;
}
hlog_result_t hlog_store_init(hlog_store_t *s,const hlog_flash_ops_t *io,uint8_t *queue,size_t bytes,uint64_t close_timeout)
{
    size_t slots=bytes/120;
    if(!s||!io||!io->read||!io->program||!io->erase||!io->poll||!queue||slots<2||slots>UINT32_MAX||(slots&(slots-1))||!close_timeout)return HLOG_BAD_ARGUMENT;
    memset(s,0,sizeof(*s));atomic_init(&s->queue_head,0);atomic_init(&s->queue_tail,0);atomic_init(&s->producer_state,HLOG_STORE_IDLE);atomic_init(&s->dropped,0);atomic_init(&s->full,false);atomic_init(&s->producer_active,false);s->flash=*io;s->queue=queue;s->queue_slots=slots;s->close_timeout_us=close_timeout;return HLOG_OK;
}
hlog_result_t hlog_store_mount(hlog_store_t *s)
{
    if(!s||s->status.state!=HLOG_STORE_IDLE)return HLOG_BUSY;
    state(s,HLOG_STORE_MOUNT);s->job=JOB_READ_A;return HLOG_OK;
}
hlog_result_t hlog_store_format(hlog_store_t *s,const uint8_t epoch[16],const uint8_t sha[32],bool disabled)
{
    if(!s||!epoch||!sha||!disabled)return HLOG_BAD_ARGUMENT;
    if(s->pending||s->job||s->export_owned||(s->status.state!=HLOG_STORE_IDLE&&s->status.state!=HLOG_STORE_READY&&s->status.state!=HLOG_STORE_PREPARED&&s->status.state!=HLOG_STORE_FAILED))return HLOG_BUSY;
    memset(&s->directory,0,sizeof(s->directory));memcpy(s->directory.partition_epoch,epoch,16);memcpy(s->directory.config_sha256,sha,32);
    state(s,HLOG_STORE_FORMAT);s->status.error=HLOG_OK;s->cursor=0;s->job=JOB_FORMAT_ERASE;s->selected_slot=1;return HLOG_OK;
}
hlog_result_t hlog_store_prepare(hlog_store_t *s,const uint8_t id[16],const uint8_t *manifest,size_t bytes)
{
    unsigned i;hlog_entry_t *e;bool nonzero=false;
    if(!s||!id||!manifest||!bytes||bytes>4096)return HLOG_BAD_ARGUMENT;
    for(i=0;i<16;++i)if(id[i])nonzero=true;if(!nonzero)return HLOG_BAD_ARGUMENT;
    if(s->status.state!=HLOG_STORE_READY||s->pending||s->job||s->export_owned)return HLOG_NOT_READY;
    if(s->directory.count==48||s->directory.next_page+((bytes+175)/176)+1>HLOG_DATA_PAGES)return HLOG_FULL;
    for(i=0;i<s->directory.count;++i)if(!memcmp(id,s->directory.entries[i].session_id,16))return HLOG_CONFLICT;
    s->session_index=s->directory.count++;e=s->directory.entries+s->session_index;memset(e,0,sizeof(*e));memcpy(e->session_id,id,16);e->start_page=s->directory.next_page;e->state=HLOG_SESSION_OPEN;hlog_sha256(manifest,bytes,e->manifest_sha256);
    memcpy(s->manifest,manifest,bytes);s->manifest_bytes=(uint32_t)bytes;s->fragment_index=0;s->phase=0;s->running_started=false;s->start_us=0;s->stop_us=0;s->stop_reason=0;s->status.snapshots=0;atomic_store(&s->dropped,0);atomic_store(&s->full,false);atomic_store(&s->queue_head,0);atomic_store(&s->queue_tail,0);
    hlog_sha256_init(&s->stream_hash);state(s,HLOG_STORE_PREPARE);return HLOG_OK;
}
bool hlog_store_ready(const hlog_store_t *s){return s&&s->status.state==HLOG_STORE_PREPARED;}
hlog_result_t hlog_store_start(hlog_store_t *s,uint64_t enable_us)
{
    if(!hlog_store_ready(s)||s->export_owned)return HLOG_NOT_READY;s->start_us=enable_us;s->running_started=true;state(s,HLOG_STORE_RECORDING);return HLOG_OK;
}
hlog_result_t hlog_store_enqueue(hlog_store_t *s,const uint8_t snapshot[120])
{
    uint32_t head,tail;hlog_snapshot_t value;hlog_result_t result=HLOG_OK;
    if(!s||!snapshot)return HLOG_BAD_ARGUMENT;
    if(atomic_exchange_explicit(&s->producer_active,true,memory_order_acquire))return HLOG_BUSY;
    if(atomic_load_explicit(&s->producer_state,memory_order_acquire)!=HLOG_STORE_RECORDING){result=HLOG_NOT_READY;goto finish;}
    if(atomic_load(&s->full)){atomic_fetch_add(&s->dropped,1);result=HLOG_FULL;goto finish;}
    if(hlog_snapshot_decode(&value,snapshot)!=HLOG_OK){result=HLOG_BAD_ARGUMENT;goto finish;}
    head=atomic_load_explicit(&s->queue_head,memory_order_relaxed);tail=atomic_load_explicit(&s->queue_tail,memory_order_acquire);
    if((uint32_t)(head-tail)>=s->queue_slots){atomic_store(&s->full,true);atomic_fetch_add(&s->dropped,1);result=HLOG_FULL;goto finish;}
    memcpy(s->queue+(head%s->queue_slots)*120,snapshot,120);atomic_store_explicit(&s->queue_head,head+1,memory_order_release);
finish:atomic_store_explicit(&s->producer_active,false,memory_order_release);return result;
}
void hlog_store_stop(hlog_store_t *s,uint64_t now,uint32_t reason)
{
    if(!s||(s->status.state!=HLOG_STORE_RECORDING&&s->status.state!=HLOG_STORE_PREPARED))return;
    state(s,HLOG_STORE_CLOSING);s->stop_us=now;s->stop_reason=reason;
    s->close_remaining_us=s->close_timeout_us;s->close_last_service_us=now;s->close_budget_active=true;
}
static hlog_result_t submit(hlog_store_t *s,uint64_t now,bool disabled)
{
    switch(s->job){
    case JOB_READ_A:return s->flash.read(s->flash.context,0,s->directories[0],4096,now);
    case JOB_READ_B:return s->flash.read(s->flash.context,4096,s->directories[1],4096,now);
    case JOB_SCAN:return s->flash.read(s->flash.context,address(s->cursor),s->page,256,now);
    case JOB_PAGE_WRITE:return s->flash.program(s->flash.context,address(s->directory.next_page),s->page,256,now);
    case JOB_PAGE_VERIFY:return s->flash.read(s->flash.context,address(s->directory.next_page),s->readback,256,now);
    case JOB_DIR_ERASE:return disabled?s->flash.erase(s->flash.context,s->target_slot*4096u,true,now):HLOG_BUSY;
    case JOB_DIR_WRITE:return s->flash.program(s->flash.context,s->target_slot*4096u+s->cursor*256u,s->image+s->cursor*256u,256,now);
    case JOB_DIR_VERIFY:return s->flash.read(s->flash.context,s->target_slot*4096u,s->readback,4096,now);
    case JOB_FORMAT_ERASE:return disabled?s->flash.erase(s->flash.context,s->cursor*4096u,true,now):HLOG_BUSY;
    default:return HLOG_BAD_ORDER;
    }
}
static void completed(hlog_store_t *s)
{
    unsigned i;
    switch(s->job){
    case JOB_READ_A:s->job=JOB_READ_B;break;
    case JOB_READ_B:
        if(hlog_directory_select(&s->directory,&s->selected_slot,s->directories[0],s->directories[1])!=HLOG_OK){fail(s,HLOG_NOT_READY);break;}
        hlog_scan_init(&s->scan,&s->directory);s->cursor=0;s->job=JOB_SCAN;break;
    case JOB_SCAN:
        (void)hlog_scan_feed(&s->scan,s->cursor,s->page);++s->cursor;
        if(s->cursor==HLOG_DATA_PAGES){
            (void)hlog_scan_finish(&s->scan);
            for(i=0;i<s->directory.count;++i){hlog_entry_t *e=s->directory.entries+i;hlog_session_scan_t *r=s->scan.sessions+i;
                e->state=r->recovered_state;e->page_count=r->valid_pages;
            }
            if(s->directory.next_page<s->scan.occupied_highwater)s->directory.next_page=s->scan.occupied_highwater;
            commit(s,AFTER_RECOVER);
        }break;
    case JOB_PAGE_WRITE:s->job=JOB_PAGE_VERIFY;break;
    case JOB_PAGE_VERIFY:
        if(memcmp(s->page,s->readback,256)){fail(s,HLOG_BAD_CRC);break;}
        if(s->phase!=3)hlog_sha256_update(&s->stream_hash,s->page,256);
        ++s->directory.next_page;s->job=JOB_NONE;
        if(s->phase==1){++s->fragment_index;
            if(s->fragment_index==(s->manifest_bytes+175)/176)commit(s,AFTER_PREPARE);
        }else if(s->phase==2){s->status.snapshots+=s->page[8];}
        else if(s->phase==3){hlog_entry_t *e=s->directory.entries+s->session_index;e->page_count=s->directory.next_page-e->start_page;e->state=HLOG_SESSION_SEALED;commit(s,AFTER_CLOSE);}
        break;
    case JOB_DIR_ERASE:s->cursor=0;s->job=JOB_DIR_WRITE;break;
    case JOB_DIR_WRITE:if(++s->cursor==16)s->job=JOB_DIR_VERIFY;break;
    case JOB_DIR_VERIFY:
        if(memcmp(s->image,s->readback,4096)){fail(s,HLOG_BAD_CRC);break;}
        s->selected_slot=s->target_slot;s->job=JOB_NONE;
        state(s,s->continuation==AFTER_PREPARE?HLOG_STORE_PREPARED:HLOG_STORE_READY);
        break;
    case JOB_FORMAT_ERASE:
        if(++s->cursor==HLOG_FLASH_BYTES/4096){commit(s,AFTER_FORMAT);}break;
    default:fail(s,HLOG_BAD_ORDER);break;
    }
}
static void build_page(hlog_store_t *s)
{
    if(s->status.state==HLOG_STORE_PREPARE){
        hlog_begin_t b;const hlog_entry_t *e=s->directory.entries+s->session_index;memset(&b,0,sizeof(b));memcpy(b.session_id,e->session_id,16);memcpy(b.manifest_sha256,e->manifest_sha256,32);b.total_bytes=s->manifest_bytes;b.fragment_index=(uint16_t)s->fragment_index;b.fragment_count=(uint16_t)((s->manifest_bytes+175)/176);b.offset=s->fragment_index*176;b.fragment_bytes=(uint16_t)(s->manifest_bytes-b.offset>176?176:s->manifest_bytes-b.offset);
        if(hlog_begin_encode(s->page,s->directory.next_page,&b,s->manifest+b.offset)!=HLOG_OK){fail(s,HLOG_BAD_ARGUMENT);return;}s->phase=1;s->job=JOB_PAGE_WRITE;
    }else if(s->status.state==HLOG_STORE_RECORDING||s->status.state==HLOG_STORE_CLOSING){
        uint32_t tail=atomic_load_explicit(&s->queue_tail,memory_order_relaxed),head=atomic_load_explicit(&s->queue_head,memory_order_acquire),available=head-tail;uint8_t payload[240];unsigned count,i;
        if(s->directory.next_page>=HLOG_DATA_PAGES-1){atomic_store(&s->full,true);atomic_fetch_add(&s->dropped,available);atomic_store_explicit(&s->queue_tail,head,memory_order_release);available=0;if(s->status.state==HLOG_STORE_RECORDING)return;}
        if(available>=2||(available&&s->status.state==HLOG_STORE_CLOSING)){
            count=available>1?2:1;
            for(i=0;i<count;++i)memcpy(payload+120*i,s->queue+((tail+i)%s->queue_slots)*120,120);
            if(hlog_page_encode(s->page,2,s->directory.next_page,(uint16_t)count,payload,120*count)!=HLOG_OK){fail(s,HLOG_BAD_ARGUMENT);return;}
            atomic_store_explicit(&s->queue_tail,tail+count,memory_order_release);s->phase=2;s->job=JOB_PAGE_WRITE;
        }else if(!available&&s->status.state==HLOG_STORE_CLOSING){
            hlog_end_t e;hlog_sha256_t hash=s->stream_hash;const hlog_entry_t *entry=s->directory.entries+s->session_index;
            if(s->directory.next_page>=HLOG_DATA_PAGES){fail(s,HLOG_FULL);return;}
            memset(&e,0,sizeof(e));memcpy(e.session_id,entry->session_id,16);e.start_page=entry->start_page;e.data_pages=s->directory.next_page-entry->start_page+1;e.snapshot_count=s->status.snapshots;e.dropped_count=atomic_load(&s->dropped);e.start_us=s->start_us;e.end_us=s->stop_us;e.reason=s->stop_reason;e.flags=(atomic_load(&s->full)?1u:0u)|(s->running_started?2u:0u);hlog_sha256_final(&hash,e.stream_sha256);
            if(hlog_end_encode(s->page,s->directory.next_page,&e)!=HLOG_OK){fail(s,HLOG_BAD_ARGUMENT);return;}s->phase=3;s->job=JOB_PAGE_WRITE;
        }
    }
}
static void service_step(hlog_store_t *s,uint64_t now,bool disabled)
{
    hlog_result_t r;
    if(s->pending){r=s->flash.poll(s->flash.context,now);if(r==HLOG_BUSY)return;s->pending=false;if(r){fail(s,r);return;}completed(s);return;}
    if(s->job==JOB_NONE){if(atomic_load_explicit(&s->producer_active,memory_order_acquire))return;build_page(s);}
    if(s->job==JOB_NONE||s->status.state==HLOG_STORE_FAILED)return;
    if(!disabled&&(s->status.state==HLOG_STORE_PREPARE||s->status.state==HLOG_STORE_FORMAT||s->job>=JOB_DIR_ERASE))return;
    r=submit(s,now,disabled);if(r==HLOG_OK)s->pending=true;else if(r!=HLOG_BUSY)fail(s,r);
}
void hlog_store_service(hlog_store_t *s,uint64_t now,bool disabled)
{
    if(!s||s->status.state==HLOG_STORE_FAILED||s->export_owned)return;
    if(s->status.state==HLOG_STORE_CLOSING){
        if(now<s->close_last_service_us){fail(s,HLOG_BAD_ORDER);return;}
        uint64_t elapsed=now-s->close_last_service_us;
        if(s->close_budget_active&&(s->pending||disabled||s->job<JOB_DIR_ERASE)){
            if(elapsed>=s->close_remaining_us){fail(s,HLOG_PARTIAL);return;}
            s->close_remaining_us-=elapsed;
        }
    }
    service_step(s,now,disabled);
    if(s->status.state==HLOG_STORE_CLOSING){
        s->close_last_service_us=now;
        /* 已提交 I/O 始终计时；运行期间禁止提交的目录任务保留剩余预算。 */
        s->close_budget_active=s->pending||disabled||s->job<JOB_DIR_ERASE;
    }else s->close_budget_active=false;
}
void hlog_store_status(const hlog_store_t *s,hlog_store_status_t *out)
{
    if(s&&out){*out=s->status;out->queued=atomic_load(&s->queue_head)-atomic_load(&s->queue_tail);out->next_page=s->directory.next_page;out->dropped=atomic_load(&s->dropped);out->full=atomic_load(&s->full);}
}
hlog_result_t hlog_store_export_begin(hlog_store_t *s,bool disabled)
{
    if(!s||!disabled)return HLOG_NOT_READY;
    if(s->pending||s->job||s->export_owned||(s->status.state!=HLOG_STORE_READY&&s->status.state!=HLOG_STORE_PREPARED))return HLOG_BUSY;
    s->export_owned=true;return HLOG_OK;
}
void hlog_store_export_end(hlog_store_t *s){if(s)s->export_owned=false;}
