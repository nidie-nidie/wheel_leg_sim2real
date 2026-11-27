#ifndef HLOG_STORE_H
#define HLOG_STORE_H
#include "hlog.h"
#include <stdatomic.h>

typedef struct {
    void *context;
    hlog_result_t (*read)(void *,uint32_t,uint8_t *,size_t,uint64_t);
    hlog_result_t (*program)(void *,uint32_t,const uint8_t *,size_t,uint64_t);
    hlog_result_t (*erase)(void *,uint32_t,bool,uint64_t);
    hlog_result_t (*poll)(void *,uint64_t);
} hlog_flash_ops_t;
typedef enum { HLOG_STORE_IDLE, HLOG_STORE_MOUNT, HLOG_STORE_READY,
    HLOG_STORE_PREPARE, HLOG_STORE_PREPARED, HLOG_STORE_RECORDING,
    HLOG_STORE_CLOSING, HLOG_STORE_FORMAT, HLOG_STORE_FAILED } hlog_store_state_t;
typedef struct {
    hlog_store_state_t state;
    hlog_result_t error;
    uint32_t snapshots, dropped, queued, next_page;
    bool full;
} hlog_store_status_t;
typedef struct {
    hlog_flash_ops_t flash;
    hlog_directory_t directory;
    hlog_scan_t scan;
    hlog_store_status_t status;
    uint8_t directories[2][4096];
    uint8_t image[4096], readback[4096], page[256], manifest[4096];
    uint8_t *queue;
    size_t queue_slots;
    _Atomic(uint32_t) queue_head, queue_tail, producer_state, dropped;
    _Atomic(bool) full, producer_active;
    uint32_t phase, cursor, job, continuation, manifest_bytes, fragment_index;
    uint32_t session_index, stop_reason;
    uint64_t start_us, stop_us, close_remaining_us, close_last_service_us, close_timeout_us;
    uint8_t selected_slot, target_slot;
    bool pending, running_started, export_owned, close_budget_active;
    hlog_sha256_t stream_hash;
} hlog_store_t;

hlog_result_t hlog_store_init(hlog_store_t *,const hlog_flash_ops_t *,
    uint8_t *queue,size_t queue_bytes,uint64_t close_timeout_us);
hlog_result_t hlog_store_mount(hlog_store_t *);
hlog_result_t hlog_store_format(hlog_store_t *,const uint8_t epoch[16],
    const uint8_t config_sha256[32],bool disabled);
hlog_result_t hlog_store_prepare(hlog_store_t *,const uint8_t session_id[16],
    const uint8_t *manifest,size_t bytes);
bool hlog_store_ready(const hlog_store_t *);
hlog_result_t hlog_store_start(hlog_store_t *,uint64_t enable_us);
hlog_result_t hlog_store_enqueue(hlog_store_t *,const uint8_t snapshot[120]);
void hlog_store_stop(hlog_store_t *,uint64_t stop_us,uint32_t reason);
void hlog_store_service(hlog_store_t *,uint64_t now_us,bool motor_disabled);
void hlog_store_status(const hlog_store_t *,hlog_store_status_t *);
/* 除enqueue外由唯一日志后台调用；导出期间禁止prepare/format提交。 */
hlog_result_t hlog_store_export_begin(hlog_store_t *,bool motor_disabled);
void hlog_store_export_end(hlog_store_t *);

#endif
