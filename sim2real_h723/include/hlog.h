#ifndef HLOG_H
#define HLOG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define HLOG_FLASH_BYTES 8388608u
#define HLOG_DIRECTORY_BYTES 4096u
#define HLOG_DATA_ADDRESS 8192u
#define HLOG_PAGE_BYTES 256u
#define HLOG_DATA_PAGES 32736u
#define HLOG_SNAPSHOT_BYTES 120u
#define HLOG_MAX_SESSIONS 48u
#define HLOG_MAX_MANIFEST 4096u
#define HLOG_BEGIN_FRAGMENT 176u
#define HLOG_PAGE_MAGIC 0x31474c48u
#define HLOG_DIR_MAGIC 0x31444c48u
#define HLOG_VERSION 1u

typedef enum { HLOG_OK, HLOG_BUSY, HLOG_FULL, HLOG_BAD_ARGUMENT,
    HLOG_BAD_CRC, HLOG_BAD_VERSION, HLOG_BAD_ORDER, HLOG_NOT_READY,
    HLOG_IO_ERROR, HLOG_PARTIAL, HLOG_CONFLICT } hlog_result_t;
typedef enum { HLOG_FORMAT_BEGIN=1, HLOG_FORMAT_SNAPSHOT=2,
    HLOG_FORMAT_END=3, HLOG_FORMAT_EVENT=4 } hlog_format_t;
typedef enum { HLOG_SESSION_OPEN=1, HLOG_SESSION_SEALED=2,
    HLOG_SESSION_PARTIAL=3, HLOG_SESSION_PREPARED=4 } hlog_session_state_t;

typedef struct {
    uint32_t seq;
    uint64_t snapshot_us;
    uint32_t rc_seq;
    uint64_t rc_rx_us;
    int16_t rc_channels[6];
    uint8_t enable, phase, valid_mask, status;
    float q[6], dq[6];
    uint16_t rx_age_us[6], rx_seq[6];
} hlog_snapshot_t;

typedef struct {
    uint32_t global_page;
    uint16_t count, format;
    const uint8_t *payload;
} hlog_page_view_t;
typedef struct {
    uint8_t session_id[16];
    uint32_t start_page, page_count;
    uint8_t state;
    uint8_t manifest_sha256[32];
} hlog_entry_t;
typedef struct {
    uint64_t generation;
    uint16_t count;
    uint32_t next_page;
    uint8_t partition_epoch[16], config_sha256[32];
    hlog_entry_t entries[HLOG_MAX_SESSIONS];
} hlog_directory_t;
typedef struct {
    uint8_t session_id[16], manifest_sha256[32];
    uint32_t total_bytes, offset;
    uint16_t fragment_bytes, fragment_index, fragment_count;
} hlog_begin_t;
typedef struct {
    uint8_t session_id[16];
    uint32_t start_page, data_pages, snapshot_count, dropped_count;
    uint64_t start_us, end_us;
    uint32_t reason, flags;
    uint8_t stream_sha256[32];
} hlog_end_t;
typedef struct {
    uint32_t state[8];
    uint64_t bytes;
    uint8_t block[64];
    size_t used;
} hlog_sha256_t;

uint32_t hlog_crc32_update(uint32_t state, const uint8_t *data, size_t bytes);
uint32_t hlog_crc32(const uint8_t *data, size_t bytes);
void hlog_sha256_init(hlog_sha256_t *ctx);
void hlog_sha256_update(hlog_sha256_t *ctx, const uint8_t *data, size_t bytes);
void hlog_sha256_final(hlog_sha256_t *ctx, uint8_t out[32]);
void hlog_sha256(const uint8_t *data, size_t bytes, uint8_t out[32]);
bool hlog_blank(const uint8_t *data, size_t bytes);
hlog_result_t hlog_snapshot_encode(uint8_t out[120], const hlog_snapshot_t *in);
hlog_result_t hlog_snapshot_decode(hlog_snapshot_t *out, const uint8_t in[120]);
hlog_result_t hlog_page_encode(uint8_t out[256], uint16_t format,
    uint32_t global_page, uint16_t count, const uint8_t *payload, size_t bytes);
hlog_result_t hlog_page_decode(hlog_page_view_t *out, const uint8_t in[256]);
hlog_result_t hlog_directory_encode(uint8_t out[4096], const hlog_directory_t *in);
hlog_result_t hlog_directory_decode(hlog_directory_t *out, const uint8_t in[4096]);
hlog_result_t hlog_directory_select(hlog_directory_t *out, uint8_t *slot,
    const uint8_t a[4096], const uint8_t b[4096]);
hlog_result_t hlog_begin_encode(uint8_t out[256], uint32_t page,
    const hlog_begin_t *begin, const uint8_t *fragment);
hlog_result_t hlog_begin_decode(hlog_begin_t *out, const uint8_t **fragment,
    const uint8_t page[256]);
hlog_result_t hlog_end_encode(uint8_t out[256], uint32_t page, const hlog_end_t *end);
hlog_result_t hlog_end_decode(hlog_end_t *out, const uint8_t page[256]);

typedef struct {
    uint32_t valid_pages, snapshots;
    uint8_t recovered_state;
    hlog_result_t failure;
    bool begin_verified, end_verified;
} hlog_session_scan_t;
typedef struct {
    hlog_directory_t directory;
    hlog_session_scan_t sessions[HLOG_MAX_SESSIONS];
    uint32_t next_feed, occupied_highwater, orphan_pages, bad_pages;
    uint32_t manifest_seen, last_snapshot_seq;
    uint64_t last_snapshot_us;
    uint16_t begin_fragments;
    int16_t active;
    bool blocked, have_snapshot;
    hlog_sha256_t manifest_hash, stream_hash;
} hlog_scan_t;
void hlog_scan_init(hlog_scan_t *scan, const hlog_directory_t *directory);
hlog_result_t hlog_scan_feed(hlog_scan_t *scan, uint32_t page, const uint8_t data[256]);
hlog_result_t hlog_scan_finish(hlog_scan_t *scan);

#endif
