#include "hlog.h"
#include <string.h>

void hlog_scan_init(hlog_scan_t *s,const hlog_directory_t *d)
{
    memset(s,0,sizeof(*s));s->directory=*d;s->active=-1;
}
static hlog_result_t reject(hlog_scan_t *s,hlog_result_t reason)
{
    hlog_session_scan_t *r=s->sessions+s->active;
    r->failure=reason;r->recovered_state=HLOG_SESSION_PARTIAL;s->blocked=true;++s->bad_pages;++s->orphan_pages;
    return reason;
}
hlog_result_t hlog_scan_feed(hlog_scan_t *s,uint32_t page,const uint8_t data[256])
{
    unsigned i;int16_t entry=-1;hlog_page_view_t v;hlog_result_t result;
    hlog_session_scan_t *r;const hlog_entry_t *e;
    if(!s||!data||page!=s->next_feed||page>=HLOG_DATA_PAGES)return HLOG_BAD_ORDER;
    ++s->next_feed;
    if(!hlog_blank(data,256))s->occupied_highwater=page+1;
    for(i=0;i<s->directory.count;++i){
        const hlog_entry_t *candidate=s->directory.entries+i;
        uint32_t limit=i+1<s->directory.count?s->directory.entries[i+1].start_page:HLOG_DATA_PAGES;
        if(candidate->state!=HLOG_SESSION_OPEN)limit=candidate->start_page+candidate->page_count;
        if(page>=candidate->start_page&&page<limit)entry=(int16_t)i;
    }
    if(entry<0){if(!hlog_blank(data,256))++s->orphan_pages;return HLOG_OK;}
    if(s->active!=entry){
        s->active=entry;s->blocked=false;s->manifest_seen=0;s->begin_fragments=0;s->have_snapshot=false;
        hlog_sha256_init(&s->manifest_hash);hlog_sha256_init(&s->stream_hash);
    }
    r=s->sessions+entry;e=s->directory.entries+entry;
    if(s->blocked||r->end_verified){if(!hlog_blank(data,256))++s->orphan_pages;return HLOG_OK;}
    if(hlog_blank(data,256)){s->blocked=true;return HLOG_OK;}
    result=hlog_page_decode(&v,data);
    if(result||v.global_page!=page)return reject(s,result?result:HLOG_BAD_ORDER);
    if(!r->begin_verified){
        hlog_begin_t b;const uint8_t *fragment;uint8_t sha[32];
        result=hlog_begin_decode(&b,&fragment,data);
        if(result||memcmp(b.session_id,e->session_id,16)||memcmp(b.manifest_sha256,e->manifest_sha256,32)||b.fragment_index!=s->begin_fragments||b.offset!=s->manifest_seen)return reject(s,result?result:HLOG_BAD_ORDER);
        hlog_sha256_update(&s->manifest_hash,fragment,b.fragment_bytes);
        s->manifest_seen+=b.fragment_bytes;++s->begin_fragments;
        if(s->begin_fragments==b.fragment_count){
            hlog_sha256_final(&s->manifest_hash,sha);
            if(s->manifest_seen!=b.total_bytes||memcmp(sha,e->manifest_sha256,32))return reject(s,HLOG_BAD_CRC);
            r->begin_verified=true;
        }
    }else if(v.format==HLOG_FORMAT_SNAPSHOT){
        uint32_t last=s->last_snapshot_seq;uint64_t last_us=s->last_snapshot_us;bool have=s->have_snapshot;
        for(i=0;i<v.count;++i){hlog_snapshot_t snapshot;
            result=hlog_snapshot_decode(&snapshot,v.payload+120*i);
            if(result)return reject(s,result);
            if((!have&&snapshot.seq!=0)||(have&&(last==UINT32_MAX||snapshot.seq!=last+1||snapshot.snapshot_us<=last_us)))return reject(s,HLOG_BAD_ORDER);
            last=snapshot.seq;last_us=snapshot.snapshot_us;have=true;
        }
        s->last_snapshot_seq=last;s->last_snapshot_us=last_us;s->have_snapshot=have;r->snapshots+=v.count;
    }else if(v.format==HLOG_FORMAT_END){
        hlog_end_t end;hlog_sha256_t hash=s->stream_hash;uint8_t sha[32];
        result=hlog_end_decode(&end,data);hlog_sha256_final(&hash,sha);
        if(result||memcmp(end.session_id,e->session_id,16)||end.start_page!=e->start_page||end.data_pages!=page-e->start_page+1||end.snapshot_count!=r->snapshots||memcmp(end.stream_sha256,sha,32))return reject(s,result?result:HLOG_BAD_CRC);
        r->end_verified=true;r->recovered_state=HLOG_SESSION_SEALED;++r->valid_pages;return HLOG_OK;
    }else if(v.format!=HLOG_FORMAT_EVENT)return reject(s,HLOG_BAD_ORDER);
    hlog_sha256_update(&s->stream_hash,data,256);++r->valid_pages;
    return HLOG_OK;
}
hlog_result_t hlog_scan_finish(hlog_scan_t *s)
{
    unsigned i;hlog_result_t result=HLOG_OK;
    if(!s||s->next_feed!=HLOG_DATA_PAGES)return HLOG_BAD_ORDER;
    for(i=0;i<s->directory.count;++i){hlog_session_scan_t *r=s->sessions+i;
        if(!r->end_verified){r->recovered_state=(r->begin_verified&&!r->snapshots&&!r->failure)?HLOG_SESSION_PREPARED:HLOG_SESSION_PARTIAL;result=HLOG_PARTIAL;}
        if(s->directory.entries[i].state==HLOG_SESSION_SEALED&&r->valid_pages!=s->directory.entries[i].page_count){if(!r->failure)r->failure=HLOG_BAD_ORDER;r->recovered_state=HLOG_SESSION_PARTIAL;result=HLOG_PARTIAL;}
        if(s->directory.entries[i].state==HLOG_SESSION_PARTIAL){r->recovered_state=HLOG_SESSION_PARTIAL;result=HLOG_PARTIAL;}
        if(s->directory.entries[i].state==HLOG_SESSION_SEALED&&!r->end_verified){r->recovered_state=HLOG_SESSION_PARTIAL;result=HLOG_PARTIAL;}
    }
    return result;
}
