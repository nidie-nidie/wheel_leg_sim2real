#include "hlog.h"
#include <math.h>
#include <string.h>

_Static_assert(sizeof(float)==4,"float32 required");
static uint16_t u16(const uint8_t *p){return (uint16_t)((uint16_t)p[0]|((uint16_t)p[1]<<8));}
static uint32_t u32(const uint8_t *p){return (uint32_t)p[0]|((uint32_t)p[1]<<8)|((uint32_t)p[2]<<16)|((uint32_t)p[3]<<24);}
static uint64_t u64(const uint8_t *p){return (uint64_t)u32(p)|((uint64_t)u32(p+4)<<32);}
static void p16(uint8_t *p,uint16_t v){p[0]=(uint8_t)v;p[1]=(uint8_t)(v>>8);}
static void p32(uint8_t *p,uint32_t v){unsigned i;for(i=0;i<4;++i)p[i]=(uint8_t)(v>>(8*i));}
static void p64(uint8_t *p,uint64_t v){p32(p,(uint32_t)v);p32(p+4,(uint32_t)(v>>32));}
static void pf(uint8_t *p,float f){uint32_t v;memcpy(&v,&f,4);p32(p,v);}
static float uf(const uint8_t *p){uint32_t v=u32(p);float f;memcpy(&f,&v,4);return f;}
static uint32_t skip_crc(const uint8_t *p,size_t total,size_t offset)
{
    uint32_t s=hlog_crc32_update(0xffffffffu,p,offset);
    return hlog_crc32_update(s,p+offset+4,total-offset-4)^0xffffffffu;
}
static bool zeros(const uint8_t *p,size_t n){size_t i;for(i=0;i<n;++i)if(p[i])return false;return true;}
static hlog_result_t valid_snapshot(const hlog_snapshot_t *s)
{
    unsigned i;
    if(s->valid_mask&0xc0u || s->enable>1 || s->rc_rx_us>s->snapshot_us)return HLOG_BAD_ARGUMENT;
    for(i=0;i<6;++i)if((s->valid_mask&(1u<<i)) && (!isfinite(s->q[i])||!isfinite(s->dq[i])||s->rx_age_us[i]==65535u))return HLOG_BAD_ARGUMENT;
    return HLOG_OK;
}
hlog_result_t hlog_snapshot_encode(uint8_t out[120],const hlog_snapshot_t *s)
{
    unsigned i;if(!out||!s||valid_snapshot(s)!=HLOG_OK)return HLOG_BAD_ARGUMENT;
    memset(out,0,120);p32(out,s->seq);p64(out+4,s->snapshot_us);p32(out+12,s->rc_seq);p64(out+16,s->rc_rx_us);
    for(i=0;i<6;++i){p16(out+24+2*i,(uint16_t)s->rc_channels[i]);pf(out+40+4*i,s->q[i]);pf(out+64+4*i,s->dq[i]);p16(out+88+2*i,s->rx_age_us[i]);p16(out+100+2*i,s->rx_seq[i]);}
    out[36]=s->enable;out[37]=s->phase;out[38]=s->valid_mask;out[39]=s->status;p32(out+112,skip_crc(out,120,112));return HLOG_OK;
}
hlog_result_t hlog_snapshot_decode(hlog_snapshot_t *s,const uint8_t in[120])
{
    unsigned i;if(!s||!in)return HLOG_BAD_ARGUMENT;
    if(u32(in+112)!=skip_crc(in,120,112))return HLOG_BAD_CRC;
    if(u32(in+116))return HLOG_BAD_VERSION;
    memset(s,0,sizeof(*s));s->seq=u32(in);s->snapshot_us=u64(in+4);s->rc_seq=u32(in+12);s->rc_rx_us=u64(in+16);
    s->enable=in[36];s->phase=in[37];s->valid_mask=in[38];s->status=in[39];
    for(i=0;i<6;++i){s->rc_channels[i]=(int16_t)u16(in+24+2*i);s->q[i]=uf(in+40+4*i);s->dq[i]=uf(in+64+4*i);s->rx_age_us[i]=u16(in+88+2*i);s->rx_seq[i]=u16(in+100+2*i);}
    return valid_snapshot(s);
}
hlog_result_t hlog_page_encode(uint8_t out[256],uint16_t format,uint32_t page,uint16_t count,const uint8_t *payload,size_t bytes)
{
    if(!out||page>=HLOG_DATA_PAGES||bytes>240||(!payload&&bytes)||format<1||format>4)return HLOG_BAD_ARGUMENT;
    if(format==HLOG_FORMAT_SNAPSHOT && (count>2||bytes!=(size_t)count*120))return HLOG_BAD_ARGUMENT;
    if(format!=HLOG_FORMAT_SNAPSHOT && count!=1)return HLOG_BAD_ARGUMENT;
    memset(out,0xff,256);p32(out,HLOG_PAGE_MAGIC);p32(out+4,page);p16(out+8,count);p16(out+10,format);
    if(bytes)memcpy(out+16,payload,bytes);p32(out+12,skip_crc(out,256,12));return HLOG_OK;
}
hlog_result_t hlog_page_decode(hlog_page_view_t *v,const uint8_t in[256])
{
    if(!v||!in)return HLOG_BAD_ARGUMENT;
    if(u32(in)!=HLOG_PAGE_MAGIC)return HLOG_BAD_VERSION;
    if(u32(in+12)!=skip_crc(in,256,12))return HLOG_BAD_CRC;
    v->global_page=u32(in+4);v->count=u16(in+8);v->format=u16(in+10);v->payload=in+16;
    if(v->global_page>=HLOG_DATA_PAGES||v->format<1||v->format>4)return HLOG_BAD_VERSION;
    if(v->format==HLOG_FORMAT_SNAPSHOT){
        unsigned i;hlog_snapshot_t s;
        if(v->count>2)return HLOG_BAD_VERSION;
        for(i=0;i<v->count;++i)if(hlog_snapshot_decode(&s,in+16+i*120)!=HLOG_OK)return HLOG_BAD_CRC;
        if(!hlog_blank(in+16+v->count*120,240-v->count*120))return HLOG_BAD_VERSION;
    }else if(v->count!=1)return HLOG_BAD_VERSION;
    return HLOG_OK;
}
static hlog_result_t valid_directory(const hlog_directory_t *d)
{
    unsigned i,j,open=0;uint32_t previous_end=0;
    if(d->count>48||d->next_page>HLOG_DATA_PAGES||!d->generation)return HLOG_BAD_ARGUMENT;
    for(i=0;i<d->count;++i){const hlog_entry_t *e=d->entries+i;
        if(zeros(e->session_id,16)||e->start_page>=HLOG_DATA_PAGES||e->page_count>HLOG_DATA_PAGES-e->start_page||e->start_page<previous_end||e->state<1||e->state>4)return HLOG_BAD_ARGUMENT;
        if(e->state==HLOG_SESSION_OPEN){++open;if(i+1!=d->count)return HLOG_BAD_ORDER;}
        else if(!e->page_count&&e->state!=HLOG_SESSION_PARTIAL)return HLOG_BAD_ARGUMENT;
        previous_end=e->start_page+e->page_count;
        for(j=0;j<i;++j)if(!memcmp(e->session_id,d->entries[j].session_id,16))return HLOG_CONFLICT;
    }
    if(open>1||d->next_page<previous_end)return HLOG_BAD_ORDER;
    return HLOG_OK;
}
hlog_result_t hlog_directory_encode(uint8_t out[4096],const hlog_directory_t *d)
{
    unsigned i;hlog_result_t r;if(!out||!d)return HLOG_BAD_ARGUMENT;r=valid_directory(d);if(r)return r;
    memset(out,0xff,4096);p32(out,HLOG_DIR_MAGIC);p16(out+4,1);p16(out+6,80);p64(out+8,d->generation);p16(out+16,d->count);p16(out+18,48);p32(out+20,d->next_page);memcpy(out+24,d->partition_epoch,16);memcpy(out+40,d->config_sha256,32);p32(out+76,0);
    for(i=0;i<d->count;++i){uint8_t *p=out+80+64*i;const hlog_entry_t *e=d->entries+i;memcpy(p,e->session_id,16);p32(p+16,e->start_page);p32(p+20,e->page_count);p[24]=e->state;memset(p+25,0,7);memcpy(p+32,e->manifest_sha256,32);}
    p32(out+72,skip_crc(out,4096,72));return HLOG_OK;
}
hlog_result_t hlog_directory_decode(hlog_directory_t *d,const uint8_t in[4096])
{
    unsigned i;if(!d||!in)return HLOG_BAD_ARGUMENT;
    if(u32(in)!=HLOG_DIR_MAGIC||u16(in+4)!=1||u16(in+6)!=80||u16(in+18)!=48||u32(in+76))return HLOG_BAD_VERSION;
    if(u32(in+72)!=skip_crc(in,4096,72))return HLOG_BAD_CRC;
    memset(d,0,sizeof(*d));d->generation=u64(in+8);d->count=u16(in+16);d->next_page=u32(in+20);memcpy(d->partition_epoch,in+24,16);memcpy(d->config_sha256,in+40,32);
    if(d->count>48)return HLOG_BAD_VERSION;
    for(i=0;i<d->count;++i){const uint8_t *p=in+80+64*i;hlog_entry_t *e=d->entries+i;memcpy(e->session_id,p,16);e->start_page=u32(p+16);e->page_count=u32(p+20);e->state=p[24];if(!zeros(p+25,7))return HLOG_BAD_VERSION;memcpy(e->manifest_sha256,p+32,32);}
    if(!hlog_blank(in+80+64*d->count,4096-80-64*d->count))return HLOG_BAD_VERSION;
    return valid_directory(d);
}
hlog_result_t hlog_directory_select(hlog_directory_t *out,uint8_t *slot,const uint8_t a[4096],const uint8_t b[4096])
{
    uint64_t ga,gb;uint8_t selected;hlog_result_t ra,rb;
    if(!out||!slot||!a||!b)return HLOG_BAD_ARGUMENT;
    ra=hlog_directory_decode(out,a);ga=ra?0:out->generation;
    rb=hlog_directory_decode(out,b);gb=rb?0:out->generation;
    if(ra&&rb){memset(out,0,sizeof(*out));return HLOG_NOT_READY;}
    if(!ra&&!rb&&ga==gb&&memcmp(a,b,4096)){memset(out,0,sizeof(*out));return HLOG_CONFLICT;}
    selected=(uint8_t)(ra?1:(rb?0:(gb>ga)));
    if(hlog_directory_decode(out,selected?b:a)!=HLOG_OK){memset(out,0,sizeof(*out));return HLOG_BAD_CRC;}
    *slot=selected;return HLOG_OK;
}
hlog_result_t hlog_begin_encode(uint8_t out[256],uint32_t page,const hlog_begin_t *b,const uint8_t *fragment)
{
    uint8_t p[240];
    if(!b||!fragment||!b->total_bytes||b->total_bytes>4096||b->fragment_count!=(b->total_bytes+175)/176||b->fragment_index>=b->fragment_count||b->offset!=(uint32_t)b->fragment_index*176||b->offset>=b->total_bytes||b->fragment_bytes!=(b->total_bytes-b->offset>176?176:b->total_bytes-b->offset))return HLOG_BAD_ARGUMENT;
    memset(p,0xff,240);memcpy(p,b->session_id,16);p32(p+16,b->total_bytes);p32(p+20,b->offset);p16(p+24,b->fragment_bytes);p16(p+26,b->fragment_index);p16(p+28,b->fragment_count);p16(p+30,0);memcpy(p+32,b->manifest_sha256,32);memcpy(p+64,fragment,b->fragment_bytes);
    return hlog_page_encode(out,1,page,1,p,240);
}
hlog_result_t hlog_begin_decode(hlog_begin_t *b,const uint8_t **fragment,const uint8_t page[256])
{
    hlog_page_view_t v;hlog_result_t r;if(!b||!fragment)return HLOG_BAD_ARGUMENT;r=hlog_page_decode(&v,page);if(r)return r;if(v.format!=1)return HLOG_BAD_VERSION;
    memcpy(b->session_id,v.payload,16);b->total_bytes=u32(v.payload+16);b->offset=u32(v.payload+20);b->fragment_bytes=u16(v.payload+24);b->fragment_index=u16(v.payload+26);b->fragment_count=u16(v.payload+28);memcpy(b->manifest_sha256,v.payload+32,32);*fragment=v.payload+64;
    if(u16(v.payload+30)||!b->total_bytes||b->total_bytes>4096||!b->fragment_bytes||b->fragment_bytes>176||b->offset>b->total_bytes||b->fragment_bytes>b->total_bytes-b->offset||b->fragment_count!=(b->total_bytes+175)/176||b->fragment_index>=b->fragment_count||b->offset!=(uint32_t)b->fragment_index*176)return HLOG_BAD_VERSION;
    if(b->fragment_bytes!=(b->total_bytes-b->offset>176?176:b->total_bytes-b->offset)||!hlog_blank(v.payload+64+b->fragment_bytes,176-b->fragment_bytes))return HLOG_BAD_VERSION;
    return HLOG_OK;
}
hlog_result_t hlog_end_encode(uint8_t out[256],uint32_t page,const hlog_end_t *e)
{
    uint8_t p[96];if(!e||e->end_us<e->start_us)return HLOG_BAD_ARGUMENT;
    memset(p,0,96);memcpy(p,e->session_id,16);p32(p+16,e->start_page);p32(p+20,e->data_pages);p32(p+24,e->snapshot_count);p32(p+28,e->dropped_count);p64(p+32,e->start_us);p64(p+40,e->end_us);p32(p+48,e->reason);p32(p+52,e->flags);memcpy(p+56,e->stream_sha256,32);
    return hlog_page_encode(out,3,page,1,p,96);
}
hlog_result_t hlog_end_decode(hlog_end_t *e,const uint8_t page[256])
{
    hlog_page_view_t v;hlog_result_t r;if(!e)return HLOG_BAD_ARGUMENT;r=hlog_page_decode(&v,page);if(r)return r;if(v.format!=3||!zeros(v.payload+88,8)||!hlog_blank(v.payload+96,144))return HLOG_BAD_VERSION;
    memcpy(e->session_id,v.payload,16);e->start_page=u32(v.payload+16);e->data_pages=u32(v.payload+20);e->snapshot_count=u32(v.payload+24);e->dropped_count=u32(v.payload+28);e->start_us=u64(v.payload+32);e->end_us=u64(v.payload+40);e->reason=u32(v.payload+48);e->flags=u32(v.payload+52);memcpy(e->stream_sha256,v.payload+56,32);return e->end_us>=e->start_us?HLOG_OK:HLOG_BAD_ORDER;
}
