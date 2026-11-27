#define _CRT_SECURE_NO_WARNINGS
#include "hlog.h"
#include "hlog_store.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* 使用生产编码器构建并读回真实文件；不模拟HAL、Flash或硬件时序。 */
static unsigned checks;
#define CHECK(x) do { if(!(x)){fprintf(stderr,"check failed line %d: %s\n",__LINE__,#x);exit(2);} ++checks;} while(0)
static uint8_t partition[HLOG_FLASH_BYTES];
static uint8_t page[256], record[120], manifest[4096], a[4096], b[4096];
static hlog_scan_t scan;
static hlog_directory_t directory, decoded;

static void feed_file(const char *path,hlog_scan_t *s,const hlog_directory_t *d)
{
    FILE *f=fopen(path,"rb");uint32_t i;CHECK(f!=NULL);CHECK(!fseek(f,HLOG_DATA_ADDRESS,SEEK_SET));hlog_scan_init(s,d);
    for(i=0;i<HLOG_DATA_PAGES;++i){CHECK(fread(page,1,256,f)==256);(void)hlog_scan_feed(s,i,page);}CHECK(fclose(f)==0);
}
static void scan_memory(void)
{
    uint32_t i;hlog_scan_init(&scan,&directory);
    for(i=0;i<HLOG_DATA_PAGES;++i)(void)hlog_scan_feed(&scan,i,partition+8192+i*256);
}
int main(int argc,char **argv)
{
    static const uint8_t expected[32]={0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad};
    uint8_t hash[32],slot,pair[240];hlog_snapshot_t snapshot={0},readback;hlog_begin_t begin={0};hlog_end_t end={0};hlog_sha256_t stream;hlog_page_view_t view;uint32_t i;FILE *f;const char *path=argc>1?argv[1]:"logging_partition.bin";
    CHECK(hlog_crc32((const uint8_t *)"123456789",9)==0xcbf43926u);hlog_sha256((const uint8_t *)"abc",3,hash);CHECK(!memcmp(hash,expected,32));
    snapshot.seq=0;snapshot.snapshot_us=123456789;snapshot.rc_seq=3;snapshot.rc_rx_us=123456000;snapshot.valid_mask=63;snapshot.enable=1;snapshot.phase=2;
    for(i=0;i<6;++i){snapshot.q[i]=(float)i*0.25f;snapshot.dq[i]=-(float)i*1.5f;snapshot.rx_age_us[i]=(uint16_t)(100+i);snapshot.rx_seq[i]=(uint16_t)(65530+i);snapshot.rc_channels[i]=(int16_t)(-300+(int)i);}
    CHECK(hlog_snapshot_encode(record,&snapshot)==HLOG_OK);CHECK(record[36]==1&&record[38]==63&&record[116]==0);CHECK(hlog_snapshot_decode(&readback,record)==HLOG_OK);CHECK(readback.snapshot_us==snapshot.snapshot_us&&readback.q[5]==1.25f&&readback.dq[5]==-7.5f);
    record[40]^=1;CHECK(hlog_snapshot_decode(&readback,record)==HLOG_BAD_CRC);record[40]^=1;
    CHECK(hlog_page_encode(page,2,HLOG_DATA_PAGES,1,record,120)==HLOG_BAD_ARGUMENT);CHECK(hlog_page_encode(page,2,0,1,record,120)==HLOG_OK);CHECK(hlog_page_decode(&view,page)==HLOG_OK&&view.count==1);page[255]^=1;CHECK(hlog_page_decode(&view,page)==HLOG_BAD_CRC);
    memset(partition,0xff,sizeof(partition));memset(&directory,0,sizeof(directory));directory.generation=1;directory.count=1;directory.next_page=24;directory.partition_epoch[0]=77;directory.config_sha256[0]=55;
    directory.entries[0].session_id[0]=17;directory.entries[0].start_page=0;directory.entries[0].state=HLOG_SESSION_OPEN;
    for(i=0;i<4096;++i)manifest[i]=(uint8_t)(i*13u);hlog_sha256(manifest,4096,directory.entries[0].manifest_sha256);
    CHECK(hlog_directory_encode(a,&directory)==HLOG_OK);CHECK(hlog_directory_decode(&decoded,a)==HLOG_OK&&decoded.count==1);directory.generation=2;CHECK(hlog_directory_encode(b,&directory)==HLOG_OK);CHECK(hlog_directory_select(&decoded,&slot,a,b)==HLOG_OK&&slot==1&&decoded.generation==2);
    directory.config_sha256[1]=1;CHECK(hlog_directory_encode(a,&directory)==HLOG_OK);CHECK(hlog_directory_select(&decoded,&slot,a,b)==HLOG_CONFLICT);CHECK(decoded.generation==0&&decoded.count==0&&slot==1);directory.config_sha256[1]=0;
    hlog_sha256_init(&stream);memcpy(begin.session_id,directory.entries[0].session_id,16);memcpy(begin.manifest_sha256,directory.entries[0].manifest_sha256,32);begin.total_bytes=4096;begin.fragment_count=24;
    for(i=0;i<24;++i){begin.fragment_index=(uint16_t)i;begin.offset=i*176;begin.fragment_bytes=(uint16_t)(4096-begin.offset>176?176:4096-begin.offset);CHECK(hlog_begin_encode(page,i,&begin,manifest+begin.offset)==HLOG_OK);memcpy(partition+8192+i*256,page,256);hlog_sha256_update(&stream,page,256);}
    begin.fragment_count=23;CHECK(hlog_begin_encode(page,0,&begin,manifest)==HLOG_BAD_ARGUMENT);begin.fragment_count=24;
    CHECK(hlog_page_encode(page,2,24,1,record,120)==HLOG_OK);memcpy(partition+8192+24*256,page,256);hlog_sha256_update(&stream,page,256);
    memcpy(end.session_id,begin.session_id,16);end.start_page=0;end.data_pages=26;end.snapshot_count=1;end.start_us=100;end.end_us=123456789;end.flags=2;hlog_sha256_final(&stream,end.stream_sha256);CHECK(hlog_end_encode(page,25,&end)==HLOG_OK);memcpy(partition+8192+25*256,page,256);
    directory.next_page=26;directory.entries[0].page_count=26;directory.entries[0].state=HLOG_SESSION_SEALED;CHECK(hlog_directory_encode(partition,&directory)==HLOG_OK);
    f=fopen(path,"wb");CHECK(f!=NULL);CHECK(fwrite(partition,1,sizeof(partition),f)==sizeof(partition));CHECK(fclose(f)==0);feed_file(path,&scan,&directory);CHECK(hlog_scan_finish(&scan)==HLOG_OK);CHECK(scan.sessions[0].begin_verified&&scan.sessions[0].end_verified&&scan.sessions[0].snapshots==1&&scan.sessions[0].valid_pages==26&&scan.occupied_highwater==26);
    directory.entries[0].state=HLOG_SESSION_OPEN;directory.entries[0].page_count=0;memset(partition+8192+25*256,0xff,256);partition[8192+30*256]=0;hlog_scan_init(&scan,&directory);
    for(i=0;i<HLOG_DATA_PAGES;++i)(void)hlog_scan_feed(&scan,i,partition+8192+i*256);CHECK(hlog_scan_finish(&scan)==HLOG_PARTIAL);CHECK(scan.sessions[0].recovered_state==HLOG_SESSION_PARTIAL&&scan.sessions[0].valid_pages==25&&scan.sessions[0].snapshots==1&&scan.orphan_pages==1&&scan.occupied_highwater==31);
    memset(partition+8192+24*256,0xff,256);hlog_scan_init(&scan,&directory);for(i=0;i<HLOG_DATA_PAGES;++i)(void)hlog_scan_feed(&scan,i,partition+8192+i*256);CHECK(hlog_scan_finish(&scan)==HLOG_PARTIAL&&scan.sessions[0].recovered_state==HLOG_SESSION_PREPARED);
    f=fopen(path,"rb");CHECK(f!=NULL);CHECK(fread(partition,1,sizeof(partition),f)==sizeof(partition));CHECK(fclose(f)==0);
    directory.entries[0].state=HLOG_SESSION_SEALED;directory.entries[0].page_count=26;
    snapshot.seq=0;CHECK(hlog_snapshot_encode(pair,&snapshot)==HLOG_OK);
    snapshot.seq=2;snapshot.snapshot_us+=5000;CHECK(hlog_snapshot_encode(pair+120,&snapshot)==HLOG_OK);
    CHECK(hlog_page_encode(page,2,24,2,pair,240)==HLOG_OK);memcpy(partition+8192+24*256,page,256);scan_memory();
    CHECK(hlog_scan_finish(&scan)==HLOG_PARTIAL&&scan.sessions[0].failure==HLOG_BAD_ORDER&&scan.sessions[0].snapshots==0&&scan.sessions[0].valid_pages==24);
    snapshot.seq=1;snapshot.snapshot_us-=5000;CHECK(hlog_snapshot_encode(pair+120,&snapshot)==HLOG_OK);
    CHECK(hlog_page_encode(page,2,24,2,pair,240)==HLOG_OK);memcpy(partition+8192+24*256,page,256);scan_memory();
    CHECK(hlog_scan_finish(&scan)==HLOG_PARTIAL&&scan.sessions[0].failure==HLOG_BAD_ORDER&&scan.sessions[0].snapshots==0);
    CHECK(hlog_page_encode(page,2,24,1,record,120)==HLOG_OK);memcpy(partition+8192+24*256,page,256);
    partition[8192+25*256+20]^=1;scan_memory();CHECK(hlog_scan_finish(&scan)==HLOG_PARTIAL&&scan.sessions[0].recovered_state==HLOG_SESSION_PARTIAL&&scan.sessions[0].valid_pages==25);
    partition[8192+20]^=1;scan_memory();CHECK(hlog_scan_finish(&scan)==HLOG_PARTIAL&&scan.sessions[0].valid_pages==0&&scan.occupied_highwater==26);
    directory.entries[0].state=HLOG_SESSION_PARTIAL;directory.entries[0].page_count=0;CHECK(hlog_directory_encode(a,&directory)==HLOG_OK);CHECK(hlog_directory_decode(&decoded,a)==HLOG_OK&&decoded.entries[0].state==HLOG_SESSION_PARTIAL&&decoded.entries[0].page_count==0);
    printf("logging production checks=%u sizeof_store=%zu sizeof_scan=%zu hardware_verified=false\n",checks,sizeof(hlog_store_t),sizeof(hlog_scan_t));return 0;
}
