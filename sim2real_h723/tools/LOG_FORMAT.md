# H723日志与只读USB工具

实现入口为 `include/hlog.h`、`hlog_store.h`、`firmware/App/h723_w25.h` 和 `h723_usb.h`。所有整数及IEEE-754 float32显式little-endian。生产实现不依赖结构体内存布局。

## 目录和会话

Flash前两份4KiB目录分别独立完整：80B头、至多48项64B目录项、其余0xFF。头偏移为magic0/u32、version4/u16、header_size6/u16、generation8/u64、count16/u16、capacity18/u16、next_global_page20/u32、partition_epoch24/16B、config_sha25640/32B、CRC72/u32、flags76/u32=0。CRC覆盖0..71与76..4095。数据起始8192，物理global_page=(address−8192)/256。两目录同generation但内容不同明确冲突；最高有效generation获选，不覆盖孤立页。选择器使用调用者输出作为验证工作区，仅HLOG_OK保证有效输出，失败时清零且不修改slot；调用者需独占输出并保证不与两个原始输入重叠。

mount对所有历史状态重新核验当前页，而非仅恢复OPEN。目录状态与extent采用当前CRC/Begin/End验证得到的有效前缀；原SEALED缺失有效End或extent不符标为PARTIAL。PARTIAL允许page_count=0以保留首Begin已损坏的会话身份，USB拒绝读取空extent。原始目录输入保留在scan.directory和directories，损坏数据页原址保留；occupied_highwater覆盖全部非空页，新会话不得复用这些地址。

SessionBegin页payload为64B头+最多176B manifest片段：session_id0/16B、total16/u32、offset20/u32、fragment_size24/u16、index26/u16、count28/u16、reserved30/u16=0、manifest_sha25632/32B。manifest≤4096B，片段数严格ceil(total/176)。所有页回读后才提交OPEN目录。

SessionEnd payload96B：session_id0/16B、start_page16/u32、data_pages20/u32（含Begin和End）、snapshot_count24/u32、dropped28/u32、start_us32/u64、end_us40/u64、reason48/u32、flags52/u32、stream_sha25656/32B、reserved88/8B=0。stream_sha256覆盖本会话所有End之前的完整256B页，包含页头、CRC和padding；不包含End。flags bit0=full，bit1=已START采样。未START已准备会话可单独结束；重启无End且只有完整Begin恢复为PREPARED，出现快照而无End为PARTIAL。

RAM队列要求2的幂条目，建议128×120=15360B。enqueue为唯一采样生产者，其余store生命周期和service均由唯一后台调用。START/STOP从独立控制状态机向后台传事件；不能在控制任务同步等待Flash。START仅将已准备会话切入RAM采样。store和USB通过export lease独占Flash；配置和擦除不能并行导出。

停止后的收尾预算只计算允许推进的时间及已提交操作的等待时间。再次START期间，禁止提交的目录擦写等待不消耗收尾预算；已经提交的操作仍受期限约束，重复START不会重置预算。新会话等待旧会话收尾和准备完成，期间logger_not_ready明确保留；电机控制继续按START执行。

每个会话首条snapshot.seq=0，此后严格递增1，snapshot_us严格递增；出现缺号、重复、倒序或非递增时间的页不属于有效前缀。队列或Flash容量耗尽时锁存full并拒绝本会话后续快照、持续累计dropped；已接受的连续前缀继续写入并有限收尾。

## USB HLU1 v1

帧头64B：magic0/u32=0x31554C48、version4/u16=1、op6/u16、request_id8/u32、status12/u32、session_id16/16B、offset32/u32、length36/u32、payload_bytes40/u32、flags44/u32、reserved48/12B=0、CRC60/u32。payload最多512B。CRC为ISO-HDLC，覆盖头0..59和完整payload。请求status=0；响应回显op/id/session/offset/flags。status数值对应hlog_result_t。帧CRC不代替整会话SHA。

- INFO(1)：零session、offset、length、payload、flags。响应8个u32：flash_bytes、data_pages、store_state、session_count、next_page、orphan_pages、store_error、hardware_verified（本实现固定0，软件成功不能自行变为实板验证）。
- LIST(2)：offset为目录项索引，length为1..8项，响应原64B目录项；请求payload与flags为空。允许取0项之外的边界检查与目录一致。
- READ(3)，flags=0：session必须为非OPEN且page_count>0。offset为该会话extent内字节偏移，length为1..512，请求无payload；响应payload为对应字节，响应length为完整extent字节数。
- READ(3)，flags=1：offset/length/payload为空。后台从Flash读取整个有效extent并返回32B SHA256，响应length为extent总字节数。PC下载及续传完成后必须将本机全文件SHA与此值相等才标记complete。
- CONFIG(4)：仅准备日志manifest，不修改控制模式、不使能电机。header session指定会话ID，length指定完整manifest字节数，offset指定按序分片位置，payload为≤512B片段；offset0重新开始分片。完成后调用端提供的严格validate_manifest回调，再交store_prepare异步写入。回调缺失/身份不符拒绝。响应length是已收片段字节数，成功响应不代表Flash准备完成；INFO状态需为PREPARED。manifest实际身份必须由整合端验证。
- ERASE(5)：offset/length/flags为空，payload恰56B：epoch16B+config_sha25632B+ASCII `ERASELOG`8B。仅START暂停且没有pending/job/export占有时接受，允许明确擦除未START的PREPARED会话。返回成功仅代表启动后台逐扇区擦除；INFO报告后续结果。

所有命令仅START暂停时执行，不含电机使能/切换命令；历史API中的disabled指策略暂停，电机保持参考dev的使能状态。USB RX回调仅入2048B原子RAM环，溢出计数而非阻塞；解析/Flash/发送只在低优先级后台。单个响应buffer从CDC接受到TX完成保持不变，BUSY重试最多2s，已经提交的buffer不因超时被重用。断连必须先由USB栈取消传输再调用disconnected；不擦除、不改变电机权限。

USB逻辑服务在Flash准备前建立。探测未完成时INFO报告NOT_READY；Flash初始化或探测失败后INFO继续返回对应错误，其余存储请求返回NOT_READY，且不调用Flash。硬件不可用时不能通过擦除请求绕过该状态。

断连回调只发布原子事件，后台唯一所有者清理解析、分片和发送状态；仍有Flash读取时先等待该操作完成，再释放导出占有权。

`log_client.py --port COMxx --list` 与 `--session HEX --output FILE` 仅查询/下载。续传核对目录身份、字节界限和最终设备SHA；原始文件与`.download.json`保留。`log_decode.py PARTITION --output REPORT`独立检查完整8MiB分区，保留来源SHA、目录选择、有效前缀、孤立页和失败原因。JSON中无效反馈的非有限浮点转null并保留valid_mask，原始字节不改。基础快照不是完整CAN事件/控制映射证据。

首次显式格式化入口为 `log_client.py --port COMxx --format --confirm ERASELOG --manifest COMPILED_MANIFEST --output FORMAT_REPORT.json`，销毁整个日志分区。epoch使用新UUID，config_sha为用户给出的完整编译manifest SHA，不推断板卡身份。请求前保存报告，请求被接受后轮询INFO直至READY/PREPARED、明确故障或超时；只记录真实响应，失败保留已有报告。该软件接口当前没有实板执行证据。

## HAL边界与待验收

普通1线03/02/20 indirect，未使用quad/QE配置、DMA或memory mapped。BSP负责OCTOSPI2实际时钟、GPIO、IRQ，HAL Rx/Tx/Cmd/Error回调仅转发h723_w25_irq。驱动先读实际JEDEC及SR1..3；只接受EF4017/EF7017的8MiB标识。编程前空白检查、WEL/WIP检查、逐字节回读；擦除后逐页检查整个4KiB。单页事务软件期限20ms、扇区450ms；超时锁住buffer和驱动，不能重新使用可能仍被硬件占有的buffer。

`h723_w25_quiescent`只在已识别设备、无当前操作、成功完成、HAL READY且硬件BUSY清零时返回true。擦写成功须经过WIP清零与回读；超时/错误不会因此释放未知占有。该条件用于存储操作和buffer所有权判断。Flash准备、收尾或失败状态不增加电机使能条件。

所有host/ARM编译、文件CRC/SHA及恢复扫描证据均是软件证据。真实ID/引脚/IRQ、忙碌时长、200Hz持续记录、断电、USB BUSY/断连和读回仍未实板验证。本轮没有烧录、擦除或运动。

当前mount逐256B事务完整扫描32736个数据页。每事务至少一次提交和一次poll完成；假如日志后台每1ms仅调用一次service，仅调度开销下界约65.5s，再加实际Flash传输、CRC与目录提交，不能把它写成实测启动耗时。motor控制不等待扫描；扫描完成前明确logger_not_ready。此可用性限制保留，待实板吞吐证据后再决定批量扫描优化，不能省略全分区孤立页检查。
