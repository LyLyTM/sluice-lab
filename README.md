# sluice-lab

Phòng thí nghiệm chính xác (exact, `Fraction`) về **lập lịch bộ nhớ host khi
reload KV-cache trên node nhiều GPU**: vì sao relay qua link của GPU khác vẫn
chạm trần, chia pool qua các socket mua được bao nhiêu, và ưu tiên reload hơn
offload tốn gì cho phía bị ưu tiên thấp.

Cảm hứng từ bài *Sluice: Scheduling Host Memory for KV-Cache Reloads on
Multi-GPU Nodes* (arXiv:2612.36934, nộp 22/12/2026). Lab chỉ đọc abstract nên
**không** tái lập hệ thống hay số liệu phần cứng của tác giả (245/442 GB/s,
428 GB/s, TTFT giảm 4,3–4,4 lần); mô hình dưới đây do lab tự định nghĩa tường
minh và mọi số liệu đều tự đo.

## Mô hình của lab

- Node gồm `S` socket; mỗi socket có trần băng thông DRAM dùng chung cho
  đọc+ghi và `L` link tới GPU local (mặc định 2 socket × 4 link × 55 = 440
  đơn vị băng thông, cùng thang với 442 GB/s trong abstract).
- Một transfer (reload hoặc offload) gồm nhiều chunk; mỗi chunk nằm trên một
  socket và đi qua một link, tiêu thụ đồng thời băng thông DRAM của socket
  chứa nó và băng thông link. Chunk đọc qua link của socket khác còn tiêu thụ
  trần fabric liên socket (khi đặt).
- Chia băng thông là max-min fair exact bằng `Fraction` (progressive
  filling); ưu tiên nghiêm ngặt = cấp cho lớp reload trước, offload dùng trần
  dư. Mô phỏng fluid hướng sự kiện arrival/completion, tốc độ hằng giữa hai
  sự kiện. Oracle placement brute-force mọi cách gán chunk vào (socket, link)
  ở quy mô nhỏ.
- Chính sách: `direct` (1 chunk, pool socket 0, link của chính GPU), `relay`
  (pool socket 0, trải mọi link), `prio_only` (relay + ưu tiên), `split`
  (pool trải đều socket, link local), `split_remote` (split nhưng link ở
  socket khác), `sluice` (split + ưu tiên reload).

## Phát hiện chính (benchmark 8 bảng, ~17 giây)

- **Relay chạm trần DRAM của socket chứa pool, đúng bằng trần đó.** Một
  reload đơn độc: direct luôn 55 (một link); relay = min(DRAM, 440) — DRAM
  100/150/200/245/300 cho relay đúng 100/150/200/245/300 dù có đủ 8 link;
  split = min(2·DRAM, 440), chạm đủ 440 ngay khi DRAM ≥ 220. Relay chỉ bằng
  split khi một socket DRAM đã nuôi nổi mọi link (DRAM ≥ 440). Dạng đóng
  `min(tổng DRAM các socket chứa dữ liệu, tổng băng thông link dùng)` khớp
  mô phỏng exact ở mọi điểm quét.
- **Thêm socket chỉ giúp phía split, relay đứng yên.** Tổng 8 link, DRAM
  150/socket: S=1/2/4/8 cho split 150/300/440/440 trong khi relay kẹt 150 ở
  mọi S — pool ghim một socket thì số socket của node không liên quan.
- **Trong burst, relay gần như không hơn direct; hai cơ chế nhân nhau.**
  8 phiên reload so le + 4 offload nền (DRAM 200): median latency direct
  37,67, relay 37,63 (hơn 0,1%), prio_only 22,60, split 18,38, sluice 10,22 —
  sluice nhanh hơn direct 3,68 lần và hơn split 1,80 lần. Kịch bản đồng bộ
  (4 offload + 4 reload): median 22/22/11/11/5,5 — mỗi cơ chế (split, ưu
  tiên) đúng một hệ số 2, cộng dồn thành 4.
- **Không ưu tiên, mỗi offload nền cộng đúng một đơn vị latency reload.**
  Một reload 550: latency split = 1,375·(n_offload+1) tuyến tính exact tới
  n=8 (12,375, gấp 9 lần), vì max-min fair chia đều trần DRAM cho mọi
  transfer. Với ưu tiên, latency bất biến 1,375 ở mọi n — reload không nhìn
  thấy offload.
- **Ưu tiên gần như miễn phí cho makespan offload, nhưng không tuyệt đối.**
  Dòng 0–16 reload đến so le: thời điểm offload xong giống hệt split và
  sluice ở mọi điểm (5,5/8,25/11/16,5/27,5) — hệ bảo toàn công việc trên nút
  thắt nên ưu tiên chỉ sắp xếp lại thứ tự. Nhưng burst so le ở bảng 3:
  offload makespan sluice 26,125 so split 25,402 (chậm hơn 2,8%) — khi mẫu
  arrival làm nút thắt dịch chuyển, ưu tiên có giá thật, nhỏ.
- **Split lệch bị phạt nặng và không trơn.** 16 chunk, tỉ lệ chunk trên
  socket 0 là 8/16 → rate 400; 10/16 → 293,3; 12/16 → 266,7; 14/16 → 220;
  16/16 → 200. Chỉ lệch 62,5/37,5 đã mất 27% băng thông: chunk thừa trên một
  socket vừa chạm trần DRAM của nó vừa xếp hàng trên ít link hơn. Số chunk
  cũng có ngưỡng: size 1000, split time 18,18 (1 chunk) → 9,09 (2) → 4,55
  (4) → 2,5 (8) và phẳng từ 8 chunk — cần ít nhất một chunk cho mỗi link.
- **Locality chỉ quan trọng khi fabric là nút thắt.** Split đọc qua link
  socket khác: rate đúng bằng trần fabric (50/100/200/400) và bằng split
  local 440 khi fabric không giới hạn — trong mô hình này "đọc local" không
  tự nó nhanh hơn, nó chỉ tránh một trần dùng chung.
- **Một link chậm 1/4 kéo dài transfer 4 lần, striping mịn hơn không cứu.**
  Striping đều qua 8 link (một link 13,75, còn lại 55): time 40,0 ở mọi số
  chunk 8–128, vì phần dữ liệu gán cho link chậm luôn là 1/8 tổng. Striping
  có trọng số theo băng thông link khôi phục gần hết: time 11,03, rate
  398,75 đúng tổng băng thông thật, so 10,0 khi mọi link đều.
- **Greedy placement gần tối ưu ở quy mô census.** 20 instance ngẫu nhiên
  (4 chunk, 2 socket × 2 link): greedy thua oracle brute-force 1/20, gap tối
  đa 7,5%, gap trung bình 0,37% — bài toán khó nằm ở chính sách lớp
  (split/ưu tiên), không nằm ở gán chunk tinh vi.

## Chạy

```bash
python3 -m unittest discover -s tests   # 24 test
python3 -m benchmarks.bench             # 8 bảng, ~17 giây
```

Chỉ dùng thư viện chuẩn Python 3.

## Giới hạn

Mô hình fluid: không có chi phí khởi tạo transfer, độ trễ cố định, hàng đợi
gói hay hiệu ứng NUMA ngoài trần fabric; chunk gán cứng vào link (không di
trú giữa chừng); đích GPU không bị chặn ngoài chính sách direct; ưu tiên
nghiêm ngặt hai lớp, chưa có trọng số/aging chống đói offload khi reload đến
liên tục vô hạn; chưa đọc toàn văn nên chưa đối chiếu mô hình contention
DRAM, thuật toán chia pool và tham số phần cứng thật của tác giả; census
oracle nhỏ (4 chunk) vì brute-force (socket×link)^chunk.

## English summary

Exact (`Fraction`) fluid lab on host-memory scheduling for KV-cache reloads
on multi-GPU nodes, inspired by arXiv:2612.36934 (abstract only; the authors'
system and hardware numbers are not reproduced). Each chunk consumes both
the DRAM bandwidth of the socket holding it (shared read+write) and its
link's bandwidth; sharing is exact max-min fair, strict priority serves
reloads first. Findings: relaying through idle links plateaus exactly at the
pool socket's DRAM cap (relay = min(DRAM, total link BW)) while splitting
the pool reaches min(S·DRAM, total link BW); in an 8-session burst relay
beats direct by 0.1% in median latency while split+priority is 3.68x faster
than direct; without priority each background offload adds exactly one unit
of reload latency (linear to 9x at 8 offloads), with priority reload latency
is invariant; priority is free for offload makespan under a reload stream
(work conservation) but costs 2.8% in a staggered burst; a 62.5/37.5 pool
split already loses 27% bandwidth; one quarter-speed link quadruples
transfer time under equal striping at any chunk count, while
bandwidth-weighted striping recovers the true aggregate rate; greedy chunk
placement is within 0.37% mean / 7.5% max of brute-force oracle in a
20-instance census.
