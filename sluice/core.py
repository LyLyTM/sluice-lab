"""Mô hình fluid exact cho lập lịch bộ nhớ host khi reload KV-cache.

Cảm hứng từ Sluice (arXiv:2612.36934, chỉ đọc abstract). Mô hình do lab tự
định nghĩa: node gồm S socket, mỗi socket có trần băng thông DRAM dùng chung
cho đọc+ghi và L link tới GPU local. Một chunk KV nằm trên một socket và đi
qua một link; chunk tiêu thụ đồng thời băng thông DRAM của socket chứa nó
và băng thông link. Chunk đọc qua link của socket khác còn tiêu thụ trần
fabric liên socket (nếu có). Chia băng thông là max-min fair exact bằng
Fraction; ưu tiên nghiêm ngặt = cấp cho lớp reload trước, offload dùng phần
dư. Mô phỏng hướng sự kiện (arrival/completion), tốc độ hằng giữa hai sự kiện.
"""
from fractions import Fraction
from dataclasses import dataclass, field

F = Fraction


@dataclass(frozen=True)
class Node:
    sockets: int
    links_per_socket: int
    dram: Fraction          # trần DRAM mỗi socket (đọc+ghi dùng chung)
    link_bw: Fraction       # băng thông mỗi link
    fabric: Fraction = None  # trần tổng lưu lượng liên socket, None = vô hạn
    link_bw_override: tuple = ()  # ((socket, idx), bw) cho link dị thể

    def links(self):
        return [(s, i) for s in range(self.sockets)
                for i in range(self.links_per_socket)]

    def bw_of(self, link):
        for lk, bw in self.link_bw_override:
            if lk == link:
                return bw
        return self.link_bw

    def total_link_bw(self):
        return sum((self.bw_of(l) for l in self.links()), F(0))


@dataclass
class Flow:
    name: str
    size: Fraction
    arrival: Fraction
    cls: str                # 'reload' hoặc 'offload'
    socket: int             # socket chứa chunk
    link: tuple             # (socket, idx) của link mang chunk
    group: str              # transfer cha
    remaining: Fraction = field(default=None)
    completion: Fraction = field(default=None)

    def __post_init__(self):
        self.size = F(self.size)
        self.arrival = F(self.arrival)
        if self.remaining is None:
            self.remaining = self.size


def _constraints(node, flows, caps):
    """Danh sách (key, cap, [chỉ số flow dùng]) cho các trần đang xét."""
    cons = []
    for s in range(node.sockets):
        idx = [i for i, f in enumerate(flows) if f.socket == s]
        if idx:
            cons.append((('dram', s), caps[('dram', s)], idx))
    for lk in node.links():
        idx = [i for i, f in enumerate(flows) if f.link == lk]
        if idx:
            cons.append((('link', lk), caps[('link', lk)], idx))
    if node.fabric is not None:
        idx = [i for i, f in enumerate(flows) if f.link[0] != f.socket]
        if idx:
            cons.append((('fabric',), caps[('fabric',)], idx))
    return cons


def _maxmin(node, flows, caps):
    """Max-min fair exact (progressive filling) dưới các trần caps."""
    n = len(flows)
    rates = [F(0)] * n
    if n == 0:
        return rates
    cons = _constraints(node, flows, caps)
    remaining_cap = {key: cap for key, cap, _ in cons}
    unfrozen = set(range(n))
    while unfrozen:
        delta = None
        for key, cap, idx in cons:
            users = [i for i in idx if i in unfrozen]
            if users:
                d = remaining_cap[key] / len(users)
                if delta is None or d < delta:
                    delta = d
        if delta is None:
            break
        for i in unfrozen:
            rates[i] += delta
        saturated = set()
        for key, cap, idx in cons:
            users = [i for i in idx if i in unfrozen]
            if users:
                remaining_cap[key] -= delta * len(users)
                if remaining_cap[key] == 0:
                    saturated.update(users)
        if not saturated:  # không thể xảy ra với cap hữu hạn, phòng thủ
            break
        unfrozen -= saturated
    return rates


def allocate(node, flows, priority=False):
    """Tốc độ exact cho các flow đang hoạt động.

    priority=False: mọi flow max-min fair chung.
    priority=True: reload cấp trước (max-min trong lớp), offload dùng trần dư.
    """
    caps = {('dram', s): node.dram for s in range(node.sockets)}
    caps.update({('link', lk): node.bw_of(lk) for lk in node.links()})
    if node.fabric is not None:
        caps[('fabric',)] = node.fabric
    if not priority:
        return _maxmin(node, flows, caps)
    rates = [F(0)] * len(flows)
    for cls in ('reload', 'offload'):
        idx = [i for i, f in enumerate(flows) if f.cls == cls]
        if not idx:
            continue
        sub = [flows[i] for i in idx]
        sub_rates = _maxmin(node, sub, caps)
        for i, r in zip(idx, sub_rates):
            rates[i] = r
        for key, cap, users in _constraints(node, sub, caps):
            caps[key] -= sum((sub_rates[u] for u in users), F(0))
    return rates


def simulate(node, flows, priority=False):
    """Mô phỏng fluid hướng sự kiện. Trả dict group -> (arrival, completion).

    Flow đầu vào không bị sửa (làm việc trên bản sao trạng thái).
    """
    state = [Flow(f.name, f.size, f.arrival, f.cls, f.socket, f.link, f.group)
             for f in flows]
    pending = sorted(state, key=lambda f: f.arrival)
    active = []
    t = F(0)
    done = {}
    while pending or active:
        if not active:
            t = max(t, pending[0].arrival)
        while pending and pending[0].arrival <= t:
            active.append(pending.pop(0))
        rates = allocate(node, active, priority)
        # thời điểm sự kiện kế tiếp: arrival mới hoặc flow xong sớm nhất
        dt = None
        for f, r in zip(active, rates):
            if r > 0:
                d = f.remaining / r
                if dt is None or d < dt:
                    dt = d
        if pending:
            d = pending[0].arrival - t
            if dt is None or d < dt:
                dt = d
        if dt is None:
            raise RuntimeError('flow không tiến triển được (trần bằng 0?)')
        t += dt
        still = []
        for f, r in zip(active, rates):
            f.remaining -= r * dt
            if f.remaining == 0:
                f.completion = t
                done[f.name] = f
            else:
                still.append(f)
        active = still
    groups = {}
    for f in state:
        arr, comp = groups.get(f.group, (f.arrival, F(0)))
        groups[f.group] = (min(arr, f.arrival), max(comp, f.completion))
    return groups


def chunk_sizes(size, k):
    """Chia size thành k chunk; phần dư dồn vào chunk đầu (định lượng)."""
    size = F(size)
    base = size / k
    return [base] * k


def chunk_sizes_quantized(size, chunk):
    """Chia theo kích thước chunk cố định; chunk cuối nhỏ hơn."""
    size, chunk = F(size), F(chunk)
    out = []
    left = size
    while left > chunk:
        out.append(chunk)
        left -= chunk
    out.append(left)
    return out


def build_flows(node, transfers, policy, chunks=8):
    """Dựng flow theo chính sách.

    transfers: list dict(size, arrival, cls, gpu) với gpu là chỉ số link
    toàn cục của GPU đích. Chính sách:
      direct       1 chunk, pool socket 0, link của chính GPU
      relay        chunks chunk, pool socket 0, trải mọi link
      prio_only    như relay (ưu tiên bật ở simulate)
      split        chunks chunk trải đều socket, link local của socket
      split_remote như split nhưng link ở socket kế tiếp (liên socket)
      sluice       như split (ưu tiên bật ở simulate)
    """
    links = node.links()
    flows = []
    for ti, tr in enumerate(transfers):
        group = f't{ti}'
        if policy == 'direct':
            flows.append(Flow(f'{group}.0', tr['size'], tr['arrival'],
                              tr['cls'], 0, links[tr['gpu']], group))
            continue
        sizes = chunk_sizes(tr['size'], chunks)
        for ci, sz in enumerate(sizes):
            if policy in ('relay', 'prio_only'):
                socket = 0
                link = links[ci % len(links)]
            elif policy in ('split', 'sluice', 'split_remote'):
                socket = ci % node.sockets
                if policy == 'split_remote':
                    ls = (socket + 1) % node.sockets
                else:
                    ls = socket
                link = (ls, (ci // node.sockets) % node.links_per_socket)
            else:
                raise ValueError(policy)
            flows.append(Flow(f'{group}.{ci}', sz, tr['arrival'],
                              tr['cls'], socket, link, group))
    return flows


PRIORITY_POLICIES = {'sluice', 'prio_only'}


def run_policy(node, transfers, policy, chunks=8):
    flows = build_flows(node, transfers, policy, chunks)
    return simulate(node, flows, priority=policy in PRIORITY_POLICIES)


def latencies(groups, transfers, cls='reload'):
    out = []
    for ti, tr in enumerate(transfers):
        if tr['cls'] == cls:
            arr, comp = groups[f't{ti}']
            out.append(comp - arr)
    return sorted(out)


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n % 2:
        return xs[n // 2]
    return (xs[n // 2 - 1] + xs[n // 2]) / 2


def analytic_single_rate(node, socket_shares, links_used):
    """Tốc độ trần của một transfer đơn độc: min(tổng DRAM các socket chứa
    dữ liệu, tổng băng thông link dùng). socket_shares: tập socket có chunk."""
    dram = node.dram * len(set(socket_shares))
    link = sum((node.bw_of(l) for l in set(links_used)), F(0))
    return min(dram, link)


def oracle_placement(node, chunk_sizes_list, arrival=F(0), cls='reload'):
    """Brute-force gán mỗi chunk vào (socket, link) cực tiểu makespan.

    Trả (makespan, assignment). Chỉ cho quy mô nhỏ.
    """
    from itertools import product
    options = [(s, lk) for s in range(node.sockets) for lk in node.links()]
    best = None
    for assign in product(options, repeat=len(chunk_sizes_list)):
        flows = [Flow(f'c{i}', sz, arrival, cls, s, lk, 't')
                 for i, (sz, (s, lk)) in enumerate(zip(chunk_sizes_list, assign))]
        comp = simulate(node, flows)['t'][1]
        if best is None or comp < best[0]:
            best = (comp, assign)
    return best


def greedy_placement(node, chunk_sizes_list, arrival=F(0), cls='reload'):
    """Gán tham lam: mỗi chunk vào (socket, link) ít tải tích lũy nhất
    (tải socket + tải link, hòa theo thứ tự liệt kê)."""
    load_socket = {s: F(0) for s in range(node.sockets)}
    load_link = {lk: F(0) for lk in node.links()}
    assign = []
    for sz in chunk_sizes_list:
        best = min(((load_socket[s] + load_link[lk], s, lk)
                    for s in range(node.sockets) for lk in node.links()))
        _, s, lk = best
        assign.append((s, lk))
        load_socket[s] += sz
        load_link[lk] += sz
    flows = [Flow(f'c{i}', sz, arrival, cls, s, lk, 't')
             for i, (sz, (s, lk)) in enumerate(zip(chunk_sizes_list, assign))]
    return simulate(node, flows)['t'][1], tuple(assign)
