"""Benchmark 8 bảng cho sluice-lab. Chạy: python3 -m benchmarks.bench"""
import random
import time
from fractions import Fraction as F

from sluice.core import (
    Flow, Node, greedy_placement, latencies, median, oracle_placement,
    run_policy, simulate,
)


def rate(node, tr, pol, chunks=16):
    g = run_policy(node, tr, pol, chunks=chunks)
    return tr[0]['size'] / g['t0'][1]


def one(size=4400):
    return [dict(size=F(size), arrival=F(0), cls='reload', gpu=0)]


def table1_plateau():
    print('== Bảng 1: trần DRAM socket chứa pool (8 link x 55 = 440) ==')
    print('DRAM/socket | direct | relay | split')
    for dram in (100, 150, 200, 245, 300, 440, 600):
        node = Node(2, 4, F(dram), F(55))
        print(dram, [float(rate(node, one(), p)) for p in
                     ('direct', 'relay', 'split')])


def table2_sockets():
    print('== Bảng 2: số socket (tổng 8 link, DRAM 150/socket) ==')
    for s, l in ((1, 8), (2, 4), (4, 2), (8, 1)):
        node = Node(s, l, F(150), F(55))
        print(f'S={s} L={l}',
              [float(rate(node, one(), p, chunks=32))
               for p in ('direct', 'relay', 'split')])


def burst():
    tr = [dict(size=F(1100), arrival=F(0), cls='offload', gpu=i)
          for i in range(4)]
    sizes = [550, 825, 550, 1100, 550, 825, 550, 1100]
    tr += [dict(size=F(s), arrival=F(i, 2), cls='reload', gpu=i)
           for i, s in enumerate(sizes)]
    return tr


def table3_priority_burst():
    print('== Bảng 3: ưu tiên + burst 8 phiên (DRAM 200/socket) ==')
    node = Node(2, 4, F(200), F(55))
    tr = [dict(size=F(2200), arrival=F(0), cls='offload', gpu=i)
          for i in range(4)]
    tr += [dict(size=F(550), arrival=F(1), cls='reload', gpu=i)
           for i in range(4)]
    for pol in ('direct', 'relay', 'prio_only', 'split', 'sluice'):
        g = run_policy(node, tr, pol, chunks=16)
        print(pol, 'reload median', float(median(latencies(g, tr))),
              'offload makespan', float(max(g[f't{i}'][1] for i in range(4))))
    print('-- burst so le, 4 offload nền --')
    tr = burst()
    for pol in ('direct', 'relay', 'prio_only', 'split', 'sluice'):
        g = run_policy(node, tr, pol, chunks=16)
        lat = latencies(g, tr)
        print(pol, 'reload median', round(float(median(lat)), 3),
              'max', round(float(lat[-1]), 3),
              'offload makespan', round(float(max(g[f't{i}'][1]
                                                  for i in range(4))), 3))


def table4_offload_load():
    print('== Bảng 4: tải offload nền và dòng reload (DRAM 200) ==')
    node = Node(2, 4, F(200), F(55))
    for n_off in range(0, 9):
        tr = [dict(size=F(2200), arrival=F(0), cls='offload', gpu=i % 8)
              for i in range(n_off)]
        tr.append(dict(size=F(550), arrival=F(1), cls='reload', gpu=0))
        row = [float(latencies(run_policy(node, tr, p, chunks=16), tr)[0])
               for p in ('split', 'sluice')]
        print('offload', n_off, 'split/sluice reload latency', row)
    for n_rel in (0, 2, 4, 8, 16):
        tr = [dict(size=F(2200), arrival=F(0), cls='offload', gpu=0)]
        tr += [dict(size=F(550), arrival=F(i), cls='reload', gpu=i % 8)
               for i in range(n_rel)]
        row = {}
        for p in ('split', 'sluice'):
            g = run_policy(node, tr, p, chunks=16)
            row[p] = (float(g['t0'][1]),
                      round(float(median(latencies(g, tr))), 3) if n_rel
                      else None)
        print('reload stream', n_rel, 'offload done/reload median', row)


def table5_uneven_chunks():
    print('== Bảng 5: split lệch và số chunk (DRAM 200) ==')
    node = Node(2, 4, F(200), F(55))
    for k in (1, 2, 4, 8, 16, 64):
        t = run_policy(node, one(1000), 'split', chunks=k)['t0'][1]
        print('chunks', k, 'split time size1000', round(float(t), 4))
    for n0 in (8, 10, 12, 14, 16):
        flows = []
        for ci in range(16):
            s = 0 if ci < n0 else 1
            flows.append(Flow(f'c{ci}', F(4400, 16), F(0), 'reload',
                              s, (s, ci % 4), 't'))
        t = simulate(node, flows)['t'][1]
        print(f'chunk trên socket0 {n0}/16', 'time', float(t),
              'rate', round(float(F(4400) / t), 1))


def table6_fabric():
    print('== Bảng 6: trần fabric liên socket (DRAM 300) ==')
    for fab in (50, 100, 200, 400, None):
        node = Node(2, 4, F(300), F(55),
                    fabric=F(fab) if fab else None)
        print('fabric', fab,
              [float(rate(node, one(), p)) for p in ('split', 'split_remote')])


def table7_slow_link():
    print('== Bảng 7: một link chậm 1/4 (DRAM 400/socket) ==')
    node = Node(2, 4, F(400), F(55), link_bw_override=(((0, 0), F(55, 4)),))
    for k in (8, 16, 32, 64, 128):
        t = run_policy(node, one(), 'split', chunks=k)['t0'][1]
        print('striping đều chunks', k, 'time', float(t))
    # striping có trọng số: dữ liệu mỗi link tỉ lệ băng thông link
    links = node.links()
    total_bw = node.total_link_bw()
    flows = [Flow(f'c{i}', F(4400) * node.bw_of(lk) / total_bw, F(0),
                  'reload', lk[0], lk, 't') for i, lk in enumerate(links)]
    t = simulate(node, flows)['t'][1]
    print('striping trọng số theo bw', 'time', round(float(t), 4),
          'rate', round(float(F(4400) / t), 2))
    print('link đều hoàn hảo time',
          float(run_policy(Node(2, 4, F(400), F(55)), one(), 'split',
                           chunks=8)['t0'][1]))


def table8_oracle():
    print('== Bảng 8: oracle placement so greedy (census 20 instance) ==')
    node = Node(2, 2, F(120), F(55))
    rng = random.Random(42)
    gaps, worse = [], 0
    for _ in range(20):
        sizes = [F(rng.choice([55, 110, 165, 220, 275])) for _ in range(4)]
        om, _ = oracle_placement(node, sizes)
        gm, _ = greedy_placement(node, sizes)
        gaps.append(gm / om)
        worse += gm > om
    print('greedy thua oracle', worse, '/20', 'gap max',
          round(float(max(gaps)), 4), 'gap mean',
          round(float(sum(gaps) / len(gaps)), 4))


if __name__ == '__main__':
    t0 = time.time()
    for fn in (table1_plateau, table2_sockets, table3_priority_burst,
               table4_offload_load, table5_uneven_chunks, table6_fabric,
               table7_slow_link, table8_oracle):
        fn()
    print(f'Tổng thời gian benchmark: {time.time() - t0:.1f} giây')
