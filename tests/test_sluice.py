import random
import unittest
from fractions import Fraction as F

from sluice.core import (
    Flow, Node, allocate, analytic_single_rate, build_flows,
    chunk_sizes_quantized, greedy_placement, latencies, median,
    oracle_placement, run_policy, simulate,
)

NODE = Node(2, 4, F(200), F(55))  # 8 link x 55 = 440, DRAM 200/socket


def one(size=4400, cls='reload', arrival=0, gpu=0):
    return [dict(size=F(size), arrival=F(arrival), cls=cls, gpu=gpu)]


class TestAllocate(unittest.TestCase):
    def test_single_flow_link_capped(self):
        f = [Flow('a', F(100), F(0), 'reload', 0, (0, 0), 't')]
        self.assertEqual(allocate(NODE, f), [F(55)])

    def test_single_flow_dram_capped(self):
        node = Node(2, 4, F(30), F(55))
        f = [Flow('a', F(100), F(0), 'reload', 0, (0, 0), 't')]
        self.assertEqual(allocate(node, f), [F(30)])

    def test_two_flows_share_dram(self):
        flows = [Flow('a', F(100), F(0), 'reload', 0, (0, 0), 't'),
                 Flow('b', F(100), F(0), 'reload', 0, (0, 1), 'u')]
        # DRAM 200 không chạm, mỗi link 55
        self.assertEqual(allocate(NODE, flows), [F(55), F(55)])
        node = Node(2, 4, F(80), F(55))
        self.assertEqual(allocate(node, flows), [F(40), F(40)])

    def test_maxmin_unequal_bottlenecks(self):
        # flow a bị link 10 chặn, flow b lấy phần DRAM còn lại
        node = Node(1, 2, F(100), F(55), link_bw_override=(((0, 0), F(10)),))
        flows = [Flow('a', F(100), F(0), 'reload', 0, (0, 0), 't'),
                 Flow('b', F(100), F(0), 'reload', 0, (0, 1), 'u')]
        self.assertEqual(allocate(node, flows), [F(10), F(55)])

    def test_priority_residual(self):
        flows = [Flow('r', F(100), F(0), 'reload', 0, (0, 0), 't'),
                 Flow('o', F(100), F(0), 'offload', 0, (0, 0), 'u')]
        fair = allocate(NODE, flows, priority=False)
        prio = allocate(NODE, flows, priority=True)
        self.assertEqual(fair, [F(55, 2), F(55, 2)])
        self.assertEqual(prio, [F(55), F(0)])

    def test_fabric_cap(self):
        node = Node(2, 4, F(400), F(55), fabric=F(30))
        remote = [Flow('a', F(100), F(0), 'reload', 0, (1, 0), 't')]
        local = [Flow('a', F(100), F(0), 'reload', 0, (0, 0), 't')]
        self.assertEqual(allocate(node, remote), [F(30)])
        self.assertEqual(allocate(node, local), [F(55)])


class TestPolicies(unittest.TestCase):
    def test_direct_rate_is_one_link(self):
        g = run_policy(NODE, one(), 'direct')
        self.assertEqual(F(4400) / g['t0'][1], F(55))

    def test_relay_plateaus_at_dram(self):
        g = run_policy(NODE, one(), 'relay', chunks=16)
        self.assertEqual(F(4400) / g['t0'][1], F(200))  # DRAM socket 0

    def test_split_doubles_dram(self):
        g = run_policy(NODE, one(), 'split', chunks=16)
        self.assertEqual(F(4400) / g['t0'][1], F(400))  # 2 socket x 200

    def test_split_capped_by_links(self):
        node = Node(2, 4, F(245), F(55))
        g = run_policy(node, one(), 'split', chunks=16)
        self.assertEqual(F(4400) / g['t0'][1], F(440))  # đủ 8 link

    def test_relay_equals_split_when_dram_huge(self):
        node = Node(2, 4, F(440), F(55))
        for pol in ('relay', 'split'):
            g = run_policy(node, one(), pol, chunks=16)
            self.assertEqual(F(4400) / g['t0'][1], F(440))

    def test_analytic_matches_sim(self):
        for dram in (100, 150, 200, 245, 300, 440):
            node = Node(2, 4, F(dram), F(55))
            g = run_policy(node, one(), 'relay', chunks=16)
            self.assertEqual(F(4400) / g['t0'][1],
                             analytic_single_rate(node, {0}, node.links()))
            g = run_policy(node, one(), 'split', chunks=16)
            self.assertEqual(F(4400) / g['t0'][1],
                             analytic_single_rate(node, {0, 1}, node.links()))

    def test_chunk_count_threshold(self):
        # split cần đủ chunk để chạm cả hai socket lẫn nhiều link
        times = {k: run_policy(NODE, one(1000), 'split', chunks=k)['t0'][1]
                 for k in (1, 2, 4, 8, 16)}
        self.assertEqual(times[1], F(1000, 55))
        self.assertEqual(times[8], F(5, 2))
        self.assertEqual(times[8], times[16])
        self.assertTrue(times[1] > times[2] > times[4] > times[8])

    def test_priority_scenario_exact(self):
        tr = [dict(size=F(2200), arrival=F(0), cls='offload', gpu=i)
              for i in range(4)]
        tr += [dict(size=F(550), arrival=F(1), cls='reload', gpu=i)
               for i in range(4)]
        expect = {'direct': F(22), 'relay': F(22), 'prio_only': F(11),
                  'split': F(11), 'sluice': F(11, 2)}
        for pol, med in expect.items():
            g = run_policy(NODE, tr, pol, chunks=16)
            self.assertEqual(median(latencies(g, tr)), med, pol)

    def test_priority_free_for_offload_makespan(self):
        tr = [dict(size=F(2200), arrival=F(0), cls='offload', gpu=i)
              for i in range(4)]
        tr += [dict(size=F(550), arrival=F(1), cls='reload', gpu=i)
               for i in range(4)]
        for fair, prio in (('relay', 'prio_only'), ('split', 'sluice')):
            gf = run_policy(NODE, tr, fair, chunks=16)
            gp = run_policy(NODE, tr, prio, chunks=16)
            self.assertEqual(max(gf[f't{i}'][1] for i in range(4)),
                             max(gp[f't{i}'][1] for i in range(4)))

    def test_offload_load_linear_without_priority(self):
        for n_off in range(0, 5):
            tr = [dict(size=F(2200), arrival=F(0), cls='offload', gpu=i % 8)
                  for i in range(n_off)]
            tr.append(dict(size=F(550), arrival=F(1), cls='reload', gpu=0))
            g = run_policy(NODE, tr, 'split', chunks=16)
            self.assertEqual(latencies(g, tr)[0], F(11, 8) * (n_off + 1))
            g = run_policy(NODE, tr, 'sluice', chunks=16)
            self.assertEqual(latencies(g, tr)[0], F(11, 8))

    def test_split_remote_fabric_bound(self):
        node = Node(2, 4, F(300), F(55), fabric=F(100))
        g = run_policy(node, one(), 'split_remote', chunks=16)
        self.assertEqual(F(4400) / g['t0'][1], F(100))
        g = run_policy(node, one(), 'split', chunks=16)
        self.assertEqual(F(4400) / g['t0'][1], F(440))


class TestSimulate(unittest.TestCase):
    def test_arrival_offset(self):
        g = run_policy(NODE, one(550, arrival=3), 'direct')
        self.assertEqual(g['t0'], (F(3), F(13)))

    def test_input_flows_not_mutated(self):
        flows = build_flows(NODE, one(), 'split', chunks=8)
        simulate(NODE, flows)
        self.assertTrue(all(f.remaining == f.size for f in flows))

    def test_quantized_chunks(self):
        self.assertEqual(chunk_sizes_quantized(F(1000), F(300)),
                         [F(300), F(300), F(300), F(100)])
        self.assertEqual(sum(chunk_sizes_quantized(F(1000), F(7))), F(1000))

    def test_median(self):
        self.assertEqual(median([F(1), F(3), F(2)]), F(2))
        self.assertEqual(median([F(1), F(2)]), F(3, 2))


class TestOracle(unittest.TestCase):
    def test_oracle_beats_or_matches_greedy(self):
        node = Node(2, 2, F(120), F(55))
        rng = random.Random(7)
        for _ in range(6):
            sizes = [F(rng.choice([55, 110, 165, 220])) for _ in range(4)]
            om, _ = oracle_placement(node, sizes)
            gm, _ = greedy_placement(node, sizes)
            self.assertLessEqual(om, gm)

    def test_oracle_single_chunk(self):
        node = Node(2, 2, F(120), F(55))
        om, assign = oracle_placement(node, [F(110)])
        self.assertEqual(om, F(2))  # một link 55
        self.assertEqual(len(assign), 1)

    def test_oracle_spreads_sockets(self):
        # 4 chunk 220: tối ưu trải 2 socket; mỗi socket 2 link x 55 = 110
        # chặn trước DRAM 120 nên makespan = 440/110 = 4
        node = Node(2, 2, F(120), F(55))
        om, assign = oracle_placement(node, [F(220)] * 4)
        self.assertEqual(om, F(4))
        self.assertEqual({s for s, _ in assign}, {0, 1})


if __name__ == '__main__':
    unittest.main()
