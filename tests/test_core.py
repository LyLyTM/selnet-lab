"""Test selnet-lab: oracle BFS, xay dung, can duoi, lemma ba comparator."""

import itertools
import math
import random
import unittest

from selnet_lab.core import (
    KNOWN_G,
    KNOWN_MEDIAN,
    KNOWN_SORT,
    KNOWN_U,
    alekseev_lb,
    apply_network,
    batcher,
    bubble_select,
    delete_path_network,
    depth,
    exact_bfs,
    extreme_paths,
    greedy,
    halver_weights,
    image,
    is_selector,
    is_selector_fast,
    local_search,
    lower_bound_g,
    lower_bound_u,
    median_lower_bound,
    median_weights,
    output_masks,
    penalty,
    prune,
    redundant_count,
    tournament_max,
    tomar_u5_lb,
)


class TestBasics(unittest.TestCase):
    def test_batcher_sorts(self):
        for n in range(2, 13):
            net = batcher(n)
            for perm in itertools.permutations(range(n)) if n <= 7 else [tuple(range(n - 1, -1, -1))]:
                self.assertEqual(apply_network(perm, net), tuple(range(n)))
            self.assertTrue(is_selector(net, n, tuple(range(1, n))))

    def test_batcher_sizes(self):
        self.assertEqual([len(batcher(n)) for n in (4, 8, 9, 10, 12, 16)],
                         [5, 19, 28, 32, 42, 63])

    def test_tournament_max(self):
        for n in range(2, 13):
            net = tournament_max(n)
            self.assertEqual(len(net), n - 1)
            self.assertTrue(is_selector(net, n, (1,)))

    def test_bubble_select(self):
        for n in range(4, 11):
            for t in range(1, n):
                self.assertTrue(is_selector(bubble_select(n, t), n, (t,)))

    def test_zero_one_vs_real_values(self):
        rng = random.Random(7)
        for n in (8, 10, 12):
            for w in (halver_weights(n), median_weights(n)):
                net = prune(batcher(n), n, w)
                out = output_masks(net, n, w)
                self.assertIsNotNone(out)
                for _ in range(200):
                    vals = [rng.random() for _ in range(n)]
                    res = apply_network(vals, net)
                    for wi, om in zip(w, out):
                        top = sorted(vals, reverse=True)[:wi]
                        got = sorted(res[i] for i in range(n) if (om >> i) & 1)
                        self.assertEqual(got, sorted(top))

    def test_penalty_zero_iff_selector(self):
        rng = random.Random(3)
        for n in (7, 9, 10):
            w = median_weights(n)
            nets = [batcher(n), prune(batcher(n), n, w), batcher(n)[:-2]]
            for _ in range(20):
                nets.append(tuple((i, j) for i, j in
                                  [(rng.randrange(n), rng.randrange(n)) for _ in range(15)]
                                  if i < j))
            for net in nets:
                self.assertEqual(penalty(net, n, w) == 0, is_selector(net, n, w))
                self.assertEqual(is_selector_fast(net, n, w), is_selector(net, n, w))

    def test_depth(self):
        self.assertEqual(depth(batcher(8), 8), 6)
        self.assertEqual(depth((), 5), 0)
        self.assertEqual(depth(((0, 1), (2, 3), (0, 2)), 4), 2)


class TestConstructions(unittest.TestCase):
    def test_prune_reaches_known_optima_small(self):
        # Batcher + cat tia dat toi uu da biet o n=8,9 trung vi va halver nho
        self.assertEqual(len(prune(batcher(8), 8, median_weights(8))), 16)
        self.assertEqual(len(prune(batcher(9), 9, median_weights(9))), 19)
        self.assertEqual(len(prune(batcher(6), 6, halver_weights(6))), 8)

    def test_prune_minimal_locally(self):
        for n in (9, 10, 11):
            w = median_weights(n)
            net = prune(batcher(n), n, w)
            self.assertTrue(is_selector(net, n, w))
            self.assertEqual(redundant_count(net, n, w), 0)

    def test_prune_gap_to_optimum(self):
        # halver 10: cat tia 21, toi uu 20; trung vi 10: 24 so voi 22
        self.assertEqual(len(prune(batcher(10), 10, halver_weights(10))), 21)
        self.assertEqual(len(prune(batcher(10), 10, median_weights(10))), 24)

    def test_greedy_valid(self):
        for n in range(5, 12):
            for w in (halver_weights(n), median_weights(n)):
                for score in ("sum", "max", "log", "penalty"):
                    net = greedy(n, w, score=score)
                    self.assertTrue(is_selector(net, n, w), (n, w, score))

    def test_greedy_halver9_beats_prune(self):
        self.assertLess(len(greedy(9, halver_weights(9))),
                        len(prune(batcher(9), 9, halver_weights(9))))

    def test_local_search_improves_or_keeps(self):
        n, w = 10, halver_weights(10)
        start = prune(batcher(n), n, w)
        best, info = local_search(n, w, start, iterations=4000, seed=1)
        self.assertTrue(is_selector(best, n, w))
        self.assertLessEqual(len(best), len(start))

    def test_local_search_median10_valid(self):
        n, w = 10, median_weights(10)
        start = prune(batcher(n), n, w)
        best, _ = local_search(n, w, start, iterations=4000, seed=2)
        self.assertTrue(is_selector(best, n, w))
        self.assertLessEqual(len(best), len(start))
        self.assertGreaterEqual(len(best), KNOWN_MEDIAN[10])


class TestExactBFS(unittest.TestCase):
    def test_exact_small_selectors(self):
        cases = {(5, (2,)): 6, (6, (3,)): 8, (7, (2,)): 10, (7, (3,)): 11,
                 (8, (3,)): 13, (8, (4,)): 14}
        for (n, w), size in cases.items():
            r = exact_bfs(n, w)
            self.assertEqual(r["size"], size, (n, w))
            self.assertTrue(is_selector(r["net"], n, w))
            self.assertEqual(len(r["net"]), size)

    def test_exact_median_small(self):
        for n, size in ((6, 10), (7, 13)):
            r = exact_bfs(n, median_weights(n))
            self.assertEqual(r["size"], size)
            self.assertEqual(size, KNOWN_MEDIAN[n])
            self.assertTrue(is_selector(r["net"], n, median_weights(n)))

    def test_exact_u2_formula(self):
        for n in range(4, 9):
            r = exact_bfs(n, (2,))
            self.assertEqual(r["size"], 2 * n - 4)

    def test_bfs_level_counts_grow(self):
        r = exact_bfs(8, (4,))
        self.assertEqual(r["level_counts"][0], 1)
        self.assertGreater(max(r["level_counts"]), 500)


class TestLowerBounds(unittest.TestCase):
    def test_paper_u5_chain(self):
        # U_5(10..13) = 20,23,26,29 suy ra tu buoc +3 va co so U_4 cua Tomar
        for n, v in ((10, 20), (11, 23), (12, 26), (13, 29)):
            self.assertEqual(lower_bound_u(5, n), v)
        self.assertEqual(lower_bound_u(6, 12), 26)

    def test_median_chain(self):
        self.assertEqual([median_lower_bound(n) for n in (10, 11, 12, 13)],
                         [22, 25, 29, 31])

    def test_step2_weaker(self):
        # buoc +2 cu khong du de chung minh toi uu trung vi 11/12
        self.assertLess(median_lower_bound(11, step=2), 25)
        self.assertLess(median_lower_bound(12, step=2), 29)
        self.assertLess(median_lower_bound(13, step=2), 31)

    def test_lb_never_exceeds_known_exact(self):
        for (t, n), v in KNOWN_U.items():
            self.assertLessEqual(lower_bound_u(t, n), v, (t, n))
        for n, v in KNOWN_MEDIAN.items():
            self.assertLessEqual(median_lower_bound(n), v, n)
        for (n, t1, t2), v in KNOWN_G.items():
            self.assertLessEqual(lower_bound_g(n, t1, t2), v, (n, t1, t2))

    def test_alekseev_and_3n_minus_11(self):
        self.assertEqual(alekseev_lb(5, 20), 15 * 3)
        for t in range(4, 10):
            self.assertGreaterEqual(lower_bound_u(t, 2 * t), 3 * (2 * t) - 11)

    def test_tomar_u5_crossover(self):
        # bai bao: can Tomar t=5 bang 3n-11 khi 21<=n<=40, vuot tu n=41
        self.assertEqual(tomar_u5_lb(10), 17)
        self.assertEqual(tomar_u5_lb(21), 3 * 21 - 11)
        self.assertEqual(tomar_u5_lb(40), 3 * 40 - 11)
        self.assertGreater(tomar_u5_lb(41), 3 * 41 - 11)

    def test_duality(self):
        for n in range(8, 15):
            for t in range(1, n):
                self.assertEqual(lower_bound_u(t, n), lower_bound_u(n - t, n))


class TestThreeComparatorLemma(unittest.TestCase):
    def _check_lemma(self, net, n, t):
        mins, maxs = extreme_paths(net, n)
        best = max(max(a, b) for a, b in zip(mins, maxs))
        if 4 <= t <= n - 4:
            self.assertGreaterEqual(best, 3, (n, t, mins, maxs))
        return best

    def test_lemma_on_constructions(self):
        for n in range(8, 14):
            for t in range(4, n - 3):
                net = prune(batcher(n), n, (t,))
                self._check_lemma(net, n, t)
                g = greedy(n, (t,))
                self._check_lemma(g, n, t)

    def test_lemma_two_sided_median(self):
        # dang tong quat: t1 <= n-4 va t2 >= 4 (trung vi 10: t1=4,t2=6)
        for n in range(9, 14):
            t1, t2 = median_weights(n)
            net = prune(batcher(n), n, (t1, t2))
            mins, maxs = extreme_paths(net, n)
            self.assertGreaterEqual(max(max(a, b) for a, b in zip(mins, maxs)), 3)

    def test_condition_needed_t3(self):
        # t=3 (ngoai vung lemma): duong cua gia tri nho nhat bi chan o 2
        # comparator trong cac mang cat tia - mot phia cuc tri don le khong
        # du cho buoc +3, dung nhan xet cua Tomar duoc bai bao trich.
        for n in range(7, 14):
            net = prune(batcher(n), n, (3,))
            mins, maxs = extreme_paths(net, n)
            self.assertEqual(max(mins), 2, n)
            self.assertGreaterEqual(max(maxs), 3, n)

    def test_deletion_argument(self):
        # xoa comparator tren duong min cua x + bo duong x: con lai la
        # (t, n-1)-selector; duong max: (t-1, n-1)-selector (Lemma 9)
        for n, t in ((9, 4), (10, 5), (11, 5), (12, 6)):
            net = prune(batcher(n), n, (t,))
            mins, maxs = extreme_paths(net, n)
            ok_min = ok_max = 0
            for x in range(n):
                if is_selector(delete_path_network(net, n, x, "min"), n - 1, (t,)):
                    ok_min += 1
                if is_selector(delete_path_network(net, n, x, "max"), n - 1, (t - 1,)):
                    ok_max += 1
            self.assertGreater(ok_min, 0, (n, t))
            self.assertGreater(ok_max, 0, (n, t))


class TestKnownTables(unittest.TestCase):
    def test_sorting_vs_selection_gap(self):
        # chon re hon sap xep ro ret o n=10,12
        self.assertLess(KNOWN_U[(5, 10)], KNOWN_SORT[10])
        self.assertLess(KNOWN_MEDIAN[12], KNOWN_SORT[12])

    def test_g_plateau_n10(self):
        vals = [v for (n, t1, t2), v in KNOWN_G.items() if n == 10 and t1 >= 3]
        self.assertEqual(sorted(set(vals)), [22, 23])

    def test_image_size_counts(self):
        # so input 0-1 can kiem: C(n,t) thay vi 2^n
        self.assertEqual(len(image((), 12, (6,))[0]), math.comb(12, 6))
        self.assertLess(math.comb(12, 6), 2 ** 12)


if __name__ == "__main__":
    unittest.main()
