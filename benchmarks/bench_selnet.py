"""Benchmark selnet-lab: 15 bang doi chieu bai bao arXiv:2612.27521.

Chay: python3 benchmarks/bench_selnet.py
"""

import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from selnet_lab.core import (  # noqa: E402
    KNOWN_G,
    KNOWN_MEDIAN,
    KNOWN_SORT,
    KNOWN_U,
    alekseev_lb,
    batcher,
    bubble_select,
    delete_path_network,
    depth,
    exact_bfs,
    extreme_paths,
    greedy,
    halver_weights,
    is_selector,
    local_search,
    lower_bound_g,
    lower_bound_u,
    median_lower_bound,
    median_weights,
    prune,
    redundant_count,
    tomar_u5_lb,
)


def table(title):
    print(f"\n=== {title} ===")


def main():
    t_start = time.time()

    table("1. Can duoi de quy buoc +3 so voi gia tri chinh xac (bai bao muc 4)")
    print("t n | LB(+3) LB(+2 cu) Alekseev 3n-11 | chinh xac da biet")
    for t, ns in ((4, range(8, 16)), (5, range(10, 16)), (6, range(12, 17)),
                  (7, range(14, 18))):
        for n in ns:
            print(t, n, "|", lower_bound_u(t, n), lower_bound_u(t, n, step=2),
                  alekseev_lb(t, n), 3 * n - 11 if n >= 2 * t else "-",
                  "|", KNOWN_U.get((t, n), "-"))

    table("2. Chuoi can duoi trung vi (buoc +3 dang hai phia, bang 3 lam co so)")
    print("n | LB(+3) LB(+2) | chinh xac/tot nhat da biet")
    for n in range(9, 14):
        known = KNOWN_MEDIAN.get(n, "31<=x<=32" if n == 13 else "-")
        print(n, "|", median_lower_bound(n), median_lower_bound(n, step=2),
              "|", known)
    pure = min(lower_bound_g(10, 4, 6), lower_bound_g(10, 3, 5)) + 3
    print("g(11;4,6): de quy +3 thuan cho", pure,
          "; bai bao nang len >=26 nho tim kiem may tinh + chung chi,",
          "keo theo trung vi 12 >= 29")

    table("3. Xay dung halver: Batcher / cat tia / greedy / SA so toi uu")
    print("n | Batcher cat-tia greedy greedy+cat SA(tot nhat 4 seed) | LB toi-uu")
    for n in range(6, 15):
        w = halver_weights(n)
        b = batcher(n)
        p = prune(b, n, w)
        g = greedy(n, w)
        gp = prune(g, n, w)
        sa = min(len(local_search(n, w, p, iterations=30000, seed=s)[0])
                 for s in range(4)) if n >= 10 else "-"
        print(n, "|", len(b), len(p), len(g), len(gp), sa, "|",
              lower_bound_u(n // 2, n), KNOWN_U.get((n // 2, n), "-"))

    table("4. Xay dung trung vi: Batcher / cat tia / greedy / SA so toi uu")
    print("n | Batcher cat-tia greedy greedy+cat SA(tot nhat 4 seed) | LB toi-uu")
    for n in range(5, 14):
        w = median_weights(n)
        b = batcher(n)
        p = prune(b, n, w)
        g = greedy(n, w)
        gp = prune(g, n, w)
        sa = min(len(local_search(n, w, p, iterations=30000, seed=s)[0])
                 for s in range(4)) if n >= 10 else "-"
        print(n, "|", len(b), len(p), len(g), len(gp), sa, "|",
              median_lower_bound(n) if n >= 9 else "-",
              KNOWN_MEDIAN.get(n, "-"))

    table("5. Oracle BFS anh chinh xac (phuong phap (a) cua bai bao)")
    print("(n, trong luong) | kich thuoc toi thieu | so trang thai chuan | giay")
    for n, w in [(6, (3,)), (7, (3,)), (8, (3,)), (8, (4,)),
                 (7, median_weights(7)), (8, median_weights(8))]:
        t0 = time.time()
        r = exact_bfs(n, w)
        assert is_selector(r["net"], n, w)
        print((n, w), "|", r["size"], "|", r["total_states"], "|",
              round(time.time() - t0, 1), "tang:", r["level_counts"])

    table("6. Bung no trang thai BFS khi len n=9,10 (vi sao can chung chi)")
    for n, w in [(9, (4,)), (10, median_weights(10))]:
        t0 = time.time()
        r = exact_bfs(n, w, max_states=100000, max_depth=9, canonical=False)
        print((n, w), "BFS khong modulo hoan vi, tang da thay (dung o gioi han):",
              r["level_counts"], "giay", round(time.time() - t0, 1))
    print("bai bao: g(10;4,6) BFS thuan giu toi 6,4e8 anh; chung chi",
          "g(11;4,6)>25 co 9,4e6 anh tren 24 tang")

    table("7. Lemma ba comparator tren mang cat tia (4<=t<=n-4)")
    print("n t | kich thuoc | max duong cuc tri | min cua max(min,max) theo duong")
    sharp = 0
    total = 0
    for n in range(8, 15):
        for t in range(4, n - 3):
            net = prune(batcher(n), n, (t,))
            mins, maxs = extreme_paths(net, n)
            best = max(max(a, b) for a, b in zip(mins, maxs))
            total += 1
            sharp += best == 3
            print(n, t, "|", len(net), "|", best, "|",
                  min(max(a, b) for a, b in zip(mins, maxs)))
    print(f"lemma chat (best dung =3) o {sharp}/{total} truong hop")

    table("8. Ngoai vung lemma: t=3, duong nho nhat bi chan o 2")
    print("n | kich thuoc U3 cat tia | max duong min | max duong max")
    for n in range(6, 14):
        net = prune(batcher(n), n, (3,))
        mins, maxs = extreme_paths(net, n)
        print(n, "|", len(net), "|", max(mins), "|", max(maxs))

    table("9. Luan chung xoa (Lemma 9) ban ngay tho: ti le duong vao thanh cong")
    print("n t | kich thuoc | xoa-duong-min ok | xoa-duong-max ok | size-best_extreme vs LB(n-1)")
    for n, t in [(9, 4), (10, 5), (11, 5), (12, 6), (12, 4)]:
        net = prune(batcher(n), n, (t,))
        mins, maxs = extreme_paths(net, n)
        best = max(max(a, b) for a, b in zip(mins, maxs))
        ok_min = sum(1 for x in range(n)
                     if is_selector(delete_path_network(net, n, x, "min"), n - 1, (t,)))
        ok_max = sum(1 for x in range(n)
                     if is_selector(delete_path_network(net, n, x, "max"), n - 1, (t - 1,)))
        print(n, t, "|", len(net), "|", f"{ok_min}/{n}", "|", f"{ok_max}/{n}",
              "|", len(net) - best, "vs",
              min(lower_bound_u(t, n - 1), lower_bound_u(t - 1, n - 1)))

    table("10. Thu tu cat tia co quan trong khong? (60 thu tu ngau nhien)")
    for n, w, opt in [(10, halver_weights(10), 20), (10, median_weights(10), 22),
                      (12, halver_weights(12), 26), (12, median_weights(12), 29)]:
        rng = random.Random(0)
        sizes = [len(prune(batcher(n), n, w, order="random", rng=rng))
                 for _ in range(60)]
        print(n, w, "toi uu", opt, "| min", min(sizes), "mean",
              round(statistics.mean(sizes), 2), "max", max(sizes))

    table("11. Greedy theo diem khac nhau + khoi dong lai nhieu")
    for n, w in [(10, halver_weights(10)), (10, median_weights(10)),
                 (12, halver_weights(12))]:
        row = {s: len(greedy(n, w, score=s)) for s in ("sum", "max", "log", "penalty")}
        rand_sizes = [len(prune(greedy(n, w, rng=random.Random(s), tie_noise=3.0), n, w))
                      for s in range(40)]
        print(n, w, row, "| greedy nhieu+cat tia: min", min(rand_sizes),
              "mean", round(statistics.mean(rand_sizes), 2))

    table("12. SA: ti le cham toi uu / khoang cach con lai (6 seed, 60k vong)")
    for n, w, opt in [(10, halver_weights(10), 20), (10, median_weights(10), 22),
                      (11, median_weights(11), 25), (12, halver_weights(12), 26),
                      (12, median_weights(12), 29)]:
        start = prune(batcher(n), n, w)
        sizes = [len(local_search(n, w, start, iterations=60000, seed=s)[0])
                 for s in range(6)]
        print(n, w, "bat dau", len(start), "toi uu", opt, "| SA", sizes)

    table("13. Alekseev vs 3n-11 vs Tomar t=5 theo n (diem giao nhau)")
    print("n | Alekseev(t=5) 3n-11 Tomar(t=5)")
    for n in (10, 15, 20, 21, 30, 40, 41, 50, 60):
        print(n, "|", alekseev_lb(5, n), 3 * n - 11, tomar_u5_lb(n))
    for t in (5, 6, 7, 8, 16):
        cross = next((n for n in range(2 * t, 500)
                      if alekseev_lb(t, n) > 3 * n - 11), None)
        print(f"t={t}: Alekseev vuot 3n-11 tu n={cross}")

    table("14. Do sau song song vs kich thuoc (cat tia / SA / Batcher)")
    print("n bai-toan | Batcher(size,depth) cat-tia SA")
    for n, w, label in [(10, halver_weights(10), "halver"),
                        (10, median_weights(10), "median"),
                        (12, halver_weights(12), "halver"),
                        (12, median_weights(12), "median"),
                        (16, halver_weights(16), "halver")]:
        b = batcher(n)
        p = prune(b, n, w)
        sa = local_search(n, w, p, iterations=30000, seed=0)[0]
        print(n, label, "|", (len(b), depth(b, n)), (len(p), depth(p, n)),
              (len(sa), depth(sa, n)))

    table("15. Chi phi kiem chung 0-1 va do thua cua Batcher")
    print("n t | C(n,t) input can kiem | 2^n | ti le comparator Batcher xoa duoc khi chi chon")
    for n, t in [(10, 5), (12, 6), (14, 7), (16, 8)]:
        w = (t,)
        b = batcher(n)
        p = prune(b, n, w)
        print(n, t, "|", math.comb(n, t), "|", 2 ** n, "|",
              f"{len(b) - len(p)}/{len(b)}")
    print("g(10;t1,t2) plateau (bang 3 bai bao):",
          sorted({v for (nn, a, b), v in KNOWN_G.items() if nn == 10 and a >= 3}))
    print("sap xep vs chon n=10: S(10)=", KNOWN_SORT[10],
          "halver=", KNOWN_U[(5, 10)], "median=", KNOWN_MEDIAN[10],
          "| bubble chon 5/10 =", len(bubble_select(10, 5)))

    print(f"\nTong thoi gian benchmark: {time.time() - t_start:.1f} giay")


if __name__ == "__main__":
    main()
