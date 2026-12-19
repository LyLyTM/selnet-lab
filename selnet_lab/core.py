"""selnet-lab: mo phong selection networks va buoc ba comparator.

Bai bao goc: Marcos Vinicius Silva Oliveira, "A three-comparator step for
selection networks and the optimality of the median networks on 10, 11 and
12 inputs", arXiv:2612.27521 (nop 16/12/2026).

Mo hinh: comparator (i, j), i < j, dua gia tri nho hon len duong i, lon hon
len duong j. Mang chon (t, n)-selector dua t gia tri lon nhat toi t duong co
dinh (thu tu tuy y). Mang trung vi (median) la selector hai phia:
n = 2m+1 -> (m, m+1); n = 2m -> (m-1, m+1). Nguyen ly 0-1: chi can kiem
tra cac input nhi phan dung trong luong (weight) t (va t2 neu hai phia):
mang la selector khi va chi khi moi lop trong luong anh xa toi dung mot
vector dau ra.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import deque
from functools import lru_cache

Comparator = tuple[int, int]
Network = tuple[Comparator, ...]


# ---------------------------------------------------------------------------
# Co ban: ap dung mang, anh (image) 0-1, kiem chung selector
# ---------------------------------------------------------------------------

def apply_network(values, net: Network) -> tuple:
    """Chay mang tren mot input bat ky (so thuc/nguyen)."""
    a = list(values)
    for i, j in net:
        if a[i] > a[j]:
            a[i], a[j] = a[j], a[i]
    return tuple(a)


def apply_mask(mask: int, comp: Comparator) -> int:
    i, j = comp
    if (mask >> i) & 1 and not (mask >> j) & 1:
        mask ^= (1 << i) | (1 << j)
    return mask


def weight_masks(n: int, w: int) -> list[int]:
    out = []
    for ones in itertools.combinations(range(n), w):
        m = 0
        for k in ones:
            m |= 1 << k
        out.append(m)
    return out


def image(net: Network, n: int, weights) -> tuple[frozenset, ...]:
    """Anh cua tung lop trong luong qua mang (tap vector dau ra)."""
    imgs = []
    for w in weights:
        s = set()
        for m in weight_masks(n, w):
            for c in net:
                m = apply_mask(m, c)
            s.add(m)
        imgs.append(frozenset(s))
    return tuple(imgs)


def is_selector(net: Network, n: int, weights) -> bool:
    return all(len(s) == 1 for s in image(net, n, weights))


def output_masks(net: Network, n: int, weights) -> tuple[int, ...] | None:
    imgs = image(net, n, weights)
    if any(len(s) != 1 for s in imgs):
        return None
    return tuple(next(iter(s)) for s in imgs)


def median_weights(n: int) -> tuple[int, int]:
    m = n // 2
    return (m, m + 1) if n % 2 else (m - 1, m + 1)


def halver_weights(n: int) -> tuple[int, ...]:
    return (n // 2,)


def depth(net: Network, n: int) -> int:
    """Do sau song song: so tang comparator khong chong duong."""
    level = [0] * n
    d = 0
    for i, j in net:
        lv = max(level[i], level[j]) + 1
        level[i] = level[j] = lv
        d = max(d, lv)
    return d


# ---------------------------------------------------------------------------
# Bieu dien bitset theo duong: kiem chung nhanh + ham phat mem cho local search
# Moi duong la mot so nguyen lon: bit k = gia tri tren duong do o input thu k
# cua lop trong luong. Comparator (i,j): duong i := a & b, duong j := a | b.
# Mang la selector khi moi duong hang (0 hoac toan 1) trong tung lop.
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _initial_lines(n: int, weights: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    classes = []
    totals = []
    for w in weights:
        masks = weight_masks(n, w)
        lines = [0] * n
        for idx, m in enumerate(masks):
            mm = m
            while mm:
                b = mm & -mm
                lines[b.bit_length() - 1] |= 1 << idx
                mm ^= b
        classes.append(tuple(lines))
        totals.append(len(masks))
    return tuple(classes), tuple(totals)


def evaluate_lines(net: Network, n: int, weights) -> tuple[list[list[int]], tuple[int, ...]]:
    classes, totals = _initial_lines(n, tuple(weights))
    state = [list(c) for c in classes]
    for i, j in net:
        for lines in state:
            a, b = lines[i], lines[j]
            lines[i] = a & b
            lines[j] = a | b
    return state, totals


def penalty(net: Network, n: int, weights) -> int:
    """Tong do khong-hang: sum min(popcount, tong-popcount) tren moi duong/lop.

    Bang 0 khi va chi khi mang la selector dung trong luong da cho.
    """
    state, totals = evaluate_lines(net, n, weights)
    pen = 0
    for lines, total in zip(state, totals):
        for x in lines:
            c = x.bit_count()
            pen += c if c <= total - c else total - c
    return pen


def is_selector_fast(net: Network, n: int, weights) -> bool:
    return penalty(net, n, weights) == 0


def image_sizes(net: Network, n: int, weights) -> tuple[int, ...]:
    return tuple(len(s) for s in image(net, n, weights))


# ---------------------------------------------------------------------------
# Xay dung co dien: Batcher odd-even mergesort, giai dau (tournament), bubble
# ---------------------------------------------------------------------------

def batcher(n: int) -> Network:
    """Mang sap xep Batcher cho n duong (dem len luy thua 2, bo comparator
    cham duong dem: chung la no-op vi duong dem mang +vo cuc)."""
    N = 1
    while N < n:
        N *= 2
    comps: list[Comparator] = []

    def merge(lo: int, k: int, r: int) -> None:
        step = r * 2
        if step < k:
            merge(lo, k, step)
            merge(lo + r, k, step)
            for i in range(lo + r, lo + k - r, step):
                comps.append((i, i + r))
        else:
            comps.append((lo, lo + r))

    def sort(lo: int, k: int) -> None:
        if k > 1:
            m = k // 2
            sort(lo, m)
            sort(lo + m, m)
            merge(lo, k, 1)

    sort(0, N)
    return tuple(c for c in comps if c[1] < n)


def bubble_select(n: int, t: int) -> Network:
    """Day t gia tri lon nhat ve cuoi bang t luot bubble ke nhau."""
    comps = []
    for k in range(t):
        for i in range(n - 1 - k):
            comps.append((i, i + 1))
    return tuple(comps)


def tournament_max(n: int) -> Network:
    """Cay giai dau tim max: n-1 comparator, dua max len duong n-1."""
    comps = []
    alive = list(range(n))
    while len(alive) > 1:
        nxt = []
        for a, b in zip(alive[0::2], alive[1::2]):
            comps.append((min(a, b), max(a, b)))
            nxt.append(max(a, b))
        if len(alive) % 2:
            nxt.append(alive[-1])
        alive = nxt
    return tuple(comps)


# ---------------------------------------------------------------------------
# Cat tia (prune): xoa comparator thua trong khi van la selector
# ---------------------------------------------------------------------------

def prune(net: Network, n: int, weights, order: str = "reverse",
          rng: random.Random | None = None) -> Network:
    """Xoa tham lam tung comparator thua; lap den khi khong xoa duoc nua.

    order: thu tu thu xoa trong moi luot ('reverse' | 'forward' | 'random').
    Ket qua la mang toi thieu cuc bo (khong xoa duoc comparator nao don le).
    """
    net = list(net)
    changed = True
    while changed:
        changed = False
        positions = list(range(len(net)))
        if order == "reverse":
            positions.reverse()
        elif order == "random":
            (rng or random).shuffle(positions)
        for pos in positions:
            if pos >= len(net):
                continue
            cand = tuple(net[:pos] + net[pos + 1:])
            if is_selector_fast(cand, n, weights):
                net = list(cand)
                changed = True
    return tuple(net)


def redundant_count(net: Network, n: int, weights) -> int:
    """So comparator xoa don le duoc ma van la selector."""
    cnt = 0
    for pos in range(len(net)):
        if is_selector_fast(net[:pos] + net[pos + 1:], n, weights):
            cnt += 1
    return cnt


# ---------------------------------------------------------------------------
# Greedy theo kich thuoc anh
# ---------------------------------------------------------------------------

def greedy(n: int, weights, score: str = "sum", rng: random.Random | None = None,
           tie_noise: float = 0.0) -> Network:
    """Moi buoc chon comparator lam giam kich thuoc anh nhieu nhat.

    score: 'sum' tong kich thuoc anh cac lop, 'max' lop lon nhat,
    'log' tong log2 kich thuoc anh (can bang cac lop), 'penalty' ham phat
    bitset (khong can liet ke anh). tie_noise > 0: cong nhieu ngau nhien
    vao diem de pha hoa / khoi dong lai nhieu lan.
    """
    rng = rng or random.Random(0)
    net: list[Comparator] = []
    if score == "penalty":
        cur_pen = penalty((), n, weights)
        stall = 0
        while cur_pen > 0:
            best = None
            for i in range(n):
                for j in range(i + 1, n):
                    p = penalty(tuple(net) + ((i, j),), n, weights)
                    key = p + (rng.random() * tie_noise if tie_noise else 0.0)
                    if best is None or key < best[0]:
                        best = (key, (i, j), p)
            if best is None:
                break
            if best[2] >= cur_pen:
                # ket cuc tri dia phuong cua ham phat: di ngau nhien de thoat
                # (day la diem yeu that cua greedy penalty, do trong benchmark)
                stall += 1
                if stall > 60:
                    net.extend(batcher(n))
                    break
                i, j = sorted(rng.sample(range(n), 2))
                net.append((i, j))
                cur_pen = penalty(tuple(net), n, weights)
                continue
            stall = 0
            net.append(best[1])
            cur_pen = best[2]
        return tuple(net)

    imgs = image((), n, weights)
    while any(len(s) > 1 for s in imgs):
        best = None
        for i in range(n):
            for j in range(i + 1, n):
                cand = tuple(
                    frozenset(apply_mask(m, (i, j)) for m in s) for s in imgs
                )
                if cand == imgs:
                    continue
                sizes = [len(s) for s in cand]
                if score == "sum":
                    sc = float(sum(sizes))
                elif score == "max":
                    sc = float(max(sizes))
                else:  # log
                    sc = sum(math.log2(s) for s in sizes)
                key = sc + (rng.random() * tie_noise if tie_noise else 0.0)
                if best is None or key < best[0]:
                    best = (key, (i, j), cand)
        if best is None:
            break
        net.append(best[1])
        imgs = best[2]
    return tuple(net)


# ---------------------------------------------------------------------------
# Local search / simulated annealing tren day comparator
# Muc tieu: kich thuoc nho nhat trong cac mang hop le (penalty = 0).
# Nang luong E = size * W + penalty, W lon de uu tien hop le.
# ---------------------------------------------------------------------------

def local_search(n: int, weights, start: Network, iterations: int = 20000,
                 seed: int = 0, w_size: int = 6, temp0: float = 14.0,
                 temp1: float = 0.08) -> tuple[Network, dict]:
    rng = random.Random(seed)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    def energy(net: Network) -> int:
        return len(net) * w_size + penalty(net, n, weights)

    cur = list(start)
    cur_e = energy(tuple(cur))
    best_valid = tuple(cur) if penalty(tuple(cur), n, weights) == 0 else None
    accepted = 0
    first_best_iter = 0 if best_valid is not None else -1
    for it in range(iterations):
        temp = temp0 * (temp1 / temp0) ** (it / max(1, iterations - 1))
        cand = list(cur)
        move = rng.random()
        if move < 0.45 and cand:
            # thay mot comparator bang cap khac
            pos = rng.randrange(len(cand))
            cand[pos] = pairs[rng.randrange(len(pairs))]
        elif move < 0.70 and len(cand) > 1:
            # xoa mot comparator
            cand.pop(rng.randrange(len(cand)))
        elif move < 0.90:
            # chen mot comparator
            cand.insert(rng.randrange(len(cand) + 1), pairs[rng.randrange(len(pairs))])
        elif len(cand) > 1:
            # doi cho hai comparator (doi thu tu thuc thi)
            a, b = rng.randrange(len(cand)), rng.randrange(len(cand))
            cand[a], cand[b] = cand[b], cand[a]
        cand_t = tuple(cand)
        e = energy(cand_t)
        if e <= cur_e or rng.random() < math.exp(-(e - cur_e) / max(temp, 1e-9)):
            cur, cur_e = cand, e
            accepted += 1
            if penalty(cand_t, n, weights) == 0:
                if best_valid is None or len(cand_t) < len(best_valid):
                    best_valid = cand_t
                    if first_best_iter < 0:
                        first_best_iter = it
    info = {"accepted": accepted, "iterations": iterations,
            "first_valid_iter": first_best_iter}
    if best_valid is None:
        return tuple(cur), info
    return prune(best_valid, n, weights), info


# ---------------------------------------------------------------------------
# Oracle chinh xac: BFS tren anh (image) modulo hoan vi duong - phuong phap
# (a) cua bai bao. Trang thai = tuple cac frozenset mask theo lop trong luong.
# Dang chuan (canonical): nhom duong theo trong so cot, thu moi cach gan
# duong vao vi tri cung nhom, lay tuple mask da sap xep nho nhat.
# ---------------------------------------------------------------------------

def _canonical(state: tuple[frozenset, ...], n: int) -> tuple:
    # trong so cot cua moi duong trong tung lop
    sig = []
    for line in range(n):
        sig.append(tuple(sum(1 for m in s if (m >> line) & 1) for s in state))
    groups: dict[tuple, list[int]] = {}
    for line, sg in enumerate(sig):
        groups.setdefault(sg, []).append(line)
    # vi tri dich: sap xep theo chu ky, cac vi tri cung nhom lien tiep
    ordered_sigs = sorted(groups)
    positions: dict[tuple, list[int]] = {}
    pos = 0
    for sg in ordered_sigs:
        positions[sg] = list(range(pos, pos + len(groups[sg])))
        pos += len(groups[sg])
    per_group = []
    for sg in ordered_sigs:
        per_group.append(list(itertools.permutations(groups[sg])))
    best = None
    for combo in itertools.product(*per_group):
        # relabel[line] = vi tri moi
        relabel = [0] * n
        for sg, perm in zip(ordered_sigs, combo):
            for line, p in zip(perm, positions[sg]):
                relabel[line] = p
        new_state = []
        for s in state:
            mapped = []
            for m in s:
                nm = 0
                mm = m
                while mm:
                    b = mm & -mm
                    nm |= 1 << relabel[b.bit_length() - 1]
                    mm ^= b
                mapped.append(nm)
            new_state.append(tuple(sorted(mapped)))
        key = tuple(new_state)
        if best is None or key < best:
            best = key
    return best


def exact_bfs(n: int, weights, max_states: int = 2_000_000,
              max_depth: int | None = None, canonical: bool = True) -> dict:
    """BFS anh chinh xac: kich thuoc toi thieu va mot mang dat no.

    Tra ve dict: size (None neu vuot gioi han), net, level_counts (so trang
    thai moi tang), total_states, exhausted. canonical=False: khong modulo
    hoan vi duong (re hon moi trang thai nhung nhieu trang thai hon nhieu;
    dung de do bung no o n=9,10).
    """
    start = image((), n, weights)
    if all(len(s) == 1 for s in start):
        return {"size": 0, "net": (), "level_counts": [1],
                "total_states": 1, "exhausted": False}
    def key_of(state):
        if canonical:
            return _canonical(state, n)
        return tuple(tuple(sorted(s)) for s in state)

    start_key = key_of(start)
    # parent[key] = (parent_key, comparator, state) de dung lai mang
    parent: dict[tuple, tuple | None] = {start_key: None}
    states: dict[tuple, tuple[frozenset, ...]] = {start_key: start}
    frontier = [start_key]
    level_counts = [1]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    depth_now = 0
    while frontier:
        if max_depth is not None and depth_now >= max_depth:
            break
        depth_now += 1
        nxt: list[tuple] = []
        for key in frontier:
            state = states[key]
            for comp in pairs:
                cand = tuple(frozenset(apply_mask(m, comp) for m in s) for s in state)
                if cand == state:
                    continue
                ckey = key_of(cand)
                if ckey in parent:
                    continue
                parent[ckey] = (key, comp)
                states[ckey] = cand
                if all(len(s) == 1 for s in cand):
                    # dung lai mang: cac comparator tren duong BFS
                    net = []
                    k = ckey
                    while parent[k] is not None:
                        pk, c = parent[k]
                        net.append(c)
                        k = pk
                    net.reverse()
                    level_counts.append(len(nxt) + 1)
                    return {"size": depth_now, "net": tuple(net),
                            "level_counts": level_counts,
                            "total_states": len(parent), "exhausted": False}
                nxt.append(ckey)
                if len(parent) > max_states:
                    level_counts.append(len(nxt))
                    return {"size": None, "net": None,
                            "level_counts": level_counts,
                            "total_states": len(parent), "exhausted": False}
        level_counts.append(len(nxt))
        frontier = nxt
    return {"size": None, "net": None, "level_counts": level_counts,
            "total_states": len(parent), "exhausted": True}


# ---------------------------------------------------------------------------
# Duong di cua gia tri nho nhat / lon nhat (min-path, max-path) va lemma
# ba comparator. Gia tri nho nhat luon di ve phia min (duong chi so nho),
# gia tri lon nhat ve phia max.
# ---------------------------------------------------------------------------

def extreme_paths(net: Network, n: int) -> tuple[list[int], list[int]]:
    """Voi moi duong vao x: so comparator gia tri nho nhat gap khi vao o x,
    va tuong tu gia tri lon nhat. Tra ve (min_counts, max_counts)."""
    min_counts, max_counts = [], []
    for x in range(n):
        line, cnt = x, 0
        for i, j in net:
            if line == i or line == j:
                cnt += 1
                line = i  # nho nhat ve duong i
        min_counts.append(cnt)
        line, cnt = x, 0
        for i, j in net:
            if line == i or line == j:
                cnt += 1
                line = j  # lon nhat ve duong j
        max_counts.append(cnt)
    return min_counts, max_counts


def extreme_path_comparators(net: Network, x: int, which: str) -> list[int]:
    """Chi so cac comparator tren duong di cua gia tri cuc tri vao o duong x."""
    idx = []
    line = x
    for pos, (i, j) in enumerate(net):
        if line == i or line == j:
            idx.append(pos)
            line = i if which == "min" else j
    return idx


def delete_path_network(net: Network, n: int, x: int, which: str) -> Network:
    """Xoa ngây thơ cac comparator tren duong cuc tri cua x va bo duong vao x,
    danh so lai cac duong con lai. Luu y: luan chung xoa cua bai bao (Lemma 9)
    con doi ten duong doc duong di; ban ngây thơ nay chi thanh cong o mot so
    duong vao (do trong benchmark), khong phai chung minh day du."""
    drop = set(extreme_path_comparators(net, x, which))
    kept = [c for pos, c in enumerate(net) if pos not in drop]
    remap = {}
    nxt = 0
    for line in range(n):
        if line == x:
            continue
        remap[line] = nxt
        nxt += 1
    out = []
    for i, j in kept:
        if i == x or j == x:
            # comparator cham duong da bo nhung khong nam tren duong cuc tri:
            # giu lai duoi dang comparator tren duong con lai neu con du hai
            # dau; neu mot dau la x thi comparator nay khong con tac dung
            # len cac gia tri con lai theo luan chung cua bai bao (gia tri
            # cuc tri khong con o do) - bo qua.
            continue
        a, b = remap[i], remap[j]
        out.append((min(a, b), max(a, b)))
    return tuple(out)


# ---------------------------------------------------------------------------
# Can duoi: Alekseev, 3n-11, de quy buoc +3 (bai bao) / +2 (Tomar), doi ngau
# U_t(n) = U_{n-t}(n). Gia tri chinh xac da biet tu bai bao lam co so.
# ---------------------------------------------------------------------------

# U_t(n) chinh xac trich tu bai bao (muc 1, 4 va Tomar [17] duoc trich):
# U_4(n) = 3n-10 (6<=n<=14), U_5(10..13), U_6(12).
KNOWN_U: dict[tuple[int, int], int] = {}
for _n in range(6, 15):
    KNOWN_U[(4, _n)] = 3 * _n - 10
KNOWN_U.update({(5, 10): 20, (5, 11): 23, (5, 12): 26, (5, 13): 29,
                (6, 12): 26})
# Trung vi chinh xac: n=9 (Smith), 10/11/12 (bai bao), 13: can duoi 31,
# mang tot nhat da biet 32.
KNOWN_MEDIAN = {3: 3, 4: 5, 5: 7, 6: 10, 7: 13, 8: 16, 9: 19,
                10: 22, 11: 25, 12: 29}
# g(n; t1, t2) bang 3 cua bai bao (n=9, 10; t1+t2<=n), con lai theo doi xung
# g(n;t1,t2) = g(n;n-t2,n-t1).
KNOWN_G: dict[tuple[int, int, int], int] = {
    (9, 1, 2): 15, (9, 1, 3): 16, (9, 1, 4): 18, (9, 1, 5): 18,
    (9, 1, 6): 17, (9, 1, 7): 16, (9, 1, 8): 12,
    (9, 2, 3): 16, (9, 2, 4): 19, (9, 2, 5): 19, (9, 2, 6): 19, (9, 2, 7): 18,
    (9, 3, 4): 19, (9, 3, 5): 19, (9, 3, 6): 19,
    (9, 4, 5): 19,
    (10, 1, 2): 17, (10, 1, 3): 18, (10, 1, 4): 21, (10, 1, 5): 21,
    (10, 1, 6): 21, (10, 1, 7): 19, (10, 1, 8): 18, (10, 1, 9): 13,
    (10, 2, 3): 19, (10, 2, 4): 22, (10, 2, 5): 22, (10, 2, 6): 22,
    (10, 2, 7): 21, (10, 2, 8): 20,
    (10, 3, 4): 22, (10, 3, 5): 22, (10, 3, 6): 23, (10, 3, 7): 22,
    (10, 4, 5): 22, (10, 4, 6): 22,
}
# Can duoi tu tim kiem may tinh cua bai bao (khong suy ra tu buoc +3 don thuan):
# g(11;4,6) >= 26 (chung chi 9,4 trieu anh), keo theo trung vi 12 >= 29.
KNOWN_G_LB = {(11, 4, 6): 26}
# Kich thuoc mang sap xep toi thieu da biet S(n), n<=12 (van lieu chuan).
KNOWN_SORT = {1: 0, 2: 1, 3: 3, 4: 5, 5: 9, 6: 12, 7: 16, 8: 19,
              9: 25, 10: 29, 11: 35, 12: 39}


def alekseev_lb(t: int, n: int) -> int:
    """U_t(n) >= (n-t) * ceil(lg(t+1)) (Alekseev)."""
    if t <= 0 or t >= n:
        return 0
    return (n - t) * math.ceil(math.log2(t + 1))


def tomar_u5_lb(n: int) -> int:
    """Can Tomar cho t=5: 3n-14+ceil(lg ceil(n/5)) (bai bao, muc 1)."""
    return 3 * n - 14 + math.ceil(math.log2(math.ceil(n / 5)))


@lru_cache(maxsize=None)
def lower_bound_u(t: int, n: int, step: int = 3, _top: bool = True) -> int:
    """Can duoi U_t(n) bang de quy: co so chinh xac da biet + Alekseev +
    3n-11 + buoc de quy (+3 cua bai bao khi 4<=t<=n-4; step=2 la buoc cu
    cua Tomar de so sanh). Doi ngau U_t(n)=U_{n-t}(n) duoc ap dung.
    """
    if t <= 0 or t >= n:
        return 0
    if t > n - t:
        t = n - t
    if t == 1:
        return n - 1
    if t == 2:
        return 2 * n - 4
    best = alekseev_lb(t, n)
    best = max(best, alekseev_lb(n - t, n))
    if t >= 4 and n >= 2 * t:
        best = max(best, 3 * n - 11)
    if not _top and (t, n) in KNOWN_U:
        # gia tri chinh xac da biet (Tomar/bai bao) lam co so cho de quy;
        # o tang tren cung thi khong dung de thay buoc suy luan can kiem chung.
        return KNOWN_U[(t, n)]
    if t >= 4 and t <= n - 4:
        cand = min(lower_bound_u(t, n - 1, step, False),
                   lower_bound_u(t - 1, n - 1, step, False)) + step
        best = max(best, cand)
    elif t >= 4:
        # ngoai vung lemma: chi con buoc +2 cu (Tomar) theo mot chieu
        cand = lower_bound_u(t, n - 1, step, False) + 2
        best = max(best, cand)
    return best


@lru_cache(maxsize=None)
def lower_bound_g(n: int, t1: int, t2: int, step: int = 3) -> int:
    """Can duoi g(n; t1, t2) (selector hai phia) bang de quy buoc +3 dang
    tong quat cua bai bao: neu t1 <= n-4 va t2 >= 4 thi
    g(n;t1,t2) >= min{g(n-1;t1,t2), g(n-1;t1-1,t2-1)} + 3.
    Co so: bang 3 (n=9) va U_t khi t1=t2. Doi xung g(n;t1,t2)=g(n;n-t2,n-t1).
    """
    if t1 > t2:
        t1, t2 = t2, t1
    # chuan hoa theo doi xung de dung co so bang 3 (t1+t2<=n)
    if t1 + t2 > n:
        t1, t2 = n - t2, n - t1
    if t1 == t2:
        return lower_bound_u(t1, n, step)
    if (n, t1, t2) in KNOWN_G:
        return KNOWN_G[(n, t1, t2)]
    if (n, t1, t2) in KNOWN_G_LB:
        return KNOWN_G_LB[(n, t1, t2)]
    best = max(lower_bound_u(t1, n, step), lower_bound_u(t2, n, step))
    if t1 <= n - 4 and t2 >= 4 and n > 9:
        cand = min(lower_bound_g(n - 1, t1, t2, step),
                   lower_bound_g(n - 1, t1 - 1, t2 - 1, step)) + step
        best = max(best, cand)
    return best


def median_lower_bound(n: int, step: int = 3) -> int:
    t1, t2 = median_weights(n)
    return lower_bound_g(n, t1, t2, step)
