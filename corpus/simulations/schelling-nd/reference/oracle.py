#!/usr/bin/env python3
"""Independent Schelling oracle for corpus/simulations/schelling-nd.

Written from the model rules in README.md / SCIENTIFIC_MODEL.md, not from
the Faber code: one host RNG (31-bit LCG, xorshift-mixed output),
placement by sorted draws, per-round visit and cell orders, per-agent
thresholds (fixed numerator or calibrated k / k+1 mix),
first-satisfying-empty-cell-in-order moves, incremental integer counts,
cascade inheritance, and the same metric formulas and transcript format.

Modes:
  python3 oracle.py run  <d> <L> <seed> <mode> <radius> <num> <cap>
  python3 oracle.py cmp  <d> <L> <seed> <mode> <radius> <num> <cap> <faber-transcript>
"""

import sys
import math
from collections import defaultdict

MASK31 = (1 << 31) - 1


class Rng:
    """31-bit LCG with an xorshift-mixed output (mirrors the Faber host)."""

    def __init__(self, seed):
        self.st = seed & MASK31

    def draw_key(self):
        self.st = (self.st * 1103515245 + 12345) & MASK31
        h = self.st ^ (self.st >> 15)
        h = (h * 668265261) & MASK31
        h = h ^ (h >> 13)
        return h


def permuted_ranks(rng, n):
    kvs = [(rng.draw_key(), i) for i in range(n)]
    kvs.sort(key=lambda kv: kv[0])
    ranks = [0] * n
    for i, (_k, v) in enumerate(kvs):
        ranks[v] = i
    return ranks


def build_offsets(d, mode, radius):
    offs = []
    if mode == 2:
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dy != 0 or dx != 0:
                    offs.append((dy, dx))
    else:
        for code in range(3 ** d):
            vec = []
            rem = code
            nonzero = 0
            for _axis in range(d):
                digit = rem % 3 - 1
                rem //= 3
                if digit != 0:
                    nonzero += 1
                vec.append(digit)
            if nonzero == 0:
                continue
            if mode == 1 and nonzero != 1:
                continue
            offs.append(tuple(vec))
    return offs


def face_neighbor(cell, axis, step, L):
    p = L ** axis
    low = cell % p
    mid = (cell // p) % L
    high = cell // (p * L)
    nmid = (mid + step + L) % L
    return high * p * L + nmid * p + low


def torus_chebyshev(a, b, L, d):
    far = 0
    for _axis in range(d):
        ca, cb = a % L, b % L
        a //= L
        b //= L
        delta = min(abs(ca - cb) % L, L - abs(ca - cb) % L)
        far = max(far, delta)
    return far


def simulate(d, L, seed, mode, radius, num_in, cap):
    C = L ** d
    A = C * 9 // 10
    col_a = A // 2
    offs = build_offsets(d, mode, radius)
    OFF = len(offs)
    den = float(OFF)

    lines = []
    lines.append("params,%d,%d,%d,%d,%d,%d,%d" % (d, L, C, A, OFF, mode, seed))
    if C >= 16777216:
        lines.append("memory,%d,%d,%d" % (C, C * 24 + A * 28, num_in))
        lines.append("error,cells,%d,%d" % (C, 16777216))
        return lines
    lines.append("memory,%d,%d,%d" % (C, C * 24 + A * 28, num_in))

    rng = Rng(seed)
    place = permuted_ranks(rng, C)
    board = [0] * C
    pos = [0] * A
    who = [None] * C
    for cell in range(C):
        rank = place[cell]
        if rank < A:
            board[cell] = 1 if rank < col_a else 2
            pos[rank] = cell
            who[cell] = rank

    nbr = []
    for cell in range(C):
        coords = []
        rem = cell
        for _axis in range(d):
            coords.append(rem % L)
            rem //= L
        row = []
        for vec in offs:
            n = 0
            base = 1
            for axis in range(d):
                nc = (coords[axis] + vec[axis]) % L
                n += nc * base
                base *= L
            row.append(n)
        nbr.append(row)

    cnt_a = [0.0] * C
    cnt_b = [0.0] * C
    for y in range(C):
        na = nb = 0.0
        for n in nbr[y]:
            if board[n] == 1:
                na += 1.0
            elif board[n] == 2:
                nb += 1.0
        cnt_a[y] = na
        cnt_b[y] = nb

    def satisfied(cell, col, t):
        occ = cnt_a[cell] + cnt_b[cell]
        like = cnt_a[cell] if col == 1 else cnt_b[cell]
        return occ == 0.0 or like * den >= t * occ

    # Thresholds: fixed numerator, or calibrated mix of k and k+1.
    thr = [0.0] * A
    calib = 1 if num_in <= 0 else 0
    unhappy0 = 0
    if calib:
        # kk = largest numerator whose uniform share <= 15% (monotone).
        kk = 0
        share_k = 0.0
        share_k1 = -1.0
        for cand in range(1, OFF + 1):
            cnt = 0
            for i in range(C):
                col = board[i]
                if col != 0 and not satisfied(i, col, float(cand)):
                    cnt += 1
            share = cnt / A
            if share <= 0.15:
                kk = cand
                share_k = share
            elif share_k1 < 0.0:
                share_k1 = share
        q_mix = 0.0
        if share_k1 > share_k:
            q_mix = (0.15 - share_k) / (share_k1 - share_k)
        num = float(kk)
        scaled = int(q_mix * 10000.0)
        for i in range(A):
            key = rng.draw_key()
            if key % 10000 < scaled:
                thr[i] = float(kk + 1)
            else:
                thr[i] = float(kk)
        lines.append("calib,%d,%d,%s,%s,%s" % (kk, kk + 1, repr(share_k), repr(share_k1), repr(q_mix)))
    else:
        num = float(num_in)
        for i in range(A):
            thr[i] = num

    sat_c = [1.0] * C
    cid_c = [-1.0] * C
    for cell in range(C):
        b = who[cell]
        if b is not None:
            if satisfied(cell, board[cell], thr[b]):
                sat_c[cell] = 1.0
                cid_c[cell] = -1.0
            else:
                sat_c[cell] = 0.0
                cid_c[cell] = float(cell)
                unhappy0 += 1
    lines.append("init,%d" % unhappy0)

    ROWS = cap * A
    log_to = [-1] * ROWS
    log_cid = [-1.0] * ROWS
    visits = []
    total_moves = 0
    total_flips = 0
    tip_dist_sum = 0.0
    tip_dist_cnt = 0
    rounds_run = 0
    cap_hit = 0
    while True:
        r = rounds_run
        visit_ranks = permuted_ranks(rng, A)
        visit = [0] * A
        for agent in range(A):
            visit[visit_ranks[agent]] = agent
        visits.append(visit)
        order = permuted_ranks(rng, C)

        moved = 0
        base = r * A
        flip_mark = defaultdict(int)
        flip_dist_sum = defaultdict(int)
        for k in range(A):
            agent = visit[k]
            x = pos[agent]
            col = board[x]
            if col == 0:
                continue
            if satisfied(x, col, thr[agent]):
                continue
            best = -1
            best_rank = None
            for y in range(C):
                if board[y] == 0:
                    # as-if-moved: drop the mover's own occupancy at x from
                    # candidates adjacent to x (the mover will have left)
                    if y in nbr[x]:
                        occ = cnt_a[y] + cnt_b[y] - 1.0
                        like = (cnt_a[y] if col == 1 else cnt_b[y]) - 1.0
                        ok = occ == 0.0 or like * den >= thr[agent] * occ
                    else:
                        ok = satisfied(y, col, thr[agent])
                    rk = order[y]
                    if ok and (best_rank is None or rk < best_rank):
                        best = y
                        best_rank = rk
            if best < 0:
                continue
            t = best
            board[x] = 0
            board[t] = col
            who[x] = None
            who[t] = agent
            for n in nbr[x]:
                if col == 1:
                    cnt_a[n] -= 1.0
                else:
                    cnt_b[n] -= 1.0
            for n in nbr[t]:
                if col == 1:
                    cnt_a[n] += 1.0
                else:
                    cnt_b[n] += 1.0
            mcid = cid_c[x]
            cid_c[t] = mcid
            cid_c[x] = -1.0
            touched = set(nbr[x]) | set(nbr[t]) | {t}
            for y in touched:
                b = who[y]
                if b is None:
                    continue
                if not satisfied(y, board[y], thr[b]):
                    if sat_c[y] == 1.0:
                        cid_c[y] = mcid
                        flip_mark[y] += 1
                        flip_dist_sum[y] += torus_chebyshev(y, t, L, d)
            for y in touched:
                b = who[y]
                if b is None:
                    continue
                sat_c[y] = 1.0 if satisfied(y, board[y], thr[b]) else 0.0
            log_to[base + k] = t
            log_cid[base + k] = cid_c[t]
            pos[agent] = t
            moved += 1

        flips_round = 0
        for i, cnt in flip_mark.items():
            flips_round += cnt
            tip_dist_sum += flip_dist_sum[i]
            tip_dist_cnt += cnt
        lines.append("flips,%d,%d" % (r, flips_round))
        total_flips += flips_round
        total_moves += moved
        lines.append("round,%d,%d" % (r, moved))
        rounds_run += 1
        if moved == 0:
            break
        if rounds_run >= cap:
            cap_hit = 1
            break
    lines.append("stop,%d,%d" % (rounds_run, cap_hit))

    # --- metrics (mirror of the Faber host formulas) ------------------------
    like_sum = 0.0
    occ_sum = 0.0
    for a in range(A):
        cell = pos[a]
        occ = cnt_a[cell] + cnt_b[cell]
        like = cnt_a[cell] if board[cell] == 1 else cnt_b[cell]
        like_sum += like
        occ_sum += occ

    unlike = 0
    face_pairs = 0
    for i in range(C):
        if board[i] == 0:
            continue
        for axis in range(d):
            for step in (1, -1):
                n = face_neighbor(i, axis, step, L)
                if board[n] != 0:
                    face_pairs += 1
                    if board[i] != board[n]:
                        unlike += 1

    seen = [0] * C
    blocks = 0
    block_sum = 0.0
    block_max = 0
    for start in range(C):
        if seen[start] == 0 and board[start] != 0:
            blocks += 1
            stack = [start]
            seen[start] = 1
            size = 0
            while stack:
                cell = stack.pop()
                size += 1
                for axis in range(d):
                    for step in (1, -1):
                        n = face_neighbor(cell, axis, step, L)
                        if seen[n] == 0 and board[n] == board[cell]:
                            seen[n] = 1
                            stack.append(n)
            block_sum += size
            block_max = max(block_max, size)

    moved_flag = [0] * A
    casc_count = [0] * C
    ever_moved = 0
    logged_moves = 0
    for k in range(ROWS):
        if log_to[k] >= 0:
            logged_moves += 1
            visit = visits[k // A]
            agent = visit[k % A]
            if moved_flag[agent] == 0:
                moved_flag[agent] = 1
                ever_moved += 1
            cid = int(log_cid[k])
            if cid >= 0:
                casc_count[cid] += 1
    cascades = sum(1 for c in casc_count if c > 0)
    casc_sum = float(sum(casc_count))
    casc_max = max(casc_count) if casc_count else 0

    like_share = like_sum / occ_sum
    mean_block = block_sum / blocks if blocks else float("nan")
    mean_casc = casc_sum / cascades if cascades else float("nan")
    moves_per_unhappy = total_moves / unhappy0 if unhappy0 else float("nan")
    lines.append("metrics_like,%s,%s,%s,%s" % (fmt(like_sum), fmt(occ_sum), fmt(like_share), fmt(mean_block)))
    lines.append("metrics_pairs,%d,%d" % (unlike, face_pairs))
    lines.append("metrics_moves,%d,%d,%d,%s" % (total_moves, logged_moves, ever_moved, fmt(moves_per_unhappy)))
    lines.append("metrics_blocks,%d,%d" % (blocks, cascades))
    flips_per_move = total_flips / total_moves if total_moves else float("nan")
    mean_tip_dist = tip_dist_sum / tip_dist_cnt if tip_dist_cnt else float("nan")
    lines.append("metrics_casc,%s,%d" % (fmt(mean_casc), casc_max))
    lines.append("metrics_flips,%s,%s" % (fmt(flips_per_move), fmt(mean_tip_dist)))
    lines.append("block_max,%d" % block_max)

    h = 0
    for i in range(C):
        h = (h * 1000003 + board[i]) & MASK31
    lines.append("boardhash,%d" % h)

    if d == 2:
        for y in range(L):
            row = [board[y * L + x] for x in range(L)]
            lines.append("board," + str(row).replace(" ", ""))
    return lines


def fmt(v):
    if math.isnan(v):
        return "NaN"
    return repr(float(v))


def main():
    mode = sys.argv[1]
    d, L, seed, nmode, radius, num_in, cap = (int(x) for x in sys.argv[2:9])
    lines = simulate(d, L, seed, nmode, radius, num_in, cap)
    if mode == "run":
        print("\n".join(lines))
        return 0
    path = sys.argv[9]
    keep = ("params,", "memory,", "calib,", "init,", "flips,", "round,", "stop,", "metrics_", "block_max,", "boardhash,", "board,", "error,")
    faber = [ln.rstrip("\n").replace(" ", "") for ln in open(path) if ln.strip().startswith(keep)]
    ours = [ln.replace(" ", "") for ln in lines]
    ok = True
    for i in range(max(len(faber), len(ours))):
        f = faber[i] if i < len(faber) else "<missing>"
        o = ours[i] if i < len(ours) else "<missing>"
        if f != o and not loose_eq(f, o):
            print("DIVERGE line %d: faber=%r oracle=%r" % (i + 1, f, o))
            ok = False
            if i > 0 and i - 1 < len(faber) and faber[i - 1].startswith("round") and o.startswith("round"):
                break
    print("ORACLE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def loose_eq(a, b):
    if a == b:
        return True
    fa = a.split(",")
    fb = b.split(",")
    if len(fa) != len(fb) or fa[0] != fb[0]:
        return False
    for x, y in zip(fa[1:], fb[1:]):
        try:
            fx = float(x)
            fy = float(y)
            if math.isnan(fx) and math.isnan(fy):
                continue
            if fx != fy:
                return False
        except ValueError:
            if x != y:
                return False
    return True


if __name__ == "__main__":
    sys.exit(main())
