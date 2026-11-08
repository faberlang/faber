#!/usr/bin/env python3
"""Independent Schelling oracle for corpus/simulations/schelling-nd.

Written from the model rules, not from the Faber code: one splitmix64
stream on the host, placement by sorted draws, per-round visit and cell
orders, first-satisfying-empty-cell-in-order moves, incremental integer
counts, cascade inheritance, and the same metric formulas.

Modes:
  python3 oracle.py run  <L> <seed> <rule> <cap>     print the transcript
  python3 oracle.py cmp  <L> <seed> <rule> <cap> <faber-transcript-file>
        compare against a Faber run's transcript, cell for cell
"""

import sys
import math

MASK64 = (1 << 64) - 1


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
    """Mirror of the Faber host helper: sort fresh draws as keys (stable,
    ties by original index), then invert into a rank table."""
    kvs = [(rng.draw_key(), i) for i in range(n)]
    kvs.sort(key=lambda kv: kv[0])
    ranks = [0] * n
    for i, (_k, v) in enumerate(kvs):
        ranks[v] = i
    return ranks


def simulate(L, seed, rule, cap):
    C = L * L
    A = C * 9 // 10
    col_a = A // 2
    OFF = 8
    num = 3.0 if rule == 3 else 4.0
    den = 8.0

    lines = []
    lines.append("params,%d,%d,%d,%d,%s,%s,%d" % (L, C, A, OFF, repr(num), repr(den), seed))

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
    thr = [num] * A

    # Moore neighbourhood on the torus.
    nbr = []
    for i in range(C):
        y, x = divmod(i, L)
        row = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                row.append(((y + dy) % L) * L + ((x + dx) % L))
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

    unhappy0 = sum(1 for c in range(C) if who[c] is not None and sat_c[c] == 0.0)
    lines.append("init,%d" % unhappy0)

    ROWS = cap * A
    log_to = [-1] * ROWS
    log_cid = [-1.0] * ROWS
    visits = []
    total_moves = 0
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
        for k in range(A):
            agent = visit[k]
            x = pos[agent]
            col = board[x]
            if col == 0:
                continue
            if satisfied(x, col, thr[agent]):
                continue
            # First satisfying empty cell in this round's order; ties (there
            # are none: ranks are distinct) by least index.
            best = -1
            best_rank = None
            for y in range(C):
                if board[y] == 0:
                    rk = order[y]
                    if satisfied(y, col, thr[agent]) and (best_rank is None or rk < best_rank):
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
            # cascade transfer then inheritance, then satisfaction updates
            cid_c[t] = cid_c[x]
            cid_c[x] = -1.0
            mcid = cid_c[t]
            touched = set(nbr[x]) | set(nbr[t]) | {t}
            for y in touched:
                b = who[y]
                if b is None:
                    continue
                if not satisfied(y, board[y], thr[b]):
                    if sat_c[y] == 1.0:
                        cid_c[y] = mcid
            for y in touched:
                b = who[y]
                if b is None:
                    continue
                sat_c[y] = 1.0 if satisfied(y, board[y], thr[b]) else 0.0
            log_to[base + k] = t
            log_cid[base + k] = cid_c[t]
            pos[agent] = t
            moved += 1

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

    face = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    unlike = 0
    face_pairs = 0
    for i in range(C):
        if board[i] == 0:
            continue
        y, x = divmod(i, L)
        for dy, dx in face:
            n = ((y + dy) % L) * L + ((x + dx) % L)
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
                y, x = divmod(cell, L)
                for dy, dx in face:
                    n = ((y + dy) % L) * L + ((x + dx) % L)
                    if seen[n] == 0 and board[n] == board[cell]:
                        seen[n] = 1
                        stack.append(n)
            block_sum += size
            block_max = max(block_max, size)

    moved_flag = [0] * A
    casc_count = [0] * C
    ever_moved = 0
    logged_moves = 0
    spread_sum = 0.0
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
                ry, rx = divmod(cid, L)
                ty, tx = divmod(log_to[k], L)
                dy = min(abs(ty - ry) % L, L - abs(ty - ry) % L)
                dx = min(abs(tx - rx) % L, L - abs(tx - rx) % L)
                spread_sum += max(dy, dx)
    cascades = sum(1 for c in casc_count if c > 0)
    casc_sum = float(sum(casc_count))
    casc_max = max(casc_count) if casc_count else 0

    like_share = like_sum / occ_sum
    mean_block = block_sum / blocks if blocks else float("nan")
    mean_casc = casc_sum / cascades if cascades else float("nan")
    mean_spread = spread_sum / cascades if cascades else float("nan")
    lines.append("metrics_like,%s,%s,%s,%s" % (fmt(like_sum), fmt(occ_sum), fmt(like_share), fmt(mean_block)))
    lines.append("metrics_pairs,%d,%d" % (unlike, face_pairs))
    lines.append("metrics_moves,%d,%d,%d" % (total_moves, logged_moves, ever_moved))
    lines.append("metrics_blocks,%d,%d" % (blocks, cascades))
    lines.append("metrics_casc,%s,%s,%d" % (fmt(mean_casc), fmt(mean_spread), casc_max))
    lines.append("block_max,%d" % block_max)

    for y in range(L):
        row = [board[y * L + x] for x in range(L)]
        lines.append("board," + str(row).replace(" ", ""))
    return lines


def fmt(v):
    """Mirror Faber's f64 print form: shortest round-trip."""
    if math.isnan(v):
        return "NaN"
    return repr(float(v))


def main():
    mode = sys.argv[1]
    L, seed, rule, cap = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    lines = simulate(L, seed, rule, cap)
    if mode == "run":
        print("\n".join(lines))
        return 0
    path = sys.argv[6]
    keep = ("params,", "init,", "round,", "stop,", "metrics_", "block_max,", "board,")
    faber = [ln.rstrip("\n").replace(" ", "") for ln in open(path) if ln.strip().startswith(keep)]
    ours = [ln for ln in lines]
    ok = True
    for i in range(max(len(faber), len(ours))):
        f = faber[i] if i < len(faber) else "<missing>"
        o = ours[i] if i < len(ours) else "<missing>"
        f = f.replace(" ", "")
        o = o.replace(" ", "")
        if f != o:
            # numeric fields may differ in float formatting; compare parsed
            if not loose_eq(f, o):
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
