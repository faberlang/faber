"""Fast Numba port of swarm.py: the same fixed-point d64 process, byte-identical output.

The simulation stores every quantity as a d64 (an i64 raw meaning raw * 10**-8, the
contract in d64.py). Correctness here therefore means reproducing that arithmetic
exactly, not approximately:

  * scale-16 products reach ~5e21 and scale-24 sums ~1e26, past the i64 range, so the
    hot code carries magnitudes as an unsigned (hi, lo) 128-bit pair built from 32-bit
    limbs, with the sign carried beside it. NumPy has no int128 and float64 cannot
    represent decimal half-even rounding above 2**53, so no vectorized dtype can hold
    this arithmetic (probe_numpy_exactness.py demonstrates both failure modes); typed
    scalar loops are the fast honest shape. The decision and integration phases take
    `prange` over entities: each lane reads only the tick-start snapshot and writes
    only its own intent slots, so the result is scheduling-independent —
    test_swarm_fast proves the parallel variant against the golden bytes.
  * a store (`st`) is one rounding: half-even to scale 8 at the END of an expression,
    by an exact 128-bit division whose quotient is compared with twice the remainder.
    Divisions use a remainder-sized limb schoolbook (the limb width keeps base*d below
    2**64) and stay off the hot path.

Naming follows swarm.py; constants are imported from it (and from d64) so the two
implementations cannot drift. Run outputs are assembled in Python between ticks: the
per-tick state lives in numpy arrays, and the digest/summary/snapshot builders reuse
d64.show so the printed bytes match by construction. State rows (per kind) are
F_IDS..F_ST in the reference's Pop.FIELDS order.
"""
import hashlib
import struct

import numpy as np
from numba import njit, prange

import d64
import swarm
from d64 import S, show, I64_MAX

# State array rows, in the reference Pop.FIELDS order.
F_IDS, F_PX, F_PY, F_PZ, F_VX, F_VY, F_VZ, F_EN, F_ST = range(9)

U64 = np.uint64
I = np.int64
M32 = U64(0xFFFFFFFF)
S32 = U64(32)
B1 = U64(1)

# ---- parameters (the reference module is the single source; see its table) ----
ONE, TWO, THREE, FOUR, HALF, QUARTER = swarm.ONE, swarm.TWO, swarm.THREE, swarm.FOUR, swarm.HALF, swarm.QUARTER
RS_A, RS_B = swarm.RS_A, swarm.RS_B
TURN, DT = swarm.TURN, swarm.DT
WX, WY, WZ = swarm.WX, swarm.WY, swarm.WZ
CELL = swarm.CELL
R_FLEE, R_FLOCK, R_SEP = swarm.R_FLEE, swarm.R_FLOCK, swarm.R_SEP
R_FOOD, R_SENSE = swarm.R_FOOD, swarm.R_SENSE
R_FLEE2, R_FLOCK2, R_SEP2 = swarm.R_FLEE2, swarm.R_FLOCK2, swarm.R_SEP2
R_FOOD2, R_GRAZE2, R_SENSE2, R_CONTACT2 = swarm.R_FOOD2, swarm.R_GRAZE2, swarm.R_SENSE2, swarm.R_CONTACT2
W_SEP, W_ALI, W_COH, W_FOOD = swarm.W_SEP, swarm.W_ALI, swarm.W_COH, swarm.W_FOOD
KEEP, JITTER = swarm.KEEP, swarm.JITTER
PREY_WANDER_V, PREY_FLOCK_V, PREY_FLEE_V = swarm.PREY_WANDER_V, swarm.PREY_FLOCK_V, swarm.PREY_FLEE_V
PREY_VMAX, PREY_VMAX2 = swarm.PREY_VMAX, swarm.PREY_VMAX2
PRED_WANDER_V, PRED_CHASE_V, PRED_VMAX, PRED_VMAX2 = swarm.PRED_WANDER_V, swarm.PRED_CHASE_V, swarm.PRED_VMAX, swarm.PRED_VMAX2
PREY_COST, PREY_COSTV, E_HUNGRY, PREY_REPRO = swarm.PREY_COST, swarm.PREY_COSTV, swarm.E_HUNGRY, swarm.PREY_REPRO
PRED_COST, PRED_REST_COST, PRED_COSTV = swarm.PRED_COST, swarm.PRED_REST_COST, swarm.PRED_COSTV
E_SATED, PRED_REPRO, MEAL = swarm.E_SATED, swarm.PRED_REPRO, swarm.MEAL
FOOD_CAP, FOOD_REGROW, BITE, FOOD_ENERGY = swarm.FOOD_CAP, swarm.FOOD_REGROW, swarm.BITE, swarm.FOOD_ENERGY
SPREAD, BIRTH_V = swarm.SPREAD, swarm.BIRTH_V
SEED = swarm.SEED
NX, NY, NZ, NCELL = swarm.NX, swarm.NY, swarm.NZ, swarm.NCELL
WANDER, FLOCK, FLEE, GRAZE = swarm.WANDER, swarm.FLOCK, swarm.FLEE, swarm.GRAZE
CHASE, EAT, REST = swarm.CHASE, swarm.EAT, swarm.REST
P_WANDER, P_OFFSET, P_BIRTHV, P_INIT, P_INIT_E = swarm.P_WANDER, swarm.P_OFFSET, swarm.P_BIRTHV, swarm.P_INIT, swarm.P_INIT_E
PREY_MAX, PRED_MAX, NPREY, NPRED, NFOOD = swarm.PREY_MAX, swarm.PRED_MAX, swarm.NPREY, swarm.NPRED, swarm.NFOOD
PREY_E0, PREY_E0_SPAN, PRED_E0, PRED_E0_SPAN = swarm.PREY_E0, swarm.PREY_E0_SPAN, swarm.PRED_E0, swarm.PRED_E0_SPAN
S16 = S * S                                    # exact scale lift for the energy store


# ---- unsigned 128-bit arithmetic: magnitudes as (hi, lo) uint64 pairs ----

@njit(cache=False)
def mul_u64(a, b):
    """Full u64 x u64 product as (hi, lo) via 32-bit limbs; every partial fits u64."""
    a0 = a & M32
    a1 = a >> S32
    b0 = b & M32
    b1 = b >> S32
    p0 = a0 * b0
    p1 = a0 * b1
    p2 = a1 * b0
    p3 = a1 * b1
    mid = (p0 >> S32) + (p1 & M32) + (p2 & M32)
    hi = p3 + (p1 >> S32) + (p2 >> S32) + (mid >> S32)
    lo = (p0 & M32) + ((mid & M32) << S32)
    return hi, lo


@njit(cache=False)
def mag64(a):
    """|a| as uint64; the i64 minimum must not negate inside int64."""
    if a < 0:
        return U64(-(a + 1)) + B1
    return U64(a)


@njit(cache=False)
def smul64(a, b):
    """Exact signed product of two i64 values as (neg, hi, lo); zero loses its sign."""
    hi, lo = mul_u64(mag64(a), mag64(b))
    neg = I(0)
    if (hi != U64(0) or lo != U64(0)) and ((a < 0) != (b < 0)):
        neg = I(1)
    return neg, hi, lo


@njit(cache=False)
def add_u128(ah, al, bh, bl):
    lo = al + bl
    carry = B1 if lo < al else U64(0)
    return ah + bh + carry, lo


@njit(cache=False)
def sub_u128(ah, al, bh, bl):
    borrow = B1 if al < bl else U64(0)
    return ah - bh - borrow, al - bl


@njit(cache=False)
def cmp_u128(ah, al, bh, bl):
    if ah != bh:
        return I(1) if ah > bh else I(-1)
    if al != bl:
        return I(1) if al > bl else I(-1)
    return I(0)


@njit(cache=False)
def s128_add(n1, h1, l1, n2, h2, l2):
    if n1 == n2:
        hi, lo = add_u128(h1, l1, h2, l2)
        return n1, hi, lo
    c = cmp_u128(h1, l1, h2, l2)
    if c == 0:
        return I(0), U64(0), U64(0)
    if c > 0:
        hi, lo = sub_u128(h1, l1, h2, l2)
        return n1, hi, lo
    hi, lo = sub_u128(h2, l2, h1, l1)
    return n2, hi, lo


@njit(cache=False)
def s128_sub(n1, h1, l1, n2, h2, l2):
    nn2 = I(0) if (h2 == U64(0) and l2 == U64(0)) else I(1 - n2)
    return s128_add(n1, h1, l1, nn2, h2, l2)


@njit(cache=False)
def le_const(hi, lo, c):
    """(hi, lo) <= c for a positive i64 constant c (the radius squares are < 2**63)."""
    if hi != U64(0):
        return False
    return lo <= U64(c)


# ---- exact 128-bit division: (hi, lo) // d -> (q, r); every quotient stays < 2**64 ----

@njit(cache=False)
def _divrem_32(hi, lo, d):
    """Long division by d < 2**26, two 32-bit digits over the low word. The caller
    contract keeps hi < d (else the store must trap): the high digit is then zero and
    each step is one u64 division whose digit < 2**32 by construction (cur < d*2**32)."""
    if hi >= d:
        raise ValueError("quotient past u64")
    mid = (hi << S32) | (lo >> S32)
    q = mid // d
    cur = ((mid % d) << S32) | (lo & M32)
    q = (q << S32) | (cur // d)
    return q, cur % d


@njit(cache=False)
def _divrem_16(hi, lo, d):
    """Long division by d < 2**37, four 16-bit digits over the low word (each step's
    digit < 2**16 by construction, cur < d*2**16; rem stays below d)."""
    if hi >= d:
        raise ValueError("quotient past u64")
    q = U64(0)
    rem = hi
    shift = U64(16)
    mask = U64(0xFFFF)
    for i in range(3, -1, -1):
        cur = (rem << shift) | ((lo >> U64(16 * i)) & mask)
        q = (q << shift) | (cur // d)
        rem = cur % d
    return q, rem


@njit(cache=False)
def divrem128(hi, lo, d):
    """Unsigned (hi, lo) // d with remainder for d > 0 and (hi, lo) below 2**96 (every
    numerator in the simulation is: the widest store sum is ~1.2e26 < 2**87). A
    quotient of 2**64 or more raises: the store's i64 range check is the guard of
    record, and that case is unreachable at the simulation's magnitudes."""
    if d < U64(67108864):
        return _divrem_32(hi, lo, d)
    if d < U64(137438953472):
        return _divrem_16(hi, lo, d)
    q = U64(0)
    rem = U64(0)
    for i in range(95, -1, -1):
        if i >= 64:
            bit = (hi >> U64(i - 64)) & B1
        else:
            bit = (lo >> U64(i)) & B1
        rem = (rem << B1) | bit
        if rem >= d:
            rem -= d
            if i >= 64:
                q |= B1 << U64(i - 64)
            else:
                q |= B1 << U64(i)
    return q, rem


@njit(cache=False)
def rne_round(q, r, d):
    """Round half-even: q += 1 when 2r > d, or on the exact tie when q is odd."""
    two_r = r + r
    if two_r > d or (two_r == d and (q & B1) == B1):
        q = q + B1
    return q


@njit(cache=False)
def as_i64(q, neg):
    """A rounded magnitude with sign back into i64; outside is the store trap."""
    if q > U64(I64_MAX):
        raise ValueError("d64 range trap")
    v = I(q)
    return -v if neg else v


@njit(cache=False)
def st128(neg, hi, lo, scale):
    """The store of an exact (neg, hi, lo) value at `scale`: half-even to scale 8, then
    the i64 range check. Mirrors d64.st for every scale the simulation stores."""
    if scale > 8:
        div = U64(10 ** (scale - 8))
        q, r = divrem128(hi, lo, div)
        q = rne_round(q, r, div)
    else:
        if hi != U64(0):
            raise ValueError("d64 range trap")
        q = lo
    return as_i64(q, neg)


@njit(cache=False)
def div8(a, b):
    """d64 / d64 stored to d64: exact a*10**8 over b, half-even, range checked."""
    hi, lo = mul_u64(mag64(a), U64(S))
    q, r = divrem128(hi, lo, U64(b))
    q = rne_round(q, r, U64(b))
    neg = (a < 0) and (q != U64(0))
    return as_i64(q, I(neg))


@njit(cache=False)
def low64(neg, hi, lo):
    """An exact signed intermediate whose magnitude fits u64 back into i64 (the chained
    products inside rsqrt stay below 2**64; the low word is the whole value)."""
    if hi != U64(0) or lo > U64(I64_MAX):
        raise ValueError("d64 range trap")
    v = I(lo)
    return -v if neg else v


# ---- SplitMix64 RNG (counter-based; u64 wrap IS the & M64 of the reference) ----

@njit(cache=False)
def mix(z):
    z = z + U64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> U64(30))) * U64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> U64(27))) * U64(0x94D049BB133111EB)
    return z ^ (z >> U64(31))


@njit(cache=False)
def rnd(tick, ident, purpose):
    return mix(mix(mix(mix(U64(SEED)) ^ U64(tick)) ^ U64(ident)) ^ U64(purpose))


@njit(cache=False)
def unit(h):
    """Uniform over the 2*10**8 + 1 raw values of [-1.0, 1.0]."""
    return I(h % U64(2 * S + 1)) - S


# ---- numeric kernels (swarm.rsqrt / aim / cap_speed / wall, expression by expression) ----

@njit(cache=False)
def rsqrt(x):
    """~1/sqrt(x) for a positive d64: reduce by 4 into [0.25, 1), linear guess, 3 Newton
    steps, undo the reduction. Every assignment is a st128 at the reference's scale."""
    k = I(0)
    while x >= ONE:
        n, h, l = smul64(x, QUARTER)
        x = st128(n, h, l, 16)
        k += 1
    while x < QUARTER:
        n, h, l = smul64(x, FOUR)
        x = st128(n, h, l, 16)
        k -= 1
    na, ha, la = smul64(RS_A, S)
    nb, hb, lb = smul64(RS_B, x)
    y = st128(*s128_sub(na, ha, la, nb, hb, lb), 16)
    for _ in range(3):
        n1, h1, l1 = smul64(x, y)
        xy = low64(n1, h1, l1)
        n2, h2, l2 = smul64(xy, y)
        h24 = st128(n2, h2, l2, 24)
        n3, h3, l3 = smul64(y, THREE - h24)
        y3h = low64(n3, h3, l3)
        n4, h4, l4 = smul64(y3h, HALF)
        y = st128(n4, h4, l4, 24)
    for _ in range(k):
        n, h, l = smul64(y, HALF)
        y = st128(n, h, l, 16)
    for _ in range(-k):
        n, h, l = smul64(y, TWO)
        y = st128(n, h, l, 16)
    return y


@njit(cache=False)
def aim(dx, dy, dz, speed):
    """Desired velocity: the direction of (dx,dy,dz) at `speed`; a zero d2 rests."""
    d1 = smul64(dx, dx)
    d2 = smul64(dy, dy)
    d3 = smul64(dz, dz)
    n, h, l = s128_add(d1[0], d1[1], d1[2], d2[0], d2[1], d2[2])
    n, h, l = s128_add(n, h, l, d3[0], d3[1], d3[2])
    if h == U64(0) and l == U64(0):
        return 0, 0, 0
    rx = rsqrt(st128(n, h, l, 16))
    s = st128(*smul64(speed, rx), 16)
    return (st128(*smul64(dx, s), 16), st128(*smul64(dy, s), 16), st128(*smul64(dz, s), 16))


@njit(cache=False)
def cap_speed(vx, vy, vz, vmax, vmax2):
    """If |v|^2 > vmax^2 (exact scale-16 compare), scale down by vmax * rsqrt(v2)."""
    v1 = smul64(vx, vx)
    v2 = smul64(vy, vy)
    v3 = smul64(vz, vz)
    n, h, l = s128_add(v1[0], v1[1], v1[2], v2[0], v2[1], v2[2])
    n, h, l = s128_add(n, h, l, v3[0], v3[1], v3[2])
    if not le_const(h, l, vmax2):
        # |v|^2 at every call site is below 1.3e18: the exact scale-16 sum fits u64
        if h != U64(0):
            raise ValueError("d64 range trap")
        v2s = st128(I(0), U64(0), l, 16)
        f = st128(*smul64(vmax, rsqrt(v2s)), 16)
        return (st128(*smul64(vx, f), 16), st128(*smul64(vy, f), 16), st128(*smul64(vz, f), 16))
    return vx, vy, vz


@njit(cache=False)
def wall(p, v, w):
    """Reflect at 0 and w (exact); one reflection suffices since |v|*dt << w."""
    if p < 0:
        return -p, -v
    if p > w:
        return w + w - p, -v
    return p, v


@njit(cache=False)
def clamp(p, w):
    if p < 0:
        return 0
    if p > w:
        return w
    return p


@njit(cache=False)
def cell_of(x, y, z):
    """The uniform-grid cell of a raw position, clamped per axis (positions stay in the
    box, so the divisions are over non-negative values)."""
    cx = x // CELL
    if cx > NX - 1:
        cx = NX - 1
    cy = y // CELL
    if cy > NY - 1:
        cy = NY - 1
    cz = z // CELL
    if cz > NZ - 1:
        cz = NZ - 1
    return (cz * NY + cy) * NX + cx


@njit(cache=False)
def _lo(p, r):
    """First cell index overlapping [p-r, p+r] on one axis (floor division)."""
    if p > r:
        return (p - r) // CELL
    return 0


@njit(cache=False)
def _hi(p, r, nmax):
    """One past the last cell index overlapping [p-r, p+r] on one axis."""
    h = (p + r) // CELL
    if h > nmax - 1:
        h = nmax - 1
    return h + 1


# ---- grids: count per cell, exclusive prefix, scatter (ascending index = id) ----

@njit(cache=False)
def build_grid(state, n, cell_idx, cnt, cur, start, items):
    for c in range(NCELL):
        cnt[c] = 0
    for i in range(n):
        c = cell_of(state[F_PX, i], state[F_PY, i], state[F_PZ, i])
        cell_idx[i] = c
        cnt[c] += 1
    start[0] = 0
    for c in range(NCELL):
        start[c + 1] = start[c] + cnt[c]
    for c in range(NCELL):
        cur[c] = start[c]
    for i in range(n):
        c = cell_idx[i]
        items[cur[c]] = i
        cur[c] += 1


# ---- decisions (phase 2): pure over the tick-start snapshot; returns own intent ----

@njit(cache=False)
def decide_prey_one(t, i, P, Q, F, starts, items):
    x = P[F_PX, i]
    y = P[F_PY, i]
    z = P[F_PZ, i]
    vx = P[F_VX, i]
    vy = P[F_VY, i]
    vz = P[F_VZ, i]

    # nearest predator in flee range: min (d2, id)
    best_d2 = I(-1)
    best_id = I(0)
    bdx = I(0)
    bdy = I(0)
    bdz = I(0)
    for cz in range(_lo(z, R_FLEE), _hi(z, R_FLEE, NZ)):
        for cy in range(_lo(y, R_FLEE), _hi(y, R_FLEE, NY)):
            for cx in range(_lo(x, R_FLEE), _hi(x, R_FLEE, NX)):
                c = (cz * NY + cy) * NX + cx
                for s in range(starts[1, c], starts[1, c + 1]):
                    j = items[1, s]
                    ddx = x - Q[F_PX, j]
                    ddy = y - Q[F_PY, j]
                    ddz = z - Q[F_PZ, j]
                    m1 = smul64(ddx, ddx)
                    m2 = smul64(ddy, ddy)
                    m3 = smul64(ddz, ddz)
                    n, h, l = s128_add(m1[0], m1[1], m1[2], m2[0], m2[1], m2[2])
                    n, h, l = s128_add(n, h, l, m3[0], m3[1], m3[2])
                    if le_const(h, l, R_FLEE2):
                        d2 = low64(I(0), h, l)
                        if best_d2 < 0 or d2 < best_d2 or (d2 == best_d2 and Q[F_IDS, j] < best_id):
                            best_d2 = d2
                            best_id = Q[F_IDS, j]
                            bdx = ddx
                            bdy = ddy
                            bdz = ddz
    if best_d2 >= 0:
        fx, fy, fz = aim(bdx, bdy, bdz, PREY_FLEE_V)
        return FLEE, fx, fy, fz, I(-1)

    # nearest non-depleted food in sense range, when hungry
    fbest_d2 = I(-1)
    fbest_id = I(0)
    fdx = I(0)
    fdy = I(0)
    fdz = I(0)
    fbest_j = I(-1)
    if P[F_EN, i] < E_HUNGRY:
        for cz in range(_lo(z, R_FOOD), _hi(z, R_FOOD, NZ)):
            for cy in range(_lo(y, R_FOOD), _hi(y, R_FOOD, NY)):
                for cx in range(_lo(x, R_FOOD), _hi(x, R_FOOD, NX)):
                    c = (cz * NY + cy) * NX + cx
                    for s in range(starts[2, c], starts[2, c + 1]):
                        j = items[2, s]
                        ddx = F[F_PX, j] - x
                        ddy = F[F_PY, j] - y
                        ddz = F[F_PZ, j] - z
                        m1 = smul64(ddx, ddx)
                        m2 = smul64(ddy, ddy)
                        m3 = smul64(ddz, ddz)
                        n, h, l = s128_add(m1[0], m1[1], m1[2], m2[0], m2[1], m2[2])
                        n, h, l = s128_add(n, h, l, m3[0], m3[1], m3[2])
                        if F[F_EN, j] >= BITE and le_const(h, l, R_FOOD2):
                            d2 = low64(I(0), h, l)
                            if fbest_d2 < 0 or d2 < fbest_d2 or (d2 == fbest_d2 and F[F_IDS, j] < fbest_id):
                                fbest_d2 = d2
                                fbest_id = F[F_IDS, j]
                                fdx = ddx
                                fdy = ddy
                                fdz = ddz
                                fbest_j = j
        if fbest_j >= 0 and fbest_d2 <= R_GRAZE2:
            return GRAZE, 0, 0, 0, fbest_j

    # flock: neighbours in fixed order (cell, then id); sums are exact, order-free
    n_count = I(0)
    sx = I(0)
    sy = I(0)
    sz = I(0)
    svx = I(0)
    svy = I(0)
    svz = I(0)
    qx = I(0)
    qy = I(0)
    qz = I(0)
    for cz in range(_lo(z, R_FLOCK), _hi(z, R_FLOCK, NZ)):
        for cy in range(_lo(y, R_FLOCK), _hi(y, R_FLOCK, NY)):
            for cx in range(_lo(x, R_FLOCK), _hi(x, R_FLOCK, NX)):
                c = (cz * NY + cy) * NX + cx
                for s in range(starts[0, c], starts[0, c + 1]):
                    j = items[0, s]
                    ddx = x - P[F_PX, j]
                    ddy = y - P[F_PY, j]
                    ddz = z - P[F_PZ, j]
                    m1 = smul64(ddx, ddx)
                    m2 = smul64(ddy, ddy)
                    m3 = smul64(ddz, ddz)
                    n, h, l = s128_add(m1[0], m1[1], m1[2], m2[0], m2[1], m2[2])
                    n, h, l = s128_add(n, h, l, m3[0], m3[1], m3[2])
                    if j != i and le_const(h, l, R_FLOCK2):
                        n_count += 1
                        sx += P[F_PX, j]
                        sy += P[F_PY, j]
                        sz += P[F_PZ, j]
                        svx += P[F_VX, j]
                        svy += P[F_VY, j]
                        svz += P[F_VZ, j]
                        if le_const(h, l, R_SEP2):
                            qx += ddx
                            qy += ddy
                            qz += ddz
    if fbest_j >= 0:
        wfx = fdx
        wfy = fdy
        wfz = fdz
    else:
        wfx = I(0)
        wfy = I(0)
        wfz = I(0)
    if n_count > 0:
        nd = n_count * S
        ax = div8(svx, nd) - vx
        ay = div8(svy, nd) - vy
        az = div8(svz, nd) - vz
        cx2 = div8(sx, nd) - x
        cy2 = div8(sy, nd) - y
        cz2 = div8(sz, nd) - z
        dx = _steer(qx, ax, cx2, wfx)
        dy = _steer(qy, ay, cy2, wfy)
        dz = _steer(qz, az, cz2, wfz)
        fx, fy, fz = aim(dx, dy, dz, PREY_FLOCK_V)
        return FLOCK, fx, fy, fz, I(-1)
    dx = _wander(t, P[F_IDS, i], vx, wfx, P_WANDER)
    dy = _wander(t, P[F_IDS, i], vy, wfy, P_WANDER + 1)
    dz = _wander(t, P[F_IDS, i], vz, wfz, P_WANDER + 2)
    fx, fy, fz = aim(dx, dy, dz, PREY_WANDER_V)
    return WANDER, fx, fy, fz, I(-1)


@njit(cache=False)
def _steer(q, al, coh, food):
    """st(W_SEP*q + W_ALI*al + W_COH*coh + W_FOOD*food, 16), exact to the one store."""
    t1 = smul64(W_SEP, q)
    t2 = smul64(W_ALI, al)
    t3 = smul64(W_COH, coh)
    t4 = smul64(W_FOOD, food)
    n, h, l = s128_add(t1[0], t1[1], t1[2], t2[0], t2[1], t2[2])
    n, h, l = s128_add(n, h, l, t3[0], t3[1], t3[2])
    n, h, l = s128_add(n, h, l, t4[0], t4[1], t4[2])
    return st128(n, h, l, 16)


@njit(cache=False)
def _wander(t, ident, v, food, purpose):
    """st(KEEP*v + JITTER*unit(rnd(t, ident, purpose)) + W_FOOD*food, 16)."""
    t1 = smul64(KEEP, v)
    t2 = smul64(JITTER, unit(rnd(t, ident, purpose)))
    t3 = smul64(W_FOOD, food)
    n, h, l = s128_add(t1[0], t1[1], t1[2], t2[0], t2[1], t2[2])
    n, h, l = s128_add(n, h, l, t3[0], t3[1], t3[2])
    return st128(n, h, l, 16)


@njit(cache=False)
def decide_pred_one(t, i, P, Q, starts, items):
    x = Q[F_PX, i]
    y = Q[F_PY, i]
    z = Q[F_PZ, i]

    # nearest prey in sense range: min (d2, id)
    best_d2 = I(-1)
    best_id = I(0)
    bdx = I(0)
    bdy = I(0)
    bdz = I(0)
    best_j = I(-1)
    for cz in range(_lo(z, R_SENSE), _hi(z, R_SENSE, NZ)):
        for cy in range(_lo(y, R_SENSE), _hi(y, R_SENSE, NY)):
            for cx in range(_lo(x, R_SENSE), _hi(x, R_SENSE, NX)):
                c = (cz * NY + cy) * NX + cx
                for s in range(starts[0, c], starts[0, c + 1]):
                    j = items[0, s]
                    ddx = P[F_PX, j] - x
                    ddy = P[F_PY, j] - y
                    ddz = P[F_PZ, j] - z
                    m1 = smul64(ddx, ddx)
                    m2 = smul64(ddy, ddy)
                    m3 = smul64(ddz, ddz)
                    n, h, l = s128_add(m1[0], m1[1], m1[2], m2[0], m2[1], m2[2])
                    n, h, l = s128_add(n, h, l, m3[0], m3[1], m3[2])
                    if le_const(h, l, R_SENSE2):
                        d2 = low64(I(0), h, l)
                        if best_d2 < 0 or d2 < best_d2 or (d2 == best_d2 and P[F_IDS, j] < best_id):
                            best_d2 = d2
                            best_id = P[F_IDS, j]
                            bdx = ddx
                            bdy = ddy
                            bdz = ddz
                            best_j = j
    if best_j >= 0 and best_d2 <= R_CONTACT2:
        return EAT, 0, 0, 0, best_j, best_d2
    if Q[F_EN, i] >= E_SATED:
        return REST, 0, 0, 0, I(-1), I(0)
    if best_j >= 0:
        fx, fy, fz = aim(bdx, bdy, bdz, PRED_CHASE_V)
        return CHASE, fx, fy, fz, I(-1), I(0)
    dx = _wander(t, Q[F_IDS, i], Q[F_VX, i], 0, P_WANDER)
    dy = _wander(t, Q[F_IDS, i], Q[F_VY, i], 0, P_WANDER + 1)
    dz = _wander(t, Q[F_IDS, i], Q[F_VZ, i], 0, P_WANDER + 2)
    fx, fy, fz = aim(dx, dy, dz, PRED_WANDER_V)
    return WANDER, fx, fy, fz, I(-1), I(0)


# ---- decision drivers: serial and prange variants (each lane writes only its slots) ----

@njit(cache=False)
def decide_prey_serial(t, nP, nQ, nF, P, Q, F, starts, items, i_st, i_dx, i_dy, i_dz, i_food):
    for i in range(nP):
        st, dx, dy, dz, f = decide_prey_one(t, i, P, Q, F, starts, items)
        i_st[i] = st
        i_dx[i] = dx
        i_dy[i] = dy
        i_dz[i] = dz
        i_food[i] = f


@njit(cache=False, parallel=True)
def decide_prey_parallel(t, nP, nQ, nF, P, Q, F, starts, items, i_st, i_dx, i_dy, i_dz, i_food):
    for i in prange(nP):
        st, dx, dy, dz, f = decide_prey_one(t, i, P, Q, F, starts, items)
        i_st[i] = st
        i_dx[i] = dx
        i_dy[i] = dy
        i_dz[i] = dz
        i_food[i] = f


@njit(cache=False)
def decide_pred_serial(t, nP, nQ, P, Q, starts, items, i_st, i_dx, i_dy, i_dz, i_tgt, i_d2):
    for j in range(nQ):
        st, dx, dy, dz, tgt, d2 = decide_pred_one(t, j, P, Q, starts, items)
        i_st[j] = st
        i_dx[j] = dx
        i_dy[j] = dy
        i_dz[j] = dz
        i_tgt[j] = tgt
        i_d2[j] = d2


@njit(cache=False, parallel=True)
def decide_pred_parallel(t, nP, nQ, P, Q, starts, items, i_st, i_dx, i_dy, i_dz, i_tgt, i_d2):
    for j in prange(nQ):
        st, dx, dy, dz, tgt, d2 = decide_pred_one(t, j, P, Q, starts, items)
        i_st[j] = st
        i_dx[j] = dx
        i_dy[j] = dy
        i_dz[j] = dz
        i_tgt[j] = tgt
        i_d2[j] = d2


# ---- conflict resolution (phase 3): predation claims, then bites in prey id order ----

@njit(cache=False)
def resolve_claims(nP, nQ, Q, q_tgt, q_d2, win_d2, win_pred):
    """Per prey index, the claimant with min (d2, predator id); preds arrive in id order,
    so a strict compare keeps the first of an exact tie. Every prey slot is cleared:
    claims are keyed by prey index and run past the predator count."""
    for t in range(nP):
        win_pred[t] = -1
    for j in range(nQ):
        tgt = q_tgt[j]
        if tgt >= 0:
            d2 = q_d2[j]
            w = win_pred[tgt]
            if w < 0 or d2 < win_d2[tgt] or (d2 == win_d2[tgt] and Q[F_IDS, j] < Q[F_IDS, w]):
                win_pred[tgt] = j
                win_d2[tgt] = d2


@njit(cache=False)
def bites_and_meals(nP, p_food, win_pred, F_en, left, bite):
    """Food units go out in prey id order; an eaten prey receives nothing."""
    for f in range(NFOOD):
        left[f] = F_en[f]
    for i in range(nP):
        bite[i] = 0
        f = p_food[i]
        if f >= 0 and win_pred[i] < 0:
            b = BITE if BITE < left[f] else left[f]
            bite[i] = b
            left[f] -= b


@njit(cache=False)
def mark_meals(nQ, nP, win_pred, meal):
    """Each claimed prey feeds its claimant a full meal."""
    for j in range(nQ):
        meal[j] = 0
    for t in range(nP):
        w = win_pred[t]
        if w >= 0:
            meal[w] = MEAL


# ---- integration (phase 4) + food regrowth; each entity touches only its own row ----

@njit(cache=False)
def move_one(state, i, dvx, dvy, dvz, gain, cost0, costv, vmax, vmax2):
    n1, h1, l1 = smul64(state[F_VX, i], S)
    n2, h2, l2 = smul64(dvx - state[F_VX, i], TURN)
    n, h, l = s128_add(n1, h1, l1, n2, h2, l2)
    vx = st128(n, h, l, 16)
    n1, h1, l1 = smul64(state[F_VY, i], S)
    n2, h2, l2 = smul64(dvy - state[F_VY, i], TURN)
    n, h, l = s128_add(n1, h1, l1, n2, h2, l2)
    vy = st128(n, h, l, 16)
    n1, h1, l1 = smul64(state[F_VZ, i], S)
    n2, h2, l2 = smul64(dvz - state[F_VZ, i], TURN)
    n, h, l = s128_add(n1, h1, l1, n2, h2, l2)
    vz = st128(n, h, l, 16)
    vx, vy, vz = cap_speed(vx, vy, vz, vmax, vmax2)
    n1, h1, l1 = smul64(state[F_PX, i], S)
    n2, h2, l2 = smul64(vx, DT)
    n, h, l = s128_add(n1, h1, l1, n2, h2, l2)
    px = st128(n, h, l, 16)
    n1, h1, l1 = smul64(state[F_PY, i], S)
    n2, h2, l2 = smul64(vy, DT)
    n, h, l = s128_add(n1, h1, l1, n2, h2, l2)
    py = st128(n, h, l, 16)
    n1, h1, l1 = smul64(state[F_PZ, i], S)
    n2, h2, l2 = smul64(vz, DT)
    n, h, l = s128_add(n1, h1, l1, n2, h2, l2)
    pz = st128(n, h, l, 16)
    px, vx = wall(px, vx, WX)
    py, vy = wall(py, vy, WY)
    pz, vz = wall(pz, vz, WZ)
    # v2 is exact at scale 16 and below 1.3e18: int64 carries it
    v2 = vx * vx + vy * vy + vz * vz
    ea = smul64(state[F_EN, i] - cost0, S16)
    eb = smul64(gain, S)
    ec = smul64(costv, v2)
    n, h, l = s128_add(ea[0], ea[1], ea[2], eb[0], eb[1], eb[2])
    n, h, l = s128_sub(n, h, l, ec[0], ec[1], ec[2])
    state[F_EN, i] = st128(n, h, l, 24)
    state[F_PX, i] = px
    state[F_PY, i] = py
    state[F_PZ, i] = pz
    state[F_VX, i] = vx
    state[F_VY, i] = vy
    state[F_VZ, i] = vz


@njit(cache=False)
def integrate_serial(nP, nQ, P, Q, p_st, p_dx, p_dy, p_dz, p_food, q_st, q_dx, q_dy, q_dz, bite, meal):
    for i in range(nP):
        P[F_ST, i] = p_st[i]
        move_one(P, i, p_dx[i], p_dy[i], p_dz[i], bite[i] * FOOD_ENERGY,
                 PREY_COST, PREY_COSTV, PREY_VMAX, PREY_VMAX2)
    for j in range(nQ):
        Q[F_ST, j] = q_st[j]
        cost0 = PRED_REST_COST if q_st[j] == REST else PRED_COST
        move_one(Q, j, q_dx[j], q_dy[j], q_dz[j], meal[j] * ONE,
                 cost0, PRED_COSTV, PRED_VMAX, PRED_VMAX2)


@njit(cache=False, parallel=True)
def integrate_parallel(nP, nQ, P, Q, p_st, p_dx, p_dy, p_dz, p_food, q_st, q_dx, q_dy, q_dz, bite, meal):
    for i in prange(nP):
        P[F_ST, i] = p_st[i]
        move_one(P, i, p_dx[i], p_dy[i], p_dz[i], bite[i] * FOOD_ENERGY,
                 PREY_COST, PREY_COSTV, PREY_VMAX, PREY_VMAX2)
    for j in prange(nQ):
        Q[F_ST, j] = q_st[j]
        cost0 = PRED_REST_COST if q_st[j] == REST else PRED_COST
        move_one(Q, j, q_dx[j], q_dy[j], q_dz[j], meal[j] * ONE,
                 cost0, PRED_COSTV, PRED_VMAX, PRED_VMAX2)


@njit(cache=False)
def food_regrow(left, F_en):
    for f in range(NFOOD):
        v = left[f] + FOOD_REGROW
        F_en[f] = FOOD_CAP if FOOD_CAP < v else v


# ---- births, deaths, order-preserving compaction (phase 5) ----

@njit(cache=False)
def birth_kid(t, state, i, kids, kid_n, next_id):
    """Child next to the parent; energy split half-even (parent keeps e/2.0)."""
    pid = state[F_IDS, i]
    cid = next_id
    px = clamp(state[F_PX, i] + st128(*smul64(unit(rnd(t, pid, P_OFFSET)), SPREAD), 16), WX)
    py = clamp(state[F_PY, i] + st128(*smul64(unit(rnd(t, pid, P_OFFSET + 1)), SPREAD), 16), WY)
    pz = clamp(state[F_PZ, i] + st128(*smul64(unit(rnd(t, pid, P_OFFSET + 2)), SPREAD), 16), WZ)
    kvx = st128(*smul64(unit(rnd(t, pid, P_BIRTHV)), BIRTH_V), 16)
    kvy = st128(*smul64(unit(rnd(t, pid, P_BIRTHV + 1)), BIRTH_V), 16)
    kvz = st128(*smul64(unit(rnd(t, pid, P_BIRTHV + 2)), BIRTH_V), 16)
    half = div8(state[F_EN, i], TWO)
    kids[F_IDS, kid_n] = cid
    kids[F_PX, kid_n] = px
    kids[F_PY, kid_n] = py
    kids[F_PZ, kid_n] = pz
    kids[F_VX, kid_n] = kvx
    kids[F_VY, kid_n] = kvy
    kids[F_VZ, kid_n] = kvz
    kids[F_EN, kid_n] = state[F_EN, i] - half
    kids[F_ST, kid_n] = WANDER
    state[F_EN, i] = half


@njit(cache=False)
def births_and_compact(t, state, n, alive, repro, cap, kids, next_id):
    """Births in parent id order under the cap, then order-preserving in-place
    compaction of the dead, then the kids appended. Returns (new_n, next_id)."""
    count = 0
    for i in range(n):
        if alive[i]:
            count += 1
    kid_n = 0
    for i in range(n):
        if alive[i] and state[F_EN, i] >= repro and count < cap:
            count += 1
            birth_kid(t, state, i, kids, kid_n, next_id)
            kid_n += 1
            next_id += 1
    dst = 0
    for i in range(n):
        if alive[i]:
            if dst != i:
                for f in range(9):
                    state[f, dst] = state[f, i]
            dst += 1
    for f in range(9):
        for k in range(kid_n):
            state[f, dst + k] = kids[f, k]
    return dst + kid_n, next_id


@njit(cache=False)
def alive_flags(n, state, win_pred):
    """Prey survive when uneaten with energy above zero (energy is post-move)."""
    alive = np.empty(n, dtype=np.int64)
    for i in range(n):
        alive[i] = 1 if (win_pred[i] < 0 and state[F_EN, i] > 0) else 0
    return alive


@njit(cache=False)
def alive_flags_pred(n, state):
    alive = np.empty(n, dtype=np.int64)
    for i in range(n):
        alive[i] = 1 if state[F_EN, i] > 0 else 0
    return alive


# ---- world state and outputs (Python side) ----

PREY_DT = np.dtype([("id", "<u4"), ("kind", "u1"), ("st", "u1"), ("v", "<i8", (7,))])
FOOD_DT = np.dtype([("id", "<u4"), ("kind", "u1"), ("st", "u1"), ("v", "<i8", (4,))])
assert PREY_DT.itemsize == 4 + 1 + 1 + 7 * 8
assert FOOD_DT.itemsize == 4 + 1 + 1 + 4 * 8
SNAPS = (0, 100, 500)
SUMMARY_HEADER = swarm.SUMMARY_HEADER
PREY_STATES = swarm.PREY_STATES
PRED_STATES = swarm.PRED_STATES


class World:
    """The swarm state in numpy arrays with the njit phases; outputs reuse d64.show."""

    def __init__(self):
        self.tick = 0
        self.next_id = 0
        cap_p, cap_q = PREY_MAX, PRED_MAX
        self.prey = np.zeros((9, cap_p), dtype=np.int64)
        self.pred = np.zeros((9, cap_q), dtype=np.int64)
        self.food = np.zeros((9, NFOOD), dtype=np.int64)
        self.nP = 0
        self.nQ = 0
        self.nF = 0
        self.cell_idx = np.empty(cap_p, dtype=np.int64)
        self.cnt = np.empty(NCELL, dtype=np.int64)
        self.cur = np.empty(NCELL, dtype=np.int64)
        self.starts = np.zeros((3, NCELL + 1), dtype=np.int64)
        self.items = np.zeros((3, cap_p), dtype=np.int64)
        self.p_st = np.empty(cap_p, dtype=np.int64)
        self.p_dx = np.empty(cap_p, dtype=np.int64)
        self.p_dy = np.empty(cap_p, dtype=np.int64)
        self.p_dz = np.empty(cap_p, dtype=np.int64)
        self.p_food = np.empty(cap_p, dtype=np.int64)
        self.q_st = np.empty(cap_q, dtype=np.int64)
        self.q_dx = np.empty(cap_q, dtype=np.int64)
        self.q_dy = np.empty(cap_q, dtype=np.int64)
        self.q_dz = np.empty(cap_q, dtype=np.int64)
        self.q_tgt = np.empty(cap_q, dtype=np.int64)
        self.q_d2 = np.empty(cap_q, dtype=np.int64)
        self.win_d2 = np.empty(cap_p, dtype=np.int64)
        self.win_pred = np.empty(cap_p, dtype=np.int64)
        self.left = np.empty(NFOOD, dtype=np.int64)
        self.bite = np.empty(cap_p, dtype=np.int64)
        self.meal = np.empty(cap_q, dtype=np.int64)
        self.alive = np.empty(max(cap_p, cap_q), dtype=np.int64)
        self.kids_p = np.zeros((9, cap_p), dtype=np.int64)
        self.kids_q = np.zeros((9, cap_q), dtype=np.int64)
        self._init_entities()

    def _init_entities(self):
        # tick-0 spawn, verbatim from swarm.World (plain Python; one-time)
        for i in range(NPREY + NPRED):
            if i < NPREY:
                pop, e0, span = self.prey, PREY_E0, PREY_E0_SPAN
            else:
                pop, e0, span = self.pred, PRED_E0, PRED_E0_SPAN
            j = self.nP if i < NPREY else self.nQ
            energy = e0 + swarm.rnd(0, i, P_INIT_E) % (span + 1)
            pos = [swarm.rnd(0, i, P_INIT + a) % (w + 1) for a, w in enumerate((WX, WY, WZ))]
            vel = [d64.st(swarm.unit(swarm.rnd(0, i, P_INIT + 3 + a)) * TWO, 16) for a in range(3)]
            pop[F_IDS, j] = i
            pop[F_PX, j], pop[F_PY, j], pop[F_PZ, j] = pos
            pop[F_VX, j], pop[F_VY, j], pop[F_VZ, j] = vel
            pop[F_EN, j] = energy
            pop[F_ST, j] = WANDER
            if i < NPREY:
                self.nP += 1
            else:
                self.nQ += 1
            self.next_id += 1
        for _ in range(NFOOD):
            i = self.next_id
            pos = [swarm.rnd(0, i, P_INIT + a) % (w + 1) for a, w in enumerate((WX, WY, WZ))]
            self.food[:, self.nF] = (i, *pos, 0, 0, 0, FOOD_CAP, 0)
            self.nF += 1
            self.next_id += 1

    def step(self, parallel=True):
        t = self.tick + 1
        P, Q, F = self.prey, self.pred, self.food
        nP, nQ, nF = self.nP, self.nQ, self.nF
        build_grid(P, nP, self.cell_idx, self.cnt, self.cur, self.starts[0], self.items[0])
        build_grid(Q, nQ, self.cell_idx, self.cnt, self.cur, self.starts[1], self.items[1])
        build_grid(F, nF, self.cell_idx, self.cnt, self.cur, self.starts[2], self.items[2])
        decide = decide_prey_parallel if parallel else decide_prey_serial
        decide(t, nP, nQ, nF, P, Q, F, self.starts, self.items,
               self.p_st, self.p_dx, self.p_dy, self.p_dz, self.p_food)
        decidep = decide_pred_parallel if parallel else decide_pred_serial
        decidep(t, nP, nQ, P, Q, self.starts, self.items,
                self.q_st, self.q_dx, self.q_dy, self.q_dz, self.q_tgt, self.q_d2)
        resolve_claims(nP, nQ, Q, self.q_tgt, self.q_d2, self.win_d2, self.win_pred)
        bites_and_meals(nP, self.p_food, self.win_pred, F[F_EN], self.left, self.bite)
        mark_meals(nQ, nP, self.win_pred, self.meal)
        integrate = integrate_parallel if parallel else integrate_serial
        integrate(nP, nQ, P, Q, self.p_st, self.p_dx, self.p_dy, self.p_dz, self.p_food,
                  self.q_st, self.q_dx, self.q_dy, self.q_dz, self.bite, self.meal)
        food_regrow(self.left, F[F_EN])
        alive_p = alive_flags(nP, P, self.win_pred)
        self.nP, self.next_id = births_and_compact(t, P, nP, alive_p, PREY_REPRO, PREY_MAX,
                                                   self.kids_p, self.next_id)
        alive_q = alive_flags_pred(nQ, Q)
        self.nQ, self.next_id = births_and_compact(t, Q, nQ, alive_q, PRED_REPRO, PRED_MAX,
                                                   self.kids_q, self.next_id)
        self.tick = t

    # -- outputs, byte-shaped like swarm.World's --
    def _digest_pop(self, h, kind, state, n):
        h.update(struct.pack("<BI", kind, n))
        if kind < 2:
            rec = np.empty(n, dtype=PREY_DT)
            rec["v"] = state[F_PX:F_EN + 1, :n].T
        else:
            rec = np.empty(n, dtype=FOOD_DT)
            rec["v"] = np.concatenate([state[F_PX:F_PZ + 1, :n].T, state[F_EN:F_EN + 1, :n].T], axis=1)
        rec["id"] = state[F_IDS, :n]
        rec["kind"] = kind
        rec["st"] = state[F_ST, :n]
        h.update(rec.tobytes())

    def digest(self):
        h = hashlib.sha256()
        self._digest_pop(h, 0, self.prey, self.nP)
        self._digest_pop(h, 1, self.pred, self.nQ)
        self._digest_pop(h, 2, self.food, self.nF)
        return h.hexdigest()

    def summary_row(self):
        occ = lambda arr, n, k: int(np.count_nonzero(arr[F_ST, :n] == k))
        cols = [self.tick, self.nP, self.nQ, show(int(self.food[F_EN, :self.nF].sum()))]
        return cols + [occ(self.prey, self.nP, k) for k in range(4)] + [occ(self.pred, self.nQ, k) for k in range(4)]

    def snapshot_csv(self):
        rows = ["id,kind,state,x,y,z,vx,vy,vz,energy"]
        for kind, names, state, n in ((0, PREY_STATES, self.prey, self.nP),
                                      (1, PRED_STATES, self.pred, self.nQ),
                                      (2, None, self.food, self.nF)):
            for i in range(n):
                vel = [show(state[F_VX, i]), show(state[F_VY, i]), show(state[F_VZ, i])] if names else ["", "", ""]
                rows.append(",".join([str(state[F_IDS, i]), "prey" if kind == 0 else "predator" if kind == 1 else "food",
                                      names[state[F_ST, i]] if names else "grown",
                                      show(state[F_PX, i]), show(state[F_PY, i]), show(state[F_PZ, i])]
                                     + vel + [show(state[F_EN, i])]))
        return "\n".join(rows) + "\n"


def simulate(ticks=swarm.TICKS, parallel=True):
    """Yield (tick, world) for ticks 0..ticks, as swarm.simulate does."""
    w = World()
    yield 0, w
    for _ in range(ticks):
        w.step(parallel=parallel)
        yield w.tick, w


def run_output(ticks=swarm.TICKS, parallel=True):
    """The full output file set: hashes.txt, summary.csv, snapshot_<t>.csv texts."""
    hashes, summary, snaps = [], [SUMMARY_HEADER], {}
    for t, w in simulate(ticks, parallel=parallel):
        hashes.append("%d %s" % (t, w.digest()))
        if t % 50 == 0:
            summary.append(",".join(map(str, w.summary_row())))
        if t in SNAPS:
            snaps[t] = w.snapshot_csv()
    files = {"hashes.txt": "\n".join(hashes) + "\n", "summary.csv": "\n".join(summary) + "\n"}
    files.update({"snapshot_%d.csv" % t: s for t, s in snaps.items()})
    return files


if __name__ == "__main__":
    import sys
    ticks = int(sys.argv[1]) if len(sys.argv) > 1 else swarm.TICKS
    files = run_output(ticks)
    import json
    golden = {}
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    gold = os.path.join(here, "golden")
    for name in ("hashes.txt", "summary.csv") + tuple("snapshot_%d.csv" % t for t in SNAPS if t <= ticks):
        with open(os.path.join(gold, name), "rb") as f:
            golden[name] = f.read()
    ok = True
    for name, text in files.items():
        got = text.encode()
        want = golden.get(name)
        same = want == got
        ok &= same
        print("%-18s %s" % (name, "match" if same else "DIFF"))
    sys.exit(0 if ok else 1)
