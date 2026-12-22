//! The MSL helper library behind `d64` kernel arithmetic (kernel-wide types
//! ruling 2026-10-28): the host's decimal meaning, bit for bit.
//!
//! A stored `d64` is an `i64` mantissa at scale 10^-8 (`long` in tensors,
//! params, locals and returns). An expression value is a [`faber_d128`] in
//! the host's own exact form (`runtime/rust/src/dec.rs`): a 128-bit two's
//! complement carrier, the scale it is at, and a sticky `bad` flag.
//!
//! * `+ -` align both sides to the larger scale (exact) and add;
//! * `*` multiplies the carriers and adds the scales;
//! * `/` scales the numerator to the larger operand scale and rounds the
//!   quotient half-even there;
//! * every result is normalized the way the host does: trailing decimal zeros
//!   are stripped while the scale is above 8, so the scale a later `/` sees
//!   is the value's own, not an expression-shape artifact;
//! * a carrier overflow, a power of ten past 10^38, a zero divisor or a
//!   negation of the minimum sets `bad`, which the store (or a comparison)
//!   turns into the device fault;
//! * the store rounds half-even to scale 8 and `bad`s a value outside `i64`;
//! * a comparison aligns to the larger scale and, as the host does, lets an
//!   operand too large to align decide by its sign.
//!
//! The carrier is two `ulong` words: MSL has no 128-bit integer, so the
//! 64x64 to 128 product is `mulhi` plus the low product, and the quotient is
//! Knuth algorithm D word-at-a-time over 32-bit limbs (one 64-bit divide per
//! quotient word; PERF: a 128-step bit-serial loop measured 750-1900x slower
//! than f32 on M5 Max, and rescaling one decimal digit per divide-by-10 made
//! a multiply with trailing zeros the worst case on the device).
//! Rescaling by a power of ten ([`faber_d128_norm`]) strips the whole
//! trailing-zero run at once: a reciprocal multiply reads the last decimal
//! digit without a divide, and a binary search over the run length finds the
//! largest 10^j that divides the magnitude exactly. Scale-16-or-lower
//! magnitudes that fit one word instead use modular-inverse divisibility
//! tests, stripping 8/4/2/1 digits without quotient/remainder division.

#[cfg(test)]
#[path = "d64_msl_test.rs"]
mod tests;

/// The helper definitions (see the module docs).
pub(crate) const D64_HELPERS: &str = r"#ifndef FABER_D64_HELPERS
#define FABER_D64_HELPERS
struct faber_d128 { ulong lo; ulong hi; uint scale; uint bad; };
static inline faber_d128 faber_d128_make(ulong lo, ulong hi, uint scale, uint bad) {
    faber_d128 r; r.lo = lo; r.hi = hi; r.scale = scale; r.bad = bad; return r;
}
static inline faber_d128 faber_d64_widen(long v) {
    return faber_d128_make((ulong)v, v < 0 ? 0xFFFFFFFFFFFFFFFFul : 0ul, 8u, 0u);
}
static inline bool faber_d128_is_neg(faber_d128 a) { return (a.hi >> 63) != 0ul; }
static inline bool faber_d128_is_zero(faber_d128 a) { return a.lo == 0ul && a.hi == 0ul; }
static inline faber_d128 faber_d128_neg_raw(faber_d128 a) {
    ulong lo = ~a.lo + 1ul;
    ulong hi = ~a.hi + (lo == 0ul ? 1ul : 0ul);
    return faber_d128_make(lo, hi, a.scale, a.bad);
}
static inline faber_d128 faber_d128_abs_raw(faber_d128 a) {
    return faber_d128_is_neg(a) ? faber_d128_neg_raw(a) : a;
}
static inline int faber_d128_ucmp(faber_d128 a, faber_d128 b) {
    if (a.hi != b.hi) { return a.hi < b.hi ? -1 : 1; }
    if (a.lo != b.lo) { return a.lo < b.lo ? -1 : 1; }
    return 0;
}
static inline int faber_d128_scmp(faber_d128 a, faber_d128 b) {
    bool na = faber_d128_is_neg(a);
    bool nb = faber_d128_is_neg(b);
    if (na != nb) { return na ? -1 : 1; }
    return faber_d128_ucmp(a, b);
}
static inline faber_d128 faber_d128_negate(faber_d128 a) {
    uint bad = a.bad | ((a.hi == 0x8000000000000000ul && a.lo == 0ul) ? 1u : 0u);
    faber_d128 r = faber_d128_neg_raw(a);
    r.bad = bad;
    return r;
}
static inline faber_d128 faber_d128_addr(faber_d128 a, faber_d128 b) {
    ulong lo = a.lo + b.lo;
    ulong carry = lo < a.lo ? 1ul : 0ul;
    ulong hi = a.hi + b.hi + carry;
    uint overflow = (((a.hi ^ hi) & (b.hi ^ hi)) >> 63) != 0ul ? 1u : 0u;
    return faber_d128_make(lo, hi, a.scale, a.bad | b.bad | overflow);
}
static inline faber_d128 faber_d128_subr(faber_d128 a, faber_d128 b) {
    ulong lo = a.lo - b.lo;
    ulong borrow = a.lo < b.lo ? 1ul : 0ul;
    ulong hi = a.hi - b.hi - borrow;
    uint overflow = (((a.hi ^ b.hi) & (a.hi ^ hi)) >> 63) != 0ul ? 1u : 0u;
    return faber_d128_make(lo, hi, a.scale, a.bad | b.bad | overflow);
}
static inline faber_d128 faber_d128_mul10(faber_d128 a) {
    bool n = faber_d128_is_neg(a);
    faber_d128 m = faber_d128_abs_raw(a);
    ulong lo = m.lo * 10ul;
    ulong carry = mulhi(m.lo, 10ul);
    ulong hi_low = m.hi * 10ul;
    uint overflow = mulhi(m.hi, 10ul) != 0ul ? 1u : 0u;
    ulong hi = hi_low + carry;
    if (hi < hi_low) { overflow = 1u; }
    if ((hi >> 63) != 0ul) {
        bool exact_min = n && hi == 0x8000000000000000ul && lo == 0ul;
        if (!exact_min) { overflow = 1u; }
    }
    faber_d128 r = faber_d128_make(lo, hi, a.scale, a.bad | overflow);
    return n ? faber_d128_neg_raw(r) : r;
}
static inline ulong faber_d128_pow10_u64(uint k) {
    switch (k) {
        case 0u: return 1ul;
        case 1u: return 10ul;
        case 2u: return 100ul;
        case 3u: return 1000ul;
        case 4u: return 10000ul;
        case 5u: return 100000ul;
        case 6u: return 1000000ul;
        case 7u: return 10000000ul;
        case 8u: return 100000000ul;
        case 9u: return 1000000000ul;
        case 10u: return 10000000000ul;
        case 11u: return 100000000000ul;
        case 12u: return 1000000000000ul;
        case 13u: return 10000000000000ul;
        case 14u: return 100000000000000ul;
        case 15u: return 1000000000000000ul;
        case 16u: return 10000000000000000ul;
        case 17u: return 100000000000000000ul;
        case 18u: return 1000000000000000000ul;
        case 19u: return 10000000000000000000ul;
        default: return 0ul;
    }
}
static inline faber_d128 faber_d128_mul_u64(faber_d128 a, ulong factor) {
    bool n = faber_d128_is_neg(a);
    faber_d128 m = faber_d128_abs_raw(a);
    ulong lo = m.lo * factor;
    ulong carry = mulhi(m.lo, factor);
    ulong hi_low = m.hi * factor;
    uint overflow = mulhi(m.hi, factor) != 0ul ? 1u : 0u;
    ulong hi = hi_low + carry;
    if (hi < hi_low) { overflow = 1u; }
    if ((hi >> 63) != 0ul) {
        bool exact_min = n && hi == 0x8000000000000000ul && lo == 0ul;
        if (!exact_min) { overflow = 1u; }
    }
    faber_d128 r = faber_d128_make(lo, hi, a.scale, a.bad | overflow);
    return n ? faber_d128_neg_raw(r) : r;
}
static inline faber_d128 faber_d128_mulk(faber_d128 a, uint k) {
    uint scale = a.scale + k;
    // A scale that leaves `uint` is bad; zero stays zero at any scale.
    if (scale < k) { a.bad = 1u; a.scale = scale; return a; }
    if (a.lo == 0ul && a.hi == 0ul) { a.scale = scale; return a; }
    if (k > 38u) { a.bad = 1u; a.scale = scale; return a; }
    if (k == 0u) { a.scale = scale; return a; }
    if (k == 1u) { a = faber_d128_mul10(a); a.scale = scale; return a; }
    // A scale alignment by 10^k is one 128-by-64 multiply for k <= 19,
    // rather than k separate multiply-by-10 operations. Larger powers fit in
    // two such chunks; overflow remains sticky across both exact low words.
    if (k <= 19u) {
        a = faber_d128_mul_u64(a, faber_d128_pow10_u64(k));
    } else {
        a = faber_d128_mul_u64(a, 10000000000000000000ul);
        a = faber_d128_mul_u64(a, faber_d128_pow10_u64(k - 19u));
    }
    a.scale = scale;
    return a;
}
static inline faber_d128 faber_d128_pow10(uint k) {
    switch (k) {
        case 0u: return faber_d128_make(1ul, 0ul, 0u, 0u);
        case 1u: return faber_d128_make(10ul, 0ul, 0u, 0u);
        case 2u: return faber_d128_make(100ul, 0ul, 0u, 0u);
        case 3u: return faber_d128_make(1000ul, 0ul, 0u, 0u);
        case 4u: return faber_d128_make(10000ul, 0ul, 0u, 0u);
        case 5u: return faber_d128_make(100000ul, 0ul, 0u, 0u);
        case 6u: return faber_d128_make(1000000ul, 0ul, 0u, 0u);
        case 7u: return faber_d128_make(10000000ul, 0ul, 0u, 0u);
        case 8u: return faber_d128_make(100000000ul, 0ul, 0u, 0u);
        case 9u: return faber_d128_make(1000000000ul, 0ul, 0u, 0u);
        default: break;
    }
    faber_d128 r = faber_d128_make(1ul, 0ul, 0u, 0u);
    if (k > 38u) { r.bad = 1u; return r; }
    for (uint i = 0u; i < k; ++i) { r = faber_d128_mul10(r); }
    return r;
}
static inline faber_d128 faber_d128_udivmod(faber_d128 n, faber_d128 d, thread faber_d128& rem) {
    // Unsigned 128/128 quotient and remainder, Knuth algorithm D word-at-a-time
    // over 32-bit limbs (PERF: one 64-bit divide per quotient word instead of
    // 128 shift-subtract steps; exact, so every result is bit-identical to the
    // bit-serial form it replaces and to the host's i128 division).
    if (d.lo == 0ul && d.hi == 0ul) {
        rem = faber_d128_make(0ul, 0ul, 0u, 0u);
        return faber_d128_make(0ul, 0ul, 0u, 0u);
    }
    if (faber_d128_ucmp(n, d) < 0) {
        rem = n;
        return faber_d128_make(0ul, 0ul, 0u, 0u);
    }
    uint u[5];
    u[0] = (uint)n.lo; u[1] = (uint)(n.lo >> 32); u[2] = (uint)n.hi; u[3] = (uint)(n.hi >> 32); u[4] = 0u;
    uint v[4];
    v[0] = (uint)d.lo; v[1] = (uint)(d.lo >> 32); v[2] = (uint)d.hi; v[3] = (uint)(d.hi >> 32);
    uint q[4] = { 0u, 0u, 0u, 0u };
    int vn = v[3] != 0u ? 4 : (v[2] != 0u ? 3 : (v[1] != 0u ? 2 : 1));
    if (vn == 1) {
        // EDGE: a divisor below 2^32 divides word-at-a-time from the top.
        ulong r = 0ul;
        for (int i = 3; i >= 0; --i) {
            ulong cur = (r << 32) | (ulong)u[i];
            q[i] = (uint)(cur / (ulong)v[0]);
            r = cur % (ulong)v[0];
        }
        rem = faber_d128_make(r, 0ul, 0u, 0u);
        return faber_d128_make(((ulong)q[1] << 32) | (ulong)q[0], ((ulong)q[3] << 32) | (ulong)q[2], 0u, 0u);
    }
    // Normalize so the divisor's top limb has its high bit set (Knuth D1).
    int s = 0;
    uint t = v[vn - 1];
    if (t < (1u << 16)) { s += 16; t <<= 16; }
    if (t < (1u << 24)) { s += 8; t <<= 8; }
    if (t < (1u << 28)) { s += 4; t <<= 4; }
    if (t < (1u << 30)) { s += 2; t <<= 2; }
    if (t < (1u << 31)) { s += 1; }
    if (s > 0) {
        for (int i = vn - 1; i > 0; --i) { v[i] = (v[i] << s) | (v[i - 1] >> (32 - s)); }
        v[0] = v[0] << s;
        u[4] = u[3] >> (32 - s);
        for (int i = 3; i > 0; --i) { u[i] = (u[i] << s) | (u[i - 1] >> (32 - s)); }
        u[0] = u[0] << s;
    }
    for (int j = 4 - vn; j >= 0; --j) {
        // The quotient-word estimate and its at-most-two-step correction (D3).
        ulong num = ((ulong)u[j + vn] << 32) | (ulong)u[j + vn - 1];
        ulong qhat = num / (ulong)v[vn - 1];
        ulong rhat = num % (ulong)v[vn - 1];
        for (;;) {
            if (qhat < 4294967296ul && qhat * (ulong)v[vn - 2] <= ((rhat << 32) | (ulong)u[j + vn - 2])) { break; }
            qhat -= 1ul;
            rhat += (ulong)v[vn - 1];
            if (rhat >= 4294967296ul) { break; }
        }
        // Multiply-subtract the divisor window (D4), borrow tracked explicitly.
        ulong carry = 0ul;
        uint borrow = 0u;
        for (int i = 0; i < vn; ++i) {
            ulong p = qhat * (ulong)v[i] + carry;
            carry = p >> 32;
            ulong minuend = (ulong)u[i + j];
            ulong subtr = (ulong)(uint)p + (ulong)borrow;
            if (minuend < subtr) {
                u[i + j] = (uint)(minuend + (4294967296ul - subtr));
                borrow = 1u;
            } else {
                u[i + j] = (uint)(minuend - subtr);
                borrow = 0u;
            }
        }
        {
            ulong minuend = (ulong)u[j + vn];
            ulong subtr = carry + (ulong)borrow;
            if (minuend < subtr) {
                u[j + vn] = (uint)(minuend + (4294967296ul - subtr));
                borrow = 1u;
            } else {
                u[j + vn] = (uint)(minuend - subtr);
                borrow = 0u;
            }
        }
        if (borrow != 0u) {
            // EDGE: the estimate overshot by one (D6): add the divisor back.
            qhat -= 1ul;
            ulong c2 = 0ul;
            for (int i = 0; i < vn; ++i) {
                ulong t2 = (ulong)u[i + j] + (ulong)v[i] + c2;
                u[i + j] = (uint)t2;
                c2 = t2 >> 32;
            }
            u[j + vn] = (uint)((ulong)u[j + vn] + c2);
        }
        q[j] = (uint)qhat;
    }
    uint rr[4] = { 0u, 0u, 0u, 0u };
    if (s > 0) {
        for (int i = 0; i < vn; ++i) {
            rr[i] = (u[i] >> s) | (i + 1 < vn ? (u[i + 1] << (32 - s)) : 0u);
        }
    } else {
        for (int i = 0; i < vn; ++i) { rr[i] = u[i]; }
    }
    rem = faber_d128_make(((ulong)rr[1] << 32) | (ulong)rr[0], ((ulong)rr[3] << 32) | (ulong)rr[2], 0u, 0u);
    return faber_d128_make(((ulong)q[1] << 32) | (ulong)q[0], ((ulong)q[3] << 32) | (ulong)q[2], 0u, 0u);
}
// PERF: constant powers through 10^9 fit in one word and divide a 128-bit
// magnitude as four base-2^32 digits. Each partial dividend fits ulong. A
// floor(2^64/d) reciprocal gives the quotient digit at most one low; one exact
// remainder correction replaces each ulong divide/remainder with mulhi.
static inline faber_d128 faber_d128_udiv_small(faber_d128 n, ulong d, ulong reciprocal, thread faber_d128& rem) {
    uint words[4] = { (uint)n.lo, (uint)(n.lo >> 32), (uint)n.hi, (uint)(n.hi >> 32) };
    uint quotient[4] = { 0u, 0u, 0u, 0u };
    ulong r = 0ul;
    for (int i = 3; i >= 0; --i) {
        ulong cur = (r << 32) | (ulong)words[i];
        ulong q = mulhi(cur, reciprocal);
        ulong next_r = cur - q * d;
        if (next_r >= d) { q += 1ul; next_r -= d; }
        quotient[i] = (uint)q;
        r = next_r;
    }
    rem = faber_d128_make(r, 0ul, 0u, 0u);
    return faber_d128_make(((ulong)quotient[1] << 32) | (ulong)quotient[0], ((ulong)quotient[3] << 32) | (ulong)quotient[2], 0u, 0u);
}
static inline faber_d128 faber_d128_udiv_pow10(faber_d128 n, uint k, thread faber_d128& rem) {
    if (k == 0u) { rem = faber_d128_make(0ul, 0ul, 0u, 0u); return n; }
    switch (k) {
        case 1u: return faber_d128_udiv_small(n, 10ul, 1844674407370955161ul, rem);
        case 2u: return faber_d128_udiv_small(n, 100ul, 184467440737095516ul, rem);
        case 3u: return faber_d128_udiv_small(n, 1000ul, 18446744073709551ul, rem);
        case 4u: return faber_d128_udiv_small(n, 10000ul, 1844674407370955ul, rem);
        case 5u: return faber_d128_udiv_small(n, 100000ul, 184467440737095ul, rem);
        case 6u: return faber_d128_udiv_small(n, 1000000ul, 18446744073709ul, rem);
        case 7u: return faber_d128_udiv_small(n, 10000000ul, 1844674407370ul, rem);
        case 8u: return faber_d128_udiv_small(n, 100000000ul, 184467440737ul, rem);
        case 9u: return faber_d128_udiv_small(n, 1000000000ul, 18446744073ul, rem);
        default: return faber_d128_udivmod(n, faber_d128_pow10(k), rem);
    }
}
// PERF: the last decimal digit of a magnitude without a divide: the classic
// ceil(2^67/10) reciprocal is exact for every ulong, and 2^64 ≡ 6 (mod 10).
static inline uint faber_d128_mod10(faber_d128 m) {
    ulong ql = mulhi(m.lo, 0xCCCCCCCCCCCCCCCDul) >> 3;
    ulong rl = m.lo - ql * 10ul;
    ulong qh = mulhi(m.hi, 0xCCCCCCCCCCCCCCCDul) >> 3;
    ulong rh = m.hi - qh * 10ul;
    uint t = (uint)(rh * 6ul + rl);
    if (t >= 40u) { t -= 40u; }
    if (t >= 20u) { t -= 20u; }
    if (t >= 10u) { t -= 10u; }
    return t;
}
// PERF: for a one-word magnitude, exact division by 10^k is a shift followed
// by multiplication by the inverse of 5^k modulo 2^64. If the candidate is
// <= floor((2^64 - 1) / 5^k), its product with 5^k cannot wrap, so congruence
// proves equality. Rejecting nonzero low k bits also proves divisibility by
// 2^k. Unlike reciprocal quotient/remainder, this needs no mulhi or correction.
static inline void faber_d64_unscale_if_exact(thread faber_d128& m, uint k, ulong inverse, ulong limit) {
    if (m.scale < 8u + k || (m.lo & ((1ul << k) - 1ul)) != 0ul) { return; }
    ulong q = (m.lo >> k) * inverse;
    if (q > limit) { return; }
    m.lo = q;
    m.scale -= k;
}
static inline faber_d128 faber_d128_norm64(faber_d128 m) {
    // EDGE: the caller guarantees hi == 0 and 8 < scale <= 16. Greedily
    // stripping 8/4/2/1 digits finds every possible run without crossing 8.
    faber_d64_unscale_if_exact(m, 8u, 0xC767074B22E90E21ul, 47223664828696ul);
    faber_d64_unscale_if_exact(m, 4u, 0xD288CE703AFB7E91ul, 29514790517935282ul);
    faber_d64_unscale_if_exact(m, 2u, 0x8F5C28F5C28F5C29ul, 737869762948382064ul);
    faber_d64_unscale_if_exact(m, 1u, 0xCCCCCCCCCCCCCCCDul, 3689348814741910323ul);
    return m;
}
static inline faber_d128 faber_d128_norm(faber_d128 a) {
    if (a.scale <= 8u) { return a; }
    if (a.lo == 0ul && a.hi == 0ul) { return faber_d128_make(0ul, 0ul, 8u, a.bad); }
    bool n = faber_d128_is_neg(a);
    faber_d128 m = faber_d128_abs_raw(a);
    // PERF: stored-value products commonly fit ulong at scale 16. Keep them
    // out of the multiword quotient/remainder search, including nonmultiples.
    if (m.hi == 0ul && m.scale <= 16u) {
        faber_d128 q = faber_d128_norm64(m);
        return n ? faber_d128_neg_raw(q) : q;
    }
    // PERF: WHY the reciprocal first: the common value has no trailing decimal
    // zero at all, and `faber_d128_mod10` above costs two multiplies, not a
    // device divide. 2^64 ≡ 6 (mod 10) folds the two words' digits together.
    if (faber_d128_mod10(m) != 0u) { return a; }
    // PERF: strip the whole run at once. Divisibility by 10^j is monotone in
    // j, so a binary search over [1, min(scale - 8, 38)] finds the largest j in a
    // handful of word-at-a-time divisions (EDGE: 10^39 exceeds the carrier, so
    // a nonzero magnitude has at most 38 trailing decimal zeros).
    uint hi = m.scale - 8u;
    if (hi > 38u) { hi = 38u; }
    uint lo = 1u;
    while (lo < hi) {
        uint mid = lo + (hi - lo + 1u) / 2u;
        faber_d128 r;
        faber_d128_udiv_pow10(m, mid, r);
        if (r.lo == 0ul && r.hi == 0ul) { lo = mid; } else { hi = mid - 1u; }
    }
    faber_d128 r;
    faber_d128 q = faber_d128_udiv_pow10(m, lo, r);
    q.scale = m.scale - lo;
    q.bad = m.bad;
    return n ? faber_d128_neg_raw(q) : q;
}
static inline faber_d128 faber_d128_align(faber_d128 a, uint scale) {
    return faber_d128_mulk(a, scale - a.scale);
}
static inline faber_d128 faber_d128_add(faber_d128 a, faber_d128 b) {
    uint s = max(a.scale, b.scale);
    return faber_d128_norm(faber_d128_addr(faber_d128_align(a, s), faber_d128_align(b, s)));
}
static inline faber_d128 faber_d128_sub(faber_d128 a, faber_d128 b) {
    uint s = max(a.scale, b.scale);
    return faber_d128_norm(faber_d128_subr(faber_d128_align(a, s), faber_d128_align(b, s)));
}
static inline faber_d128 faber_d128_mul(faber_d128 a, faber_d128 b) {
    bool n = faber_d128_is_neg(a) != faber_d128_is_neg(b);
    faber_d128 x = faber_d128_abs_raw(a);
    faber_d128 y = faber_d128_abs_raw(b);
    uint overflow = (x.hi != 0ul && y.hi != 0ul) ? 1u : 0u;
    ulong lo = x.lo * y.lo;
    ulong hi = mulhi(x.lo, y.lo);
    ulong c1 = x.hi * y.lo;
    if (mulhi(x.hi, y.lo) != 0ul) { overflow = 1u; }
    ulong c2 = x.lo * y.hi;
    if (mulhi(x.lo, y.hi) != 0ul) { overflow = 1u; }
    ulong h1 = hi + c1;
    if (h1 < hi) { overflow = 1u; }
    ulong h2 = h1 + c2;
    if (h2 < h1) { overflow = 1u; }
    if ((h2 >> 63) != 0ul) {
        bool exact_min = n && overflow == 0u && h2 == 0x8000000000000000ul && lo == 0ul;
        if (!exact_min) { overflow = 1u; }
    }
    uint scale = a.scale + b.scale;
    if (scale < a.scale) { overflow = 1u; }
    faber_d128 r = faber_d128_make(lo, h2, scale, a.bad | b.bad | overflow);
    return faber_d128_norm(n ? faber_d128_neg_raw(r) : r);
}
static inline faber_d128 faber_d128_rhe_round(faber_d128 num, faber_d128 den, faber_d128 ud, faber_d128 q, faber_d128 r, uint scale, uint bad) {
    bool n = faber_d128_is_neg(num) != faber_d128_is_neg(den);
    if (!faber_d128_is_zero(r)) {
        ulong rest_lo = ud.lo - r.lo;
        ulong rest_hi = ud.hi - r.hi - (ud.lo < r.lo ? 1ul : 0ul);
        faber_d128 rest = faber_d128_make(rest_lo, rest_hi, 0u, 0u);
        int c = faber_d128_ucmp(r, rest);
        if (c > 0 || (c == 0 && (q.lo & 1ul) != 0ul)) {
            ulong lo = q.lo + 1ul;
            q.hi += (lo == 0ul ? 1ul : 0ul);
            q.lo = lo;
        }
    }
    if ((q.hi >> 63) != 0ul) {
        bool exact_min = n && q.hi == 0x8000000000000000ul && q.lo == 0ul;
        if (!exact_min) { bad = 1u; }
    }
    q.scale = scale;
    q.bad = bad;
    return n ? faber_d128_neg_raw(q) : q;
}
static inline faber_d128 faber_d128_rhe(faber_d128 num, faber_d128 den, uint scale) {
    uint bad = num.bad | den.bad;
    if (faber_d128_is_zero(den)) { return faber_d128_make(0ul, 0ul, scale, 1u); }
    faber_d128 un = faber_d128_abs_raw(num);
    faber_d128 ud = faber_d128_abs_raw(den);
    faber_d128 r = faber_d128_make(0ul, 0ul, 0u, 0u);
    faber_d128 q = faber_d128_udivmod(un, ud, r);
    return faber_d128_rhe_round(num, den, ud, q, r, scale, bad);
}
static inline faber_d128 faber_d128_rhe_pow10(faber_d128 num, uint k, uint scale) {
    faber_d128 den = faber_d128_pow10(k);
    if (den.bad != 0u) { return faber_d128_make(0ul, 0ul, scale, num.bad | 1u); }
    faber_d128 un = faber_d128_abs_raw(num);
    faber_d128 r = faber_d128_make(0ul, 0ul, 0u, 0u);
    faber_d128 q = faber_d128_udiv_pow10(un, k, r);
    return faber_d128_rhe_round(num, den, den, q, r, scale, num.bad);
}
static inline faber_d128 faber_d128_div(faber_d128 a, faber_d128 b) {
    uint scale = max(a.scale, b.scale);
    if (faber_d128_is_zero(b)) { return faber_d128_make(0ul, 0ul, scale, 1u); }
    // A lift that leaves `uint` saturates, and `mulk` flags it.
    uint widened = scale + b.scale;
    faber_d128 num = faber_d128_mulk(a, widened < scale ? 0xFFFFFFFFu : widened - a.scale);
    return faber_d128_norm(faber_d128_rhe(num, b, scale));
}
static inline int faber_d128_cmp(faber_d128 a, faber_d128 b, thread uint& bad) {
    bad |= a.bad | b.bad;
    a.bad = 0u;
    b.bad = 0u;
    uint scale = max(a.scale, b.scale);
    faber_d128 x = faber_d128_mulk(a, scale - a.scale);
    faber_d128 y = faber_d128_mulk(b, scale - b.scale);
    if (x.bad != 0u) { return faber_d128_is_neg(a) ? -1 : 1; }
    if (y.bad != 0u) { return faber_d128_is_neg(b) ? 1 : -1; }
    return faber_d128_scmp(x, y);
}
static inline long faber_d64_store(faber_d128 a, thread uint& bad) {
    faber_d128 v = a;
    uint failed = a.bad;
    if (a.scale > 8u) {
        uint k = a.scale - 8u;
        // Past 10^38 the value is below half a unit of scale 8: zero.
        if (k > 38u) { v = faber_d128_make(0ul, 0ul, 8u, a.bad); } else { v = faber_d128_rhe_pow10(a, k, 8u); }
    } else if (a.scale < 8u) {
        v = faber_d128_mulk(a, 8u - a.scale);
    }
    ulong sign = (v.lo >> 63) != 0ul ? 0xFFFFFFFFFFFFFFFFul : 0ul;
    if (v.hi != sign) { failed = 1u; }
    bad |= failed | v.bad;
    return (long)v.lo;
}
static inline faber_d128 faber_d64_from_long(long v) {
    return faber_d128_mulk(faber_d128_make((ulong)v, v < 0 ? 0xFFFFFFFFFFFFFFFFul : 0ul, 0u, 0u), 8u);
}
static inline faber_d128 faber_d64_from_ulong(ulong v) {
    return faber_d128_mulk(faber_d128_make(v, 0ul, 0u, 0u), 8u);
}
// Decimal longhand square root of value * 10^scale. The radicand may
// exceed 128 bits even when the rounded root fits the signed carrier.
static inline faber_d128 faber_d128_sqrt(faber_d128 a) {
    faber_d128 bad = faber_d128_make(0ul, 0ul, a.scale, 1u);
    if (a.bad != 0u || faber_d128_is_neg(a)) { return bad; }
    if (faber_d128_is_zero(a)) { return a; }
    if (a.scale >= 77u) { return bad; }
    uint n[116] = {};
    faber_d128 v = a;
    faber_d128 ten = faber_d128_make(10ul, 0ul, 0u, 0u);
    uint len = a.scale;
    while (!faber_d128_is_zero(v)) {
        faber_d128 rem = faber_d128_make(0ul, 0ul, 0u, 0u);
        v = faber_d128_udivmod(v, ten, rem);
        n[len++] = (uint)rem.lo;
    }
    if (len > 77u) { return bad; }
    uint root[41] = {};
    uint rem[41] = {};
    // Each step brings down two digits and chooses d with
    // (20 * root + d) * d <= remainder.
    for (int pair = (int)((len + 1u) / 2u) - 1; pair >= 0; --pair) {
        for (int i = 40; i >= 2; --i) { rem[i] = rem[i - 2]; }
        rem[0] = n[2 * pair]; rem[1] = n[2 * pair + 1];
        uint chosen = 0u;
        uint trial[41] = {};
        for (uint d = 9u; d > 0u; --d) {
            uint carry = d * d;
            for (uint i = 0u; i < 41u; ++i) {
                uint x = root[i] * (20u * d) + carry;
                trial[i] = x % 10u; carry = x / 10u;
            }
            int cmp = 0;
            for (int i = 40; i >= 0; --i) {
                if (trial[i] != rem[i]) { cmp = trial[i] < rem[i] ? -1 : 1; break; }
            }
            if (cmp <= 0) { chosen = d; break; }
        }
        if (chosen != 0u) {
            int borrow = 0;
            for (uint i = 0u; i < 41u; ++i) {
                int x = (int)rem[i] - (int)trial[i] - borrow;
                borrow = x < 0 ? 1 : 0;
                rem[i] = (uint)(x + borrow * 10);
            }
        }
        for (int i = 40; i >= 1; --i) { root[i] = root[i - 1]; }
        root[0] = chosen;
    }
    // sqrt(N) rounds up iff N - root^2 > root; a half tie is impossible.
    int cmp = 0;
    for (int i = 40; i >= 0; --i) {
        if (rem[i] != root[i]) { cmp = rem[i] < root[i] ? -1 : 1; break; }
    }
    if (cmp > 0) {
        uint carry = 1u;
        for (uint i = 0u; i < 41u && carry != 0u; ++i) {
            uint x = root[i] + carry; root[i] = x % 10u; carry = x / 10u;
        }
    }
    faber_d128 result = faber_d128_make(0ul, 0ul, a.scale, 0u);
    for (int i = 40; i >= 0; --i) {
        result = faber_d128_mul10(result);
        if (result.bad != 0u) { return bad; }
        result = faber_d128_addr(result, faber_d128_make((ulong)root[i], 0ul, a.scale, 0u));
        if (result.bad != 0u) { return bad; }
    }
    return result;
}
static inline faber_d128 faber_d128_to_int(faber_d128 a, uint mode) {
    // The authored rounding modes of `d64 ↦ integer`: 0 trunc, 1 floor,
    // 2 ceil, 3 half-even. The result is the rounded scale-0 carrier with
    // its inputs' `bad` preserved; the target width range-checks at the
    // call site, and an out-of-range or bad value takes the recovery or
    // the fault there.
    if (a.scale == 0u) { return a; }
    if (a.scale > 38u) {
        // Below half a unit: zero, and a directed mode moves a nonzero value
        // one step away from it.
        bool negative = faber_d128_is_neg(a);
        if (mode == 1u && negative) { return faber_d128_make(0xFFFFFFFFFFFFFFFFul, 0xFFFFFFFFFFFFFFFFul, 0u, a.bad); }
        if (mode == 2u && !negative && !faber_d128_is_zero(a)) { return faber_d128_make(1ul, 0ul, 0u, a.bad); }
        return faber_d128_make(0ul, 0ul, 0u, a.bad);
    }
    if (mode == 3u) { return faber_d128_rhe_pow10(a, a.scale, 0u); }
    faber_d128 den = faber_d128_pow10(a.scale);
    if (den.bad != 0u) { return faber_d128_make(0ul, 0ul, 0u, 1u); }
    faber_d128 un = faber_d128_abs_raw(a);
    faber_d128 r = faber_d128_make(0ul, 0ul, 0u, 0u);
    faber_d128 q = faber_d128_udivmod(un, den, r);
    q.scale = 0u;
    q.bad = a.bad;
    bool neg = faber_d128_is_neg(a);
    bool rem = !faber_d128_is_zero(r);
    if (neg) {
        q = faber_d128_neg_raw(q);
        if (rem && mode == 1u) { q = faber_d128_subr(q, faber_d128_make(1ul, 0ul, 0u, 0u)); }
    } else if (rem && mode == 2u) {
        q = faber_d128_addr(q, faber_d128_make(1ul, 0ul, 0u, 0u));
    }
    return q;
}
#endif
";
