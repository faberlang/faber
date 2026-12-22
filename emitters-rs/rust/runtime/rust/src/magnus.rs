//! Exact signed integer arithmetic using owned, arbitrary-precision magnitudes.
//!
//! This module owns limb arithmetic, ordering, parsing, formatting, and numeric/byte conversions.
//! Inputs and outputs are self-contained `Magnus` values, not HIR/MIR nodes or arena IDs. Compiler
//! type selection and runtime carrier/trap policy live elsewhere: `radix-mir-interpreter/src/inf.rs`
//! adapts these values and errors to interpreter results and applies its own resource ceilings.
//!
//! Values use a sign and little-endian base-2^32 limbs. Constructors and arithmetic boundaries
//! remove high zero limbs and clear the sign of zero; the unique zero is an empty magnitude.
//! This makes derived equality and hashing agree with numeric ordering. Internal split slices and
//! division scratch buffers can be padded, but public values always restore the canonical form.
//!
//! Addition, subtraction, multiplication, and nonnegative powers are exact; floor division returns
//! a remainder with the divisor's sign. Bitwise methods use infinite two's-complement semantics,
//! and right shift floors rather than truncating toward zero. Explicit narrowing can fail or
//! discard bits, and floating conversion rounds or overflows as documented on those methods.
//!
//! Domain, parse, and detected size failures return `MagnusError`; no diagnostics, I/O, processes,
//! or shared state are involved. Unbounded operations can allocate arbitrarily large results.
//! Bounded operations reject obvious oversize results before computing and may check again after
//! computation: they do not bound temporary memory or recover allocation failures. Capacity
//! overflow may panic; allocation failure follows the allocator's policy, not `MagnusError`.
//! `potentia_within` also has small-result fast paths that bypass its ceiling, documented below.
//!
//! Small products use schoolbook multiplication; balanced large products use Karatsuba. Division
//! uses single-limb division, Knuth Algorithm D, or recursive block division according to divisor
//! size. Decimal parsing/rendering split large inputs recursively using cached powers of ten;
//! binary, octal, and hexadecimal rendering extract bits directly. Algorithm thresholds and local
//! preconditions are recorded beside the private helpers rather than imposed on callers.

use std::cmp::Ordering;
use std::fmt;

// A u64 holds one full limb product plus a destination limb and carry without overflow.
const LIMB_BITS: usize = 32;
const BASE: u64 = 1 << 32;

/// Minimum shorter-operand length for Karatsuba when the longer operand is at most twice as long.
/// Smaller or more lopsided operands use schoolbook multiplication to avoid recursive split,
/// temporary-sum, and recombination overhead.
const KARATSUBA_THRESHOLD: usize = 32;

/// Divisor limb count below which `divmod_mag` runs Knuth Algorithm D directly; at or above it
/// the recursive divide-and-conquer path (Burnikel-Ziegler shape) takes over, so a 2n-by-n
/// division costs about `M(n) · log n` instead of O(n²). Above `KARATSUBA_THRESHOLD`, so the
/// recursive path's own products are sub-quadratic.
const DIVMOD_THRESHOLD: usize = 40;

/// Maximum decimal digit count handled directly by chunked multiply-add parsing. Larger inputs
/// build a power-of-ten table and recurse; short inputs avoid that setup and its allocations.
const DECIMAL_PARSE_DC_THRESHOLD: usize = 512;

/// Maximum magnitude limb count handled directly by the nine-digit decimal peel. Larger values
/// build a power-of-ten table for recursive division. Roughly the parse threshold's decimal
/// magnitude: 54 limbs is a little over 500 digits.
const DECIMAL_RENDER_DC_THRESHOLD: usize = 54;

/// Recoverable domain, conversion, or detected size failure from a [`Magnus`] operation.
///
/// Callers decide how these map to diagnostics or runtime traps. Allocation failure and capacity
/// panics are not represented by this enum. `Display` provides a short English description.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MagnusError {
    /// Floor division or remainder with a zero divisor.
    DivisionByZero,
    /// A power was requested with a negative exponent, which has no general integer result.
    NegativeExponent,
    /// A signed shift count was negative; counts are not masked or interpreted as opposite shifts.
    NegativeShift,
    /// `from_f64` of NaN or `±∞`.
    NotFinite,
    /// Text is empty, is only a sign, or contains a character that is not a digit of the radix.
    Malformed,
    /// A bounded operation detected a magnitude bit length above the supplied inclusive ceiling.
    /// This can be detected before allocation or only after computing the result.
    CeilingExceeded,
    /// A nonzero left-shift size failed the addressability checks, or its count exceeded `u64`;
    /// also used for a power with `|base| >= 2` whose exponent exceeds `u64`. This is not an
    /// allocation-failure report or a universal proof that the mathematical value is unaddressable.
    Unrepresentable,
}

impl fmt::Display for MagnusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            MagnusError::DivisionByZero => "division by zero",
            MagnusError::NegativeExponent => "negative exponent",
            MagnusError::NegativeShift => "negative shift count",
            MagnusError::NotFinite => "NaN or infinity has no integer value",
            MagnusError::Malformed => "malformed integer text",
            MagnusError::CeilingExceeded => "integer size ceiling exceeded",
            MagnusError::Unrepresentable => "integer size is not representable",
        };
        f.write_str(text)
    }
}

impl std::error::Error for MagnusError {}

/// Supported bases for [`Magnus::parse_radix`] and [`Magnus::to_string_radix`].
///
/// Radix selection does not add or recognize prefixes; the sign is handled separately. Rendering
/// uses lowercase hexadecimal digits, while parsing accepts either ASCII letter case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Radix {
    /// Base two, with digits `0` and `1`.
    Bin,
    /// Base eight, with digits `0` through `7`.
    Oct,
    /// Base ten, also used by `FromStr` and `Display` for `Magnus`.
    Dec,
    /// Base sixteen, with digits `0` through `9` and `a` through `f` when rendered.
    Hex,
}

impl Radix {
    /// Return the numeric base; the enum prevents unsupported radices reaching digit parsing.
    fn base(self) -> u32 {
        match self {
            Radix::Bin => 2,
            Radix::Oct => 8,
            Radix::Dec => 10,
            Radix::Hex => 16,
        }
    }
}

/// Owned, canonically normalized arbitrary-precision signed integer.
///
/// `Default` is zero. Equality, ordering, and hashing compare numeric values; the sign/magnitude
/// representation is private and contains no negative zero. Cloning copies the magnitude.
/// `From` for supported integer types is exact; `FromStr` parses decimal text, `Display` emits
/// decimal digits with formatter padding, and `Debug` wraps the displayed value in `Magnus(...)`.
///
/// Owned and borrowed `Add`, `Sub`, and `Mul` combinations return exact, unbounded results;
/// negation preserves canonical zero. Division, shifts, and bitwise operations use named methods,
/// not division/shift/bitwise operator traits. Resource-limited callers must select the bounded
/// methods or check results explicitly; constructing a value does not apply a runtime ceiling.
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct Magnus {
    // True only for a strictly negative value; an empty magnitude always clears this flag.
    neg: bool,
    // Least-significant limb first; the last limb is nonzero unless the vector is empty.
    mag: Vec<u32>,
}

// ---------------------------------------------------------------------------------------------
// Limb helpers use little-endian magnitudes. Split slices and scratch buffers can retain high
// zero limbs; helpers requiring trimmed input say so, and public values pass through from_parts.
// ---------------------------------------------------------------------------------------------

/// Extract the low base-2^32 limb; higher bits are deliberately discarded.
#[allow(clippy::cast_possible_truncation)] // WHY: the mask makes the truncation exact.
fn lo(x: u64) -> u32 {
    (x & 0xFFFF_FFFF) as u32
}

/// Extract the high base-2^32 limb from a product or sum accumulator.
fn hi(x: u64) -> u32 {
    lo(x >> 32)
}

/// Remove high zero limbs, converting every zero magnitude to the empty vector.
fn trim(v: &mut Vec<u32>) {
    while v.last() == Some(&0) {
        v.pop();
    }
}

/// Compare trimmed unsigned magnitudes; length is significant only under that precondition.
fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
    a.len().cmp(&b.len()).then_with(|| {
        a.iter()
            .rev()
            .zip(b.iter().rev())
            .map(|(x, y)| x.cmp(y))
            .find(|ord| ord.is_ne())
            .unwrap_or(Ordering::Equal)
    })
}

/// Add two 64-bit limb pairs with an incoming carry.
#[inline]
fn add_limb_pair(a0: u32, a1: u32, b0: u32, b1: u32, carry: bool) -> (u32, u32, bool) {
    let av = u64::from(a0) | (u64::from(a1) << 32);
    let bv = u64::from(b0) | (u64::from(b1) << 32);
    let (sum, next_carry) = av.carrying_add(bv, carry);
    (lo(sum), hi(sum), next_carry)
}

/// Subtract two 64-bit limb pairs with an incoming borrow.
#[inline]
fn sub_limb_pair(a0: u32, a1: u32, b0: u32, b1: u32, borrow: bool) -> (u32, u32, bool) {
    let av = u64::from(a0) | (u64::from(a1) << 32);
    let bv = u64::from(b0) | (u64::from(b1) << 32);
    let (diff, next_borrow) = av.borrowing_sub(bv, borrow);
    (lo(diff), hi(diff), next_borrow)
}

/// Add magnitudes with a carry, processing 512-bit (`8 × u64`) blocks so hardware carry flags
/// stay live across consecutive additions instead of being reloaded on every limb. Padded inputs
/// can retain high zeroes in the output; callers using scratch/split inputs must trim before
/// relying on length-based comparison.
fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    if short.is_empty() {
        return long.to_vec();
    }
    let mut out = Vec::with_capacity(long.len() + 1);
    out.resize(long.len(), 0);
    let mut carry = false;
    let (a_blocks, a_tail) = long[..short.len()].as_chunks::<16>();
    let (b_blocks, b_tail) = short.as_chunks::<16>();
    let (out_blocks, out_tail) = out[..short.len()].as_chunks_mut::<16>();
    for ((ab, bb), ob) in a_blocks.iter().zip(b_blocks).zip(out_blocks) {
        let (r0, r1, c) = add_limb_pair(ab[0], ab[1], bb[0], bb[1], carry);
        let (r2, r3, c) = add_limb_pair(ab[2], ab[3], bb[2], bb[3], c);
        let (r4, r5, c) = add_limb_pair(ab[4], ab[5], bb[4], bb[5], c);
        let (r6, r7, c) = add_limb_pair(ab[6], ab[7], bb[6], bb[7], c);
        let (r8, r9, c) = add_limb_pair(ab[8], ab[9], bb[8], bb[9], c);
        let (r10, r11, c) = add_limb_pair(ab[10], ab[11], bb[10], bb[11], c);
        let (r12, r13, c) = add_limb_pair(ab[12], ab[13], bb[12], bb[13], c);
        let (r14, r15, c) = add_limb_pair(ab[14], ab[15], bb[14], bb[15], c);
        *ob = [
            r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
        ];
        carry = c;
    }
    let (a_pairs, a_rem) = a_tail.as_chunks::<2>();
    let (b_pairs, b_rem) = b_tail.as_chunks::<2>();
    let (out_pairs, out_rem) = out_tail.as_chunks_mut::<2>();
    for ((ac, bc), oc) in a_pairs.iter().zip(b_pairs).zip(out_pairs) {
        let (r0, r1, c) = add_limb_pair(ac[0], ac[1], bc[0], bc[1], carry);
        oc[0] = r0;
        oc[1] = r1;
        carry = c;
    }
    if let (Some(&x), Some(&y), Some(dest)) = (a_rem.first(), b_rem.first(), out_rem.first_mut()) {
        let (sum, next_carry) = x.carrying_add(y, carry);
        *dest = sum;
        carry = next_carry;
    }
    let tail_start = short.len();
    if carry {
        let mut idx = tail_start;
        while idx < long.len() {
            let (sum, overflow) = long[idx].overflowing_add(1);
            out[idx] = sum;
            idx += 1;
            if !overflow {
                carry = false;
                if idx < long.len() {
                    out[idx..].copy_from_slice(&long[idx..]);
                }
                break;
            }
        }
        if carry {
            out.push(1);
        }
    } else if tail_start < long.len() {
        out[tail_start..].copy_from_slice(&long[tail_start..]);
    }
    out
}

/// Return trimmed `a - b`; the caller establishes `a >= b` so no final borrow remains.
fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    if b.is_empty() {
        let mut out = a.to_vec();
        trim(&mut out);
        return out;
    }
    let mut out = vec![0_u32; a.len()];
    let mut borrow = false;
    let (a_blocks, a_tail) = a[..b.len()].as_chunks::<16>();
    let (b_blocks, b_tail) = b.as_chunks::<16>();
    let (out_blocks, out_tail) = out[..b.len()].as_chunks_mut::<16>();
    for ((ab, bb), ob) in a_blocks.iter().zip(b_blocks).zip(out_blocks) {
        let (r0, r1, br) = sub_limb_pair(ab[0], ab[1], bb[0], bb[1], borrow);
        let (r2, r3, br) = sub_limb_pair(ab[2], ab[3], bb[2], bb[3], br);
        let (r4, r5, br) = sub_limb_pair(ab[4], ab[5], bb[4], bb[5], br);
        let (r6, r7, br) = sub_limb_pair(ab[6], ab[7], bb[6], bb[7], br);
        let (r8, r9, br) = sub_limb_pair(ab[8], ab[9], bb[8], bb[9], br);
        let (r10, r11, br) = sub_limb_pair(ab[10], ab[11], bb[10], bb[11], br);
        let (r12, r13, br) = sub_limb_pair(ab[12], ab[13], bb[12], bb[13], br);
        let (r14, r15, br) = sub_limb_pair(ab[14], ab[15], bb[14], bb[15], br);
        *ob = [
            r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15,
        ];
        borrow = br;
    }
    let (a_pairs, a_rem) = a_tail.as_chunks::<2>();
    let (b_pairs, b_rem) = b_tail.as_chunks::<2>();
    let (out_pairs, out_rem) = out_tail.as_chunks_mut::<2>();
    for ((ac, bc), oc) in a_pairs.iter().zip(b_pairs).zip(out_pairs) {
        let (r0, r1, br) = sub_limb_pair(ac[0], ac[1], bc[0], bc[1], borrow);
        oc[0] = r0;
        oc[1] = r1;
        borrow = br;
    }
    if let (Some(&x), Some(&y), Some(dest)) = (a_rem.first(), b_rem.first(), out_rem.first_mut()) {
        let (diff, next_borrow) = x.borrowing_sub(y, borrow);
        *dest = diff;
        borrow = next_borrow;
    }
    let tail_start = b.len();
    if borrow {
        let mut idx = tail_start;
        while idx < a.len() {
            let (diff, underflow) = a[idx].overflowing_sub(1);
            out[idx] = diff;
            idx += 1;
            if !underflow {
                if idx < a.len() {
                    out[idx..].copy_from_slice(&a[idx..]);
                }
                break;
            }
        }
    } else if tail_start < a.len() {
        out[tail_start..].copy_from_slice(&a[tail_start..]);
    }
    trim(&mut out);
    out
}

/// Schoolbook O(n·m) product used as `mul_mag`'s base and lopsided case.
fn mul_mag_small(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    if short.is_empty() {
        return Vec::new();
    }
    if short.len() == 1 {
        let factor = u64::from(short[0]);
        if factor == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(long.len() + 1);
        let mut carry = 0_u64;
        out.extend(long.iter().map(|&limb| {
            let cur = u64::from(limb) * factor + carry;
            carry = cur >> 32;
            lo(cur)
        }));
        if carry != 0 {
            out.push(lo(carry));
        }
        trim(&mut out);
        return out;
    }
    let mut out = vec![0_u32; long.len() + short.len()];
    for (i, &y) in short.iter().enumerate() {
        if y == 0 {
            continue;
        }
        let factor = u64::from(y);
        let mut carry = 0_u64;
        for (dest, &x) in out[i..i + long.len()].iter_mut().zip(long) {
            let cur = u64::from(*dest) + u64::from(x) * factor + carry;
            *dest = lo(cur);
            carry = cur >> 32;
        }
        out[i + long.len()] = lo(carry);
    }
    trim(&mut out);
    out
}

/// Exact product of two magnitudes. Karatsuba for balanced operands of at least
/// `KARATSUBA_THRESHOLD` limbs; schoolbook otherwise (and for lopsided operands, where the
/// extra half-size products would cost more than they save).
fn mul_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    if b.is_empty() {
        return Vec::new();
    }
    if b.len() < KARATSUBA_THRESHOLD || a.len() > 2 * b.len() {
        return mul_mag_small(a, b);
    }
    let split = a.len() / 2;
    let (a_lo, a_hi) = a.split_at(split);
    let (b_lo, b_hi) = b.split_at(split);
    let z0 = mul_mag(a_lo, b_lo);
    let z2 = mul_mag(a_hi, b_hi);
    let a_sum = add_mag(a_lo, a_hi);
    let b_sum = add_mag(b_lo, b_hi);
    // z1 = (a_lo + a_hi)(b_lo + b_hi) - z0 - z2 >= 0; the two subtractions are exact.
    let z1 = sub_mag(&sub_mag(&mul_mag(&a_sum, &b_sum), &z0), &z2);
    let mut out = z0;
    add_shifted(&mut out, &z1, split);
    add_shifted(&mut out, &z2, 2 * split);
    trim(&mut out);
    out
}

/// `acc += addend * BASE^shift`, extending `acc` when the shifted sum needs more limbs.
fn add_shifted(acc: &mut Vec<u32>, addend: &[u32], shift: usize) {
    if addend.is_empty() {
        return;
    }
    let end = shift + addend.len();
    if acc.len() < end {
        acc.resize(end, 0);
    }
    let mut carry = 0_u64;
    for (dest, &limb) in acc[shift..end].iter_mut().zip(addend) {
        let cur = u64::from(*dest) + u64::from(limb) + carry;
        *dest = lo(cur);
        carry = cur >> 32;
    }
    if carry != 0 {
        for dest in &mut acc[end..] {
            let cur = u64::from(*dest) + carry;
            *dest = lo(cur);
            carry = cur >> 32;
            if carry == 0 {
                return;
            }
        }
        if carry != 0 {
            acc.push(lo(carry));
        }
    }
}

/// The pre-Karatsuba schoolbook `mul_mag`, frozen verbatim as the equality oracle for the
/// Karatsuba path (and compiled only for tests).
#[cfg(test)]
fn mul_mag_schoolbook(a: &[u32], b: &[u32]) -> Vec<u32> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0_u32; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0_u64;
        for (j, &y) in b.iter().enumerate() {
            let cur = u64::from(out[i + j]) + u64::from(x) * u64::from(y) + carry;
            out[i + j] = lo(cur);
            carry = hi(cur).into();
        }
        out[i + b.len()] = lo(carry);
    }
    trim(&mut out);
    out
}

/// `v = v * m + a` in place.
fn mul_small_add(v: &mut Vec<u32>, m: u32, a: u32) {
    let mut carry = u64::from(a);
    for limb in v.iter_mut() {
        let cur = u64::from(*limb) * u64::from(m) + carry;
        *limb = lo(cur);
        carry = cur >> 32;
    }
    if carry != 0 {
        v.push(lo(carry));
    }
}

/// Divide in place by a non-zero small divisor; returns the remainder.
fn divmod_small_in_place(v: &mut Vec<u32>, d: u32) -> u32 {
    let mut rem = 0_u64;
    for limb in v.iter_mut().rev() {
        let cur = (rem << 32) | u64::from(*limb);
        *limb = lo(cur / u64::from(d));
        rem = cur % u64::from(d);
    }
    trim(v);
    lo(rem)
}

/// Knuth TAOCP 4.3.1 Algorithm D. Requires `v.len() >= 2`, `u.len() >= v.len()`, top limb of
/// `v` non-zero. Returns `(quotient, remainder)`, trimmed.
#[allow(clippy::many_single_char_names)] // WHY: Knuth's u, v, q, n, m, s, j notation.
fn divmod_knuth(u: &[u32], v: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let n = v.len();
    let m = u.len() - n;
    let s = v[n - 1].leading_zeros();
    // D1: normalize so the divisor's top bit is set.
    let vn = shl_small(v, s, false);
    let mut un = shl_small(u, s, true);
    let v_top = u64::from(vn[n - 1]);
    let v_second = u64::from(vn[n - 2]);
    let mut q = vec![0_u32; m + 1];
    for j in (0..=m).rev() {
        // D3: estimate the quotient digit from the top two limbs, then correct it with the
        // third (at most two decrements).
        let num = (u64::from(un[j + n]) << 32) | u64::from(un[j + n - 1]);
        let mut qhat = num / v_top;
        let mut rhat = num % v_top;
        while qhat >= BASE || qhat * v_second > ((rhat << 32) | u64::from(un[j + n - 2])) {
            qhat -= 1;
            rhat += v_top;
            if rhat >= BASE {
                break;
            }
        }
        // D4: multiply and subtract qhat * v from the current window of un.
        let mut mul_carry = 0_u64;
        let mut borrow = 0_u64;
        for i in 0..n {
            let p = qhat * u64::from(vn[i]) + mul_carry;
            mul_carry = p >> 32;
            let sub = (p & 0xFFFF_FFFF) + borrow;
            let cur = u64::from(un[i + j]);
            if cur >= sub {
                un[i + j] = lo(cur - sub);
                borrow = 0;
            } else {
                un[i + j] = lo(cur + BASE - sub);
                borrow = 1;
            }
        }
        let sub = mul_carry + borrow;
        let cur = u64::from(un[j + n]);
        let went_negative = cur < sub;
        un[j + n] = if went_negative {
            lo(cur + BASE - sub)
        } else {
            lo(cur - sub)
        };
        // D5/D6: qhat was one too large (probability ~2/BASE): add the divisor back.
        if went_negative {
            qhat -= 1;
            let mut carry = 0_u64;
            for i in 0..n {
                let t = u64::from(un[i + j]) + u64::from(vn[i]) + carry;
                un[i + j] = lo(t);
                carry = t >> 32;
            }
            un[j + n] = lo(u64::from(un[j + n]) + carry);
        }
        q[j] = lo(qhat);
    }
    // D8: denormalize the remainder.
    un.truncate(n);
    let mut r = shr_small(&un, s);
    trim(&mut q);
    trim(&mut r);
    (q, r)
}

/// Divide-and-conquer magnitude division for divisors at or above `DIVMOD_THRESHOLD` limbs
/// (Burnikel-Ziegler shape: base-2^32 block division with recursive 2n-by-n quotient steps).
/// Any dividend length; `v` is non-zero. Returns trimmed `(quotient, remainder)`.
fn divmod_dc(u: &[u32], v: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let shift = v[v.len() - 1].leading_zeros();
    let vn = shl_small(v, shift, false);
    let mut un = shl_small(u, shift, true);
    let n = vn.len();
    let blocks = un.len().div_ceil(n);
    un.resize(blocks * n, 0);
    let mut quot = vec![0_u32; blocks * n];
    let mut rest: Vec<u32> = Vec::new();
    for block in (0..blocks).rev() {
        // A = rest * BASE^n + the next base-BASE^n block of the normalized dividend.
        let mut dividend: Vec<u32> = un[block * n..(block + 1) * n].to_vec();
        dividend.extend_from_slice(&rest);
        trim(&mut dividend);
        let (q_block, r_block) = divmod_dc_2n1n(&dividend, &vn);
        quot[block * n..block * n + q_block.len()].copy_from_slice(&q_block);
        rest = r_block;
    }
    let mut remainder = shr_small(&rest, shift);
    trim(&mut quot);
    trim(&mut remainder);
    (quot, remainder)
}

/// `a / v` with `v.len() = n`, `a.len() <= 2n`, `a < v * BASE^n` and `v` normalized (top bit
/// set), so the quotient fits in `n` limbs. The top three half-blocks give the high quotient
/// half; the remainder plus the low half gives the low half.
fn divmod_dc_2n1n(a: &[u32], v: &[u32]) -> (Vec<u32>, Vec<u32>) {
    if cmp_mag(a, v) == Ordering::Less {
        return (Vec::new(), a.to_vec());
    }
    let n = v.len();
    if n <= DIVMOD_THRESHOLD {
        return divmod_knuth(a, v);
    }
    if n % 2 == 1 {
        // An odd divisor length cannot be halved exactly; multiply both operands by BASE and
        // undo it on the remainder (the scaled remainder always ends in a zero limb).
        let mut scaled_a = vec![0_u32];
        scaled_a.extend_from_slice(a);
        let mut scaled_v = vec![0_u32];
        scaled_v.extend_from_slice(v);
        let (quot, scaled_r) = divmod_dc_2n1n(&scaled_a, &scaled_v);
        let remainder = if scaled_r.is_empty() {
            scaled_r
        } else {
            scaled_r[1..].to_vec()
        };
        return (quot, remainder);
    }
    let half = n / 2;
    let a_top = if a.len() > half { &a[half..] } else { &[] };
    let a_low = if a.len() >= half { &a[..half] } else { a };
    let (q_high, r_high) = divmod_dc_3n2n(a_top, v, half);
    // rest = r_high * BASE^half + a_low, which is below v * BASE^half.
    let mut rest = vec![0_u32; half];
    rest.extend_from_slice(&r_high);
    let mut rest = add_mag(&rest, a_low);
    trim(&mut rest);
    let (q_low, remainder) = divmod_dc_3n2n(&rest, v, half);
    let mut quot = vec![0_u32; half];
    quot.extend_from_slice(&q_high);
    let mut quot = add_mag(&quot, &q_low);
    trim(&mut quot);
    (quot, remainder)
}

/// `a / v` with `v.len() = 2n`, `a.len() <= 3n`, `a < v * BASE^n` and `v` normalized, so the
/// quotient is below `BASE^n`. Dividing the top `2n` limbs by the top half of `v` estimates the
/// quotient within two; the low half of `v` corrects the remainder in place.
fn divmod_dc_3n2n(a: &[u32], v: &[u32], n: usize) -> (Vec<u32>, Vec<u32>) {
    if cmp_mag(a, v) == Ordering::Less {
        return (Vec::new(), a.to_vec());
    }
    if n <= DIVMOD_THRESHOLD {
        return divmod_knuth(a, v);
    }
    let a_top = if a.len() > n { &a[n..] } else { &[] };
    let a_low = if a.len() >= n { &a[..n] } else { a };
    let (mut quot, r_high) = divmod_dc_2n1n(a_top, &v[n..]);
    let mut remainder = vec![0_u32; n];
    remainder.extend_from_slice(&r_high);
    let mut remainder = add_mag(&remainder, a_low);
    trim(&mut remainder);
    // A = quot * v + remainder - quot * v_low; subtract the low-half product, borrowing whole
    // divisors.
    let correction = mul_mag(&quot, &v[..n]);
    while cmp_mag(&remainder, &correction) == Ordering::Less {
        remainder = add_mag(&remainder, v);
        quot = sub_mag(&quot, &[1]);
    }
    remainder = sub_mag(&remainder, &correction);
    while cmp_mag(&remainder, v) != Ordering::Less {
        remainder = sub_mag(&remainder, v);
        quot = add_mag(&quot, &[1]);
    }
    (quot, remainder)
}

/// Shift by `bits < 32`, retaining input width unless `grow` appends a carry limb (even zero).
/// Without growth the caller must know the top carry is zero or intentionally discard it.
fn shl_small(a: &[u32], bits: u32, grow: bool) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + 1);
    if bits == 0 {
        out.extend_from_slice(a);
        if grow {
            out.push(0);
        }
        return out;
    }
    let mut carry = 0_u32;
    for &limb in a {
        out.push((limb << bits) | carry);
        carry = limb >> (32 - bits);
    }
    if grow {
        out.push(carry);
    }
    out
}

/// Shift right by `bits < 32`, retaining input limb count; the caller trims high zeroes.
fn shr_small(a: &[u32], bits: u32) -> Vec<u32> {
    if bits == 0 {
        return a.to_vec();
    }
    let mut out = vec![0_u32; a.len()];
    for i in 0..a.len() {
        let next = a.get(i + 1).copied().unwrap_or(0);
        out[i] = (a[i] >> bits) | (next << (32 - bits));
    }
    out
}

/// Divide trimmed magnitudes, requiring nonempty `v`; return trimmed quotient and remainder.
/// The remainder is less than `v`. Single-limb division avoids Algorithm D's two-limb precondition.
fn divmod_mag(u: &[u32], v: &[u32]) -> (Vec<u32>, Vec<u32>) {
    if cmp_mag(u, v) == Ordering::Less {
        return (Vec::new(), u.to_vec());
    }
    if v.len() == 1 {
        let mut q = u.to_vec();
        let r = divmod_small_in_place(&mut q, v[0]);
        let mut rem = vec![r];
        trim(&mut rem);
        return (q, rem);
    }
    if v.len() < DIVMOD_THRESHOLD {
        return divmod_knuth(u, v);
    }
    divmod_dc(u, v)
}

/// Return trimmed `a * 2^n`; addressability and any resource ceiling are the caller's checks.
fn shl_mag(a: &[u32], n: usize) -> Vec<u32> {
    if a.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0_u32; n / LIMB_BITS];
    #[allow(clippy::cast_possible_truncation)] // WHY: `n % 32 < 32`.
    let bits = (n % LIMB_BITS) as u32;
    out.extend(shl_small(a, bits, true));
    trim(&mut out);
    out
}

/// Return trimmed unsigned `floor(a / 2^n)`; counts beyond the magnitude return empty zero.
fn shr_mag(a: &[u32], n: usize) -> Vec<u32> {
    let limbs = n / LIMB_BITS;
    if limbs >= a.len() {
        return Vec::new();
    }
    #[allow(clippy::cast_possible_truncation)] // WHY: `n % 32 < 32`.
    let bits = (n % LIMB_BITS) as u32;
    let mut out = shr_small(&a[limbs..], bits);
    trim(&mut out);
    out
}

/// Count significant bits of a trimmed magnitude in O(1), with empty input reporting zero.
fn bit_len_mag(a: &[u32]) -> u64 {
    match a.last() {
        None => 0,
        Some(top) => {
            let full = (a.len() - 1) as u64 * 32;
            full + u64::from(32 - top.leading_zeros())
        }
    }
}

/// Inspect a zero-based magnitude bit; missing high limbs are zero rather than an error.
fn get_bit(a: &[u32], index: usize) -> bool {
    a.get(index / LIMB_BITS)
        .is_some_and(|limb| (limb >> (index % LIMB_BITS)) & 1 == 1)
}

/// Number of trailing zero bits of a non-zero magnitude.
fn trailing_zeros_mag(a: &[u32]) -> u64 {
    let mut zeros = 0_u64;
    for &limb in a {
        if limb == 0 {
            zeros += 32;
        } else {
            return zeros + u64::from(limb.trailing_zeros());
        }
    }
    zeros
}

/// Shift a trimmed nonzero magnitude right by `bits <= bit_len`, returning a trimmed magnitude.
fn shr_mag_bits(a: &[u32], bits: u64) -> Vec<u32> {
    let limbs = usize::try_from(bits / 32).unwrap_or(usize::MAX);
    if limbs >= a.len() {
        return Vec::new();
    }
    #[allow(clippy::cast_possible_truncation)] // WHY: `bits % 32 < 32`.
    let low = (bits % 32) as u32;
    let mut out = shr_small(&a[limbs..], low);
    trim(&mut out);
    out
}

/// Negate within a fixed limb width modulo BASE^len, retaining all sign-extension limbs.
fn negate_twos(v: &mut [u32]) {
    let mut carry = true;
    for limb in v.iter_mut() {
        let (value, overflow) = (!*limb).overflowing_add(u32::from(carry));
        *limb = value;
        carry = overflow;
    }
}

/// Convert a native unsigned value into at most four trimmed little-endian limbs.
fn u128_limbs(x: u128) -> Vec<u32> {
    let mut v: Vec<u32> = x
        .to_le_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| u32::from_le_bytes(*bytes))
        .collect();
    trim(&mut v);
    v
}

/// Chunked text-to-limbs parse shared by every radix: consumes as many digits per small
/// multiply as fit a `u32` multiplier. O(n²) in the digit count. This stays the production path
/// for radix 2/8/16 and short decimal, and is the equality oracle for the recursive split.
fn parse_digits_chunked(digits: &[u8], base: u32) -> Result<Vec<u32>, MagnusError> {
    // Digits consumed per limb multiply: the largest k with base^k <= u32::MAX.
    let mut per_chunk = 1_usize;
    let mut chunk_mult = u64::from(base);
    while u32::try_from(chunk_mult * u64::from(base)).is_ok() {
        chunk_mult *= u64::from(base);
        per_chunk += 1;
    }
    let mut mag: Vec<u32> = Vec::new();
    for chunk in digits.chunks(per_chunk) {
        let mut value = 0_u32;
        let mut mult = 1_u32;
        for &byte in chunk {
            let digit = char::from(byte)
                .to_digit(base)
                .ok_or(MagnusError::Malformed)?;
            value = value * base + digit;
            mult *= base;
        }
        mul_small_add(&mut mag, mult, value);
    }
    Ok(mag)
}

/// Parse a sign-stripped decimal digit string by recursive divide and conquer: the value equals
/// `high · 10^low_len + low` with the low half sized to a precomputed power of ten, so the work
/// follows M(n) log n instead of the chunked path's O(n²).
fn parse_decimal_dc(digits: &[u8]) -> Result<Vec<u32>, MagnusError> {
    // Reject non-digits up front so the error matches the chunked path exactly.
    if digits.iter().any(|byte| !byte.is_ascii_digit()) {
        return Err(MagnusError::Malformed);
    }
    // pows[i] = 10^(9·2^i), extended past the top-level split exponent so every recursive
    // split finds its power (a sub-slice's exponent never exceeds the whole input's).
    let mut pows: Vec<Vec<u32>> = vec![vec![1_000_000_000]];
    let mut i = 0_usize;
    while 9 * (1_usize << i) < digits.len() {
        pows.push(mul_mag(&pows[i], &pows[i]));
        i += 1;
    }
    Ok(parse_decimal_split(digits, &pows))
}

/// Recursive half of `parse_decimal_dc`; `digits` are validated decimal ASCII and `pows`
/// contains every power needed by the recursive splits.
fn parse_decimal_split(digits: &[u8], pows: &[Vec<u32>]) -> Vec<u32> {
    if digits.len() <= DECIMAL_PARSE_DC_THRESHOLD {
        // The all-decimal scan passed, so the chunked parse cannot fail.
        return parse_digits_chunked(digits, 10).unwrap_or_default();
    }
    // Largest k with 9·2^k below the length; `pows` always reaches that index.
    let mut k = 0_usize;
    while 9 * (1_usize << (k + 1)) < digits.len() {
        k += 1;
    }
    let low_len = 9 * (1_usize << k);
    let (high, low) = digits.split_at(digits.len() - low_len);
    // Both halves are non-empty; leading zeros in `low` are harmless.
    let mut out = add_mag(
        &mul_mag(&parse_decimal_split(high, pows), &pows[k]),
        &parse_decimal_split(low, pows),
    );
    trim(&mut out);
    out
}

// ---------------------------------------------------------------------------------------------
// construction
// ---------------------------------------------------------------------------------------------

impl Magnus {
    /// Canonicalize a sign/magnitude pair at the public-value boundary, including negative zero.
    fn from_parts(neg: bool, mut mag: Vec<u32>) -> Self {
        trim(&mut mag);
        let neg = neg && !mag.is_empty();
        Magnus { neg, mag }
    }

    /// Zero. O(1).
    #[must_use]
    pub fn zero() -> Self {
        Magnus::default()
    }

    /// One. O(1).
    #[must_use]
    pub fn one() -> Self {
        Magnus::from(1_u64)
    }

    /// Build from an exact `i64`. O(1).
    #[must_use]
    pub fn from_i64(value: i64) -> Self {
        Magnus::from_parts(value < 0, u128_limbs(u128::from(value.unsigned_abs())))
    }

    /// Build from an exact `u64`. O(1).
    #[must_use]
    pub fn from_u64(value: u64) -> Self {
        Magnus::from_parts(false, u128_limbs(u128::from(value)))
    }

    /// Build from an exact `i128`. O(1).
    #[must_use]
    pub fn from_i128(value: i128) -> Self {
        Magnus::from_parts(value < 0, u128_limbs(value.unsigned_abs()))
    }

    /// Build from an exact `u128`. O(1).
    #[must_use]
    pub fn from_u128(value: u128) -> Self {
        Magnus::from_parts(false, u128_limbs(value))
    }

    /// Truncate toward zero (`-2.9` gives `-2`, `-0.5` gives `0`). NaN and `±∞` fail with
    /// [`MagnusError::NotFinite`]. Signed zero and finite magnitudes below one become canonical
    /// integer zero. O(size of the result).
    ///
    /// # Errors
    /// [`MagnusError::NotFinite`] for NaN and infinities.
    pub fn from_f64(value: f64) -> Result<Self, MagnusError> {
        if !value.is_finite() {
            return Err(MagnusError::NotFinite);
        }
        let bits = value.to_bits();
        let negative = bits >> 63 == 1;
        let exponent_field = (bits >> 52) & 0x7FF;
        if exponent_field == 0 {
            return Ok(Magnus::zero()); // zero and subnormals truncate to 0
        }
        let mantissa = (bits & ((1_u64 << 52) - 1)) | (1_u64 << 52);
        let shift = i64::try_from(exponent_field).unwrap_or(0) - 1023 - 52;
        let base = Magnus::from_u64(mantissa);
        let magnitude = if shift >= 0 {
            // `shift <= 971`, so the shift is always representable.
            base.shl(u64::try_from(shift).unwrap_or(0))
                .unwrap_or_default()
        } else {
            base.shr(shift.unsigned_abs())
        };
        Ok(if negative { -magnitude } else { magnitude })
    }

    /// Parse an optional ASCII `+`/`-` followed by one or more ASCII digits of `radix`.
    ///
    /// No whitespace, prefixes, or separators are accepted. Hexadecimal letters may use either
    /// case; leading zeroes are accepted and signed zero is normalized to zero. Input length has
    /// no configured ceiling. Large decimal inputs use recursive splitting; other radices and
    /// short decimal inputs use chunked multiply-add parsing.
    ///
    /// # Errors
    /// Returns [`MagnusError::Malformed`] for empty text, a bare sign, or any byte that is not
    /// an ASCII digit in the selected base. No partially parsed value is returned.
    pub fn parse_radix(text: &str, radix: Radix) -> Result<Self, MagnusError> {
        let (neg, digits) = match text.as_bytes().first() {
            Some(b'-') => (true, &text.as_bytes()[1..]),
            Some(b'+') => (false, &text.as_bytes()[1..]),
            _ => (false, text.as_bytes()),
        };
        if digits.is_empty() {
            return Err(MagnusError::Malformed);
        }
        let mag = if radix == Radix::Dec && digits.len() > DECIMAL_PARSE_DC_THRESHOLD {
            parse_decimal_dc(digits)?
        } else {
            parse_digits_chunked(digits, radix.base())?
        };
        Ok(Magnus::from_parts(neg, mag))
    }

    /// Parse decimal text; see [`Magnus::parse_radix`].
    ///
    /// # Errors
    /// [`MagnusError::Malformed`].
    pub fn parse_decimal(text: &str) -> Result<Self, MagnusError> {
        Magnus::parse_radix(text, Radix::Dec)
    }

    /// Render canonical digits in `radix`, with lowercase letters and `-` only for negatives.
    ///
    /// Zero is `"0"`; no prefix, leading `+`, redundant zeroes, separators, or whitespace are
    /// emitted. Parsing the output with the same radix recovers the value, not the original
    /// spelling of parsed input. Large decimal values use recursive division; small decimal
    /// values peel nine-digit chunks. Binary, octal, and hexadecimal rendering is linear in bits.
    #[must_use]
    pub fn to_string_radix(&self, radix: Radix) -> String {
        let digits = self.digits_radix(radix);
        if self.neg {
            format!("-{digits}")
        } else {
            digits
        }
    }

    /// Render only the nonnegative magnitude, leaving sign handling to Display or the wrapper.
    fn digits_radix(&self, radix: Radix) -> String {
        if self.mag.is_empty() {
            return "0".to_owned();
        }
        if radix == Radix::Dec {
            return render_decimal(&self.mag);
        }
        let bits_per_digit = match radix {
            Radix::Bin => 1,
            Radix::Oct => 3,
            _ => 4,
        };
        let total_bits = usize::try_from(bit_len_mag(&self.mag)).unwrap_or(0);
        let digit_count = total_bits.div_ceil(bits_per_digit);
        let mut out = String::with_capacity(digit_count);
        for d in (0..digit_count).rev() {
            let mut value = 0_u32;
            for b in (0..bits_per_digit).rev() {
                value = (value << 1) | u32::from(get_bit(&self.mag, d * bits_per_digit + b));
            }
            out.push(char::from_digit(value, 16).unwrap_or('0'));
        }
        out
    }
}

/// Nine-decimal-digit peel: O(n²) in the limb count. It stays the base case at or below
/// `DECIMAL_RENDER_DC_THRESHOLD` limbs and is the equality oracle for the recursive split
/// (`decimal_render_matches_peel_oracle`).
fn render_decimal_peel(mag: &[u32]) -> String {
    if mag.is_empty() {
        return "0".to_owned();
    }
    let mut rest = mag.to_vec();
    let mut chunks: Vec<u32> = Vec::new();
    while !rest.is_empty() {
        chunks.push(divmod_small_in_place(&mut rest, 1_000_000_000));
    }
    let mut out = String::new();
    for (i, chunk) in chunks.iter().rev().enumerate() {
        let digits = chunk.to_string();
        if i > 0 {
            out.push_str(&"0".repeat(9 - digits.len()));
        }
        out.push_str(&digits);
    }
    out
}

/// Decimal render: the nine-digit peel at or below `DECIMAL_RENDER_DC_THRESHOLD` limbs, otherwise a
/// recursive split at the largest `10^(9·2^k)` below the value. Each split divides with
/// `divmod_mag` and zero-pads the low half to the split width, so the cost follows M(n) log n
/// instead of the peel's O(n²).
fn render_decimal(mag: &[u32]) -> String {
    if mag.len() <= DECIMAL_RENDER_DC_THRESHOLD {
        return render_decimal_peel(mag);
    }
    // pows[i] = 10^(9·2^i), squared until the top power exceeds `mag`; every recursive split
    // finds its power in this table because a sub-value stays below the power that split it.
    let mut pows: Vec<Vec<u32>> = vec![vec![1_000_000_000]];
    while pows
        .last()
        .is_some_and(|top| cmp_mag(top, mag) != Ordering::Greater)
    {
        let last = &pows[pows.len() - 1];
        let next = mul_mag(last, last);
        pows.push(next);
    }
    render_decimal_split(mag, &pows)
}

/// Recursive half of `render_decimal`; `pows` is the power table built for the top value,
/// truncated to the powers at or below the current split.
fn render_decimal_split(mag: &[u32], pows: &[Vec<u32>]) -> String {
    if mag.len() <= DECIMAL_RENDER_DC_THRESHOLD {
        return render_decimal_peel(mag);
    }
    // Largest `pows[k]` at or below `mag`. `render_decimal` only stops squaring after a power
    // exceeds the value, and every value this large is above `pows[0] = 10^9`, so `k` exists.
    let mut k = pows.len() - 1;
    while cmp_mag(&pows[k], mag) == Ordering::Greater {
        k -= 1;
    }
    let (high, low) = divmod_mag(mag, &pows[k]);
    let low_len = 9_usize << k;
    let mut out = render_decimal_split(&high, &pows[..k]);
    let low_text = render_decimal_split(&low, &pows[..k]);
    if low_text.len() < low_len {
        out.push_str(&"0".repeat(low_len - low_text.len()));
    }
    out.push_str(&low_text);
    out
}

impl From<i64> for Magnus {
    fn from(value: i64) -> Self {
        Magnus::from_i64(value)
    }
}
impl From<u64> for Magnus {
    fn from(value: u64) -> Self {
        Magnus::from_u64(value)
    }
}
impl From<i128> for Magnus {
    fn from(value: i128) -> Self {
        Magnus::from_i128(value)
    }
}
impl From<u128> for Magnus {
    fn from(value: u128) -> Self {
        Magnus::from_u128(value)
    }
}
impl From<i32> for Magnus {
    fn from(value: i32) -> Self {
        Magnus::from_i64(i64::from(value))
    }
}
impl From<u32> for Magnus {
    fn from(value: u32) -> Self {
        Magnus::from_u64(u64::from(value))
    }
}

impl std::str::FromStr for Magnus {
    type Err = MagnusError;
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Magnus::parse_decimal(text)
    }
}

impl fmt::Display for Magnus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad_integral(!self.neg, "", &self.digits_radix(Radix::Dec))
    }
}

impl fmt::Debug for Magnus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Magnus({self})")
    }
}

// ---------------------------------------------------------------------------------------------
// inspection and narrowing
// ---------------------------------------------------------------------------------------------

impl Magnus {
    /// True for zero. O(1).
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.mag.is_empty()
    }

    /// True for values below zero. O(1).
    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.neg
    }

    /// True when the magnitude's low bit is set, including for negative odd values. O(1).
    #[must_use]
    pub fn is_odd(&self) -> bool {
        self.mag.first().is_some_and(|limb| limb & 1 == 1)
    }

    /// Return `-1` for negatives, `0` for zero, and `1` for positives. O(1).
    #[must_use]
    pub fn signum(&self) -> i8 {
        if self.mag.is_empty() {
            0
        } else if self.neg {
            -1
        } else {
            1
        }
    }

    /// Bits in the magnitude: `0` for zero, `k + 1` for `2^k`; `-2^k` also reports `k + 1`.
    /// O(1).
    #[must_use]
    pub fn bit_len(&self) -> u64 {
        bit_len_mag(&self.mag)
    }

    /// Test whether magnitude bit length is strictly above `ceiling_bits`; equality is allowed.
    ///
    /// O(1). Zero fits a zero-bit ceiling. This only inspects an already-computed value, so it
    /// can support a result check after addition/subtraction but cannot prevent their allocation.
    #[must_use]
    pub fn exceeds_ceiling(&self, ceiling_bits: u64) -> bool {
        self.bit_len() > ceiling_bits
    }

    /// Absolute value. O(n).
    #[must_use]
    pub fn abs(&self) -> Self {
        Magnus {
            neg: false,
            mag: self.mag.clone(),
        }
    }

    /// Read up to four magnitude limbs, ignoring sign; `None` means more than 128 bits.
    fn mag_u128(&self) -> Option<u128> {
        if self.mag.len() > 4 {
            return None;
        }
        Some(
            self.mag
                .iter()
                .rev()
                .fold(0_u128, |acc, &limb| (acc << 32) | u128::from(limb)),
        )
    }

    /// Return the exact `u128`, or `None` for negatives or magnitudes above `u128::MAX`. O(1).
    #[must_use]
    pub fn to_u128(&self) -> Option<u128> {
        if self.neg { None } else { self.mag_u128() }
    }

    /// Exact `i128`, or `None` when out of range. O(1).
    #[must_use]
    pub fn to_i128(&self) -> Option<i128> {
        let magnitude = self.mag_u128()?;
        if self.neg {
            if magnitude <= 1_u128 << 127 {
                Some(0_i128.wrapping_sub_unsigned(magnitude))
            } else {
                None
            }
        } else {
            i128::try_from(magnitude).ok()
        }
    }

    /// Exact `u64`, or `None` when out of range. O(1).
    #[must_use]
    pub fn to_u64(&self) -> Option<u64> {
        self.to_u128().and_then(|v| u64::try_from(v).ok())
    }

    /// Exact `i64`, or `None` when out of range. O(1).
    #[must_use]
    pub fn to_i64(&self) -> Option<i64> {
        self.to_i128().and_then(|v| i64::try_from(v).ok())
    }

    /// Return `self mod 2^128`, the low bits of the infinite two's-complement representation.
    ///
    /// Unlike exact narrowing this deliberately discards high bits and represents negatives
    /// modulo `2^128`. Callers can mask further for narrower wrapping conversions. O(1).
    #[must_use]
    pub fn low_u128_wrapping(&self) -> u128 {
        let mut low = 0_u128;
        for &limb in self.mag.iter().take(4).rev() {
            low = (low << 32) | u128::from(limb);
        }
        if self.neg { low.wrapping_neg() } else { low }
    }

    /// Round to nearest `f64`, ties to even, returning signed infinity on overflow rather than
    /// an error. Magnitudes at least `2^1024 - 2^970` round to infinity. Zero becomes positive
    /// zero; integer values never produce NaN. O(n) in the magnitude limb count.
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        let len = self.bit_len();
        let magnitude = if len <= 64 {
            // `u64 as f64` rounds to nearest, ties to even.
            #[allow(clippy::cast_precision_loss)]
            let value = self
                .mag_u128()
                .map_or(0.0, |m| u64::try_from(m).unwrap_or(0) as f64);
            value
        } else if len > 1024 {
            f64::INFINITY
        } else {
            let drop = usize::try_from(len - 64).unwrap_or(0);
            let top_limbs = shr_mag(&self.mag, drop);
            let mut top = (u64::from(top_limbs.get(1).copied().unwrap_or(0)) << 32)
                | u64::from(top_limbs.first().copied().unwrap_or(0));
            // Sticky bit: anything dropped below the 64 kept bits forces the tie-break to
            // round up; the kept top bit guarantees bit 0 lies below the rounding position.
            if trailing_zeros_mag(&self.mag) < len - 64 {
                top |= 1;
            }
            #[allow(clippy::cast_precision_loss)]
            let scaled = top as f64;
            // `len <= 1024`, so the scale is a finite power of two; the product is exact
            // unless rounding carried to 2^1024, which correctly becomes infinity.
            scaled * f64::from_bits((1023 + (len - 64)) << 52)
        };
        if self.neg { -magnitude } else { magnitude }
    }

    /// Encode minimal signed two's-complement bytes, most significant first. O(n).
    ///
    /// Zero is `[0]`, never empty. A positive value whose top magnitude bit is set gets a leading
    /// zero byte; negative values keep just enough `0xff` sign extension to retain their sign.
    /// Decoding with [`Magnus::from_bytes_be`] recovers the original integer.
    #[must_use]
    pub fn to_bytes_be(&self) -> Vec<u8> {
        let mut bytes = self.to_bytes_le();
        bytes.reverse();
        bytes
    }

    /// Minimal two's-complement bytes, least significant first; see [`Magnus::to_bytes_be`].
    /// O(n).
    #[must_use]
    pub fn to_bytes_le(&self) -> Vec<u8> {
        let limbs = self.to_twos(self.mag.len() + 1);
        let mut bytes: Vec<u8> = limbs.iter().flat_map(|limb| limb.to_le_bytes()).collect();
        while bytes.len() > 1 {
            let top = bytes[bytes.len() - 1];
            let next_high_bit = bytes[bytes.len() - 2] & 0x80 != 0;
            let redundant = (top == 0x00 && !next_high_bit) || (top == 0xFF && next_high_bit);
            if !redundant {
                break;
            }
            bytes.pop();
        }
        bytes
    }

    /// Decode signed two's-complement bytes, most significant first. O(n).
    ///
    /// Empty input is zero; otherwise the first byte's high bit gives the sign. Redundant sign
    /// extension is accepted and normalized away, so re-encoding can produce fewer bytes. This
    /// reverses byte order and delegates to [`Magnus::from_bytes_le`].
    #[must_use]
    pub fn from_bytes_be(bytes: &[u8]) -> Self {
        let mut le = bytes.to_vec();
        le.reverse();
        Magnus::from_bytes_le(&le)
    }

    /// Decode two's-complement bytes of any length, least significant first. O(n).
    ///
    /// Empty input is zero. The top bit of the last byte is the sign; redundant sign extension
    /// is accepted and normalized away. Use an extra high zero byte for an unsigned magnitude
    /// whose highest bit is set. Rendering again produces minimal, not necessarily identical,
    /// bytes.
    #[must_use]
    pub fn from_bytes_le(bytes: &[u8]) -> Self {
        let Some(&top) = bytes.last() else {
            return Magnus::zero();
        };
        let fill = if top & 0x80 != 0 { 0xFF } else { 0x00 };
        let mut padded = bytes.to_vec();
        while !padded.len().is_multiple_of(4) {
            padded.push(fill);
        }
        let (chunks, _) = padded.as_chunks::<4>();
        let limbs = chunks.iter().map(|c| u32::from_le_bytes(*c)).collect();
        Magnus::from_twos(limbs)
    }

    /// Two's-complement limbs of exactly `len` limbs (`len > mag.len()`).
    fn to_twos(&self, len: usize) -> Vec<u32> {
        let mut v = self.mag.clone();
        v.resize(len, 0);
        if self.neg {
            negate_twos(&mut v);
        }
        v
    }

    /// Interpret the top limb's high bit as sign and normalize the result; empty input is zero.
    /// Negative inputs are negated at their supplied width before sign/magnitude construction.
    fn from_twos(mut limbs: Vec<u32>) -> Self {
        let neg = limbs.last().is_some_and(|top| top >> 31 == 1);
        if neg {
            negate_twos(&mut limbs);
        }
        Magnus::from_parts(neg, limbs)
    }
}

// ---------------------------------------------------------------------------------------------
// arithmetic
// ---------------------------------------------------------------------------------------------

impl Magnus {
    /// Combine `self` with `(rhs_neg, rhs_mag)` by selecting unsigned addition or ordered
    /// subtraction. Opposite equal magnitudes use the unique zero rather than preserving either
    /// sign.
    fn add_parts(&self, rhs_neg: bool, rhs_mag: &[u32]) -> Magnus {
        if rhs_mag.is_empty() {
            return self.clone();
        }
        if self.mag.is_empty() {
            return Magnus::from_parts(rhs_neg, rhs_mag.to_vec());
        }
        if self.neg == rhs_neg {
            return Magnus::from_parts(self.neg, add_mag(&self.mag, rhs_mag));
        }
        match cmp_mag(&self.mag, rhs_mag) {
            Ordering::Equal => Magnus::zero(),
            Ordering::Greater => Magnus::from_parts(self.neg, sub_mag(&self.mag, rhs_mag)),
            Ordering::Less => Magnus::from_parts(rhs_neg, sub_mag(rhs_mag, &self.mag)),
        }
    }

    /// Add canonical signed values by selecting unsigned addition or ordered subtraction.
    /// Opposite equal magnitudes use the unique zero rather than preserving either sign.
    fn add_ref(&self, rhs: &Magnus) -> Magnus {
        self.add_parts(rhs.neg, &rhs.mag)
    }

    /// Subtract canonical signed values without cloning the right-hand magnitude.
    fn sub_ref(&self, rhs: &Magnus) -> Magnus {
        self.add_parts(!rhs.neg, &rhs.mag)
    }

    /// Copy and negate, restoring zero's nonnegative sign through `from_parts`.
    fn neg_ref(&self) -> Magnus {
        Magnus::from_parts(!self.neg, self.mag.clone())
    }

    /// Multiply magnitudes and combine signs, without a caller resource ceiling.
    fn mul_ref(&self, rhs: &Magnus) -> Magnus {
        Magnus::from_parts(self.neg != rhs.neg, mul_mag(&self.mag, &rhs.mag))
    }

    /// Compute `self * rhs` only if its magnitude fits the inclusive `ceiling_bits` limit.
    ///
    /// For nonzero operands, the sum of their bit lengths minus one is a lower bound; if it
    /// already exceeds the ceiling, failure occurs before product allocation. Otherwise the
    /// exact product is computed and checked, so rejection can still follow allocation. Zero
    /// fits any ceiling. Uses the same schoolbook/Karatsuba selection as unbounded multiplication.
    ///
    /// # Errors
    /// Returns [`MagnusError::CeilingExceeded`] when the lower bound or actual result is too large.
    /// Temporary allocation and work are not bounded by this result-size check.
    pub fn mul_within(&self, rhs: &Magnus, ceiling_bits: u64) -> Result<Magnus, MagnusError> {
        if !self.is_zero() && !rhs.is_zero() {
            let least = self
                .bit_len()
                .saturating_add(rhs.bit_len())
                .saturating_sub(1);
            if least > ceiling_bits {
                return Err(MagnusError::CeilingExceeded);
            }
        }
        let product = self.mul_ref(rhs);
        if product.exceeds_ceiling(ceiling_bits) {
            return Err(MagnusError::CeilingExceeded);
        }
        Ok(product)
    }

    /// Floor quotient and floor remainder together: `self == rhs * q + r` and `r` takes the
    /// sign of `rhs` (or is zero), with `|r| < |rhs|`. The quotient rounds toward negative
    /// infinity, not toward zero: `-7 / 3` gives `(-3, 2)`. A zero dividend gives `(0, 0)`.
    /// Single-limb division, Knuth Algorithm D, or recursive block division is selected by
    /// divisor size. No resource ceiling is applied.
    ///
    /// # Errors
    /// [`MagnusError::DivisionByZero`].
    pub fn div_mod_floor(&self, rhs: &Magnus) -> Result<(Magnus, Magnus), MagnusError> {
        if rhs.is_zero() {
            return Err(MagnusError::DivisionByZero);
        }
        let (q, r) = divmod_mag(&self.mag, &rhs.mag);
        let same_sign = self.neg == rhs.neg;
        if r.is_empty() {
            return Ok((Magnus::from_parts(!same_sign, q), Magnus::zero()));
        }
        if same_sign {
            return Ok((Magnus::from_parts(false, q), Magnus::from_parts(rhs.neg, r)));
        }
        // Opposite signs with a remainder: truncation rounded toward zero, floor goes one
        // further down, and the remainder moves to the far side of zero.
        let q = add_mag(&q, &[1]);
        let r = sub_mag(&rhs.mag, &r);
        Ok((Magnus::from_parts(true, q), Magnus::from_parts(rhs.neg, r)))
    }

    /// Floor quotient (`/`). See [`Magnus::div_mod_floor`] for the division algorithm.
    ///
    /// # Errors
    /// [`MagnusError::DivisionByZero`].
    pub fn div_floor(&self, rhs: &Magnus) -> Result<Magnus, MagnusError> {
        self.div_mod_floor(rhs).map(|(q, _)| q)
    }

    /// Floor remainder (`%`), sign of the divisor. See [`Magnus::div_mod_floor`].
    ///
    /// # Errors
    /// [`MagnusError::DivisionByZero`].
    pub fn mod_floor(&self, rhs: &Magnus) -> Result<Magnus, MagnusError> {
        self.div_mod_floor(rhs).map(|(_, r)| r)
    }

    /// Greatest common divisor by Euclid's algorithm with exact division. The result is
    /// nonnegative for every pair of signs, `gcd(x, 0) == |x|`, and `gcd(0, 0) == 0`.
    #[must_use]
    pub fn gcd(&self, rhs: &Magnus) -> Magnus {
        // Halving is linear; division is not. Peel the common power of two once, then keep
        // the larger operand odd so each Euclid step halves at least once without dividing.
        let common_zeros = trailing_zeros_mag(&self.mag).min(trailing_zeros_mag(&rhs.mag));
        let mut a = shr_mag_bits(&self.mag, common_zeros);
        let mut b = shr_mag_bits(&rhs.mag, common_zeros);
        if cmp_mag(&a, &b) == Ordering::Less {
            std::mem::swap(&mut a, &mut b);
        }
        while !b.is_empty() {
            a = divmod_mag(&a, &b).1;
            std::mem::swap(&mut a, &mut b);
            a = shr_mag_bits(&a, trailing_zeros_mag(&a));
        }
        Magnus::from_parts(
            false,
            shl_mag(&a, usize::try_from(common_zeros).unwrap_or(usize::MAX)),
        )
    }

    /// Compute exact `self^exp` by left-to-right squaring; `0^0 == 1`.
    ///
    /// This delegates to [`Magnus::potentia_within`] with `u64::MAX` as the bit ceiling. For
    /// nonnegative exponents, bases `0`, `1`, and `-1` are handled without materializing the
    /// exponent as a machine integer. Other bases require an exponent that fits `u64`.
    ///
    /// # Errors
    /// Returns [`MagnusError::NegativeExponent`] for a negative exponent, even for a small base;
    /// [`MagnusError::Unrepresentable`] for a larger base with an exponent above `u64`; or
    /// [`MagnusError::CeilingExceeded`] if the delegated bit-length check fails.
    pub fn potentia(&self, exp: &Magnus) -> Result<Magnus, MagnusError> {
        self.potentia_within(exp, u64::MAX)
    }

    /// Compute an integer power with an inclusive magnitude bit-length check on the general path.
    ///
    /// A zero exponent returns one immediately; bases `0`, `1`, and `-1` also return directly for
    /// nonnegative exponents. These fast paths do not check `ceiling_bits`, so a zero-bit ceiling
    /// can still return `1` or `-1`. Callers requiring a strict ceiling must check those results.
    /// For other bases, a lower-bound check can reject before computing; a final check rejects
    /// actual oversize results. Intermediate squares/products are not ceiling-checked.
    ///
    /// # Errors
    /// Returns [`MagnusError::NegativeExponent`] before considering fast paths, or
    /// [`MagnusError::Unrepresentable`] when a general-path exponent does not fit `u64`.
    /// Returns [`MagnusError::CeilingExceeded`] when a general-path size check fails; this is
    /// not a bound on peak allocation or a guarantee that allocation failures are recoverable.
    pub fn potentia_within(&self, exp: &Magnus, ceiling_bits: u64) -> Result<Magnus, MagnusError> {
        if exp.neg {
            return Err(MagnusError::NegativeExponent);
        }
        if exp.is_zero() {
            return Ok(Magnus::one());
        }
        let small_base = self.is_zero() || self.mag == [1];
        let Some(count) = exp.to_u64() else {
            // An exponent beyond u64 can be answered without iteration only for 0, 1 and -1.
            if !small_base {
                return Err(MagnusError::Unrepresentable);
            }
            return Ok(if self.neg && exp.is_odd() {
                self.clone()
            } else {
                self.abs()
            });
        };
        if small_base {
            return Ok(if self.neg && count % 2 == 1 {
                self.clone()
            } else {
                self.abs()
            });
        }
        // |self| >= 2: the result has at least (bit_len - 1) * count + 1 bits.
        let least = (self.bit_len() - 1).saturating_mul(count).saturating_add(1);
        if least > ceiling_bits {
            return Err(MagnusError::CeilingExceeded);
        }
        let mut result = Magnus::one();
        for shift in (0..64 - count.leading_zeros()).rev() {
            result = result.mul_ref(&result);
            if (count >> shift) & 1 == 1 {
                result = result.mul_ref(self);
            }
        }
        if result.exceeds_ceiling(ceiling_bits) {
            return Err(MagnusError::CeilingExceeded);
        }
        Ok(result)
    }

    /// Compute exact `self * 2^count` without a configured result ceiling. O(n + count/32).
    ///
    /// Zero stays zero for every count, without allocating a shifted magnitude. Nonzero inputs
    /// retain their sign. Passing the size checks does not guarantee an allocation can succeed.
    ///
    /// # Errors
    /// Returns [`MagnusError::Unrepresentable`] if a nonzero input's count cannot fit `usize`,
    /// or if adding that count to the current limb storage width plus one limb overflows `usize`.
    pub fn shl(&self, count: u64) -> Result<Magnus, MagnusError> {
        if self.is_zero() {
            return Ok(Magnus::zero());
        }
        let count = usize::try_from(count).map_err(|_| MagnusError::Unrepresentable)?;
        let storage_bits = self
            .mag
            .len()
            .checked_mul(LIMB_BITS)
            .and_then(|bits| bits.checked_add(LIMB_BITS))
            .ok_or(MagnusError::Unrepresentable)?;
        count
            .checked_add(storage_bits)
            .ok_or(MagnusError::Unrepresentable)?;
        Ok(Magnus::from_parts(self.neg, shl_mag(&self.mag, count)))
    }

    /// Shift left with an inclusive result bit-length ceiling checked before shifted allocation.
    ///
    /// For nonzero inputs the result has `bit_len() + count` bits; this check uses saturating
    /// addition. Zero fits even a zero-bit ceiling. Storage still grows with `count / 32`, and
    /// a result-size ceiling is not a guarantee of sufficient process memory.
    ///
    /// # Errors
    /// Returns [`MagnusError::CeilingExceeded`] when the saturating bit-length estimate is above
    /// `ceiling_bits`, or [`MagnusError::Unrepresentable`] from [`Magnus::shl`]'s address checks.
    pub fn shl_within(&self, count: u64, ceiling_bits: u64) -> Result<Magnus, MagnusError> {
        if !self.is_zero() && self.bit_len().saturating_add(count) > ceiling_bits {
            return Err(MagnusError::CeilingExceeded);
        }
        self.shl(count)
    }

    /// `self ⇒ count`: the arithmetic shift `floor(self / 2^count)`; counts of any size are
    /// fine (the result saturates at `0` or `-1`). O(n).
    #[must_use]
    pub fn shr(&self, count: u64) -> Magnus {
        // A count beyond the address space is beyond every limb too.
        let count = usize::try_from(count).unwrap_or(usize::MAX);
        if !self.neg {
            return Magnus::from_parts(false, shr_mag(&self.mag, count));
        }
        // floor(-m / 2^n) == -(((m - 1) >> n) + 1)
        let shifted = shr_mag(&sub_mag(&self.mag, &[1]), count);
        Magnus::from_parts(true, add_mag(&shifted, &[1]))
    }

    /// Shift left by an arbitrary-precision count, rejecting negatives before checking the value.
    ///
    /// Zero accepts any nonnegative count; other values require a count fitting `u64` and then
    /// follow [`Magnus::shl`]. No configured bit ceiling is imposed.
    ///
    /// # Errors
    /// [`MagnusError::NegativeShift`], and as [`Magnus::shl`]; a count above `u64` with a
    /// non-zero value is [`MagnusError::Unrepresentable`].
    pub fn shl_by(&self, count: &Magnus) -> Result<Magnus, MagnusError> {
        if count.neg {
            return Err(MagnusError::NegativeShift);
        }
        if self.is_zero() {
            return Ok(Magnus::zero());
        }
        self.shl(count.to_u64().ok_or(MagnusError::Unrepresentable)?)
    }

    /// Arithmetic right shift by an arbitrary-precision count, flooring the division by a power
    /// of two. Nonnegative counts beyond `u64` use `u64::MAX`, giving the same `0`/`-1` saturation
    /// as [`Magnus::shr`] for addressable magnitudes. Zero also rejects negative counts.
    ///
    /// # Errors
    /// [`MagnusError::NegativeShift`].
    pub fn shr_by(&self, count: &Magnus) -> Result<Magnus, MagnusError> {
        if count.neg {
            return Err(MagnusError::NegativeShift);
        }
        Ok(self.shr(count.to_u64().unwrap_or(u64::MAX)))
    }

    /// Apply a limbwise boolean operation at a common two's-complement width, then normalize.
    /// One extra limb preserves both operands' sign extension, making the finite operation agree
    /// with infinite two's complement even when the result changes sign.
    fn bitwise(&self, rhs: &Magnus, op: fn(u32, u32) -> u32) -> Magnus {
        let len = self.mag.len().max(rhs.mag.len()) + 1;
        let a = self.to_twos(len);
        let b = rhs.to_twos(len);
        Magnus::from_twos(a.iter().zip(&b).map(|(&x, &y)| op(x, y)).collect())
    }

    /// Bitwise AND on infinite two's complement. O(n).
    #[must_use]
    pub fn bit_and(&self, rhs: &Magnus) -> Magnus {
        self.bitwise(rhs, |x, y| x & y)
    }

    /// Bitwise OR on infinite two's complement. O(n).
    #[must_use]
    pub fn bit_or(&self, rhs: &Magnus) -> Magnus {
        self.bitwise(rhs, |x, y| x | y)
    }

    /// Bitwise XOR on infinite two's complement. O(n).
    #[must_use]
    pub fn bit_xor(&self, rhs: &Magnus) -> Magnus {
        self.bitwise(rhs, |x, y| x ^ y)
    }

    /// Bitwise NOT: `-self - 1`. O(n).
    #[must_use]
    pub fn bit_not(&self) -> Magnus {
        self.neg_ref().add_ref(&Magnus::from_parts(true, vec![1]))
    }

    /// Integer square root and remainder `(root, self - root^2)` for a nonnegative integer.
    ///
    /// Returns `None` for negative values. For `self >= 0`, `root^2 <= self < (root + 1)^2`
    /// and `0 <= remainder <= 2 * root`.
    #[must_use]
    pub fn isqrt_rem(&self) -> Option<(Magnus, Magnus)> {
        if self.is_negative() {
            return None;
        }
        if self.is_zero() {
            return Some((Magnus::zero(), Magnus::zero()));
        }
        if let Some(value) = self.to_u128() {
            let root = value.isqrt();
            let remainder = value - root * root;
            return Some((Magnus::from_u128(root), Magnus::from_u128(remainder)));
        }
        // Start strictly above floor(sqrt(self)): 2^ceil(bit_len / 2) > sqrt(self),
        // so Newton iteration descends monotonically and halts at exact floor(sqrt(self)).
        let shift = self.bit_len().div_ceil(2);
        let mut guess = Magnus::one().shl(shift).ok()?;
        loop {
            let Ok(quotient) = self.div_floor(&guess) else {
                return None;
            };
            let next = (&guess + &quotient).shr(1);
            if next >= guess {
                break;
            }
            guess = next;
        }
        let remainder = self - &(&guess * &guess);
        Some((guess, remainder))
    }

    /// Nearest-integer square root of a nonnegative integer.
    ///
    /// Returns `None` for negative values. Because `(r + 1/2)^2 = r^2 + r + 1/4` is never an
    /// integer, no exact half-way tie exists and `remainder > root` is exact for half-even
    /// rounding as well as nearest rounding.
    #[must_use]
    pub fn isqrt_rounded(&self) -> Option<Magnus> {
        let (root, remainder) = self.isqrt_rem()?;
        if remainder > root {
            Some(&root + &Magnus::one())
        } else {
            Some(root)
        }
    }
}

// Keep all owned/borrowed operator combinations on the same arithmetic path; borrowing does
// not change normalization or result semantics; owned inputs do not enable a separate algorithm.
macro_rules! forward_binop {
    ($trait:ident, $method:ident, |$a:ident, $b:ident| $body:expr) => {
        impl std::ops::$trait<&Magnus> for &Magnus {
            type Output = Magnus;
            fn $method(self, rhs: &Magnus) -> Magnus {
                let ($a, $b) = (self, rhs);
                $body
            }
        }
        impl std::ops::$trait<Magnus> for Magnus {
            type Output = Magnus;
            fn $method(self, rhs: Magnus) -> Magnus {
                std::ops::$trait::$method(&self, &rhs)
            }
        }
        impl std::ops::$trait<&Magnus> for Magnus {
            type Output = Magnus;
            fn $method(self, rhs: &Magnus) -> Magnus {
                std::ops::$trait::$method(&self, rhs)
            }
        }
        impl std::ops::$trait<Magnus> for &Magnus {
            type Output = Magnus;
            fn $method(self, rhs: Magnus) -> Magnus {
                std::ops::$trait::$method(self, &rhs)
            }
        }
    };
}

// Operators impose no resource ceiling: addition/subtraction are linear in limb count, while
// multiplication selects schoolbook or Karatsuba. Resource-limited products use mul_within.
forward_binop!(Add, add, |a, b| a.add_ref(b));
forward_binop!(Sub, sub, |a, b| a.sub_ref(b));
forward_binop!(Mul, mul, |a, b| a.mul_ref(b));

impl std::ops::Neg for &Magnus {
    type Output = Magnus;
    fn neg(self) -> Magnus {
        self.neg_ref()
    }
}

impl std::ops::Neg for Magnus {
    type Output = Magnus;
    fn neg(self) -> Magnus {
        Magnus::from_parts(!self.neg, self.mag)
    }
}

// For negative values a larger magnitude is a smaller integer; canonical zero needs no extra case.
impl Ord for Magnus {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.neg, other.neg) {
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
            (false, false) => cmp_mag(&self.mag, &other.mag),
            (true, true) => cmp_mag(&other.mag, &self.mag),
        }
    }
}

impl PartialOrd for Magnus {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
#[path = "magnus_test.rs"]
mod tests;
