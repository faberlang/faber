//! Exact decimal values (`d64`).
//!
//! A decimal is a handle to an immutable `carrier x 10^-scale` pair. A stored
//! `d64` is a carrier at scale 8. Arithmetic mirrors the MIR runner's
//! `decimal.rs` but is not bounded by its `i128` carrier: `+ -` align the
//! scales and are exact, `*` is exact with the scales added, `/` rounds
//! half-even at the larger operand scale, and the value lands in a `d64` slot
//! only at a store (round half-even to scale 8, trap outside the `i64`
//! carrier). Nothing traps or rounds for exceeding a carrier mid-expression.
//!
//! Two representations share one handle shape. The fast path is a narrow
//! `i128` carrier held inline: every operation tries checked `i128` math
//! first and costs the same as it did before wide values existed. When a
//! result does not fit (an overflowing product, an alignment past 38 digits)
//! the operation recomputes exactly on arbitrary-precision [`Magnus`]
//! integers and the handle carries a pointer to an arena-owned `Magnus`
//! instead. An exact result that fits `i128` is always narrow again, and one
//! that is a scale-8 `i64` carrier is returned as one, so a handle is the
//! same value whatever computed it.

use super::magnus::{Magnus, Radix};
use super::{exit_contract_trap, exit_trap, flush, text_new};
use crate::arena::ArenaPointer;
use radix_runtime_contract::trap::{Trap, TrapKind};
use std::cmp::Ordering;

/// Fraction digits of a stored `d64`.
const STORED_SCALE: u32 = 8;

/// One decimal value. `wide` is null for a narrow value held in `carrier`;
/// otherwise it points at an arena-owned [`Magnus`] that holds the carrier
/// (and `carrier` is zero).
#[derive(Clone, Copy)]
pub(crate) struct Dec {
    pub(crate) carrier: i128,
    pub(crate) scale: u32,
    pub(crate) wide: *const Magnus,
}

impl Dec {
    pub(crate) fn narrow(carrier: i128, scale: u32) -> Self {
        Dec {
            carrier,
            scale,
            wide: std::ptr::null(),
        }
    }
}

/// An exact decimal value read out of a handle, narrow or wide.
#[derive(Clone)]
pub(crate) enum Num {
    Small(i128, u32),
    Big(Magnus, u32),
}

impl Num {
    pub(crate) fn scale(&self) -> u32 {
        match self {
            Num::Small(_, scale) | Num::Big(_, scale) => *scale,
        }
    }

    pub(crate) fn is_zero(&self) -> bool {
        match self {
            Num::Small(carrier, _) => *carrier == 0,
            Num::Big(carrier, _) => carrier.is_zero(),
        }
    }

    pub(crate) fn is_negative(&self) -> bool {
        match self {
            Num::Small(carrier, _) => *carrier < 0,
            Num::Big(carrier, _) => carrier.is_negative(),
        }
    }

    /// The carrier as an unbounded integer.
    fn carrier(&self) -> Magnus {
        match self {
            Num::Small(carrier, _) => Magnus::from_i128(*carrier),
            Num::Big(carrier, _) => carrier.clone(),
        }
    }

    /// The carrier at `scale` (at least this value's own scale), exactly.
    fn carrier_at(&self, scale: u32) -> Magnus {
        let carrier = self.carrier();
        if carrier.is_zero() || scale == self.scale() {
            return carrier;
        }
        carrier * pow10_big(u64::from(scale - self.scale()))
    }
}

fn overflow<T>() -> T {
    exit_contract_trap(Trap::NumerusOverflow, TrapKind::ProgramLogic)
}

fn division<T>() -> T {
    exit_contract_trap(Trap::NumerusDivisionByZero, TrapKind::ProgramLogic)
}

fn sqrt_negative<T>() -> T {
    exit_trap(
        radix_runtime_contract::trap::text::SQRT_OF_NEGATIVE_FLOAT,
        TrapKind::ProgramLogic,
    )
}

/// Precomputed `10^0..=10^38` carriers that fit `i128`.
const POW10: [i128; 39] = {
    let mut table = [1_i128; 39];
    let mut index = 1;
    while index < 39 {
        table[index] = table[index - 1] * 10;
        index += 1;
    }
    table
};

/// Modular inverse of an odd `u128` modulo `2^128` via Newton-Raphson iteration.
const fn mod_inv_odd_u128(odd: u128) -> u128 {
    let mut inv = 1_u128;
    let mut step = 0;
    while step < 7 {
        inv = inv.wrapping_mul(2_u128.wrapping_sub(odd.wrapping_mul(inv)));
        step += 1;
    }
    assert!(odd.wrapping_mul(inv) == 1);
    inv
}

const FIVE_POW_1: u128 = 5;
const FIVE_POW_2: u128 = 25;
const FIVE_POW_4: u128 = 625;
const FIVE_POW_8: u128 = 390_625;

const INV_FIVE_POW_1: u128 = mod_inv_odd_u128(FIVE_POW_1);
const INV_FIVE_POW_2: u128 = mod_inv_odd_u128(FIVE_POW_2);
const INV_FIVE_POW_4: u128 = mod_inv_odd_u128(FIVE_POW_4);
const INV_FIVE_POW_8: u128 = mod_inv_odd_u128(FIVE_POW_8);

#[inline]
fn pow10(digits: u32) -> Option<i128> {
    POW10.get(digits as usize).copied()
}

/// Exact division by `10^K = 2^K * 5^K` without a 128-bit division instruction.
/// Returns `Some(value / 10^K)` iff `10^K` divides `value` evenly.
#[inline]
fn try_div_exact_pow10_u128<const K: u32, const FIVE_K: u128, const INV_FIVE_K: u128>(
    value: u128,
) -> Option<u128> {
    if (value & ((1_u128 << K) - 1)) != 0 {
        return None;
    }
    let shifted = value >> K;
    let quotient = shifted.wrapping_mul(INV_FIVE_K);
    if quotient <= u128::MAX / FIVE_K {
        Some(quotient)
    } else {
        None
    }
}

/// `10^digits` as an unbounded integer.
fn pow10_big(digits: u64) -> Magnus {
    Magnus::from_u64(10)
        .potentia(&Magnus::from_u64(digits))
        .unwrap_or_else(|_| overflow())
}

/// A bound above the decimal digit count of `value`'s magnitude.
fn digits_bound(value: &Magnus) -> u64 {
    value.bit_len() * 30_103 / 100_000 + 1
}

/// The exact value of `carrier x 10^-scale`, as a scale-8 carrier when it is
/// exactly one.
#[inline]
fn canonical(carrier: i128, mut scale: u32) -> (i128, u32) {
    if carrier == 0 {
        return (0, STORED_SCALE);
    }
    if scale == STORED_SCALE {
        return (carrier, STORED_SCALE);
    }
    if scale > STORED_SCALE {
        let negative = carrier < 0;
        let mut mag = carrier.unsigned_abs();
        if (mag & 1) == 0 {
            while scale >= STORED_SCALE + 8
                && let Some(q) = try_div_exact_pow10_u128::<8, FIVE_POW_8, INV_FIVE_POW_8>(mag)
            {
                mag = q;
                scale -= 8;
            }
            if scale >= STORED_SCALE + 4
                && let Some(q) = try_div_exact_pow10_u128::<4, FIVE_POW_4, INV_FIVE_POW_4>(mag)
            {
                mag = q;
                scale -= 4;
            }
            if scale >= STORED_SCALE + 2
                && let Some(q) = try_div_exact_pow10_u128::<2, FIVE_POW_2, INV_FIVE_POW_2>(mag)
            {
                mag = q;
                scale -= 2;
            }
            if scale > STORED_SCALE
                && let Some(q) = try_div_exact_pow10_u128::<1, FIVE_POW_1, INV_FIVE_POW_1>(mag)
            {
                mag = q;
                scale -= 1;
            }
        }
        let signed = if negative {
            mag.wrapping_neg().cast_signed()
        } else {
            mag.cast_signed()
        };
        return (signed, scale);
    }
    if let Some(factor) = pow10(STORED_SCALE - scale)
        && let Some(stored) = carrier.checked_mul(factor)
        && i64::try_from(stored).is_ok()
    {
        return (stored, STORED_SCALE);
    }
    (carrier, scale)
}

#[inline]
fn make_stored(arena: *const super::Arena, carrier: i64) -> *const u8 {
    arena
        .put(Dec::narrow(i128::from(carrier), STORED_SCALE))
        .cast::<u8>()
}

fn make(arena: *const super::Arena, carrier: i128, scale: u32) -> *const u8 {
    let (carrier, scale) = canonical(carrier, scale);
    arena.put(Dec::narrow(carrier, scale)).cast::<u8>()
}

/// A handle for an exact value: narrow whenever the carrier fits `i128`.
fn put(arena: *const super::Arena, value: Num) -> *const u8 {
    match value {
        Num::Small(carrier, scale) => make(arena, carrier, scale),
        Num::Big(carrier, scale) => put_big(arena, carrier, scale),
    }
}

fn put_big(arena: *const super::Arena, carrier: Magnus, scale: u32) -> *const u8 {
    if let Some(small) = carrier.to_i128() {
        return make(arena, small, scale);
    }
    let wide = arena.put(carrier).cast_const();
    arena
        .put(Dec {
            carrier: 0,
            scale,
            wide,
        })
        .cast::<u8>()
}

/// An exact value from an unbounded carrier, narrow when it fits.
fn normalize(carrier: Magnus, scale: u32) -> Num {
    match carrier.to_i128() {
        Some(small) => Num::Small(small, scale),
        None => Num::Big(carrier, scale),
    }
}

/// # Safety
///
/// `handle` came from this module.
unsafe fn load(handle: *const u8) -> Dec {
    unsafe { handle.cast::<Dec>().read_unaligned() }
}

/// The exact value a handle holds.
///
/// # Safety
///
/// `handle` came from this module.
pub(crate) unsafe fn num(handle: *const u8) -> Num {
    let dec = unsafe { load(handle) };
    if dec.wide.is_null() {
        Num::Small(dec.carrier, dec.scale)
    } else {
        // SAFETY: a wide handle's pointer targets a live arena-owned Magnus.
        Num::Big(unsafe { (*dec.wide).clone() }, dec.scale)
    }
}

/// Clone a decimal handle into `arena`'s active arena, giving wide carriers an
/// independent `Magnus` allocation and destructor registration.
///
/// # Safety
///
/// `arena` is live and `handle` came from this module.
#[allow(dead_code)] // consumed by #520 CLIF lowering via promote_to_arena
pub(crate) unsafe fn clone_into(arena: *const super::Arena, handle: *const u8) -> *const u8 {
    let dec = unsafe { load(handle) };
    if dec.wide.is_null() {
        arena.put(dec).cast::<u8>()
    } else {
        // SAFETY: a wide handle's pointer targets a live Magnus owned by the source arena.
        let wide = arena.put_drop(unsafe { (*dec.wide).clone() }).cast_const();
        arena
            .put(Dec {
                carrier: 0,
                scale: dec.scale,
                wide,
            })
            .cast::<u8>()
    }
}

/// Quotient rounded half to even.
fn round_half_even_quotient(numerator: i128, denominator: i128) -> Option<i128> {
    if denominator == 0 || (numerator == i128::MIN && denominator == -1) {
        return None;
    }
    let (quotient, remainder) = if let (Ok(num), Ok(den)) =
        (i64::try_from(numerator), i64::try_from(denominator))
        && !(num == i64::MIN && den == -1)
    {
        let q = num / den;
        (i128::from(q), i128::from(num - q * den))
    } else {
        let q = numerator / denominator;
        (q, numerator - q * denominator)
    };
    if remainder == 0 {
        return Some(quotient);
    }
    let twice_remainder = remainder.unsigned_abs().checked_mul(2)?;
    let denominator_abs = denominator.unsigned_abs();
    let rounds = twice_remainder > denominator_abs
        || (twice_remainder == denominator_abs && quotient % 2 != 0);
    if !rounds {
        return Some(quotient);
    }
    let step = if (numerator < 0) == (denominator < 0) {
        1
    } else {
        -1
    };
    quotient.checked_add(step)
}

/// Exact `numerator / denominator` rounded half to even; the denominator is
/// not zero.
fn round_half_even_big(numerator: &Magnus, denominator: &Magnus) -> Magnus {
    // Floor division: `numerator == denominator * floor + rest`, with `rest`
    // taking the sign of the denominator, so the exact quotient is `floor`
    // plus a fraction in [0, 1) of magnitude `|rest| / |denominator|`.
    let (floor, rest) = numerator
        .div_mod_floor(denominator)
        .unwrap_or_else(|_| division());
    if rest.is_zero() {
        return floor;
    }
    let twice = rest.abs() + rest.abs();
    let one = Magnus::one();
    match twice.cmp(&denominator.abs()) {
        Ordering::Greater => floor + one,
        Ordering::Equal if floor.is_odd() => floor + one,
        _ => floor,
    }
}

/// `value / 10^shift` rounded half to even.
fn round_half_even_pow10_big(value: &Magnus, shift: u64) -> Magnus {
    if value.is_zero() || shift > digits_bound(value) {
        // The magnitude is below a tenth of the divisor: it rounds to zero.
        return Magnus::zero();
    }
    round_half_even_big(value, &pow10_big(shift))
}

fn floor_rem_checked(a: i128, b: i128) -> i128 {
    let r = a.checked_rem(b).unwrap_or(0);
    if r != 0 && ((r < 0) != (b < 0)) {
        r + b
    } else {
        r
    }
}

/// Shortest text of a decimal value: trailing fraction zeros are dropped.
pub(crate) fn format(carrier: i128, scale: u32) -> String {
    format_magnitude(carrier < 0, &carrier.unsigned_abs().to_string(), scale)
}

/// Shortest text of `-?magnitude x 10^-scale` from its decimal digits.
fn format_magnitude(negative: bool, magnitude: &str, scale: u32) -> String {
    let sign = if negative { "-" } else { "" };
    let digits = scale as usize;
    let text = format!("{magnitude:0>width$}", width = digits + 1);
    let (integer, fraction) = text.split_at(text.len() - digits);
    let fraction = fraction.trim_end_matches('0');
    if fraction.is_empty() {
        format!("{sign}{integer}")
    } else {
        format!("{sign}{integer}.{fraction}")
    }
}

/// Shortest text of an exact value.
pub(crate) fn format_num(value: &Num) -> String {
    match value {
        Num::Small(carrier, scale) => format(*carrier, *scale),
        Num::Big(carrier, scale) => format_magnitude(
            carrier.is_negative(),
            &carrier.abs().to_string_radix(Radix::Dec),
            *scale,
        ),
    }
}

/// Exact order of two values, on unbounded integers.
fn compare_exact(a: &Num, b: &Num) -> Ordering {
    let scale = a.scale().max(b.scale());
    a.carrier_at(scale).cmp(&b.carrier_at(scale))
}

/// Order of two values: inline `i128` alignment when it fits, exact otherwise.
fn compare(a: &Num, b: &Num) -> Ordering {
    if let (Num::Small(x, xs), Num::Small(y, ys)) = (a, b) {
        let scale = *xs.max(ys);
        let up = |carrier: i128, from: u32| {
            if carrier == 0 {
                return Some(0);
            }
            pow10(scale - from).and_then(|f| carrier.checked_mul(f))
        };
        if let (Some(x), Some(y)) = (up(*x, *xs), up(*y, *ys)) {
            return x.cmp(&y);
        }
    }
    compare_exact(a, b)
}

/// Order of two decimal handles, for the element comparisons of the runtime.
///
/// # Safety
///
/// Both handles came from this module.
pub(crate) unsafe fn order(a: *const u8, b: *const u8) -> Ordering {
    let (x, y) = (unsafe { load(a) }, unsafe { load(b) });
    if x.wide.is_null() && y.wide.is_null() {
        if x.scale == y.scale {
            return x.carrier.cmp(&y.carrier);
        }
        let scale = x.scale.max(y.scale);
        let up = |carrier: i128, from: u32| {
            if carrier == 0 {
                return Some(0);
            }
            if from == scale {
                return Some(carrier);
            }
            pow10(scale - from).and_then(|f| carrier.checked_mul(f))
        };
        if let (Some(p), Some(q)) = (up(x.carrier, x.scale), up(y.carrier, y.scale)) {
            return p.cmp(&q);
        }
    }
    compare(&unsafe { num(a) }, &unsafe { num(b) })
}

/// Text of a decimal handle.
///
/// # Safety
///
/// `handle` came from this module.
pub(crate) unsafe fn text(handle: *const u8) -> String {
    format_num(&unsafe { num(handle) })
}

/// Order of an unbounded integer against a decimal handle.
///
/// # Safety
///
/// `handle` came from this module.
pub(crate) unsafe fn compare_integer(integer: &Magnus, handle: *const u8) -> Ordering {
    let value = unsafe { num(handle) };
    if let Num::Small(carrier, scale) = value
        && let Some(divisor) = pow10(scale)
    {
        let (whole, remainder) = (carrier / divisor, carrier % divisor);
        return integer
            .cmp(&Magnus::from_i128(whole))
            .then(0.cmp(&remainder));
    }
    let scale = value.scale();
    (integer * pow10_big(u64::from(scale))).cmp(&value.carrier())
}

/// A stored carrier (scale 8) as a decimal.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_dec_stored(
    arena: *const super::Arena,
    carrier: i64,
) -> *const u8 {
    make_stored(arena, carrier)
}

/// A stored carrier at an explicit `scale` (`decimal[W, S]`) as a decimal.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_dec_stored_scaled(
    arena: *const super::Arena,
    carrier: i64,
    scale: i32,
) -> *const u8 {
    let scale = u32::try_from(scale).unwrap_or(STORED_SCALE);
    make(arena, i128::from(carrier), scale)
}

/// An integer (scale 0) as a decimal.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_dec_int(arena: *const super::Arena, value: i64) -> *const u8 {
    make(arena, i128::from(value), 0)
}

/// The `i128` fast path of `left op right`; `None` when a carrier would
/// overflow and the exact path must run. A zero divisor has been handled.
#[inline(always)]
fn binary_narrow(op: i32, a: (i128, u32), b: (i128, u32)) -> Option<(i128, u32)> {
    let align = |a: (i128, u32), b: (i128, u32)| -> Option<(i128, i128, u32)> {
        if a.1 == b.1 {
            return Some((a.0, b.0, a.1));
        }
        let scale = a.1.max(b.1);
        let up = |(carrier, from): (i128, u32)| -> Option<i128> {
            if carrier == 0 {
                return Some(0);
            }
            if from == scale {
                return Some(carrier);
            }
            pow10(scale - from).and_then(|factor| carrier.checked_mul(factor))
        };
        Some((up(a)?, up(b)?, scale))
    };
    match op {
        0 => {
            let (x, y, scale) = align(a, b)?;
            Some((x.checked_add(y)?, scale))
        }
        1 => {
            let (x, y, scale) = align(a, b)?;
            Some((x.checked_sub(y)?, scale))
        }
        2 => Some((a.0.checked_mul(b.0)?, a.1.checked_add(b.1)?)),
        3 => {
            let scale = a.1.max(b.1);
            let shift = u64::from(scale - a.1) + u64::from(b.1);
            let numerator = a.0.checked_mul(pow10(u32::try_from(shift).ok()?)?)?;
            Some((round_half_even_quotient(numerator, b.0)?, scale))
        }
        _ => {
            let (x, y, scale) = align(a, b)?;
            Some((floor_rem_checked(x, y), scale))
        }
    }
}

/// `left op right` computed exactly on unbounded integers. A zero divisor has
/// been handled by the caller.
fn binary_exact(op: i32, a: &Num, b: &Num) -> Num {
    if op >= 3 && b.is_zero() {
        division::<()>();
    }
    let aligned = |a: &Num, b: &Num| {
        let scale = a.scale().max(b.scale());
        (a.carrier_at(scale), b.carrier_at(scale), scale)
    };
    match op {
        0 => {
            let (x, y, scale) = aligned(a, b);
            normalize(x + y, scale)
        }
        1 => {
            let (x, y, scale) = aligned(a, b);
            normalize(x - y, scale)
        }
        2 => normalize(
            a.carrier() * b.carrier(),
            a.scale().checked_add(b.scale()).unwrap_or_else(overflow),
        ),
        3 => {
            let scale = a.scale().max(b.scale());
            if a.is_zero() {
                return Num::Small(0, scale);
            }
            let shift = u64::from(scale - a.scale()) + u64::from(b.scale());
            let numerator = a.carrier() * pow10_big(shift);
            normalize(round_half_even_big(&numerator, &b.carrier()), scale)
        }
        _ => {
            let (x, y, scale) = aligned(a, b);
            let rest = x.mod_floor(&y).unwrap_or_else(|_| division());
            normalize(rest, scale)
        }
    }
}

/// `left op right` for `op` 0 `+`, 1 `-`, 2 `*`, 3 `/`, 4 `%`.
///
/// The result is exact. Only a zero divisor and a scale beyond `u32` trap.
///
/// # Safety
///
/// Both handles came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_binary(
    arena: *const super::Arena,
    left: *const u8,
    right: *const u8,
    op: i32,
) -> *const u8 {
    let (l, r) = (unsafe { load(left) }, unsafe { load(right) });
    let narrow = l.wide.is_null() && r.wide.is_null();
    if narrow {
        if op >= 3 && r.carrier == 0 {
            division::<()>();
        }
        if let Some((carrier, scale)) =
            binary_narrow(op, (l.carrier, l.scale), (r.carrier, r.scale))
        {
            return make(arena, carrier, scale);
        }
    }
    put(
        arena,
        binary_exact(op, &unsafe { num(left) }, &unsafe { num(right) }),
    )
}

/// Exact sum of a decimal list; an empty list returns decimal zero.
///
/// # Safety
///
/// `list` is a live runtime list whose elements are decimal handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_sum_dec(
    arena: *const super::Arena,
    list: *const super::List,
) -> *const u8 {
    let mut total = Num::Small(0, STORED_SCALE);
    for &(_, bits) in &unsafe { super::list_ref(list) }.items {
        let value = unsafe { num(bits as *const u8) };
        total = match (&total, &value) {
            (Num::Small(x, xs), Num::Small(y, ys)) => binary_narrow(0, (*x, *xs), (*y, *ys))
                .map_or_else(
                    || binary_exact(0, &total, &value),
                    |(carrier, scale)| Num::Small(carrier, scale),
                ),
            _ => binary_exact(0, &total, &value),
        };
    }
    // Keep the wide exact total even when it exceeds a stored d64's range.
    put(arena, total)
}

/// `-value`.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_neg(
    arena: *const super::Arena,
    value: *const u8,
) -> *const u8 {
    let dec = unsafe { load(value) };
    if dec.wide.is_null()
        && let Some(negated) = dec.carrier.checked_neg()
    {
        return make(arena, negated, dec.scale);
    }
    let value = unsafe { num(value) };
    put_big(arena, -value.carrier(), value.scale())
}

/// Pure exact half-even square root at the operand's own scale; returns `None` for negative inputs.
fn sqrt_exact_checked(value: &Num) -> Option<Num> {
    if value.is_negative() {
        return None;
    }
    let scale = value.scale();
    if value.is_zero() {
        return Some(Num::Small(0, scale));
    }
    if let Num::Small(carrier, _) = value
        && let Some(root) =
            radix_runtime_contract::decimal::sqrt_scaled_u128(carrier.unsigned_abs(), scale)
        && let Ok(narrow) = i128::try_from(root)
    {
        return Some(Num::Small(narrow, scale));
    }
    let scaled = value.carrier() * pow10_big(u64::from(scale));
    let mut root = scaled.isqrt_rounded()?;
    let mut out_scale = scale;
    let ten = Magnus::from_u64(10);
    while out_scale > STORED_SCALE {
        let Ok((quotient, remainder)) = root.div_mod_floor(&ten) else {
            return Some(overflow());
        };
        if !remainder.is_zero() {
            break;
        }
        root = quotient;
        out_scale -= 1;
    }
    Some(normalize(root, out_scale))
}

/// Half-even square root of `value` at its own scale; traps on negative inputs.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_sqrt(
    arena: *const super::Arena,
    value: *const u8,
) -> *const u8 {
    let dec = unsafe { load(value) };
    if dec.wide.is_null() {
        if dec.carrier < 0 {
            sqrt_negative::<()>();
        }
        if dec.carrier == 0 {
            return make(arena, 0, dec.scale);
        }
        if let Some(root) =
            radix_runtime_contract::decimal::sqrt_scaled_u128(dec.carrier.unsigned_abs(), dec.scale)
            && let Ok(narrow) = i128::try_from(root)
        {
            return make(arena, narrow, dec.scale);
        }
    }
    let exact = unsafe { num(value) };
    match sqrt_exact_checked(&exact) {
        Some(result) => put(arena, result),
        None => sqrt_negative(),
    }
}

/// Three-way comparison: -1, 0 or 1.
///
/// # Safety
///
/// Both handles came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_compare(
    _arena: *const super::Arena,
    left: *const u8,
    right: *const u8,
) -> i32 {
    match unsafe { order(left, right) } {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

/// Inclusive signed two's-complement carrier range for `bits` in `2..=64`.
fn carrier_range_for_bits(bits: i32) -> Option<(i128, i128)> {
    if !(2..=64).contains(&bits) {
        return None;
    }
    if bits == 64 {
        Some((i128::from(i64::MIN), i128::from(i64::MAX)))
    } else {
        let half = 1_i128 << (bits - 1);
        Some((-half, half - 1))
    }
}

/// The `(bits, target_scale)` carrier of a narrow value rounded half-even, if it fits.
fn stored_narrow_ws(carrier: i128, scale: u32, bits: i32, target_scale: u32) -> Option<i64> {
    let (lo, hi) = carrier_range_for_bits(bits)?;
    let rounded = match scale.cmp(&target_scale) {
        Ordering::Equal => carrier,
        Ordering::Greater => match pow10(scale - target_scale) {
            Some(divisor) => round_half_even_quotient(carrier, divisor)?,
            None => 0,
        },
        Ordering::Less => {
            pow10(target_scale - scale).and_then(|factor| carrier.checked_mul(factor))?
        }
    };
    if !(lo..=hi).contains(&rounded) {
        return None;
    }
    i64::try_from(rounded).ok()
}

/// The `(bits, target_scale)` carrier of an exact value rounded half-even, if it fits.
fn stored_carrier_ws(value: &Num, bits: i32, target_scale: u32) -> Option<i64> {
    let (lo, hi) = carrier_range_for_bits(bits)?;
    match value {
        Num::Small(carrier, scale) => stored_narrow_ws(*carrier, *scale, bits, target_scale),
        Num::Big(carrier, scale) => {
            if *scale > target_scale {
                let rounded = round_half_even_pow10_big(carrier, u64::from(scale - target_scale))
                    .to_i128()?;
                if !(lo..=hi).contains(&rounded) {
                    return None;
                }
                i64::try_from(rounded).ok()
            } else {
                // Beyond `i128` at or below `target_scale` is beyond `i64` once scaled up.
                None
            }
        }
    }
}

/// The `(bits, target_scale)` carrier a handle stores as, if it fits.
///
/// # Safety
///
/// `value` came from this module.
unsafe fn stored_handle_ws(value: *const u8, bits: i32, target_scale: u32) -> Option<i64> {
    let dec = unsafe { load(value) };
    if dec.wide.is_null() {
        stored_narrow_ws(dec.carrier, dec.scale, bits, target_scale)
    } else {
        stored_carrier_ws(&unsafe { num(value) }, bits, target_scale)
    }
}

/// The scale-8 carrier a handle stores as, if it fits.
///
/// # Safety
///
/// `value` came from this module.
unsafe fn stored_handle(value: *const u8) -> Option<i64> {
    unsafe { stored_handle_ws(value, 64, STORED_SCALE) }
}

/// The value rounded half-even to scale 8, as a stored decimal; null when it
/// is outside the `i64` carrier (the caller then calls [`dec_trap_store`]).
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_store(
    arena: *const super::Arena,
    value: *const u8,
) -> *const u8 {
    let dec = unsafe { load(value) };
    if dec.wide.is_null() {
        if dec.scale == STORED_SCALE {
            return match i64::try_from(dec.carrier) {
                Ok(stored) => make_stored(arena, stored),
                Err(_) => std::ptr::null(),
            };
        }
        return match stored_narrow_ws(dec.carrier, dec.scale, 64, STORED_SCALE) {
            Some(stored) => make_stored(arena, stored),
            None => std::ptr::null(),
        };
    }
    match stored_carrier_ws(&unsafe { num(value) }, 64, STORED_SCALE) {
        Some(stored) => make_stored(arena, stored),
        None => std::ptr::null(),
    }
}

/// The value rounded half-even to `decimal[bits, scale]`, or null when it is
/// outside the `bits`-bit signed two's-complement carrier.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_store_ws(
    arena: *const super::Arena,
    value: *const u8,
    bits: i32,
    scale: i32,
) -> *const u8 {
    let Ok(target_scale) = u32::try_from(scale) else {
        return std::ptr::null();
    };
    match unsafe { stored_handle_ws(value, bits, target_scale) } {
        Some(stored) => make(arena, i128::from(stored), target_scale),
        None => std::ptr::null(),
    }
}

/// Text of a decimal value.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_text(
    arena: *const super::Arena,
    value: *const u8,
) -> *const u8 {
    text_new(arena, unsafe { text(value) }.as_bytes())
}

/// End the run with a store trap for a decimal outside its slot.
///
/// # Safety
///
/// `value` came from this module; `suffix` is null or points to `length`
/// readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_trap_store(
    _arena: *const super::Arena,
    value: *const u8,
    suffix: *const u8,
    length: i64,
) -> ! {
    flush();
    let length = usize::try_from(length).unwrap_or(0);
    let bytes = if suffix.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(suffix, length) }
    };
    let message = format!(
        "{}{}",
        unsafe { text(value) },
        String::from_utf8_lossy(bytes)
    );
    exit_trap(&message, TrapKind::ProgramLogic)
}

/// The raw cell carrier of a decimal tensor cell: the value rounded half-even
/// to scale 8 and range-checked as the stored `d64` carrier, which is the
/// `i64` mantissa the device bridge exchanges for a decimal cell. Traps
/// through [`__faber_clif_v1_dec_trap_store`] when the value does not fit.
///
/// # Safety
///
/// `value` came from this module; `suffix` is null or points to `length`
/// readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_cell(
    arena: *const super::Arena,
    value: *const u8,
    suffix: *const u8,
    length: i64,
) -> i64 {
    match unsafe { stored_handle(value) } {
        Some(raw) => raw,
        None => unsafe { __faber_clif_v1_dec_trap_store(arena, value, suffix, length) },
    }
}

/// The raw cell carrier of a parameterized `decimal[bits, scale]` tensor cell.
///
/// # Safety
///
/// `value` came from this module; `suffix` is null or points to `length`
/// readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_cell_ws(
    arena: *const super::Arena,
    value: *const u8,
    bits: i32,
    scale: i32,
    suffix: *const u8,
    length: i64,
) -> i64 {
    let target_scale = u32::try_from(scale).unwrap_or(STORED_SCALE);
    match unsafe { stored_handle_ws(value, bits, target_scale) } {
        Some(raw) => raw,
        None => unsafe { __faber_clif_v1_dec_trap_store(arena, value, suffix, length) },
    }
}

/// Exact order of a decimal rational and a binary64 value; 2 denotes unordered NaN.
/// No conversion or rounding is involved and no decimal slot bound applies.
///
/// # Safety
/// `decimal` is a live decimal handle from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_float_compare(
    _arena: *const super::Arena,
    decimal: *const u8,
    float: f64,
) -> i32 {
    // SAFETY: the caller supplies a live decimal handle.
    let value = unsafe { num(decimal) };
    let order = decimal_float_order(&value, float);
    match order {
        Some(Ordering::Less) => -1,
        Some(Ordering::Equal) => 0,
        Some(Ordering::Greater) => 1,
        None => 2,
    }
}

/// Compare magnitudes by exact cross-products on unbounded integers.
fn decimal_float_order(value: &Num, float: f64) -> Option<Ordering> {
    if float.is_nan() {
        return None;
    }
    if float == f64::INFINITY {
        return Some(Ordering::Less);
    }
    if float == f64::NEG_INFINITY {
        return Some(Ordering::Greater);
    }
    if float == 0.0 {
        return Some(if value.is_zero() {
            Ordering::Equal
        } else if value.is_negative() {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    if value.is_zero() {
        return Some(if float.is_sign_negative() {
            Ordering::Greater
        } else {
            Ordering::Less
        });
    }
    let negative = value.is_negative();
    if negative != float.is_sign_negative() {
        return Some(if negative {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    let bits = float.abs().to_bits();
    let exponent = i32::try_from((bits >> 52) & 0x7ff).unwrap_or(0);
    let fraction = bits & ((1_u64 << 52) - 1);
    let (mantissa, exponent) = if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1_u64 << 52), exponent - 1075)
    };
    // |value| = |carrier| / 10^scale against mantissa * 2^exponent.
    let mut left = value.carrier().abs();
    let mut right = Magnus::from_u64(mantissa) * pow10_big(u64::from(value.scale()));
    let shift = u64::from(exponent.unsigned_abs());
    if exponent >= 0 {
        right = right.shl(shift).unwrap_or_else(|_| overflow());
    } else {
        left = left.shl(shift).unwrap_or_else(|_| overflow());
    }
    let order = left.cmp(&right);
    Some(if negative { order.reverse() } else { order })
}

/// Exact order of an integer and a float: -1, 0, 1, or 2 when unordered.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_int_float_compare(
    _arena: *const super::Arena,
    int: i64,
    float: f64,
) -> i32 {
    if float.is_nan() {
        return 2;
    }
    if float >= 18_446_744_073_709_551_616.0 {
        return -1;
    }
    if float < -9_223_372_036_854_775_808.0 {
        return 1;
    }
    let floor = float.floor();
    #[allow(clippy::cast_possible_truncation)]
    let whole = floor as i128;
    match i128::from(int).cmp(&whole) {
        Ordering::Less => -1,
        Ordering::Greater => 1,
        Ordering::Equal => {
            if float > floor {
                -1
            } else {
                0
            }
        }
    }
}

fn set_status(status: i32) {
    super::PARSE_STATUS.store(status, std::sync::atomic::Ordering::Relaxed);
}

/// The `(bits, target_scale)` carrier of a decimal digit text (`4.2`, `1e-3`, `-7`):
/// `Err(1)` when the text is malformed, `Err(2)` when the rounded carrier does
/// not fit the `bits`-bit signed two's-complement slot.
fn text_carrier_ws(text: &str, bits: i32, target_scale: i32) -> Result<i64, i32> {
    let (lo, hi) = carrier_range_for_bits(bits).ok_or(2)?;
    let (negative, digits) = match text.strip_prefix('-') {
        Some(digits) => (true, digits),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let (mut mantissa, mut exponent, mut seen) = (0_i128, 0_i32, false);
    let mut rest = digits;
    let mut take = |rest: &mut &str, fraction: bool| -> Option<()> {
        while let Some(digit) = rest.chars().next().filter(char::is_ascii_digit) {
            mantissa = mantissa
                .checked_mul(10)?
                .checked_add(i128::from(digit as u8 - b'0'))?;
            if fraction {
                exponent -= 1;
            }
            seen = true;
            *rest = &rest[1..];
        }
        Some(())
    };
    take(&mut rest, false).ok_or(1)?;
    if let Some(fraction) = rest.strip_prefix('.') {
        rest = fraction;
        take(&mut rest, true).ok_or(1)?;
    }
    if let Some(power) = rest.strip_prefix(['e', 'E']) {
        let (sign, power) = match power.strip_prefix('-') {
            Some(power) => (-1_i32, power),
            None => (1_i32, power.strip_prefix('+').unwrap_or(power)),
        };
        let power: i32 = power.parse().map_err(|_| 1)?;
        exponent = exponent
            .checked_add(sign.checked_mul(power).ok_or(1)?)
            .ok_or(1)?;
    } else if !rest.is_empty() {
        return Err(1);
    }
    if !seen {
        return Err(1);
    }
    let mantissa = if negative { -mantissa } else { mantissa };
    let shift = exponent.checked_add(target_scale).ok_or(2)?;
    let carrier = if shift >= 0 {
        let factor = pow10(u32::try_from(shift).map_err(|_| 2)?).ok_or(2)?;
        mantissa.checked_mul(factor).ok_or(2)?
    } else {
        let power = u32::try_from(-i64::from(shift)).map_err(|_| 2)?;
        match pow10(power) {
            Some(divisor) => round_half_even_quotient(mantissa, divisor).ok_or(2)?,
            None => 0,
        }
    };
    if !(lo..=hi).contains(&carrier) {
        return Err(2);
    }
    i64::try_from(carrier).map_err(|_| 2)
}

/// The scale-8 carrier of a decimal digit text (`4.2`, `1e-3`, `-7`):
/// `Err(1)` when the text is malformed, `Err(2)` when the rounded carrier does
/// not fit the `i64` slot.
fn text_carrier(text: &str) -> Result<i64, i32> {
    text_carrier_ws(text, 64, 8)
}

fn from_carrier_scaled(
    arena: *const super::Arena,
    result: Result<i64, i32>,
    target_scale: u32,
) -> *const u8 {
    match result {
        Ok(carrier) => {
            set_status(0);
            make(arena, i128::from(carrier), target_scale)
        }
        Err(status) => {
            set_status(status);
            std::ptr::null()
        }
    }
}

fn from_carrier(arena: *const super::Arena, result: Result<i64, i32>) -> *const u8 {
    match result {
        Ok(carrier) => {
            set_status(0);
            make_stored(arena, carrier)
        }
        Err(status) => {
            set_status(status);
            std::ptr::null()
        }
    }
}

/// An integer converted to a stored `decimal[bits, scale]`; null (status 2)
/// when the scaled value does not fit the `bits`-bit signed carrier.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_dec_from_int_ws(
    arena: *const super::Arena,
    value: i64,
    bits: i32,
    scale: i32,
) -> *const u8 {
    let Ok(target_scale) = u32::try_from(scale) else {
        set_status(2);
        return std::ptr::null();
    };
    let result = carrier_range_for_bits(bits)
        .and_then(|(lo, hi)| {
            let scaled = pow10(target_scale).and_then(|f| i128::from(value).checked_mul(f))?;
            if !(lo..=hi).contains(&scaled) {
                return None;
            }
            i64::try_from(scaled).ok()
        })
        .ok_or(2);
    from_carrier_scaled(arena, result, target_scale)
}

/// A float converted to a stored `decimal[bits, scale]` through its shortest text.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_dec_from_float_ws(
    arena: *const super::Arena,
    value: f64,
    bits: i32,
    scale: i32,
) -> *const u8 {
    let Ok(target_scale) = u32::try_from(scale) else {
        set_status(2);
        return std::ptr::null();
    };
    from_carrier_scaled(
        arena,
        text_carrier_ws(&value.to_string(), bits, scale),
        target_scale,
    )
}

/// A text converted to a stored `decimal[bits, scale]`.
///
/// # Safety
///
/// `text` is a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_from_text_ws(
    arena: *const super::Arena,
    text: *const u8,
    bits: i32,
    scale: i32,
) -> *const u8 {
    let Ok(target_scale) = u32::try_from(scale) else {
        set_status(2);
        return std::ptr::null();
    };
    let source = super::text_str(unsafe { super::text_bytes(text) });
    from_carrier_scaled(arena, text_carrier_ws(&source, bits, scale), target_scale)
}

/// Whether `(bits, scale)` is a valid `decimal[W, S]` descriptor: `2 <= bits <= 64`,
/// `scale >= 0`, and `10^scale <= 2^(bits - 1) - 1`.
fn valid_decimal_descriptor(bits: i32, scale: i32) -> Option<u32> {
    if !(2..=64).contains(&bits) {
        return None;
    }
    let target_scale = u32::try_from(scale).ok()?;
    let max_carrier = (1_u128 << (bits - 1)) - 1;
    let factor = 10_u128.checked_pow(target_scale)?;
    (factor <= max_carrier).then_some(target_scale)
}

/// Reinterpret a `decimal[bits, scale]` stored carrier as its low `bits` raw bit pattern.
/// Traps through [`__faber_clif_v1_dec_trap_store`] when the value does not fit the
/// declared `(bits, scale)` carrier or the descriptor is out of range.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_to_bits_ws(
    arena: *const super::Arena,
    value: *const u8,
    bits: i32,
    scale: i32,
) -> i64 {
    let suffix = radix_runtime_contract::trap::text::d64_store_suffix("conversion");
    let Some(target_scale) = valid_decimal_descriptor(bits, scale) else {
        unsafe {
            __faber_clif_v1_dec_trap_store(
                arena,
                value,
                suffix.as_ptr(),
                i64::try_from(suffix.len()).unwrap_or(0),
            )
        }
    };
    let Some(stored) = (unsafe { stored_handle_ws(value, bits, target_scale) }) else {
        unsafe {
            __faber_clif_v1_dec_trap_store(
                arena,
                value,
                suffix.as_ptr(),
                i64::try_from(suffix.len()).unwrap_or(0),
            )
        }
    };
    let mask = if bits >= 64 {
        u64::MAX
    } else {
        (1_u64 << u32::try_from(bits).unwrap_or(64)) - 1
    };
    (stored.cast_unsigned() & mask).cast_signed()
}

/// Reinterpret a raw `bits`-bit pattern as a signed `decimal[bits, scale]` carrier.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_dec_from_bits_ws(
    arena: *const super::Arena,
    raw: i64,
    bits: i32,
    scale: i32,
) -> *const u8 {
    let shift = 64_u32.saturating_sub(u32::try_from(bits).unwrap_or(64));
    let carrier = (raw << shift) >> shift;
    let target_scale = u32::try_from(scale).unwrap_or(STORED_SCALE);
    make(arena, i128::from(carrier), target_scale)
}

/// An integer converted to a stored decimal; null (status 2) when the scaled
/// value does not fit.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_dec_from_int(
    arena: *const super::Arena,
    value: i64,
) -> *const u8 {
    from_carrier(
        arena,
        i128::from(value)
            .checked_mul(100_000_000)
            .and_then(|carrier| i64::try_from(carrier).ok())
            .ok_or(2),
    )
}

/// A float converted to a stored decimal through its shortest text; null
/// (status 1 or 2) when it is not a decimal number or does not fit.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_dec_from_float(
    arena: *const super::Arena,
    value: f64,
) -> *const u8 {
    from_carrier(arena, text_carrier(&value.to_string()))
}

/// A text converted to a stored decimal; null (status 1 or 2) when malformed
/// or out of range.
///
/// # Safety
///
/// `text` is a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_from_text(
    arena: *const super::Arena,
    text: *const u8,
) -> *const u8 {
    let source = super::text_str(unsafe { super::text_bytes(text) });
    from_carrier(arena, text_carrier(&source))
}

/// A decimal as a float; `narrow` rounds it through `f32`.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_to_float(
    _arena: *const super::Arena,
    value: *const u8,
    narrow: i32,
) -> f64 {
    let value = unsafe { num(value) };
    let float = match &value {
        #[allow(clippy::cast_precision_loss)]
        Num::Small(carrier, scale) if pow10(*scale).is_some() => {
            (*carrier as f64) / (pow10(*scale).unwrap_or(1) as f64)
        }
        // Exact digits through the correctly rounding text parse.
        _ => format!("{}e-{}", value.carrier(), value.scale())
            .parse::<f64>()
            .unwrap_or(f64::NAN),
    };
    if narrow == 0 {
        float
    } else {
        // The runner's round-to-odd narrowing to `f32` is the semantic op.
        #[allow(clippy::cast_possible_truncation)]
        f64::from(float as f32)
    }
}

/// Round the exact decimal to an integer: mode 0 floor, 1 ceil, 2 half-even,
/// 3 truncation. Unbounded.
fn rounded_integer(value: &Num, mode: i32) -> Magnus {
    if let Num::Small(carrier, scale) = value
        && let Some(divisor) = pow10(*scale)
    {
        let quotient = carrier / divisor;
        let remainder = carrier % divisor;
        if remainder == 0 {
            return Magnus::from_i128(quotient);
        }
        let negative = *carrier < 0;
        let step = match mode {
            0 if negative => -1,
            1 if !negative => 1,
            2 => {
                let twice = remainder.unsigned_abs().saturating_mul(2);
                let half = twice.cmp(&divisor.unsigned_abs());
                if half == Ordering::Greater || (half == Ordering::Equal && quotient % 2 != 0) {
                    if negative { -1 } else { 1 }
                } else {
                    0
                }
            }
            _ => 0,
        };
        return Magnus::from_i128(quotient) + Magnus::from_i128(step);
    }
    let carrier = value.carrier();
    let shift = u64::from(value.scale());
    if carrier.is_zero() {
        return Magnus::zero();
    }
    if shift > digits_bound(&carrier) {
        // The magnitude is below a tenth: every mode lands on 0 or +-1.
        return match mode {
            0 if carrier.is_negative() => -Magnus::one(),
            1 if !carrier.is_negative() => Magnus::one(),
            _ => Magnus::zero(),
        };
    }
    let divisor = pow10_big(shift);
    let (floor, rest) = carrier
        .div_mod_floor(&divisor)
        .unwrap_or_else(|_| division());
    if rest.is_zero() {
        return floor;
    }
    match mode {
        0 => floor,
        1 => floor + Magnus::one(),
        3 => {
            if carrier.is_negative() {
                floor + Magnus::one()
            } else {
                floor
            }
        }
        _ => round_half_even_big(&carrier, &divisor),
    }
}

/// A decimal rounded to an unbounded integer without narrowing its exact intermediate to i64.
/// Mode codes are 0 floor, 1 ceil, 2 half-even and 3 truncation.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_from_dec(
    arena: *const super::Arena,
    value: *const u8,
    mode: i32,
) -> *const u8 {
    let integer = rounded_integer(&unsafe { num(value) }, mode);
    set_status(0);
    arena.put_drop(integer).cast::<u8>()
}

/// A decimal rounded to an integer in `[low, high]`: `mode` 0 floor, 1 ceil,
/// 2 half-even, 3 toward zero. Status 4 (out of range) and 0 returned when it
/// does not fit.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_dec_to_int(
    _arena: *const super::Arena,
    value: *const u8,
    mode: i32,
    low: i64,
    high: i64,
) -> i64 {
    let rounded = rounded_integer(&unsafe { num(value) }, mode);
    if rounded < Magnus::from_i64(low) || rounded > Magnus::from_i64(high) {
        set_status(4);
        return 0;
    }
    set_status(0);
    rounded.to_i64().unwrap_or(0)
}

#[cfg(test)]
#[path = "dec_test.rs"]
mod dec_test;
