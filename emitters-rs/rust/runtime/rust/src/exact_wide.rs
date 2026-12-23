//! Fixed-count limbs for inferred wide powers and product/remainder trees.

use std::fmt;

/// A masked two's-complement value with exactly the limb count selected by codegen.
pub struct WidePower<const N: usize> {
    limbs: [u64; N],
    negative: bool,
    bits: u16,
}

fn multiply<const N: usize>(a: &[u64; N], b: &[u64; N]) -> Option<[u64; N]> {
    let mut out = [0_u64; N];
    for i in 0..N {
        if a[i] == 0 {
            continue;
        }
        let mut carry = 0_u128;
        for j in 0..N - i {
            let value = u128::from(a[i]) * u128::from(b[j]) + u128::from(out[i + j]) + carry;
            out[i + j] = value as u64;
            carry = value >> 64;
        }
        if carry != 0 || (a[i] != 0 && b[N - i..].iter().any(|&x| x != 0)) {
            return None;
        }
    }
    Some(out)
}

fn negate<const N: usize>(limbs: &mut [u64; N], bits: u16) {
    let mut carry = true;
    for limb in limbs.iter_mut() {
        let (value, next) = (!*limb).overflowing_add(u64::from(carry));
        *limb = value;
        carry = next;
    }
    let used = usize::from(bits) % 64;
    if used != 0 {
        limbs[N - 1] &= (1_u64 << used) - 1;
    }
}

/// Compute a wide power with checked fixed-count limbs, preserving the result width.
#[must_use]
pub fn pow_wide<const N: usize>(
    base: i128,
    exponent: i128,
    bits: u16,
    signed: bool,
) -> WidePower<N> {
    if exponent < 0 {
        crate::trap::fail("integer power failed: negative exponent");
    }
    if N == 0 || usize::from(bits).div_ceil(64) != N || bits == 0 {
        crate::trap::fail("integer overflow");
    }
    let mut factor = [0_u64; N];
    let magnitude = base.unsigned_abs();
    factor[0] = magnitude as u64;
    if N > 1 {
        factor[1] = (magnitude >> 64) as u64;
    }
    let mut result = [0_u64; N];
    result[0] = 1;
    let negative = base < 0 && exponent % 2 != 0;
    let mut exp = exponent as u128;
    if exp != 0 && N == 1 && magnitude >> 64 != 0 {
        crate::trap::fail("integer overflow");
    }
    if magnitude > 1 && exp > u128::from(bits) {
        crate::trap::fail("integer overflow");
    }
    while exp != 0 {
        if exp & 1 != 0 {
            result =
                multiply(&result, &factor).unwrap_or_else(|| crate::trap::fail("integer overflow"));
        }
        exp >>= 1;
        if exp != 0 {
            factor =
                multiply(&factor, &factor).unwrap_or_else(|| crate::trap::fail("integer overflow"));
        }
    }
    let sign_bit = usize::from(bits - 1);
    let word = sign_bit / 64;
    let shift = sign_bit % 64;
    let sign_mask = 1_u64 << shift;
    let high = result[word] >> shift;
    let overflow = if signed {
        if negative {
            high > 1
                || (high == 1
                    && (result[word] & (sign_mask - 1) != 0
                        || result[..word].iter().any(|&v| v != 0)))
        } else {
            high != 0
        }
    } else {
        negative || (shift != 63 && result[word] >> (shift + 1) != 0)
    };
    if overflow {
        crate::trap::fail("integer overflow");
    }
    if negative {
        negate(&mut result, bits);
    }
    WidePower {
        limbs: result,
        negative,
        bits,
    }
}

impl<const N: usize> WidePower<N> {
    /// Convert the checked power to the exact signed-magnitude carrier.
    #[must_use]
    pub fn into_product(mut self) -> WideProduct<N> {
        if self.negative {
            negate(&mut self.limbs, self.bits);
        }
        WideProduct {
            limbs: self.limbs,
            negative: self.negative,
        }
    }
}

impl<const N: usize> fmt::Display for WidePower<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut limbs = self.limbs;
        if self.negative {
            negate(&mut limbs, self.bits);
        }
        let mut digits = Vec::new();
        while limbs.iter().any(|&v| v != 0) {
            let mut rem = 0_u128;
            for limb in limbs.iter_mut().rev() {
                let value = (rem << 64) | u128::from(*limb);
                *limb = (value / 10) as u64;
                rem = value % 10;
            }
            digits.push((b'0' + rem as u8) as char);
        }
        if self.negative {
            f.write_str("-")?;
        }
        if digits.is_empty() {
            return f.write_str("0");
        }
        for digit in digits.iter().rev() {
            write!(f, "{digit}")?;
        }
        Ok(())
    }
}

/// An exact signed product stored in a statically selected limb count.
#[derive(Clone, Copy)]
pub struct WideProduct<const N: usize> {
    limbs: [u64; N],
    negative: bool,
}

/// Start an exact fixed-limb product of native signed values.
#[must_use]
pub fn product_wide<const N: usize>(value: i128) -> WideProduct<N> {
    let mut limbs = [0_u64; N];
    let magnitude = value.unsigned_abs();
    if N < 2 {
        crate::trap::fail("integer overflow");
    }
    limbs[0] = magnitude as u64;
    limbs[1] = (magnitude >> 64) as u64;
    WideProduct {
        limbs,
        negative: value < 0,
    }
}

impl<const N: usize> WideProduct<N> {
    /// Copy into a larger exact intermediate without truncation.
    #[must_use]
    pub fn widen<const M: usize>(&self) -> WideProduct<M> {
        assert!(M >= N, "wide integer narrowing is not widening");
        let mut limbs = [0; M];
        limbs[..N].copy_from_slice(&self.limbs);
        WideProduct {
            limbs,
            negative: self.negative,
        }
    }

    /// Compare exact signed magnitudes without narrowing either value.
    #[must_use]
    pub fn cmp_wide(&self, rhs: &Self) -> core::cmp::Ordering {
        let left_negative = self.negative && self.limbs.iter().any(|&limb| limb != 0);
        let right_negative = rhs.negative && rhs.limbs.iter().any(|&limb| limb != 0);
        match (left_negative, right_negative) {
            (true, false) => core::cmp::Ordering::Less,
            (false, true) => core::cmp::Ordering::Greater,
            (negative, _) => {
                let magnitude = self.limbs.iter().rev().cmp(rhs.limbs.iter().rev());
                if negative {
                    magnitude.reverse()
                } else {
                    magnitude
                }
            }
        }
    }

    /// Store in a signed 256-bit local, preserving the full exact value.
    #[must_use]
    #[track_caller]
    pub fn store_i256(&self, at: &str, inferred: &str) -> WideProduct<4> {
        let high = self.limbs.get(3).copied().unwrap_or(0);
        let beyond = self.limbs.iter().skip(4).any(|&limb| limb != 0);
        let sign_bit = 1_u64 << 63;
        let lower_nonzero = self.limbs.iter().take(3).any(|&limb| limb != 0);
        if beyond || high > sign_bit || high == sign_bit && (!self.negative || lower_nonzero) {
            crate::exact::store_failure_named(self, self.negative, "i256", false, at, inferred)
        }
        let mut limbs = [0_u64; 4];
        for (dst, src) in limbs.iter_mut().zip(self.limbs) {
            *dst = src;
        }
        WideProduct {
            limbs,
            negative: self.negative && (high != 0 || lower_nonzero),
        }
    }

    /// Store in an unsigned 256-bit local without discarding high limbs.
    #[must_use]
    #[track_caller]
    pub fn store_u256(&self, at: &str, inferred: &str) -> WideProduct<4> {
        let nonzero = self.limbs.iter().any(|&limb| limb != 0);
        if self.negative && nonzero || self.limbs.iter().skip(4).any(|&limb| limb != 0) {
            crate::exact::store_failure_named(
                self,
                self.negative && nonzero,
                "u256",
                true,
                at,
                inferred,
            )
        }
        let mut limbs = [0_u64; 4];
        for (dst, src) in limbs.iter_mut().zip(self.limbs) {
            *dst = src;
        }
        WideProduct {
            limbs,
            negative: false,
        }
    }

    /// Store in a signed 512-bit local without discarding high limbs.
    #[must_use]
    #[track_caller]
    pub fn store_i512(&self, at: &str, inferred: &str) -> WideProduct<8> {
        let high = self.limbs.get(7).copied().unwrap_or(0);
        let beyond = self.limbs.iter().skip(8).any(|&limb| limb != 0);
        let sign_bit = 1_u64 << 63;
        let lower_nonzero = self.limbs.iter().take(7).any(|&limb| limb != 0);
        if beyond || high > sign_bit || high == sign_bit && (!self.negative || lower_nonzero) {
            crate::exact::store_failure_named(self, self.negative, "i512", false, at, inferred)
        }
        let mut limbs = [0_u64; 8];
        for (dst, src) in limbs.iter_mut().zip(self.limbs) {
            *dst = src;
        }
        WideProduct {
            limbs,
            negative: self.negative && (high != 0 || lower_nonzero),
        }
    }

    /// Store in an unsigned 512-bit local without discarding high limbs.
    #[must_use]
    #[track_caller]
    pub fn store_u512(&self, at: &str, inferred: &str) -> WideProduct<8> {
        let nonzero = self.limbs.iter().any(|&limb| limb != 0);
        if self.negative && nonzero || self.limbs.iter().skip(8).any(|&limb| limb != 0) {
            crate::exact::store_failure_named(
                self,
                self.negative && nonzero,
                "u512",
                true,
                at,
                inferred,
            )
        }
        let mut limbs = [0_u64; 8];
        for (dst, src) in limbs.iter_mut().zip(self.limbs) {
            *dst = src;
        }
        WideProduct {
            limbs,
            negative: false,
        }
    }

    /// Store the exact product in a native slot, trapping with its full value.
    #[must_use]
    #[track_caller]
    pub fn store<T: TryFrom<i128>>(&self, at: &str, inferred: &str) -> T {
        if let Some(value) = self.to_i128().and_then(|v| T::try_from(v).ok()) {
            return value;
        }
        crate::exact::store_failure::<T>(
            self,
            self.negative && self.limbs.iter().any(|&x| x != 0),
            at,
            inferred,
        )
    }

    /// Store a non-negative exact product in an unsigned native slot.
    #[must_use]
    #[track_caller]
    pub fn store_unsigned<T: TryFrom<u128>>(&self, at: &str, inferred: &str) -> T {
        if let Some(value) = self.to_u128().and_then(|v| T::try_from(v).ok()) {
            return value;
        }
        crate::exact::store_failure::<T>(
            self,
            self.negative && self.limbs.iter().any(|&x| x != 0),
            at,
            inferred,
        )
    }

    /// Convert a non-negative value when it fits an unsigned native integer.
    #[must_use]
    pub fn to_u128(&self) -> Option<u128> {
        if self.negative && self.limbs.iter().any(|&x| x != 0)
            || self.limbs.iter().skip(2).any(|&x| x != 0)
        {
            return None;
        }
        Some(
            u128::from(self.limbs.first().copied().unwrap_or(0))
                | (u128::from(self.limbs.get(1).copied().unwrap_or(0)) << 64),
        )
    }

    /// Clamp to an unsigned native upper bound, without a signed intermediate.
    #[must_use]
    pub fn clamp_u128(&self, max: u128) -> u128 {
        if self.negative && self.limbs.iter().any(|&x| x != 0) {
            0
        } else {
            self.to_u128().unwrap_or(u128::MAX).min(max)
        }
    }

    /// Store after checking the declared destination range, not its carrier range.
    #[must_use]
    #[track_caller]
    pub fn store_bounded<T: TryFrom<i128>>(
        &self,
        min: i128,
        max: i128,
        name: &str,
        unsigned: bool,
        at: &str,
        inferred: &str,
    ) -> T {
        if let Some(value) = self.to_i128().filter(|v| *v >= min && *v <= max)
            && let Ok(value) = T::try_from(value)
        {
            return value;
        }
        crate::exact::store_failure_named(
            self,
            self.negative && self.limbs.iter().any(|&x| x != 0),
            name,
            unsigned,
            at,
            inferred,
        )
    }

    /// Convert the exact value when it fits a native signed integer.
    #[must_use]
    pub fn to_i128(&self) -> Option<i128> {
        let magnitude = if self.limbs.iter().skip(2).any(|&x| x != 0) {
            None
        } else {
            Some(
                u128::from(self.limbs.first().copied().unwrap_or(0))
                    | (u128::from(self.limbs.get(1).copied().unwrap_or(0)) << 64),
            )
        };
        magnitude.and_then(|m| {
            if self.negative && m != 0 {
                if m == 1_u128 << 127 {
                    Some(i128::MIN)
                } else {
                    i128::try_from(m).ok().map(|v| -v)
                }
            } else {
                i128::try_from(m).ok()
            }
        })
    }

    /// Reduce the exact value modulo 2^bits.
    #[must_use]
    pub fn wrap_u128(&self, bits: u16) -> u128 {
        assert!((1..=128).contains(&bits));
        let magnitude = u128::from(self.limbs.first().copied().unwrap_or(0))
            | (u128::from(self.limbs.get(1).copied().unwrap_or(0)) << 64);
        let value = if self.negative {
            magnitude.wrapping_neg()
        } else {
            magnitude
        };
        if bits == 128 {
            value
        } else {
            value & ((1_u128 << bits) - 1)
        }
    }

    /// Reduce the exact value modulo 2^bits and interpret the signed result.
    #[must_use]
    pub fn wrap_i128(&self, bits: u16) -> i128 {
        assert!((1..=128).contains(&bits));
        let value = self.wrap_u128(bits);
        if bits == 128 {
            return value as i128;
        }
        let mask = (1_u128 << bits) - 1;
        if value & (1_u128 << (bits - 1)) != 0 {
            (value | !mask) as i128
        } else {
            value as i128
        }
    }

    /// Reduce the exact value into an inclusive range with an i128-sized span.
    #[must_use]
    pub fn wrap_range_i128(self, min: i128, max: i128) -> i128 {
        let span = max
            .checked_sub(min)
            .and_then(|n| n.checked_add(1))
            .expect("range span fits i128");
        assert!(span > 0);
        let value = self.rem_i128(span);
        let bottom = min.rem_euclid(span);
        let offset = if value >= bottom {
            value - bottom
        } else {
            span - (bottom - value)
        };
        min + offset
    }

    /// Clamp the exact value to a destination's signed i128 bounds.
    #[must_use]
    pub fn clamp_i128(&self, min: i128, max: i128) -> i128 {
        match self.to_i128() {
            Some(value) => value.clamp(min, max),
            None if self.negative => min,
            None => max,
        }
    }

    /// Add an unsigned native value without passing through a signed carrier.
    #[must_use]
    pub fn add_u128(self, value: u128) -> Self {
        if N < 2 {
            crate::trap::fail("integer overflow");
        }
        let mut limbs = [0_u64; N];
        limbs[0] = value as u64;
        limbs[1] = (value >> 64) as u64;
        self.add_wide(Self {
            limbs,
            negative: false,
        })
    }

    /// Add a native value without narrowing the fixed-limb intermediate.
    #[must_use]
    pub fn add_i128(self, value: i128) -> Self {
        self.add_wide(product_wide::<N>(value))
    }

    /// Subtract a native value without narrowing, including `i128::MIN`.
    #[must_use]
    pub fn sub_i128(self, value: i128) -> Self {
        self.sub_wide(product_wide::<N>(value))
    }

    /// Add two fixed-limb intermediates without narrowing either operand.
    #[must_use]
    pub fn add_wide(self, rhs: Self) -> Self {
        self.add_signed(rhs, false)
    }

    /// Subtract two fixed-limb intermediates without narrowing either operand.
    #[must_use]
    pub fn sub_wide(self, rhs: Self) -> Self {
        self.add_signed(rhs, true)
    }

    fn add_signed(mut self, mut rhs: Self, subtract: bool) -> Self {
        if subtract && rhs.limbs.iter().any(|&limb| limb != 0) {
            rhs.negative = !rhs.negative;
        }
        if self.negative == rhs.negative {
            let mut carry = false;
            for (left, right) in self.limbs.iter_mut().zip(rhs.limbs) {
                let (sum, c1) = left.overflowing_add(right);
                let (sum, c2) = sum.overflowing_add(u64::from(carry));
                *left = sum;
                carry = c1 || c2;
            }
            if carry {
                crate::trap::fail("integer overflow");
            }
        } else {
            let order = self.limbs.iter().rev().cmp(rhs.limbs.iter().rev());
            let (mut larger, smaller) = if order.is_lt() {
                self.negative = rhs.negative;
                (rhs.limbs, self.limbs)
            } else {
                (self.limbs, rhs.limbs)
            };
            let mut borrow = false;
            for (left, right) in larger.iter_mut().zip(smaller) {
                let (diff, b1) = left.overflowing_sub(right);
                let (diff, b2) = diff.overflowing_sub(u64::from(borrow));
                *left = diff;
                borrow = b1 || b2;
            }
            self.limbs = larger;
            if order.is_eq() {
                self.negative = false;
            }
        }
        self
    }

    /// Take the absolute value without narrowing the magnitude.
    #[must_use]
    pub fn abs_wide(mut self) -> Self {
        self.negative = false;
        self
    }

    /// Negate without narrowing, keeping zero canonical.
    #[must_use]
    pub fn neg_wide(mut self) -> Self {
        if self.limbs.iter().any(|&limb| limb != 0) {
            self.negative = !self.negative;
        }
        self
    }

    /// Shift an exact signed magnitude left without truncating its limbs.
    #[must_use]
    pub fn shl_i128(mut self, count: i128) -> Self {
        if count < 0 {
            crate::trap::fail("negative shift count");
        }
        if self.limbs.iter().all(|&limb| limb == 0) {
            self.negative = false;
            return self;
        }
        if count >= (N as i128) * 64 {
            crate::trap::raise(crate::trap::Trap::ShiftCountTooLarge);
        }
        let words = count as usize / 64;
        let bits = count as usize % 64;
        let mut out = [0_u64; N];
        for (i, &limb) in self.limbs.iter().enumerate() {
            if limb == 0 {
                continue;
            }
            let dest = i + words;
            if dest >= N {
                crate::trap::fail("integer overflow");
            }
            out[dest] |= limb << bits;
            if bits != 0 {
                let high = limb >> (64 - bits);
                if high != 0 {
                    if dest + 1 >= N {
                        crate::trap::fail("integer overflow");
                    }
                    out[dest + 1] |= high;
                }
            }
        }
        self.limbs = out;
        self
    }

    /// Shift left by an exact wide count without narrowing it.
    #[must_use]
    pub fn shl_wide(self, count: Self) -> Self {
        if count.negative && count.limbs.iter().any(|&limb| limb != 0) {
            crate::trap::fail("negative shift count");
        }
        self.shl_i128(count.to_i128().unwrap_or(i128::MAX))
    }

    /// Shift by an exact wide count, including counts larger than i128.
    #[must_use]
    pub fn shr_wide(self, count: Self) -> Self {
        if count.negative && count.limbs.iter().any(|&limb| limb != 0) {
            crate::trap::fail("negative shift count");
        }
        self.shr_i128(count.to_i128().unwrap_or(i128::MAX))
    }

    /// Unmasked arithmetic right shift of an exact signed magnitude.
    #[must_use]
    pub fn shr_i128(mut self, count: i128) -> Self {
        if count < 0 {
            crate::trap::fail("negative shift count");
        }
        let nonzero = self.limbs.iter().any(|&limb| limb != 0);
        if count >= (N as i128) * 64 {
            self.limbs.fill(0);
            if self.negative && nonzero {
                self.limbs[0] = 1;
            } else {
                self.negative = false;
            }
            return self;
        }
        let count = count as usize;
        let words = count / 64;
        let bits = count % 64;
        let discarded = self.limbs[..words].iter().any(|&limb| limb != 0)
            || (bits != 0 && self.limbs[words] & ((1_u64 << bits) - 1) != 0);
        for i in 0..N {
            let source = i + words;
            self.limbs[i] = if source >= N {
                0
            } else {
                (self.limbs[source] >> bits)
                    | if bits != 0 && source + 1 < N {
                        self.limbs[source + 1] << (64 - bits)
                    } else {
                        0
                    }
            };
        }
        if self.negative && discarded {
            self = self.add_i128(-1);
        }
        if self.limbs.iter().all(|&limb| limb == 0) {
            self.negative = false;
        }
        self
    }

    /// Multiply by another native operand without narrowing the product.
    #[must_use]
    pub fn mul_i128(self, value: i128) -> Self {
        self.mul_wide(product_wide::<N>(value))
    }

    /// Multiply fixed-limb intermediates, trapping if the carrier overflows.
    #[must_use]
    pub fn mul_wide(mut self, factor: Self) -> Self {
        self.limbs = multiply(&self.limbs, &factor.limbs)
            .unwrap_or_else(|| crate::trap::fail("integer overflow"));
        self.negative ^= factor.negative;
        self
    }

    fn twos_complement(mut self) -> [u64; N] {
        if self.limbs.last().is_some_and(|limb| limb >> 63 != 0) {
            crate::trap::fail("integer overflow");
        }
        if self.negative {
            for limb in &mut self.limbs {
                *limb = !*limb;
            }
            let mut carry = true;
            for limb in &mut self.limbs {
                let (value, next) = limb.overflowing_add(u64::from(carry));
                *limb = value;
                carry = next;
            }
        }
        self.limbs
    }

    fn from_twos_complement(mut limbs: [u64; N]) -> Self {
        let negative = limbs.last().is_some_and(|limb| limb >> 63 != 0);
        if negative {
            for limb in &mut limbs {
                *limb = !*limb;
            }
            let mut carry = true;
            for limb in &mut limbs {
                let (value, next) = limb.overflowing_add(u64::from(carry));
                *limb = value;
                carry = next;
            }
        }
        Self { limbs, negative }
    }

    /// Apply an infinite two's-complement bitwise AND.
    #[must_use]
    pub fn bitand_wide(self, rhs: Self) -> Self {
        let mut left = self.twos_complement();
        for (a, b) in left.iter_mut().zip(rhs.twos_complement()) {
            *a &= b;
        }
        Self::from_twos_complement(left)
    }

    /// Apply an infinite two's-complement bitwise OR.
    #[must_use]
    pub fn bitor_wide(self, rhs: Self) -> Self {
        let mut left = self.twos_complement();
        for (a, b) in left.iter_mut().zip(rhs.twos_complement()) {
            *a |= b;
        }
        Self::from_twos_complement(left)
    }

    /// Apply an infinite two's-complement bitwise XOR.
    #[must_use]
    pub fn bitxor_wide(self, rhs: Self) -> Self {
        let mut left = self.twos_complement();
        for (a, b) in left.iter_mut().zip(rhs.twos_complement()) {
            *a ^= b;
        }
        Self::from_twos_complement(left)
    }

    /// Apply infinite two's-complement bitwise NOT.
    #[must_use]
    pub fn bitnot_wide(self) -> Self {
        let mut limbs = self.twos_complement();
        for limb in &mut limbs {
            *limb = !*limb;
        }
        Self::from_twos_complement(limbs)
    }

    /// Divide two fixed-limb values, rounding towards minus infinity.
    #[must_use]
    pub fn div_wide(self, divisor: Self) -> Self {
        self.div_rem_wide(divisor).0
    }

    /// Return the floor remainder of two fixed-limb values.
    #[must_use]
    pub fn rem_wide(self, divisor: Self) -> Self {
        self.div_rem_wide(divisor).1
    }

    fn div_rem_wide(self, divisor: Self) -> (Self, Self) {
        if divisor.limbs.iter().all(|&limb| limb == 0) {
            crate::trap::fail("integer division failed");
        }
        let mut quotient = [0_u64; N];
        let mut remainder = [0_u64; N];
        for word in (0..N).rev() {
            for bit in (0..64).rev() {
                let mut carry = (self.limbs[word] >> bit) & 1;
                for limb in &mut remainder {
                    let next = *limb >> 63;
                    *limb = (*limb << 1) | carry;
                    carry = next;
                }
                if carry != 0
                    || remainder
                        .iter()
                        .rev()
                        .cmp(divisor.limbs.iter().rev())
                        .is_ge()
                {
                    let mut borrow = false;
                    for (left, right) in remainder.iter_mut().zip(divisor.limbs) {
                        let (value, b1) = left.overflowing_sub(right);
                        let (value, b2) = value.overflowing_sub(u64::from(borrow));
                        *left = value;
                        borrow = b1 || b2;
                    }
                    quotient[word] |= 1_u64 << bit;
                }
            }
        }
        let opposite = self.negative ^ divisor.negative;
        let nonzero = remainder.iter().any(|&limb| limb != 0);
        if opposite && nonzero {
            let mut carry = true;
            for limb in &mut quotient {
                let (value, next) = limb.overflowing_add(u64::from(carry));
                *limb = value;
                carry = next;
            }
            if carry {
                crate::trap::fail("integer overflow");
            }
            let mut borrow = false;
            for (left, right) in remainder.iter_mut().zip(divisor.limbs) {
                let (value, b1) = right.overflowing_sub(*left);
                let (value, b2) = value.overflowing_sub(u64::from(borrow));
                *left = value;
                borrow = b1 || b2;
            }
        }
        (
            Self {
                limbs: quotient,
                negative: opposite,
            },
            Self {
                limbs: remainder,
                negative: divisor.negative,
            },
        )
    }

    /// Divide exactly by a native signed divisor, rounding towards minus infinity.
    #[must_use]
    pub fn div_i128(mut self, divisor: i128) -> Self {
        if divisor == 0 {
            crate::trap::fail("integer division failed");
        }
        let modulus = divisor.unsigned_abs();
        let mut rem = 0_u128;
        let mut quotient = [0_u64; N];
        for word in (0..N).rev() {
            for bit in (0..64).rev() {
                let mut take = rem >= modulus - rem;
                rem = if take {
                    rem - (modulus - rem)
                } else {
                    rem + rem
                };
                rem += u128::from((self.limbs[word] >> bit) & 1);
                if rem == modulus {
                    rem = 0;
                    take = true;
                }
                if take {
                    quotient[word] |= 1_u64 << bit;
                }
            }
        }
        self.negative ^= divisor < 0;
        if self.negative && rem != 0 {
            let mut carry = true;
            for limb in &mut quotient {
                let (value, next) = limb.overflowing_add(u64::from(carry));
                *limb = value;
                carry = next;
            }
            if carry {
                crate::trap::fail("integer overflow");
            }
        }
        self.limbs = quotient;
        self
    }

    /// Return the floor remainder, preserving the divisor's sign.
    #[must_use]
    pub fn rem_i128(self, divisor: i128) -> i128 {
        if divisor == 0 {
            crate::trap::fail("integer division failed");
        }
        let modulus = divisor.unsigned_abs();
        let mut rem = 0_u128;
        for word in self.limbs.iter().rev() {
            for bit in (0..64).rev() {
                // Double modulo the divisor without overflowing u128.
                rem = if rem >= modulus - rem {
                    rem - (modulus - rem)
                } else {
                    rem + rem
                };
                rem += u128::from((word >> bit) & 1);
                if rem == modulus {
                    rem = 0;
                }
            }
        }
        if rem == 0 {
            return 0;
        }
        if self.negative ^ (divisor < 0) {
            rem = modulus - rem;
        }
        let magnitude = i128::try_from(rem).expect("remainder fits i128");
        if divisor < 0 { -magnitude } else { magnitude }
    }
}

impl<const N: usize> fmt::Display for WideProduct<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut limbs = self.limbs;
        let mut digits = Vec::new();
        while limbs.iter().any(|&v| v != 0) {
            let mut rem = 0_u128;
            for limb in limbs.iter_mut().rev() {
                let value = (rem << 64) | u128::from(*limb);
                *limb = (value / 10) as u64;
                rem = value % 10;
            }
            digits.push((b'0' + rem as u8) as char);
        }
        if self.negative && !digits.is_empty() {
            f.write_str("-")?;
        }
        if digits.is_empty() {
            return f.write_str("0");
        }
        for digit in digits.iter().rev() {
            write!(f, "{digit}")?;
        }
        Ok(())
    }
}
