//! `textus` scalar helpers for generated Rust (single-codepoint cords).

const SCALAR_INVARIANT_EMPTY: &str = "scalar text invariant: empty";
const SCALAR_INVARIANT_MULTI: &str = "scalar text invariant: multi-scalar";

/// Extract the leading Unicode scalar from any single-scalar text carrier
/// (`char`, [`crate::TextusN`], [`crate::Ascii`], [`crate::AsciiN`], `str`,
/// `String`, or references to them).
///
/// WHY: `string[1]` / `ascii[1]` lower to `TextusN<1>` / `Ascii` at explicit
/// bindings and signatures, while text iteration and scalar indexing yield
/// `char`. Converting via [`single_scalar`] handles every carrier with zero
/// heap allocation.
pub trait SingleScalar {
    /// Return the first Unicode scalar, or `None` when empty.
    fn single_scalar(&self) -> Option<char>;
}

impl SingleScalar for char {
    #[inline]
    fn single_scalar(&self) -> Option<char> {
        Some(*self)
    }
}

impl<const N: usize> SingleScalar for crate::TextusN<N> {
    #[inline]
    fn single_scalar(&self) -> Option<char> {
        self.as_scalars().first().copied()
    }
}

impl SingleScalar for crate::Ascii {
    #[inline]
    fn single_scalar(&self) -> Option<char> {
        self.as_bytes().first().copied().map(char::from)
    }
}

impl<const N: usize> SingleScalar for crate::AsciiN<N> {
    #[inline]
    fn single_scalar(&self) -> Option<char> {
        self.as_bytes().first().copied().map(char::from)
    }
}

impl SingleScalar for str {
    #[inline]
    fn single_scalar(&self) -> Option<char> {
        self.chars().next()
    }
}

impl SingleScalar for String {
    #[inline]
    fn single_scalar(&self) -> Option<char> {
        self.chars().next()
    }
}

impl<T: SingleScalar + ?Sized> SingleScalar for &T {
    #[inline]
    fn single_scalar(&self) -> Option<char> {
        (**self).single_scalar()
    }
}

/// Read the leading Unicode scalar of a single-scalar text carrier without
/// allocating an intermediate `String`.
#[inline]
#[must_use]
pub fn single_scalar<T: SingleScalar + ?Sized>(value: &T) -> Option<char> {
    value.single_scalar()
}

/// Unicode scalar value for a compile-time-proven single-scalar `textus`/`ascii` cord.
///
/// WHY: chorda interval predicates compare scalar bounds, not lexicographic cords.
/// Typecheck must prove one scalar before this runs.
///
/// # Panics
///
/// Panics if `s` is empty or contains more than one Unicode scalar value.
#[must_use]
pub fn unicode_scalar_value(s: &str) -> u32 {
    let mut chars = s.chars();
    let scalar = chars.next().expect(SCALAR_INVARIANT_EMPTY);
    debug_assert!(chars.next().is_none(), "{SCALAR_INVARIANT_MULTI}");
    scalar as u32
}

/// The stride of a stepped text window `s[a‥b step n]`.
///
/// WHY: a range step is positive and the direction comes from the bounds; a
/// computed step that is zero or negative dies exactly as on the MIR runner
/// (`interval step must be positive`), never clamping to one and never wrapping
/// through an unsigned cast into a huge stride.
///
/// # Panics
///
/// When `step` is zero, negative or wider than `usize`.
#[must_use]
#[track_caller]
pub fn range_step(step: i128) -> usize {
    match usize::try_from(step) {
        Ok(step) if step > 0 => step,
        _ => crate::trap::fail("interval step must be positive"),
    }
}

/// `text[start‥end]` stepped by `step`, counted in Unicode characters.
///
/// WHY: a range index must lie fully inside the text, exactly as on the MIR
/// runner (`text range {start}‥{end} outside 0‥{len}`); it never clamps. An
/// empty range at the end is allowed. `end` is already exclusive (an inclusive
/// range adds one at the call site); `step` is at least one. The bounds stay
/// widened (`u128`) until the range check and narrow only to copy, so an
/// inclusive end advanced past `usize::MAX` reports its exact successor.
///
/// # Panics
///
/// When `start > end` or `end` is past the last character.
#[must_use]
#[track_caller]
pub fn char_window(text: &str, start: u128, end: u128, step: usize) -> String {
    let mut chars = text.chars();
    let mut position = 0_u128;
    let mut result = String::new();
    if start <= end {
        while position < end {
            let Some(ch) = chars.next() else { break };
            if position >= start && (position - start) % step.max(1) as u128 == 0 {
                result.push(ch);
            }
            position += 1;
        }
        if position == end {
            return result;
        }
    }
    let len = position + chars.count() as u128;
    crate::trap::fail(format_args!("text range {start}‥{end} outside 0‥{len}"))
}
