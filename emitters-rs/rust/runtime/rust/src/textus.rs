//! `textus` scalar helpers for generated Rust (single-codepoint cords).

const SCALAR_INVARIANT_EMPTY: &str = "scalar text invariant: empty";
const SCALAR_INVARIANT_MULTI: &str = "scalar text invariant: multi-scalar";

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
    let len = text.chars().count();
    if start > end || end > len as u128 {
        crate::trap::fail(format_args!("text range {start}‥{end} outside 0‥{len}"));
    }
    let (Ok(start), Ok(end)) = (usize::try_from(start), usize::try_from(end)) else {
        crate::trap::unreachable("window bounds within the length narrow to usize");
    };
    text.chars()
        .skip(start)
        .take(end - start)
        .step_by(step.max(1))
        .collect()
}
