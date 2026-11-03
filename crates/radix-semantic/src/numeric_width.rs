//! Semantic API boundary for numeric widths and conversion-hint recognition.
//!
//! Width parsing, policy types, range checks, and interning helpers are owned by
//! `radix_types::numeric_width` and re-exported unchanged here, so resolution and HIR lowering
//! share the same width/policy constructors rather than maintain separate interpretations. The
//! only local logic recognizes rounding-hint spellings. Conversion lowering in `lower::expr`
//! records accepted hints; `passes::typecheck::convert` owns conversion legality.
//! The local predicate is a pure string query: it neither validates operand types nor emits
//! diagnostics, mutates arenas, reads files, or launches processes.

/// Shared width types, diagnostic identities, and lowering helpers from `radix_types`.
///
/// Their contracts and any arena mutation or error callbacks belong to
/// `radix_types::numeric_width`; this re-export adds no semantic validation. In particular, a
/// lowering helper's interned recovery ID must still be paired with its reported issues; an
/// unrecognized name and a recognized but invalid width need not have the same return shape.
pub use radix_types::numeric_width::*;

/// Recognize the supported rounding hints for fractional-to-integer conversions.
///
/// Accepts exactly `floor`, `ceil`, `half_even`, and `trunc`, or the alternate spellings
/// `Floor`, `Ceil`, `HalfEven`, and `Trunc`. The mixed-case form is `HalfEven`, not `Half_even`.
/// Other casing, surrounding whitespace, and unknown spellings return `false`; this function
/// does not normalize input or choose a rounding mode.
///
/// Unlike `is_conversio_radix_hint`, these hints select which integer a fractional value becomes.
/// Recognition alone does not admit a conversion: lowering records the hint and the checker owns
/// the source/target type rules. Conversion-directed assignment can recognize a spelling before
/// its destination type is known, so this predicate must not imply target-family admission.
#[must_use]
pub fn is_float_rounding_hint(marker: &str) -> bool {
    matches!(
        marker,
        "floor" | "Floor" | "ceil" | "Ceil" | "half_even" | "HalfEven" | "trunc" | "Trunc"
    )
}
