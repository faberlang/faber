//! Integer policy predicates for scalar conversion planning.

use super::{IntKind, IntPolicy, NumericWidth};

/// Identify signed fixed-width integer cells; callers supply an integer width.
pub(super) fn signed_width(width: NumericWidth) -> bool {
    matches!(
        width,
        NumericWidth::I8
            | NumericWidth::I16
            | NumericWidth::I32
            | NumericWidth::I64
            | NumericWidth::SignedBits(_)
    )
}

/// Whether a kind is `wrapping<u64>`, the one word whose pattern the `i64` carrier holds as bits
/// rather than as a value.
pub(super) fn pattern_word(kind: IntKind) -> bool {
    !kind.ranged && kind.policy == IntPolicy::Wrap && kind.width == NumericWidth::U64
}

/// Whether a fixed integer cell's declared interval fits the signed `i64` carrier.
///
/// This range predicate is independent of policy; planning separately requires a trapping target
/// for float/text inputs. A `u64` descriptor's capped upper bound is not its full declared range.
pub(super) fn carrier_exact(kind: IntKind) -> bool {
    kind.ranged || kind.width != NumericWidth::U64
}
