//! Canonical Latin method-twin tables shared between semantic normalization and Faber re-emission.

use radix_hir::{HirBinOp, HirUnOp};
use radix_intrinsics::IntrinsicId;

/// Value-producing binary spellings, including comparisons that have no in-place twin.
pub const BINARY_TWINS: [(IntrinsicId, HirBinOp); 10] = [
    (IntrinsicId::Added, HirBinOp::Add),
    (IntrinsicId::Subtracted, HirBinOp::Sub),
    (IntrinsicId::Multiplied, HirBinOp::Mul),
    (IntrinsicId::BitAnd, HirBinOp::BitAnd),
    (IntrinsicId::BitOr, HirBinOp::BitOr),
    (IntrinsicId::Flipped, HirBinOp::BitXor),
    (IntrinsicId::Less, HirBinOp::Lt),
    (IntrinsicId::Greater, HirBinOp::Gt),
    (IntrinsicId::AtMost, HirBinOp::LtEq),
    (IntrinsicId::AtLeast, HirBinOp::GtEq),
];

/// Canonical value-producing negation/complement spellings and their operator equivalents.
pub const UNARY_TWINS: [(IntrinsicId, HirUnOp); 2] = [
    (IntrinsicId::Negated, HirUnOp::Neg),
    (IntrinsicId::Complemented, HirUnOp::BitNot),
];

/// Canonical one-argument mutators, represented as read/operate/store sequences.
pub const IN_PLACE_BINARY_TWINS: [(IntrinsicId, HirBinOp); 6] = [
    (IntrinsicId::Add, HirBinOp::Add),
    (IntrinsicId::Subtract, HirBinOp::Sub),
    (IntrinsicId::Multiply, HirBinOp::Mul),
    (IntrinsicId::BitAndAssign, HirBinOp::BitAnd),
    (IntrinsicId::BitOrAssign, HirBinOp::BitOr),
    (IntrinsicId::Flip, HirBinOp::BitXor),
];

/// Canonical zero-argument mutators, represented as unary read/operate/store sequences.
pub const IN_PLACE_UNARY_TWINS: [(IntrinsicId, HirUnOp); 2] = [
    (IntrinsicId::Negate, HirUnOp::Neg),
    (IntrinsicId::Complement, HirUnOp::BitNot),
];

/// Return the canonical value-producing method name corresponding to `x op y`.
#[must_use]
pub fn binary_twin_name(op: HirBinOp) -> Option<&'static str> {
    BINARY_TWINS
        .iter()
        .find_map(|(name, twin_op)| (*twin_op == op).then_some(name.canonical_key()))
}

/// Return the canonical value-producing method name corresponding to `op x`.
#[must_use]
pub fn unary_twin_name(op: HirUnOp) -> Option<&'static str> {
    UNARY_TWINS
        .iter()
        .find_map(|(name, twin_op)| (*twin_op == op).then_some(name.canonical_key()))
}

/// Return the canonical mutating method name corresponding to `x ← x op y`.
#[must_use]
pub fn in_place_binary_twin_name(op: HirBinOp) -> Option<&'static str> {
    IN_PLACE_BINARY_TWINS
        .iter()
        .find_map(|(name, twin_op)| (*twin_op == op).then_some(name.canonical_key()))
}

/// Return the canonical mutating method name corresponding to `x ← op x`.
#[must_use]
pub fn in_place_unary_twin_name(op: HirUnOp) -> Option<&'static str> {
    IN_PLACE_UNARY_TWINS
        .iter()
        .find_map(|(name, twin_op)| (*twin_op == op).then_some(name.canonical_key()))
}
