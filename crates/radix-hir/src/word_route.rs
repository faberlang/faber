//! Shared word-division route facts produced during semantic checking and consumed by emitters.
//!
//! A word operand can determine the zero-divisor failure policy even when range typing gives the
//! enclosing `/` or `%` a plain integer result. Keep the origin test here so every route agrees.

use crate::HirBinOp;
use radix_types::{NumericWidth, Type, TypeId, TypeTable};

/// Policy selected by a modular-word operand for integer division or remainder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum WordDivisionPolicy {
    /// Trap a zero divisor with the modular-word failure rather than the plain integer failure.
    Modular,
}

/// The operation's operand-origin policy and its declared modular-word width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WordRouteFact {
    /// Failure policy selected by the source operand.
    pub policy: WordDivisionPolicy,
    /// Width of the first modular-word operand in source order.
    pub width: NumericWidth,
}

/// Select the shared route for a typed `/` or `%` expression.
///
/// Left is examined before right, matching the runner's operand-origin rule. Access markers and
/// aliases are transparent; other word policies do not select the modular trap.
#[must_use]
pub fn word_route_for_binary(
    op: HirBinOp,
    lhs: Option<TypeId>,
    rhs: Option<TypeId>,
    types: &TypeTable,
) -> Option<WordRouteFact> {
    if !matches!(op, HirBinOp::Div | HirBinOp::Mod) {
        return None;
    }
    [lhs, rhs]
        .into_iter()
        .flatten()
        .find_map(|ty| modular_word_width(types, ty))
        .map(|width| WordRouteFact {
            policy: WordDivisionPolicy::Modular,
            width,
        })
}

fn modular_word_width(types: &TypeTable, ty: TypeId) -> Option<NumericWidth> {
    let (_, mut ty) = types.peel_access_marker(ty);
    for _ in 0..64 {
        match types.get(ty) {
            Type::ModularWord(width) => return Some(*width),
            Type::Alias(_, inner) => {
                let (_, inner) = types.peel_access_marker(*inner);
                ty = inner;
            }
            _ => return None,
        }
    }
    None
}

#[cfg(test)]
#[path = "word_route_test.rs"]
mod tests;
