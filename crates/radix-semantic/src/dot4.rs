//! Concrete operand classification for the four-lane integer dot primitive.
//!
//! This is a building block only: it does not register or admit a language method.
//! Callers must resolve inferred types and widths before using the result; `None`
//! also covers unresolved types and is not a diagnostic or a generic constraint.

use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable, evaluate_index_dimension};

/// The byte interpretation carried by each operand into integer-dot lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dot4Sign {
    Signed,
    Unsigned,
}

/// Classify a concrete four-lane `i8` or `u8` vector.
///
/// Other shapes, numeric policies and unresolved types are not classified. The
/// vector width is a scalar index, even when authored with bracket syntax.
pub fn concrete_dot4_operand(types: &TypeTable, ty: TypeId) -> Option<Dot4Sign> {
    let Type::Vector(element, width) = types.get(ty) else {
        return None;
    };
    if evaluate_index_dimension(*width, types).ok().flatten() != Some(4) {
        return None;
    }
    match types.get(*element) {
        Type::SizedNumeric(Primitive::Int, NumericWidth::I8) => Some(Dot4Sign::Signed),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U8) => Some(Dot4Sign::Unsigned),
        _ => None,
    }
}

/// Classify both operands independently, including mixed signedness.
///
/// As with [`concrete_dot4_operand`], callers must resolve types before calling;
/// failure does not itself select a diagnostic.
pub fn concrete_dot4_operands(
    types: &TypeTable,
    left: TypeId,
    right: TypeId,
) -> Option<(Dot4Sign, Dot4Sign)> {
    Some((
        concrete_dot4_operand(types, left)?,
        concrete_dot4_operand(types, right)?,
    ))
}

#[cfg(test)]
#[path = "dot4_test.rs"]
mod tests;
