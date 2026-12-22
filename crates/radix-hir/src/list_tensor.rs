//! Shared type and literal facts for bounded list-to-tensor snapshots.

use crate::{HirArrayElement, HirExpression, HirExpressionKind, HirLiteral};
use radix_types::{IndexId, Primitive, Type, TypeId, TypeTable, i64s_from_literal_index};

fn rank_one_literal_dim(index: IndexId, types: &TypeTable) -> Option<i64> {
    match i64s_from_literal_index(index, types)?.as_slice() {
        [dim] => Some(*dim),
        _ => None,
    }
}

/// Whether an alias-peeled type is a bare or sized integer/float scalar.
///
/// This is the bounded padded-snapshot fill predicate, not a general numeric
/// capability query: decimal and wrapped numeric families do not match.
/// The type ID must belong to `types`; this query does not mutate the arena.
///
/// # Panics
///
/// Panics if a traversed type ID is outside `types`.
#[must_use]
pub fn is_numeric_element(ty: TypeId, types: &TypeTable) -> bool {
    matches!(
        normalized_type(ty, types),
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
    )
}

/// Extract shared bounded-snapshot capacity facts without element equality.
/// Returns source element, target element, capacity index, and literal extent
/// only for a numeric bounded source and matching rank-one tensor extent.
/// Keeping equality out lets literal callers perform store admission instead.
fn padded_bound(
    source: TypeId,
    target: TypeId,
    types: &TypeTable,
) -> Option<(TypeId, TypeId, IndexId, i64)> {
    match (
        normalized_type(source, types),
        normalized_type(target, types),
    ) {
        (Type::BoundedArray { element, capacity }, Type::Tensor(target_elem, shape)) => {
            let elem = *element;
            if !is_numeric_element(elem, types) {
                return None;
            }
            let dim = rank_one_literal_dim(*shape, types)?;
            let bound = rank_one_literal_dim(*capacity, types)?;
            (dim == bound).then_some((elem, *target_elem, *capacity, dim))
        }
        _ => None,
    }
}

/// Whether a flat array literal's cells can all adopt a tensor target's
/// element: an integer constant into any numeric element, a float constant
/// into a float element, or a cell already typed exactly as the element.
/// Spreads and placeholder cells never adopt.
///
/// This is the literal-source counterpart of the strict flat-source
/// element rule: an untyped literal meets that rule carrying its constants'
/// default element, so a flat `↦ tensor` of constants needs this per-cell
/// adoption verdict where a named list needs exact elements. A source that is
/// not an expression array literal, and a non-tensor target, never adopt.
/// Cell types peel aliases only; a caller holding inference state that would
/// substitute a cell type must resolve before relying on the exact-typed arm.
/// Analysis admission through this predicate leaves the flat count unchecked:
/// runtime materialization owns the count against the target shape.
#[must_use]
pub fn flat_literal_adopts_tensor_element(
    source: &HirExpression,
    target: TypeId,
    types: &TypeTable,
) -> bool {
    let Type::Tensor(target_elem, _) = normalized_type(target, types) else {
        return false;
    };
    let HirExpressionKind::Array(items) = &source.kind else {
        return false;
    };
    items.iter().all(|item| match item {
        HirArrayElement::Expr(expr) => literal_item_adopts_element(expr, *target_elem, types),
        HirArrayElement::Spread(_) | HirArrayElement::Infer(_) => false,
    })
}

/// Whether one literal cell can adopt the tensor element type: an integer
/// constant into any numeric element, a float constant into a float element,
/// or an expression already typed as exactly the (alias-peeled) element.
pub fn literal_item_adopts_element(
    expr: &HirExpression,
    target_elem: TypeId,
    types: &TypeTable,
) -> bool {
    if static_integer_magnitude(expr).is_some() {
        return is_numeric_element(target_elem, types);
    }
    if static_float_magnitude(expr).is_some() {
        return matches!(
            normalized_type(target_elem, types),
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        );
    }
    expr.ty.is_some_and(|ty| types.equals(ty, target_elem))
}

/// Return `(source_element, extent)` for an eligible bounded padded snapshot.
///
/// Requires numeric source elements equal to the target elements and a literal
/// capacity equal to the tensor's sole extent. Returns `None` for every other
/// pair, including non-tensor targets, symbolic extents, and rank mismatches.
/// This checks types, not the source's current logical length or runtime data.
/// A returned extent may be zero; it is capacity, not observed element count.
/// All IDs must belong to `types`. This returns optional facts only, not a
/// diagnostic explaining refusal.
///
/// # Panics
///
/// Panics if a traversed type or index ID is outside `types`.
#[must_use]
pub fn resolve_bounded_lista_padded_shape(
    source: TypeId,
    target: TypeId,
    types: &TypeTable,
) -> Option<(TypeId, i64)> {
    let (elem, target_elem, _, dim) = padded_bound(source, target, types)?;
    types.equals(elem, target_elem).then_some((elem, dim))
}

/// Return `(source_element, target_element, extent)` for possible literal adoption.
///
/// Uses the same numeric-source and literal rank-one capacity checks as
/// [`resolve_bounded_lista_padded_shape`], but deliberately omits element equality.
/// `None` means those shared checks failed. All IDs must belong to `types`.
///
/// This function receives no HIR: it cannot prove that the source is a literal
/// or that its cells can adopt the target element. The caller must establish
/// both with store rules before admitting the conversion; `Some` alone is not
/// conversion success and does not even require a numeric target element.
///
/// # Panics
///
/// Panics if a traversed type or index ID is outside `types`.
#[must_use]
pub fn padded_literal_facts(
    source: TypeId,
    target: TypeId,
    types: &TypeTable,
) -> Option<(TypeId, TypeId, i64)> {
    let (elem, target_elem, _, dim) = padded_bound(source, target, types)?;
    Some((elem, target_elem, dim))
}

fn normalized_type(mut ty: TypeId, types: &TypeTable) -> &Type {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            resolved => return resolved,
        }
    }
}

fn static_integer_magnitude(source: &HirExpression) -> Option<i128> {
    match &source.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(i128::from(*value)),
        HirExpressionKind::Unary(crate::HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(-i128::from(*value)),
            _ => None,
        },
        _ => None,
    }
}

/// The value of a syntactic float literal (decimal or text form), folded
/// through a leading minus, or `None` for any other expression shape.
/// Infinite and NaN literals reach the caller as values, not `None`.
fn static_float_magnitude(source: &HirExpression) -> Option<f64> {
    match &source.kind {
        HirExpressionKind::Literal(HirLiteral::Infinity) => Some(f64::INFINITY),
        HirExpressionKind::Literal(HirLiteral::NaN) => Some(f64::NAN),
        HirExpressionKind::Literal(
            HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
        ) => Some(*value),
        HirExpressionKind::Unary(crate::HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Infinity) => Some(f64::NEG_INFINITY),
            HirExpressionKind::Literal(HirLiteral::NaN) => Some(f64::NAN),
            HirExpressionKind::Literal(
                HirLiteral::Float(value) | HirLiteral::FloatText { value, .. },
            ) => Some(-*value),
            _ => None,
        },
        _ => None,
    }
}
