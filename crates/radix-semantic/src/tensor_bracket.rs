//! Carrier and index-list recognition shared by coordinate-bracket consumers.
//!
//! These read-only predicates classify HIR types/expressions; they do not establish integer
//! element types, coordinate arity, or bounds. A positive receiver result and a positive index-list
//! result are independent facts, not proof that those two values can be indexed together.
//! Callers must supply IDs from the accompanying type table, with acyclic aliases. Out-of-range
//! type IDs panic through arena lookup.
//!
//! `passes::typecheck::access` validates index types and distinguishes scalar element
//! places from leading-axis tensor reads; `passes::typecheck::tensor_index` owns literal-bound
//! and slice rules. Unknown rank is not resolved here. Nullable `accipe` calls are a separate operation.
//! MIR place lowering uses list recognition to pass coordinates unchanged or wrap a scalar
//! once in a single-element list. These predicates do not make unchecked HIR safe to lower,
//! rewrite expressions, execute bounds checks, or emit diagnostics or I/O.

use radix_hir::{HirExpression, HirExpressionKind};

use super::{Type, TypeId, TypeTable};

/// Explanation for a scalar tensor index used with a statically known rank other than one.
pub const TENSOR_SCALAR_INDEX_RANK_MSG: &str =
    "tensor scalar index requires rank-1; use a lista<integer> for rank-N";
/// Explanation for a tensor bracket index outside the integer or integer-list forms.
pub const TENSOR_BRACKET_INDEX_MSG: &str =
    "tensor bracket index requires an integer or lista<integer>";

/// Recognize a tensor through aliases and at most one access-marker wrapper.
///
/// `copy`, `own`, `ref`, and `mut` do not change that carrier classification. Does not resolve
/// inference holes or inspect tensor rank; matrices return `false`. A second access marker
/// remains a wrapper and returns `false`. `ty` must belong to `types`, with acyclic aliases.
///
/// # Panics
/// Panics on an out-of-range type ID encountered during normalization.
#[must_use]
pub fn is_tensor_type(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(types.peel_access_marker(ty).1),
        Type::Tensor(_, _)
    )
}

/// Whether `ty` is a coordinate-bracket receiver: a tensor or a matrix.
///
/// The coordinate form (`m[[r, c]]`) is shared; `is_tensor_type` keeps its tensor-only meaning
/// for analyses that distinguish those carriers. Peels aliases and at most one access marker,
/// but does not validate coordinates or resolve inference holes. Further access-marker
/// nesting returns `false`. `ty` must belong to `types`, with acyclic aliases.
///
/// # Panics
/// Panics on an out-of-range type ID encountered during normalization.
#[must_use]
pub fn is_coordinate_bracket_receiver(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(types.peel_access_marker(ty).1),
        Type::Tensor(_, _) | Type::Matrix(_, _)
    )
}

/// Recognize unbounded, bounded, and ranged arrays, recursively following aliases.
///
/// This checks only list shape, not that the elements are integers. Empty/bounded capacity
/// and range details do not change recognition. Access-marker wrappers are not peeled here;
/// unlike receiver normalization, even a single reference around a list returns `false`.
/// Callers needing that normalization must perform it first. `ty` and its alias targets must
/// be valid in `types`, and aliases must be acyclic.
///
/// # Panics
/// Panics on an out-of-range type ID encountered while following aliases.
#[must_use]
pub fn is_bracket_index_list_type(types: &TypeTable, ty: TypeId) -> bool {
    match types.get(ty) {
        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } => true,
        Type::Alias(_, inner) => is_bracket_index_list_type(types, *inner),
        _ => false,
    }
}

/// Whether an index expression is list-shaped at the bracket boundary.
///
/// An inline array literal qualifies even when empty, untyped, or not yet checked.
/// Array syntax takes precedence over `expr.ty`, which is not inspected in that branch.
/// Other expressions qualify only when their `Some(ty)` is list-shaped according to
/// `is_bracket_index_list_type`; `None` returns `false` for those expressions. Any present type
/// inspected here must belong to `types`. Integer elements, rank, and scalar wrapping are
/// responsibilities of the caller, not effects of this predicate. In particular, `false`
/// does not establish a legal scalar coordinate: it also covers missing types and unsupported
/// non-list carriers.
///
/// # Panics
/// Panics if a non-array-literal expression's inspected type or alias target is out of range.
#[must_use]
pub fn is_bracket_index_list_expr(expr: &HirExpression, types: &TypeTable) -> bool {
    // Literal syntax must be recognized before its type is available. Lowering can therefore
    // use the same list/scalar distinction without making this predicate a typechecker.
    matches!(expr.kind, HirExpressionKind::Array(_))
        || expr
            .ty
            .is_some_and(|ty| is_bracket_index_list_type(types, ty))
}
