//! Shared semantic policy for `lista ↦ tensor` conversio.
//!
//! `↦` may construct a tensor from a flat list when the target type witnesses
//! the tensor element type and, when available, a literal `Figura`. Runtime
//! routes still own element-count checking through the same `structa` /
//! `TensorFromFlat` path used by explicit tensor construction.
//!
//! Boundary: everything here is a pure query over a `TypeTable` (and, for the
//! rectangular-literal walk, a borrowed HIR expression). Nothing allocates in
//! a type arena except `ensure_lista_numerus_type`, no diagnostics are
//! reported, and every refusal is a typed `Option`/`Result` value the caller
//! turns into its own diagnostic. Two consumers share this copy: the MIR
//! runner (conversio and `TensorFromFlat` execution) and MIR validation.
//! HIR→MIR lowering uses the equivalent policy copy in `radix-semantic`,
//! which additionally resolves symbolic shapes; see the note above
//! `validate_lista_to_tensor_source`.

use radix_hir::{HirArrayElement, HirExpression, HirExpressionKind};

use crate::figura::i64s_from_literal_index;
use radix_types::{IndexId, Primitive, Type, TypeId, TypeTable};

/// Outcome-ladder label when `structa` rejects a flat buffer against the
/// target `Figura`. This exact wording is a sentinel: the runner recognizes
/// the runtime failure by comparing the message text, so it must stay stable
/// and is never localized.
pub const LISTA_TO_TENSOR_STRUCTA_COUNT_MSG: &str =
    "tensor structa element count does not match shape";

/// The shape a `lista ↦ tensor` conversion can witness for its target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ListaToTensorShape {
    /// Every axis of the target `Figura` is a compile-time literal.
    Literal(Vec<i64>),
    /// No literal shape is available; the only provable fact is that the
    /// result is a flat, one-dimensional row of the list (its length becomes
    /// the extent at runtime).
    InferOneD,
}

/// Why a `lista ↦ tensor` conversion does not apply to a source/target pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListaToTensorError {
    /// The pair is not a list-to-tensor conversion at all (source not a list
    /// or bounded list, target not a tensor).
    NotListaToTensor,
    /// The source is a list of lists; only a flat list may convert.
    NestedLista,
    /// The list's element type differs from the tensor's element type.
    ElementMismatch,
    /// A bounded-list padded snapshot admits numeric element types only:
    /// every padded slot must be a real fill value (zero), never
    /// uninitialized memory, which only a numeric zero can promise.
    NonNumericElement,
    /// A bounded-list padded snapshot requires the bounded capacity to equal
    /// the rank-1 literal dim, so the padding fills exactly the declared
    /// extent.
    CapacityMismatch,
}

/// A walked rectangular rank-2 list literal: the leaf element type, the
/// literal dims it must fill, and the leaves in row-major order.
#[derive(Debug)]
pub struct RectangularListaLiteral<'a> {
    /// The target tensor's element type every leaf must already have.
    pub leaf_elem: TypeId,
    /// The literal `[rows, cols]` dims of the target.
    pub dims: Vec<i64>,
    /// The literal leaf expressions, row-major; `rows * cols` of them.
    pub flat_leaves: Vec<&'a HirExpression>,
}

/// Why a list expression is not a rectangular rank-2 literal for a target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RectangularListaLiteralError {
    /// The expression is not a nested list literal (or the target is not a
    /// tensor).
    NonNestedLiteral,
    /// The target tensor has no literal rank-2 shape.
    NonLiteralTarget,
    /// An empty row or column list: no extent can be inferred.
    Ragged,
    /// A row's length differs from the target's column count.
    RowLengthMismatch,
    /// The row count differs from the target's literal row count.
    ShapeMismatch,
    /// A spread element appears where a literal cell is required.
    Spread,
    /// A cell is not a literal expression.
    NonLiteralLeaf,
    /// A leaf carries no type annotation, so its element type cannot be
    /// checked.
    AbsentLeafType,
    /// A leaf's type differs from the target element type.
    ElementMismatch,
}

/// The shape a `lista ↦ tensor` conversion can witness for `target`.
///
/// `Some(Literal(dims))` when the target tensor's `Figura` is a compile-time
/// literal (rank-1 `[n]` and rank-2 `[r, c]` alike); `Some(InferOneD)` for a
/// tensor target whose shape is not literal; `None` when `target` is not a
/// tensor type at all.
#[must_use]
pub fn resolve_lista_to_tensor_shape(
    target: TypeId,
    types: &TypeTable,
) -> Option<ListaToTensorShape> {
    let Type::Tensor(_, shape_id) = normalized_type(target, types) else {
        return None;
    };
    Some(match i64s_from_literal_index(*shape_id, types) {
        Some(dims) => ListaToTensorShape::Literal(dims),
        None => ListaToTensorShape::InferOneD,
    })
}

/// Literal dims of a tensor type, when every axis is compile-time known.
///
/// Runners use this to recover the authoritative shape from a substituted
/// static type when the lowered shape operand was built before generic
/// instantiation (the `InferOneD` fallback for parametric targets).
#[must_use]
pub fn literal_tensor_dims(target: TypeId, types: &TypeTable) -> Option<Vec<i64>> {
    let Type::Tensor(_, shape_id) = normalized_type(target, types) else {
        return None;
    };
    i64s_from_literal_index(*shape_id, types)
}

// Divergence from the radix-semantic policy copy: the semantic resolver
// additionally carries declared symbolic targets (`[T, D]`, every dim a
// literal or `magnitudo` param) as a symbolic shape that lowering bakes
// into the `TensorFromFlat` shape operand. This runner copy keeps the
// two-arm ladder because runner resolution happens on post-finalization
// (concrete) types — a symbolic target reaching here has no executable
// shape, so the one-dimensional flat-length fallback stays its answer.

/// Whether a `lista ↦ tensor` conversion applies to this source/target pair,
/// and why not when it does not.
///
/// Two source shapes are admitted: a flat `lista<T>` whose element type
/// equals the tensor element type, and a bounded `lista<T, magnitudo N>`
/// whose numeric element type matches and whose capacity equals the target's
/// rank-1 literal dim (the padded-snapshot route; see
/// [`resolve_bounded_lista_padded_shape`]).
///
/// # Errors
/// Returns the first failing rule as a [`ListaToTensorError`]; see the
/// variants for the exact refusal.
pub fn validate_lista_to_tensor_source(
    source: TypeId,
    target: TypeId,
    types: &TypeTable,
) -> Result<(), ListaToTensorError> {
    match (
        normalized_type(source, types),
        normalized_type(target, types),
    ) {
        (Type::Array(source_elem), Type::Tensor(target_elem, _)) => {
            validate_flat_source(*source_elem, *target_elem, types)
        }
        // A bounded `lista<T, magnitudo N>` snapshots into a padded
        // `tensor<T, [N]>`: numeric `T` only, and the capacity must equal the
        // rank-1 literal dim so every padded slot is a real fill value.
        (Type::BoundedArray { element, capacity }, Type::Tensor(target_elem, shape)) => {
            let elem = *element;
            validate_flat_source(elem, *target_elem, types)?;
            if !is_numeric_element(elem, types) {
                return Err(ListaToTensorError::NonNumericElement);
            }
            let dim = rank_one_literal_dim(*shape, types);
            let capacity = rank_one_literal_dim(*capacity, types);
            if dim.is_none() || dim != capacity {
                return Err(ListaToTensorError::CapacityMismatch);
            }
            Ok(())
        }
        _ => Err(ListaToTensorError::NotListaToTensor),
    }
}

/// The single literal extent of a rank-1 index; `None` for any other rank, so a
/// `[N, M]` target never passes for its leading dim alone.
fn rank_one_literal_dim(index: IndexId, types: &TypeTable) -> Option<i64> {
    match i64s_from_literal_index(index, types)?.as_slice() {
        [dim] => Some(*dim),
        _ => None,
    }
}

/// The flat-list rule shared by both routes: the element type must be the
/// tensor's, and the list must be flat (no list of lists).
fn validate_flat_source(
    source_elem: TypeId,
    target_elem: TypeId,
    types: &TypeTable,
) -> Result<(), ListaToTensorError> {
    if matches!(normalized_type(source_elem, types), Type::Array(_)) {
        return Err(ListaToTensorError::NestedLista);
    }

    if !types.equals(source_elem, target_elem) {
        return Err(ListaToTensorError::ElementMismatch);
    }

    Ok(())
}

/// Whether a type is a numeric scalar eligible as a padded-tensor element
/// (fill contract: zero is a real value, not uninitialized memory).
#[must_use]
pub fn is_numeric_element(ty: TypeId, types: &TypeTable) -> bool {
    matches!(
        normalized_type(ty, types),
        Type::Primitive(Primitive::Numerus | Primitive::Fractus)
            | Type::SizedNumeric(Primitive::Numerus | Primitive::Fractus, _)
    )
}

/// Padded-snapshot facts for a bounded list: the element type and the literal
/// bound `N`, when `source` is a numeric bounded lista whose capacity matches
/// the rank-1 literal dim of the tensor `target`. `None` for any other pair;
/// use [`validate_lista_to_tensor_source`] when the refusal reason matters.
#[must_use]
pub fn resolve_bounded_lista_padded_shape(
    source: TypeId,
    target: TypeId,
    types: &TypeTable,
) -> Option<(TypeId, i64)> {
    match (
        normalized_type(source, types),
        normalized_type(target, types),
    ) {
        (Type::BoundedArray { element, capacity }, Type::Tensor(_, shape)) => {
            let elem = *element;
            if !is_numeric_element(elem, types) {
                return None;
            }
            let dim = rank_one_literal_dim(*shape, types)?;
            let capacity = rank_one_literal_dim(*capacity, types)?;
            (dim == capacity).then_some((elem, dim))
        }
        _ => None,
    }
}

/// Walk a rank-2 list literal against a literal `[rows, cols]` tensor target.
///
/// On success the leaves are returned in row-major order with their types
/// checked against the target element. The walk itself proves shape and
/// element compatibility; it does not fold or evaluate the leaves.
///
/// # Errors
/// Returns the first failing rule as a [`RectangularListaLiteralError`]:
/// non-list or non-literal input, a non-literal or non-rank-2 target, a row
/// count or row length that disagrees with the target, a spread, a
/// non-literal or untyped leaf, or an element mismatch.
pub fn analyze_rectangular_lista_literal<'a>(
    expr: &'a HirExpression,
    target: TypeId,
    types: &TypeTable,
) -> Result<RectangularListaLiteral<'a>, RectangularListaLiteralError> {
    let literal_target = rank_two_literal_target(target, types)?;
    let HirExpressionKind::Array(rows) = &expr.kind else {
        return Err(RectangularListaLiteralError::NonNestedLiteral);
    };
    if rows.is_empty() {
        return Err(RectangularListaLiteralError::Ragged);
    }
    if rows.len() != literal_target.rows {
        return Err(RectangularListaLiteralError::ShapeMismatch);
    }

    // Capacity from the walked leaves only — declared dims are untrusted
    // input and must never size an allocation.
    let mut flat_leaves = Vec::new();
    for row in rows {
        collect_literal_row_leaves(
            row,
            literal_target.cols,
            literal_target.elem,
            types,
            &mut flat_leaves,
        )?;
    }

    Ok(RectangularListaLiteral {
        leaf_elem: literal_target.elem,
        dims: literal_target.dims,
        flat_leaves,
    })
}

/// A tensor target with a literal rank-2 shape: element type plus `rows` and
/// `cols` as `usize`.
struct RankTwoLiteralTarget {
    elem: TypeId,
    rows: usize,
    cols: usize,
    dims: Vec<i64>,
}

/// Resolve `target` to a literal rank-2 shape, refusing anything less
/// literal (non-tensor, non-literal shape, or a rank other than 2).
fn rank_two_literal_target(
    target: TypeId,
    types: &TypeTable,
) -> Result<RankTwoLiteralTarget, RectangularListaLiteralError> {
    let Type::Tensor(elem, _) = normalized_type(target, types) else {
        return Err(RectangularListaLiteralError::NonNestedLiteral);
    };
    let elem = *elem;
    let ListaToTensorShape::Literal(dims) = resolve_lista_to_tensor_shape(target, types)
        .ok_or(RectangularListaLiteralError::NonLiteralTarget)?
    else {
        return Err(RectangularListaLiteralError::NonLiteralTarget);
    };
    if dims.len() != 2 {
        return Err(RectangularListaLiteralError::NonLiteralTarget);
    }
    let rows = dim_to_usize(dims[0])?;
    let cols = dim_to_usize(dims[1])?;
    Ok(RankTwoLiteralTarget {
        elem,
        rows,
        cols,
        dims,
    })
}

/// Walk one row: it must be a list literal of exactly `expected_cols`
/// literal leaves, each already typed as the target element. Appends the
/// leaves to `flat_leaves` in order.
fn collect_literal_row_leaves<'a>(
    row: &'a HirArrayElement,
    expected_cols: usize,
    target_elem: TypeId,
    types: &TypeTable,
    flat_leaves: &mut Vec<&'a HirExpression>,
) -> Result<(), RectangularListaLiteralError> {
    let HirArrayElement::Expr(row_expr) = row else {
        return Err(RectangularListaLiteralError::Spread);
    };
    let HirExpressionKind::Array(cells) = &row_expr.kind else {
        return Err(RectangularListaLiteralError::NonNestedLiteral);
    };
    if cells.is_empty() {
        return Err(RectangularListaLiteralError::Ragged);
    }
    if cells.len() != expected_cols {
        return Err(RectangularListaLiteralError::RowLengthMismatch);
    }

    for cell in cells {
        let HirArrayElement::Expr(leaf) = cell else {
            return Err(RectangularListaLiteralError::Spread);
        };
        if !matches!(leaf.kind, HirExpressionKind::Literal(_)) {
            return Err(RectangularListaLiteralError::NonLiteralLeaf);
        }
        let leaf_ty = leaf
            .ty
            .ok_or(RectangularListaLiteralError::AbsentLeafType)?;
        if !types.equals(leaf_ty, target_elem) {
            return Err(RectangularListaLiteralError::ElementMismatch);
        }
        flat_leaves.push(leaf);
    }
    Ok(())
}

/// A dim as `usize`; a negative dim can never size a row or column.
fn dim_to_usize(dim: i64) -> Result<usize, RectangularListaLiteralError> {
    usize::try_from(dim).map_err(|_| RectangularListaLiteralError::ShapeMismatch)
}

/// The `lista<numerus>` type used as the shape-list carrier of shape
/// construction, when the arena already holds it.
#[must_use]
pub fn lista_numerus_type(types: &TypeTable) -> Option<TypeId> {
    types.find_array(types.primitive(Primitive::Numerus))
}

/// The `lista<numerus>` shape-list type, inserted into the arena when absent.
/// Lowering calls this before building a shape operand that must name it.
pub fn ensure_lista_numerus_type(types: &mut TypeTable) -> TypeId {
    let numerus = types.primitive(Primitive::Numerus);
    types.ensure_array(numerus)
}

/// Peel alias chains to the underlying type. Aliases are transparent for
/// every rule in this module.
fn normalized_type(mut ty: TypeId, types: &TypeTable) -> &Type {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            resolved => return resolved,
        }
    }
}

#[cfg(test)]
#[path = "lista_tensor_conversio_test.rs"]
mod tests;
