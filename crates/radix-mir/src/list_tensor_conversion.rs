//! MIR-side admission and shape facts for list-to-tensor conversions.
//!
//! Queries take IDs from the supplied `TypeTable` and, for rectangular literals, borrowed HIR
//! whose leaf types use that same arena. Only alias wrappers are peeled; callers must supply
//! valid IDs and acyclic alias/index graphs. Results are shape facts, borrowed leaves, or typed
//! refusals, not diagnostics or evaluated buffers. Element equality uses `TypeTable::equals`,
//! which can update its comparison cache; only `ensure_list_number_type` adds arena entries.
//! Invalid visited IDs can panic, and alias normalization has no cycle guard. There is no I/O.
//!
//! [`crate::validate`] uses source admission to require the `TensorFromFlat` route. The MIR runner
//! uses concrete target dimensions and the count-failure sentinel below; runtime construction
//! still checks buffer length. HIR-to-MIR lowering in `radix-mir-lower` uses the separate
//! `radix-semantic::list_tensor_conversion` policy, which can also carry symbolic target shapes.
//! This module does not solve those shapes or prove runtime element counts.

use radix_hir::{HirArrayElement, HirExpression, HirExpressionKind};

use crate::figura::i64s_from_literal_index;
use radix_types::{IndexId, Primitive, Type, TypeId, TypeTable};

/// Outcome-ladder label when `structa` rejects a flat buffer against the
/// target `Figura`. This exact wording is a sentinel: the runner recognizes
/// the runtime failure by comparing the message text, so it must stay stable
/// and is never localized.
pub const LIST_TO_TENSOR_STRUCTA_COUNT_MSG: &str =
    radix_runtime_contract::trap::text::TENSOR_CONSTRUCTION_COUNT_MISMATCH;

/// Shape evidence available from a tensor target, independent of its source list.
///
/// A concrete shape is not proof that a buffer has the required number of elements. These
/// queries neither solve inference variables nor preserve a separate symbolic-shape result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ListToTensorShape {
    /// Concrete, nonnegative dimensions in axis order, each representable as `i64`.
    /// Includes evaluable affine/exact-division terms. Empty means rank zero, not unknown;
    /// zero extents are preserved rather than rejected.
    Literal(Vec<i64>),
    /// Concrete dimensions could not be extracted; the flat-list route uses its length as
    /// one runtime extent. Also covers symbolic, invalid-arithmetic, or oversized dimensions,
    /// so this classification alone does not prove that the fallback is executable.
    InferOneD,
}

/// Why a `list ↦ tensor` conversion does not apply to a source/target pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListToTensorError {
    /// The pair is not a list-to-tensor conversion at all (source not a list
    /// or bounded list, target not a tensor).
    NotListToTensor,
    /// The normalized source element is an unbounded array. This check does not classify
    /// bounded or ranged element arrays as nested lists.
    NestedList,
    /// Source and target element types are unequal under `TypeTable::equals`.
    ElementMismatch,
    /// The bounded source element is neither primitive nor sized `number`/`float`.
    /// This route restricts elements to that set for its numeric-zero padding contract.
    NonNumericElement,
    /// Bounded capacity and target shape are not equal rank-one concrete extents fitting
    /// `i64`; symbolic, higher-rank, and unrepresentable extents also reach this refusal.
    CapacityMismatch,
}

/// Borrowed, nonempty rank-two literal analyzed against a concrete tensor target.
///
/// The analyzer establishes the field contracts without evaluating or cloning leaves. Public
/// fields allow caller construction too; the guarantees apply to analyzer-produced values.
/// Type IDs remain local to its `TypeTable`, and references cannot outlive the input HIR.
#[derive(Debug)]
pub struct RectangularListLiteral<'a> {
    /// Target element type, semantically equal to each leaf's recorded type but not
    /// necessarily the same numeric `TypeId`.
    pub leaf_elem: TypeId,
    /// Exactly two target dimensions, `[rows, columns]`, both positive on analyzer success.
    pub dims: Vec<i64>,
    /// Literal leaf expressions in source row order, then column order; never empty on
    /// analyzer success and exactly enough to fill `dims`.
    pub flat_leaves: Vec<&'a HirExpression>,
}

/// Why a list expression is not a rectangular rank-2 literal for a target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RectangularListLiteralError {
    /// The source or a row is not an array literal, or the target is not a tensor.
    NonNestedLiteral,
    /// The tensor target lacks exactly two concrete dimensions representable as `i64`.
    NonLiteralTarget,
    /// The outer literal or one of its rows is empty. Unequal nonempty rows instead use
    /// `RowLengthMismatch`.
    Ragged,
    /// A row's length differs from the target's column count.
    RowLengthMismatch,
    /// Row count differs from the target, or a concrete extent cannot fit `usize`.
    ShapeMismatch,
    /// A row or cell is a spread or inference placeholder rather than an expression.
    Spread,
    /// A cell is not a HIR literal expression; deeper array nesting also fails here.
    NonLiteralLeaf,
    /// A leaf carries no type annotation, so its element type cannot be
    /// checked.
    AbsentLeafType,
    /// A leaf's recorded type is unequal to the target element under `TypeTable::equals`.
    ElementMismatch,
}

/// Classify a target's shape without checking source type or buffer length.
///
/// After alias peeling, non-tensors return `None`. A tensor returns `Literal` when every axis
/// resolves to a nonnegative `i64`, including concrete arithmetic and rank-zero `[]`;
/// otherwise it returns `InferOneD`. No positivity or rank restriction is imposed here.
///
/// # Panics
/// Panics on out-of-range visited type/index IDs. Alias/index graphs must be acyclic and
/// belong to `types`, as described in the module input contract.
#[must_use]
pub fn resolve_list_to_tensor_shape(
    target: TypeId,
    types: &TypeTable,
) -> Option<ListToTensorShape> {
    let Type::Tensor(_, shape_id) = normalized_type(target, types) else {
        return None;
    };
    Some(match i64s_from_literal_index(*shape_id, types) {
        Some(dims) => ListToTensorShape::Literal(dims),
        None => ListToTensorShape::InferOneD,
    })
}

/// Return concrete tensor dimensions, or `None` for a non-tensor or unresolved shape.
///
/// Alias wrappers are transparent; dimensions include evaluable arithmetic, zero extents, and
/// empty rank-zero shapes. Invalid arithmetic and dimensions outside `i64` also yield `None`.
/// The runner uses a substituted static type's dimensions in preference to a shape operand
/// created before generic instantiation, so an earlier one-dimensional fallback is not final.
///
/// # Panics
/// Panics on out-of-range visited type/index IDs. Alias/index graphs must be acyclic.
#[must_use]
pub fn literal_tensor_dims(target: TypeId, types: &TypeTable) -> Option<Vec<i64>> {
    let Type::Tensor(_, shape_id) = normalized_type(target, types) else {
        return None;
    };
    i64s_from_literal_index(*shape_id, types)
}

// The semantic policy can retain declared symbolic dimensions for lowering to place in a
// `TensorFromFlat` shape operand. This policy exposes only concrete dimensions or a flat-length
// fallback; it does not reconstruct a runtime symbolic shape from type parameters.

/// Whether a `list ↦ tensor` conversion applies to this source/target pair,
/// and why not when it does not.
///
/// Admits an unbounded array with an equal tensor element type, or a bounded numeric array
/// with an equal element type and capacity matching the target's single concrete dimension.
/// The nested-list test rejects only normalized `Type::Array` elements, not every array form.
/// For unbounded arrays the target's rank and element count are deliberately unchecked;
/// construction must still verify runtime length. No element conversion is performed.
///
/// # Errors
/// Returns the first failing rule as a `ListToTensorError`. Within the bounded route, nesting
/// and element equality are checked before numeric eligibility and capacity equality.
///
/// # Panics
/// Panics on out-of-range visited type/index IDs. Alias/index graphs must be acyclic.
pub fn validate_list_to_tensor_source(
    source: TypeId,
    target: TypeId,
    types: &TypeTable,
) -> Result<(), ListToTensorError> {
    match (
        normalized_type(source, types),
        normalized_type(target, types),
    ) {
        (Type::Array(source_elem), Type::Tensor(target_elem, _)) => {
            validate_flat_source(*source_elem, *target_elem, types)
        }
        // A bounded `list<T, magnitudo N>` snapshots into a padded
        // `tensor<T, [N]>`: numeric `T` only, and the capacity must equal the
        // rank-1 literal dim so every padded slot is a real fill value.
        (Type::BoundedArray { element, capacity }, Type::Tensor(target_elem, shape)) => {
            let elem = *element;
            validate_flat_source(elem, *target_elem, types)?;
            if !is_numeric_element(elem, types) {
                return Err(ListToTensorError::NonNumericElement);
            }
            let dim = rank_one_literal_dim(*shape, types);
            let capacity = rank_one_literal_dim(*capacity, types);
            if dim.is_none() || dim != capacity {
                return Err(ListToTensorError::CapacityMismatch);
            }
            Ok(())
        }
        _ => Err(ListToTensorError::NotListToTensor),
    }
}

/// Extract one concrete extent, whether from a scalar index or a one-element tuple.
/// Other ranks and unresolved/oversized dimensions yield `None`, so a higher-rank target
/// cannot pass merely because its leading dimension matches a bounded capacity.
fn rank_one_literal_dim(index: IndexId, types: &TypeTable) -> Option<i64> {
    match i64s_from_literal_index(index, types)?.as_slice() {
        [dim] => Some(*dim),
        _ => None,
    }
}

/// Apply the shared element rule before bounded numeric/capacity restrictions.
/// Only an unbounded-array element triggers `NestedList`; other element forms reach equality.
fn validate_flat_source(
    source_elem: TypeId,
    target_elem: TypeId,
    types: &TypeTable,
) -> Result<(), ListToTensorError> {
    if matches!(normalized_type(source_elem, types), Type::Array(_)) {
        return Err(ListToTensorError::NestedList);
    }

    if !types.equals(source_elem, target_elem) {
        return Err(ListToTensorError::ElementMismatch);
    }

    Ok(())
}

/// Whether alias peeling yields an integer or float primitive/sized numeric type.
///
/// These elements support numeric-zero fill for a padded snapshot. Other scalar forms,
/// including modular words and booleans, return `false`; this is not a general numeric trait.
///
/// # Panics
/// Panics on out-of-range visited type IDs. Alias chains must be acyclic.
#[must_use]
pub fn is_numeric_element(ty: TypeId, types: &TypeTable) -> bool {
    matches!(
        normalized_type(ty, types),
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Float)
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
    )
}

/// Extract a bounded numeric source's element type and matching rank-one target extent.
///
/// Both capacity and tensor shape must resolve to the same single `i64` dimension; zero is
/// allowed. Returns the source's element ID and that extent, or `None` for any failed shape,
/// source-kind, or numeric check. This helper does not compare the tensor's element type:
/// call `validate_list_to_tensor_source` as well when full source admission is required.
///
/// # Panics
/// Panics on out-of-range visited type/index IDs. Alias/index graphs must be acyclic.
#[must_use]
pub fn resolve_bounded_list_padded_shape(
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
/// Returns nonempty borrowed leaves in row-major order, with each recorded type equal to
/// the target element under `TypeTable::equals`. Outer/row expression type annotations are
/// not consulted; only structural array nodes and each leaf's type are needed. This proves
/// rectangular shape and recorded element compatibility, not literal payload correctness.
/// The walk neither folds nor evaluates leaves. Its leaf buffer grows from walked input,
/// never from the product of the declared extents.
///
/// # Errors
/// Returns the first `RectangularListLiteralError`. Target shape is checked before source
/// structure; then rows/cells are checked in source order. Empty arrays, shape disagreement,
/// spreads/inference placeholders, nonliteral or untyped leaves, and unequal leaf types fail.
///
/// # Panics
/// Panics on out-of-range visited type/index IDs, including leaf type IDs used for equality.
/// Alias/index graphs must be acyclic and all type IDs must belong to `types`.
pub fn analyze_rectangular_list_literal<'a>(
    expr: &'a HirExpression,
    target: TypeId,
    types: &TypeTable,
) -> Result<RectangularListLiteral<'a>, RectangularListLiteralError> {
    let literal_target = rank_two_literal_target(target, types)?;
    let HirExpressionKind::Array(rows) = &expr.kind else {
        return Err(RectangularListLiteralError::NonNestedLiteral);
    };
    if rows.is_empty() {
        return Err(RectangularListLiteralError::Ragged);
    }
    if rows.len() != literal_target.rows {
        return Err(RectangularListLiteralError::ShapeMismatch);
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

    Ok(RectangularListLiteral {
        leaf_elem: literal_target.elem,
        dims: literal_target.dims,
        flat_leaves,
    })
}

/// A tensor target with two concrete dimensions representable as host lengths.
/// Zero is still allowed here; the nonempty source walk is what excludes it on success.
struct RankTwoLiteralTarget {
    elem: TypeId,
    rows: usize,
    cols: usize,
    dims: Vec<i64>,
}

/// Require a tensor with two concrete `i64` dimensions also fitting `usize`.
/// Target checking precedes source walking so shape failures need not inspect the HIR.
fn rank_two_literal_target(
    target: TypeId,
    types: &TypeTable,
) -> Result<RankTwoLiteralTarget, RectangularListLiteralError> {
    let Type::Tensor(elem, _) = normalized_type(target, types) else {
        return Err(RectangularListLiteralError::NonNestedLiteral);
    };
    let elem = *elem;
    let ListToTensorShape::Literal(dims) = resolve_list_to_tensor_shape(target, types)
        .ok_or(RectangularListLiteralError::NonLiteralTarget)?
    else {
        return Err(RectangularListLiteralError::NonLiteralTarget);
    };
    if dims.len() != 2 {
        return Err(RectangularListLiteralError::NonLiteralTarget);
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
) -> Result<(), RectangularListLiteralError> {
    let HirArrayElement::Expr(row_expr) = row else {
        return Err(RectangularListLiteralError::Spread);
    };
    let HirExpressionKind::Array(cells) = &row_expr.kind else {
        return Err(RectangularListLiteralError::NonNestedLiteral);
    };
    if cells.is_empty() {
        return Err(RectangularListLiteralError::Ragged);
    }
    if cells.len() != expected_cols {
        return Err(RectangularListLiteralError::RowLengthMismatch);
    }

    for cell in cells {
        let HirArrayElement::Expr(leaf) = cell else {
            return Err(RectangularListLiteralError::Spread);
        };
        if !matches!(leaf.kind, HirExpressionKind::Literal(_))
            && !matches!(
                &leaf.kind,
                HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner)
                    if matches!(inner.kind, HirExpressionKind::Literal(radix_hir::HirLiteral::Float(_) | radix_hir::HirLiteral::FloatText { .. }))
            )
        {
            return Err(RectangularListLiteralError::NonLiteralLeaf);
        }
        let leaf_ty = leaf.ty.ok_or(RectangularListLiteralError::AbsentLeafType)?;
        if !types.equals(leaf_ty, target_elem) {
            return Err(RectangularListLiteralError::ElementMismatch);
        }
        flat_leaves.push(leaf);
    }
    Ok(())
}

/// Convert a dimension without truncation; even a valid `i64` extent may exceed host `usize`.
/// Zero passes here but cannot produce a successful nonempty rectangular literal.
fn dim_to_usize(dim: i64) -> Result<usize, RectangularListLiteralError> {
    usize::try_from(dim).map_err(|_| RectangularListLiteralError::ShapeMismatch)
}

/// Find the already-interned unbounded `list<number>` shape-operand carrier.
///
/// Returns a table-local ID, or `None` if that exact array entry is absent; no arena entry is
/// added and alias-equivalent array entries are not searched. `ensure_list_number_type`
/// establishes the carrier when mutable access is available.
#[must_use]
pub fn list_number_type(types: &TypeTable) -> Option<TypeId> {
    types.find_array(types.primitive(Primitive::Int))
}

/// Return the table-local `list<number>` shape carrier, interning it if absent.
///
/// Existing IDs stay unchanged; repeated calls reuse the same array entry. This is the only
/// helper here that extends the type arena, for callers preparing typed shape-list operands.
pub fn ensure_list_number_type(types: &mut TypeTable) -> TypeId {
    let number = types.primitive(Primitive::Int);
    types.ensure_array(number)
}

/// Peel only aliases, not access wrappers or inference solutions, for the policy queries.
/// No cycle detection is performed: valid, acyclic alias chains are an input obligation.
fn normalized_type(mut ty: TypeId, types: &TypeTable) -> &Type {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            resolved => return resolved,
        }
    }
}

#[cfg(test)]
#[path = "list_tensor_conversion_test.rs"]
mod tests;
