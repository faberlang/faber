//! Shared semantic policy for `lista ↦ tensor` conversion.
//!
//! `↦` may construct a tensor from a flat list when the target type witnesses
//! the tensor element type and, when available, a literal `Figura`. Runtime
//! routes still own element-count checking through the same `structa` /
//! `TensorFromFlat` path used by explicit tensor construction.

use radix_hir::{HirArrayElement, HirExpression, HirExpressionKind};

use crate::figura::i64s_from_literal_index;
use radix_types::{IndexExpr, IndexId, Primitive, RuntimeExtentId, Type, TypeId, TypeTable};

/// Outcome-ladder label when `structa` rejects a flat buffer against the target `Figura`.
pub const LIST_TO_TENSOR_STRUCTURE_COUNT_MSG: &str =
    "tensor conversion element count does not match shape";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ListToTensorShape {
    Literal(Vec<i64>),
    /// Declared shape whose every dim is a literal, generic expression, or
    /// runtime-origin extent: rank is known even when values are not.
    Symbolic {
        shape: IndexId,
        rank: usize,
    },
    /// A tuple shape with exactly one inference hole: the known dims in order,
    /// `None` at the hole. The hole is solved from the flat element count.
    Holes(Vec<Option<i64>>),
    InferOneD,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListToTensorError {
    NotListToTensor,
    NestedList,
    ElementMismatch,
}

#[derive(Debug)]
pub struct RectangularListLiteral<'a> {
    pub leaf_elem: TypeId,
    pub dims: Vec<i64>,
    pub flat_leaves: Vec<&'a HirExpression>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RectangularListLiteralError {
    NotNestedLiteral,
    NonLiteralTarget,
    Ragged,
    RowLengthMismatch,
    ShapeMismatch,
    Spread,
    NonLiteralLeaf,
    MissingLeafType,
    ElementMismatch,
}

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
        None => match symbolic_shape_rank(*shape_id, types) {
            Some(rank) => ListToTensorShape::Symbolic {
                shape: *shape_id,
                rank,
            },
            None => match single_hole_shape(*shape_id, types) {
                Some(dims) => ListToTensorShape::Holes(dims),
                None => ListToTensorShape::InferOneD,
            },
        },
    })
}

/// A tuple shape of literal dims with exactly one inference hole, as the
/// carrier's `structa_with_holes` operand (`None` at the hole).
fn single_hole_shape(shape: IndexId, types: &TypeTable) -> Option<Vec<Option<i64>>> {
    let IndexExpr::Tuple(dims) = types.get_index(shape) else {
        return None;
    };
    let mut holes = 0;
    let mut out = Vec::with_capacity(dims.len());
    for dim in dims {
        if matches!(types.get_index(*dim), IndexExpr::Infer(_)) {
            holes += 1;
            out.push(None);
        } else {
            let value = radix_types::evaluate_index_dimension(*dim, types).ok()??;
            out.push(Some(i64::try_from(value).ok()?));
        }
    }
    (holes == 1).then_some(out)
}

/// Rank of a shape whose every dim is declared — a literal, a `size` param,
/// or a runtime-origin extent (`[2, size n]`). Inference holes and
/// unspecified shapes declare no rank; they stay one-dimensional inferences.
fn symbolic_shape_rank(shape: IndexId, types: &TypeTable) -> Option<usize> {
    match types.get_index(shape) {
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Divide { .. }
            if valid_declared_dimension(shape, types) =>
        {
            Some(1)
        }
        IndexExpr::Tuple(dims) => dims
            .iter()
            .all(|dim| valid_declared_dimension(*dim, types))
            .then_some(dims.len()),
        _ => None,
    }
}

fn valid_declared_dimension(index: IndexId, types: &TypeTable) -> bool {
    match types.get_index(index) {
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. } => true,
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            valid_declared_dimension(*base, types)
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            valid_declared_dimension(*lhs, types) && valid_declared_dimension(*rhs, types)
        }
        IndexExpr::Divide { numerator, .. } => valid_declared_dimension(*numerator, types),
        IndexExpr::Tuple(_) | IndexExpr::Infer(_) | IndexExpr::Unspecified => false,
    }
}

/// Every dim of a declared shape renders as an in-scope Rust read — literals
/// and binding-keyed runtime extents (`[2, size n]`, `[size (n - 1)]`).
/// `size` params and expression-keyed extents have no in-scope value at the
/// use site, so such targets keep the flat-length fallback emit.
#[must_use]
pub fn shape_reads_in_scope_bindings(shape: IndexId, types: &TypeTable) -> bool {
    match types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims
            .iter()
            .all(|dim| dim_reads_in_scope_bindings(*dim, types, 0)),
        single => dim_reads_in_scope_bindings_from(single, types, 0),
    }
}

fn dim_reads_in_scope_bindings(index: IndexId, types: &TypeTable, depth: usize) -> bool {
    if depth > types.index_count() {
        return false;
    }
    dim_reads_in_scope_bindings_from(types.get_index(index), types, depth)
}

fn dim_reads_in_scope_bindings_from(expr: &IndexExpr, types: &TypeTable, depth: usize) -> bool {
    match expr {
        IndexExpr::Literal(_)
        | IndexExpr::Runtime(
            RuntimeExtentId::ScalarBinding(_)
            | RuntimeExtentId::TensorBindingAxis { .. }
            | RuntimeExtentId::TensorFieldAxis { .. },
        ) => true,
        IndexExpr::Affine { base, .. }
        | IndexExpr::Scale { base, .. }
        | IndexExpr::Divide {
            numerator: base, ..
        } => dim_reads_in_scope_bindings(*base, types, depth + 1),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            dim_reads_in_scope_bindings(*lhs, types, depth + 1)
                && dim_reads_in_scope_bindings(*rhs, types, depth + 1)
        }
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Tuple(_)
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => false,
    }
}

/// # Errors
pub fn validate_list_to_tensor_source(
    source: TypeId,
    target: TypeId,
    types: &TypeTable,
) -> Result<(), ListToTensorError> {
    let (source_elem, target_elem) = match (
        normalized_type(source, types),
        normalized_type(target, types),
    ) {
        (Type::Array(source_elem), Type::Tensor(target_elem, _)) => (*source_elem, *target_elem),
        _ => return Err(ListToTensorError::NotListToTensor),
    };

    if matches!(normalized_type(source_elem, types), Type::Array(_)) {
        return Err(ListToTensorError::NestedList);
    }

    if !types.equals(source_elem, target_elem) {
        return Err(ListToTensorError::ElementMismatch);
    }

    Ok(())
}

/// # Errors
pub fn analyze_rectangular_list_literal<'a>(
    expr: &'a HirExpression,
    target: TypeId,
    types: &TypeTable,
) -> Result<RectangularListLiteral<'a>, RectangularListLiteralError> {
    let literal_target = rank_two_literal_target(target, types)?;
    let HirExpressionKind::Array(rows) = &expr.kind else {
        return Err(RectangularListLiteralError::NotNestedLiteral);
    };
    if rows.is_empty() {
        return Err(RectangularListLiteralError::Ragged);
    }
    if rows.len() != literal_target.rows {
        return Err(RectangularListLiteralError::ShapeMismatch);
    }

    // Capacity from the walked leaves only — declared dims are untrusted
    // input and must never size an allocation (SEC-A6).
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

/// Flat literal `[a, b, ..]` converted to a literal-shape rank-1 tensor.
/// Leaves keep their own types: the emitter casts each one to `leaf_elem`
/// (an unannotated `1.0` is `f64` at a `tf32` target).
#[derive(Debug)]
pub struct RankOneListLiteral<'a> {
    pub leaf_elem: TypeId,
    pub dims: Vec<i64>,
    pub leaves: Vec<&'a HirExpression>,
}

/// Recognize a flat array literal whose element count equals the single
/// literal extent of a rank-1 tensor target. Returns `None` for every other
/// shape so callers keep their existing routes.
#[must_use]
pub fn analyze_rank_one_list_literal<'a>(
    expr: &'a HirExpression,
    target: TypeId,
    types: &TypeTable,
) -> Option<RankOneListLiteral<'a>> {
    let HirExpressionKind::Array(elements) = &expr.kind else {
        return None;
    };
    let ListToTensorShape::Literal(dims) = resolve_list_to_tensor_shape(target, types)? else {
        return None;
    };
    if dims.len() != 1 || usize::try_from(dims[0]).ok()? != elements.len() {
        return None;
    }
    let leaf_elem = tensor_element(target, types).ok()?;
    let leaves = elements
        .iter()
        .map(|element| match element {
            HirArrayElement::Expr(leaf) if !matches!(leaf.kind, HirExpressionKind::Array(_)) => {
                Some(leaf)
            }
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    Some(RankOneListLiteral {
        leaf_elem,
        dims,
        leaves,
    })
}

/// A flat array literal `[a, b, ..]` at a fully literal tensor target of any
/// rank. Leaves keep their own types: the emitter casts each one to
/// `leaf_elem` (an unannotated `1.0` is `f64` at a `tf32` target). The leaf
/// count is not a precondition: the shape-carrying constructor keeps the
/// runtime count contract, so a mismatch traps exactly like a named flat
/// list instead of reaching the raw-cast fallback.
#[derive(Debug)]
pub struct FlatListLiteral<'a> {
    pub leaf_elem: TypeId,
    pub dims: Vec<i64>,
    pub leaves: Vec<&'a HirExpression>,
}

/// Recognize a flat array literal — no nested rows, at least one leaf — at a
/// fully literal tensor target. Returns `None` for every other pair so
/// callers keep their existing routes: the exact rank-one literal route runs
/// first, nested rectangular literals stay on their structural analyzer, and
/// non-literal shapes keep the caller's fallthrough.
#[must_use]
pub fn analyze_flat_list_literal<'a>(
    expr: &'a HirExpression,
    target: TypeId,
    types: &TypeTable,
) -> Option<FlatListLiteral<'a>> {
    let HirExpressionKind::Array(elements) = &expr.kind else {
        return None;
    };
    // An empty literal leaves `vec![]` without an element type in the
    // prechecked constructor temp, so it keeps the caller's fallthrough.
    if elements.is_empty() {
        return None;
    }
    let ListToTensorShape::Literal(dims) = resolve_list_to_tensor_shape(target, types)? else {
        return None;
    };
    let leaf_elem = tensor_element(target, types).ok()?;
    let leaves = elements
        .iter()
        .map(|element| match element {
            HirArrayElement::Expr(leaf) if !matches!(leaf.kind, HirExpressionKind::Array(_)) => {
                Some(leaf)
            }
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    Some(FlatListLiteral {
        leaf_elem,
        dims,
        leaves,
    })
}

struct RankTwoLiteralTarget {
    elem: TypeId,
    rows: usize,
    cols: usize,
    dims: Vec<i64>,
}

fn rank_two_literal_target(
    target: TypeId,
    types: &TypeTable,
) -> Result<RankTwoLiteralTarget, RectangularListLiteralError> {
    if !matches!(normalized_type(target, types), Type::Tensor(_, _)) {
        return Err(RectangularListLiteralError::NotNestedLiteral);
    }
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
        elem: tensor_element(target, types)?,
        rows,
        cols,
        dims,
    })
}

fn tensor_element(
    target: TypeId,
    types: &TypeTable,
) -> Result<TypeId, RectangularListLiteralError> {
    match normalized_type(target, types) {
        Type::Tensor(elem, _) => Ok(*elem),
        _ => Err(RectangularListLiteralError::NotNestedLiteral),
    }
}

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
        return Err(RectangularListLiteralError::NotNestedLiteral);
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
        let leaf_ty = leaf
            .ty
            .ok_or(RectangularListLiteralError::MissingLeafType)?;
        if !types.equals(leaf_ty, target_elem) {
            return Err(RectangularListLiteralError::ElementMismatch);
        }
        flat_leaves.push(leaf);
    }
    Ok(())
}

fn dim_to_usize(dim: i64) -> Result<usize, RectangularListLiteralError> {
    usize::try_from(dim).map_err(|_| RectangularListLiteralError::ShapeMismatch)
}

#[must_use]
pub fn list_number_type(types: &TypeTable) -> Option<TypeId> {
    types.find_array(types.primitive(Primitive::Int))
}

pub fn ensure_list_number_type(types: &mut TypeTable) -> TypeId {
    let number = types.primitive(Primitive::Int);
    types.ensure_array(number)
}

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
mod list_tensor_conversion_test;
