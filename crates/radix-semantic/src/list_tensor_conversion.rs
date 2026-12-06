//! Semantic admission and shape queries for list-to-tensor conversions.
//!
//! Typechecking uses these queries to distinguish flat buffers, bounded numeric
//! padded snapshots, and rank-two rectangular literals. Inputs are HIR and IDs
//! from the accompanying `TypeTable`; aliases and index arithmetic graphs must
//! be acyclic, and every traversed ID must belong to that table. Only `Type::Alias`
//! wrappers are peeled here, not access markers or inference substitutions.
//!
//! Queries return shape facts, borrowed leaves, or a rejection enum; they neither
//! emit diagnostics nor evaluate HIR elements. Equality uses `TypeTable::equals`,
//! not raw ID identity or numeric conversion, and can populate its comparison
//! cache. Only `ensure_lista_numerus_type` adds arena entries. Typechecking in
//! `passes/typecheck/convert.rs` supplies expected leaf types, constrains eligible
//! target holes from known counts, and turns refusals into diagnostics. Runtime
//! count checks and materialization belong to lowering and construction through
//! `TensorFromFlat`; type admission here is not proof of a buffer's length.

use radix_hir::{HirArrayElement, HirExpression, HirExpressionKind};

use super::{IndexExpr, IndexId, Primitive, Type, TypeId, TypeTable, i64s_from_literal_index};
use crate::passes::typecheck::convert::{static_float_magnitude, static_integer_magnitude};

/// Failure label for a flat-buffer element count that disagrees with its tensor shape.
///
/// This is a construction-outcome message, not a semantic diagnostic code; the
/// type-only queries below cannot check the length of a runtime buffer.
pub const LISTA_TO_TENSOR_STRUCTA_COUNT_MSG: &str =
    radix_runtime_contract::trap::text::TENSOR_CONSTRUCTION_COUNT_MISMATCH;

/// How a tensor target supplies the shape for a list conversion.
///
/// This classification does not prove that a source buffer has the required
/// element count, nor does it solve inference variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ListaToTensorShape {
    /// Concrete nonnegative dimensions, in axis order, each representable as `i64`.
    /// Includes evaluable affine/exact-division terms, not just literal nodes.
    /// An empty vector denotes rank zero, not an unknown shape; zero extents
    /// are retained rather than rejected by this classifier.
    Literal(Vec<i64>),
    /// Declared dimensions whose rank is known even when their values are not.
    /// This also covers literal dimensions too large for the `i64` result form.
    Symbolic {
        /// Original shape index in the queried target's type table.
        shape: IndexId,
        /// Number of axes; this does not provide runtime extent values.
        rank: usize,
    },
    /// No complete declared rank was recognized; use a one-dimensional shape
    /// inferred from the flat buffer length. Also the fallback for unsupported
    /// index forms, not a certificate that an inference solution exists.
    InferOneD,
}

/// Type-level refusal of a flat or bounded list-to-tensor source.
///
/// Callers supply the source span and convert these reasons into diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListaToTensorError {
    /// The pair is not an unbounded/bounded array source and tensor target.
    /// In particular, ranged arrays and non-tensor targets reach this case.
    NonListSource,
    /// The source element is itself an unbounded, bounded, or ranged array.
    /// A rectangular literal must be checked separately, not accepted by type.
    NestedList,
    /// Source and target element types are not equal under `TypeTable::equals`.
    ElementMismatch,
    /// Bounded padded snapshots require integer or float elements to support
    /// the default numeric-zero fill for unused capacity. Explicit fill
    /// expressions are checked by the caller, not by these type-only queries.
    NonNumericElement,
    /// Bounded capacity and tensor shape are not equal rank-one literal extents
    /// representable as `i64`; symbolic or higher-rank shapes also fail here.
    CapacityMismatch,
}

/// Validated, nonempty rank-two literal viewed as a row-major flat buffer.
///
/// The analyzer borrows leaves without cloning or evaluating them. Type IDs
/// remain local to the table supplied to the analyzer; references live only as
/// long as the input HIR. Public fields allow construction by callers, so the
/// guarantees below apply to values returned by the analyzer.
#[derive(Debug)]
pub struct RectangularListaLiteral<'a> {
    /// Target tensor element type, semantically equal to every leaf's recorded
    /// type under `TypeTable::equals`, but not necessarily the same numeric ID.
    pub leaf_elem: TypeId,
    /// Exactly two target extents, `[rows, columns]`, both nonzero on success.
    pub dims: Vec<i64>,
    /// Literal expressions in source row order, then column order; never empty.
    pub flat_leaves: Vec<&'a HirExpression>,
}

/// Structural or typing refusal from the rank-two literal analyzer.
///
/// These are rejection reasons, not diagnostics; no source span is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RectangularListaLiteralError {
    /// The source or a row is not an array literal, or the target is not a tensor.
    NonNestedLiteral,
    /// The tensor target lacks exactly two concrete, `i64`-representable extents.
    NonLiteralTarget,
    /// The outer literal or one of its rows is empty. Unequal nonempty rows
    /// instead use the more specific `RowLengthMismatch` refusal.
    Ragged,
    /// A nonempty row's cell count differs from the target column count.
    RowLengthMismatch,
    /// Row count differs from the target, or an extent does not fit `usize`.
    ShapeMismatch,
    /// A row or cell is a spread or inference placeholder rather than an expression.
    Spread,
    /// A cell expression is not a HIR literal; deeper nesting also fails here.
    NonLiteralLeaf,
    /// A literal cell has no recorded type, so compatibility cannot be proved.
    AbsentLeafType,
    /// A literal cell's recorded type differs from the target element type.
    ElementMismatch,
}

/// Classify the target's shape without changing it or checking source length.
///
/// Returns `None` only for a non-tensor target after alias peeling. Concrete
/// dimensions take precedence over declared symbolic rank; an inference hole,
/// unspecified shape, or unrecognized index form falls back to `InferOneD`.
/// A literal rank-zero shape is returned as `Literal(Vec::new())`. Concrete
/// affine and exact-division terms are evaluated, but no solver is consulted.
/// Invalid arithmetic also falls back to `InferOneD`, so this classification
/// must not substitute for the caller's shape validation.
///
/// # Panics
///
/// Panics if a traversed type or index ID is outside `types`.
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
        None => match symbolic_shape_rank(*shape_id, types) {
            Some(rank) => ListaToTensorShape::Symbolic {
                shape: *shape_id,
                rank,
            },
            None => ListaToTensorShape::InferOneD,
        },
    })
}

/// Recognize a fully declared rank without requiring concrete extent values.
/// A scalar dimension has rank one; a tuple contributes its length. Holes,
/// unspecified dimensions, nested tuples, and invalid arithmetic return `None`.
fn symbolic_shape_rank(shape: IndexId, types: &TypeTable) -> Option<usize> {
    match types.get_index(shape) {
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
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

/// Distinguish declared extent expressions from holes and shape tuples.
/// Arithmetic must be admissible even when its base is symbolic: recognizing
/// rank must not bless an invalid division or overflowing concrete expression.
/// A symbolic base defers range/exactness checks until instantiation, however;
/// this predicate establishes declared rank, not validity of every future value.
fn valid_declared_dimension(index: IndexId, types: &TypeTable) -> bool {
    match types.get_index(index) {
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. } => true,
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            radix_types::evaluate_index_dimension(index, types).is_ok()
                && valid_declared_dimension(*base, types)
        }
        IndexExpr::Divide { numerator, .. } => {
            radix_types::evaluate_index_dimension(index, types).is_ok()
                && valid_declared_dimension(*numerator, types)
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            radix_types::evaluate_index_dimension(index, types).is_ok()
                && valid_declared_dimension(*lhs, types)
                && valid_declared_dimension(*rhs, types)
        }
        IndexExpr::Tuple(_) | IndexExpr::Infer(_) | IndexExpr::Unspecified => false,
    }
}

/// Check flat-list element compatibility and bounded-snapshot capacity policy.
///
/// An unbounded array must have a non-list element equal to the tensor element;
/// its length and the tensor's shape are not checked. A bounded array additionally
/// needs a numeric element and a concrete capacity equal to the rank-one target
/// extent. Scalar indices and one-element tuples both count as rank one, and
/// concrete affine/division terms are accepted. Zero capacity is not excluded.
/// Both IDs and all their children must belong to `types`.
///
/// `Ok(())` admits the type pair only: it does not inspect logical length,
/// construct padding, or solve target holes. In particular an unbounded source
/// can pass with an unresolved target shape; typechecking must finish that work.
///
/// # Errors
///
/// Returns [`ListaToTensorError`] for an unsupported source/target pair, nested
/// list elements, unequal elements, nonnumeric bounded elements, or a bounded
/// capacity/shape mismatch. Checks run in that order for bounded sources, so an
/// element failure takes precedence over a capacity failure.
///
/// # Panics
///
/// Panics if a traversed type or index ID is outside `types`.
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
        // A bounded snapshot covers capacity rather than current logical
        // length, with unused slots supplied by a fill value (zero by default).
        // Requiring the whole shape to be [capacity] prevents a higher-rank
        // target from passing on its first dimension alone.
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
        _ => Err(ListaToTensorError::NonListSource),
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

/// Reject nested storage before checking element equality, so a rectangular
/// literal can be routed to its structural analyzer instead of a type mismatch.
fn validate_flat_source(
    source_elem: TypeId,
    target_elem: TypeId,
    types: &TypeTable,
) -> Result<(), ListaToTensorError> {
    if matches!(
        normalized_type(source_elem, types),
        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
    ) {
        return Err(ListaToTensorError::NestedList);
    }

    if !types.equals(source_elem, target_elem) {
        return Err(ListaToTensorError::ElementMismatch);
    }

    Ok(())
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
        Type::Primitive(Primitive::Int | Primitive::Float)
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
/// This is the literal-source counterpart of [`validate_flat_source`]'s strict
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
pub(crate) fn literal_item_adopts_element(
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
/// All IDs must belong to `types`. This is the optional-facts counterpart of
/// [`validate_lista_to_tensor_source`] for the bounded numeric case; use that
/// validator when the reason for refusal matters.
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

/// Borrow the leaves of a nonempty rank-two literal matching a concrete tensor.
///
/// Requires exactly two target extents, an outer array of that many rows, and
/// nonempty array rows of the target column count. Every cell must be a HIR
/// literal with a recorded type equal to the target element; no expected-type
/// inference or numeric conversion happens here. Outer/row expression types
/// are not inspected. The target and leaf type IDs must belong to `types`.
///
/// Success returns target dimensions and leaves in row-major order without
/// rewriting HIR. Storage grows from observed leaves, never from target extents.
/// The borrowed leaf count equals rows times columns on success; no separate
/// product-sized allocation or arithmetic check is needed to establish it.
///
/// # Errors
///
/// Returns [`RectangularListaLiteralError`] for a non-tensor/nonliteral or
/// non-rank-two target, non-array source or rows, empty/mismatched rows,
/// spreads/placeholders, nonliteral cells, missing cell types, or unequal cell
/// types. Target validation precedes source validation; the first failure wins.
///
/// # Panics
///
/// Panics if a traversed type or index ID is outside `types`.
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

    // Target extents are untrusted input: preallocating their product could
    // exhaust memory before a short authored row can report its mismatch.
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

/// Target-only facts for rectangular admission; dimensions fit host indexing
/// but have not yet been matched against the authored nonempty rows.
struct RankTwoLiteralTarget {
    /// Tensor element type against which every literal cell is checked.
    elem: TypeId,
    /// Expected number of outer array elements.
    rows: usize,
    /// Expected number of cells per row.
    cols: usize,
    /// Original axis order for the returned shape buffer.
    dims: Vec<i64>,
}

/// Resolve only rank-two concrete targets; zero extents are rejected later by
/// the nonempty-row checks rather than by this shape extraction.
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

/// Append one row after its length check, preserving source evaluation order.
/// On a cell failure earlier appended cells remain in the temporary vector;
/// the top-level analyzer discards it rather than returning a partial result.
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
        if !matches!(leaf.kind, HirExpressionKind::Literal(_))
            && !matches!(
                &leaf.kind,
                HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner)
                    if matches!(inner.kind, HirExpressionKind::Literal(radix_hir::HirLiteral::Float(_) | radix_hir::HirLiteral::FloatText { .. }))
            )
        {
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

/// Refuse extents that cannot index a host-side row, without truncating them.
fn dim_to_usize(dim: i64) -> Result<usize, RectangularListaLiteralError> {
    usize::try_from(dim).map_err(|_| RectangularListaLiteralError::ShapeMismatch)
}

/// Look up the existing unbounded `lista<numerus>` used for shape buffers.
///
/// Returns `None` if that exact array type has not been interned. Does not
/// allocate a type or search for equivalent aliases; use
/// [`ensure_lista_numerus_type`] during mutable analysis to establish it.
#[must_use]
pub fn lista_numerus_type(types: &TypeTable) -> Option<TypeId> {
    types.find_array(types.primitive(Primitive::Int))
}

/// Ensure the unbounded `lista<numerus>` shape-buffer type exists in `types`.
///
/// Reuses the existing array ID or interns it and returns the table-local ID.
/// Typechecking calls this on admitted conversions so immutable downstream
/// consumers can use [`lista_numerus_type`] without extending the arena.
pub fn ensure_lista_numerus_type(types: &mut TypeTable) -> TypeId {
    let number = types.primitive(Primitive::Int);
    types.ensure_array(number)
}

/// Peel aliases only; callers must supply valid IDs and acyclic alias chains.
/// Access wrappers and inference substitutions belong to the typechecker, so
/// recognizing them here would silently broaden this admission policy.
fn normalized_type(mut ty: TypeId, types: &TypeTable) -> &Type {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            resolved => return resolved,
        }
    }
}
