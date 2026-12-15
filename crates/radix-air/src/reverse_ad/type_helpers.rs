use crate::{
    AirBlock, AirExpr, AirFunction, AirLiteral, AirTensorOp, AirValueId, IndexedScatterPolicy,
};
use handroll::FxHashMap;
use radix_lexer::Span;
use radix_types::{
    BuiltinAttentionPolicy, IndexExpr, IndexId, Primitive, Type, TypeId, TypeTable,
    compute_cotangent_reduction_axes, i64s_from_literal_index,
};

use super::types::ReverseAdError;

// ── Type helpers ────────────────────────────────────────────────────────

/// Compute N (element count) from a tensor type.
#[must_use]
pub fn tensor_element_count(ty: TypeId, types: &TypeTable) -> Option<f64> {
    let ty = types.get(types.peel_access_marker(ty).1);
    if let Type::Tensor(_elem, shape) = ty {
        let dims = i64s_from_literal_index(*shape, types)?;
        let product = checked_dimension_product(&dims)?;
        // Semantic: tensor element count as the f64 used by gradient-check
        // oracle math; precision loss only above 2^53, unreachable for real
        // tensor sizes.
        #[expect(clippy::cast_precision_loss)]
        let count = product as f64;
        Some(count)
    } else {
        None
    }
}

fn checked_dimension_product(dims: &[i64]) -> Option<i64> {
    dims.iter()
        .try_fold(1_i64, |product, &dimension| product.checked_mul(dimension))
}

/// Extract the size of a specific tensor axis. Returns `None` if the type is
/// not a tensor, the axis is out of range, or a dimension is not a literal.
#[must_use]
pub fn tensor_axis_size(ty: TypeId, axis: i64, types: &TypeTable) -> Option<f64> {
    let ty = types.get(types.peel_access_marker(ty).1);
    if let Type::Tensor(_elem, shape) = ty {
        let dims = i64s_from_literal_index(*shape, types)?;
        let axis_usize = normalize_axis(axis, dims.len())?;
        dims.get(axis_usize).map(|&d| {
            // Semantic: tensor axis size as the f64 used by gradient-check
            // oracle math; precision loss only above 2^53, unreachable for
            // real tensor sizes.
            #[expect(clippy::cast_precision_loss)]
            let size = d as f64;
            size
        })
    } else {
        None
    }
}

/// Normalize a possibly-negative tensor axis against a rank, returning
/// `None` when the axis is out of range or does not fit in `usize`.
fn normalize_axis(axis: i64, rank: usize) -> Option<usize> {
    if axis >= 0 {
        // Guarded: `axis >= 0`; `try_from` rejects values beyond `usize`
        // instead of truncating/wrapping on 32-bit targets. The rank check
        // makes the fail-closed contract true for non-negative axes too:
        // an axis past the rank is out of range, not a usable index.
        let axis_usize = usize::try_from(axis).ok()?;
        (axis_usize < rank).then_some(axis_usize)
    } else {
        // Checked: `unsigned_abs` cannot overflow (unlike `-axis`, which
        // panics on `i64::MIN` in debug builds), and `try_from` rejects
        // magnitudes beyond `usize` instead of truncating/wrapping on
        // 32-bit targets. `i64::MIN` is rejected here like any other
        // out-of-range axis.
        let neg_axis = usize::try_from(axis.unsigned_abs()).ok()?;
        rank.checked_sub(neg_axis)
    }
}

/// Build the AIR scalar term for a shape-derived size: the tensor element
/// count (`axis: None`) or the extent of one axis of `ty`'s shape.
///
/// Constant-folds to the existing `AirLiteral::Float` when every dim is
/// literal (the literal VJP path stays byte-identical); carries
/// `AirExpr::ShapeSize` when the shape has representable symbolic or runtime
/// terms. Returns `None` — the fail-closed signal — when the type is not a
/// tensor or the shape contains an inference hole or unspecified dimension.
#[must_use]
pub fn shape_size_expr(ty: TypeId, axis: Option<i64>, types: &TypeTable) -> Option<AirExpr> {
    let ty = types.peel_access_marker(ty).1;
    let Type::Tensor(_elem, shape) = types.get(ty) else {
        return None;
    };
    let shape = *shape;
    if let Some(dims) = i64s_from_literal_index(shape, types) {
        let value = match axis {
            None => checked_dimension_product(&dims)?,
            Some(a) => {
                let a_usize = normalize_axis(a, dims.len())?;
                *dims.get(a_usize)?
            }
        };
        // Semantic: the folded size as f64 (the same value the literal VJP
        // path always emitted); precision loss only above 2^53.
        #[expect(clippy::cast_precision_loss)]
        return Some(AirExpr::Literal(AirLiteral::Float(value as f64)));
    }
    if is_static_symbolic_shape(shape, types) {
        // The literal path above proves the axis in range through
        // `dims.get`; a symbolic shape must prove it against the structural
        // rank, or `ShapeSize` carries an out-of-range axis that VJP rules
        // (e.g. the `LayerNorm` affine reduction) turn into a bad `SumAxis`.
        if let Some(a) = axis {
            let rank = tensor_rank(ty, types);
            if normalize_axis(a, rank).is_none_or(|a_usize| a_usize >= rank) {
                return None;
            }
        }
        return Some(AirExpr::ShapeSize { shape, axis });
    }
    None
}

/// Whether a shape consists of concrete values or representable symbolic
/// terms (`Param`/`Runtime`, optionally under affine or exact division) — the
/// condition under which a shape-derived scalar can be carried. Inference
/// holes, invalid arithmetic, unspecified shapes, and mixed tuples containing
/// them fail closed instead.
fn is_static_symbolic_shape(shape: IndexId, types: &TypeTable) -> bool {
    match types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims
            .iter()
            .all(|&dimension| is_representable_shape_index(dimension, types)),
        _ => is_representable_shape_index(shape, types),
    }
}

fn is_representable_shape_index(index: IndexId, types: &TypeTable) -> bool {
    match radix_types::evaluate_index_dimension(index, types) {
        Ok(Some(_)) => true,
        Err(_) => false,
        Ok(None) => match types.get_index(index) {
            IndexExpr::Param(_) | IndexExpr::Runtime(_) | IndexExpr::LengthRange { .. } => true,
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                is_representable_shape_index(*base, types)
            }
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                is_representable_shape_index(*lhs, types)
                    && is_representable_shape_index(*rhs, types)
            }
            IndexExpr::Divide { numerator, divisor } => {
                *divisor > 0 && is_representable_shape_index(*numerator, types)
            }
            IndexExpr::Literal(_)
            | IndexExpr::Tuple(_)
            | IndexExpr::Infer(_)
            | IndexExpr::Unspecified => false,
        },
    }
}

/// Structural rank of a tensor type: tuple shapes by arity, rank-1 shorthand
/// and scalar extent terms as rank 1. Returns `None` — the fail-closed "rank
/// not known" signal — for `Infer`/`Unspecified` shapes and non-tensor types.
#[must_use]
pub(crate) fn tensor_rank_known(ty: TypeId, types: &TypeTable) -> Option<i64> {
    match types.get(types.peel_access_marker(ty).1) {
        Type::Tensor(_, shape) => match types.get_index(*shape) {
            IndexExpr::Tuple(dims) => {
                // Rank as i64 to match the i64 axis arithmetic in the VJP
                // arms; tensor ranks are small shape arities.
                #[expect(clippy::cast_possible_wrap)]
                Some(dims.len() as i64)
            }
            IndexExpr::Literal(_)
            | IndexExpr::Param(_)
            | IndexExpr::Runtime(_)
            | IndexExpr::LengthRange { .. }
            | IndexExpr::Affine { .. }
            | IndexExpr::Scale { .. }
            | IndexExpr::Add { .. }
            | IndexExpr::Subtract { .. }
            | IndexExpr::Divide { .. } => Some(1),
            // Dynamic (`Infer`) and `Unspecified` shapes carry no provable
            // rank, so the Softmax/CruxEntropia VJPs fail closed.
            IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
        },
        _ => None,
    }
}

/// Determine the reduction axis for `LayerNorm` affine gradient contributions
/// (dgamma, dbeta). Returns `Some(batch_axis)` for rank-2 tensors (the axis
/// complementary to the normalization axis) or `None` for rank-1 tensors
/// (elementwise multiply, no reduction).
///
/// Reduction rule:
/// - rank-2 axis=1 (normalize cols): dgamma/dbeta sum over axis=0 (batch/rows)
/// - rank-1 axis=0: dgamma = dy ⊙ `y_norm` elementwise; dbeta = dy elementwise
///
/// Rank is structural (tuple-of-`Param` shapes have a known arity), so the
/// rank-2 batch-axis rule holds for symbolic dims too.
///
/// `norm_axis` may be negative (normalized against the rank); any axis
/// outside `[-rank, rank)` fails closed with `None`.
pub(crate) fn layer_norm_affine_reduce_axis(
    grad_ty: TypeId,
    norm_axis: i64,
    types: &TypeTable,
) -> Option<i64> {
    if !is_tensor_type(grad_ty, types) {
        return None;
    }
    // Structural rank via `tensor_rank`: the arity is known even for
    // tuple-of-`Param` symbolic shapes.
    let rank = tensor_rank(grad_ty, types);
    match rank {
        2 => {
            // Normalize either sign through `normalize_axis`, which rejects
            // every axis outside `[0, rank)` (including `i64::MIN` and
            // `i64::MAX`) instead of folding it into a bogus complementary
            // axis.
            let naxis = normalize_axis(norm_axis, rank)?;
            // `naxis` is 0 or 1 in this arm, so the conversion cannot wrap.
            #[expect(clippy::cast_possible_wrap)]
            let naxis = naxis as i64;
            // Complementary axis: the one not being normalized.
            Some(1_i64.checked_sub(naxis)?)
        }
        // Scalar or rank-1: elementwise, no reduction. Higher ranks not yet supported.
        _ => None,
    }
}

/// Check if a type is a tensor type.
#[must_use]
pub fn is_tensor_type(ty: TypeId, types: &TypeTable) -> bool {
    matches!(
        types.get(types.peel_access_marker(ty).1),
        Type::Tensor(_, _)
    )
}

/// Extract the element `TypeId` from a tensor type.
#[must_use]
pub fn tensor_element_type(ty: TypeId, types: &TypeTable) -> TypeId {
    match types.get(types.peel_access_marker(ty).1) {
        Type::Tensor(elem, _) => *elem,
        _ => ty, // fallback: return as-is
    }
}

/// Find an existing interned tensor type whose element type is `elem` and
/// whose shape has the same rank and the same per-dimension sizes as
/// `shape_dims` (structural match), or `None` when no such type is in the
/// table.
///
/// The reverse-AD walk only holds `&TypeTable` (it cannot intern new
/// types), so an intermediate binding type must already be interned — e.g.
/// the reduced result of a softmax-VJP `SumAxis` is the scalar/prefix shape
/// produced by a downstream reduction binding in the primal.
#[must_use]
pub(crate) fn find_tensor_with_shape_dims(
    elem: TypeId,
    shape_dims: &[IndexId],
    types: &TypeTable,
) -> Option<TypeId> {
    (0..types.type_count())
        .map(|i| {
            // TypeId is a u32-by-design id; the table stays far below
            // u32::MAX in practice, mirroring `find_tuple`.
            #[expect(clippy::cast_possible_truncation)]
            TypeId(i as u32)
        })
        .find(|&ty| match types.get(ty) {
            Type::Tensor(e, s) => {
                if *e != elem {
                    return false;
                }
                match types.get_index(*s) {
                    IndexExpr::Tuple(dims) => {
                        dims.len() == shape_dims.len()
                            && dims
                                .iter()
                                .zip(shape_dims.iter())
                                .all(|(&a, &b)| types.index_equals(a, b))
                    }
                    // Rank-1 shorthand: a single literal dimension.
                    IndexExpr::Literal(n) => {
                        shape_dims.len() == 1
                            && matches!(
                                types.get_index(shape_dims[0]),
                                IndexExpr::Literal(m) if m == n
                            )
                    }
                    _ => false,
                }
            }
            _ => false,
        })
}

/// Pre-intern transposed tensor types for `MatMul` operands into the
/// `TypeTable` and return the `(operand_ty → transposed_ty)` map so the
/// reverse-AD transform can resolve them in O(1) during the walk
/// (D-BO-M-4-1). A matmul whose operands carry batch prefixes of different
/// lengths also interns the longer operand's cotangent matmul result (the
/// result's batch dims, then the shorter operand's trailing two dims) and the
/// `SumAxis` chain reducing it to the shorter operand's shape.
///
/// Builds a value→TypeId map from the primal's params and body bindings,
/// then for each `MatMul` binding resolves **operand** types (not the result
/// type) from the map, swaps the last two dimensions, and interns the
/// transposed type. Each interned `TypeId` is recorded in the returned map
/// keyed by the operand type.
/// Value→TypeId map over a primal's params and body bindings; both
/// pre-intern helpers resolve operand types through it.
fn primal_value_types(primal: &AirFunction) -> FxHashMap<AirValueId, TypeId> {
    let mut value_types: FxHashMap<AirValueId, TypeId> = FxHashMap::default();
    for param in &primal.params {
        value_types.insert(param.value, param.ty);
    }
    for binding in &primal.body.bindings {
        value_types.insert(binding.value, binding.ty);
    }
    value_types
}

pub fn ensure_matmul_transpose_types(
    primal: &AirFunction,
    types: &mut TypeTable,
) -> FxHashMap<TypeId, TypeId> {
    let value_types = primal_value_types(primal);

    let mut matmul_transpose_types: FxHashMap<TypeId, TypeId> = FxHashMap::default();

    for binding in &primal.body.bindings {
        if let AirExpr::TensorOp {
            op: AirTensorOp::MatMul,
            args,
        } = &binding.expr
        {
            for &arg in args {
                if let Some(operand_ty) = value_types.get(&arg).copied() {
                    // Intern the transposed type if it's a tensor with ≽2 dims.
                    let payload = types.peel_access_marker(operand_ty).1;
                    if let Type::Tensor(elem, shape_id) = types.get(payload) {
                        let elem = *elem;
                        let shape_id = *shape_id;
                        if let IndexExpr::Tuple(dims) = types.get_index(shape_id)
                            && dims.len() >= 2
                        {
                            let mut swapped = dims.clone();
                            let n = swapped.len();
                            swapped.swap(n - 2, n - 1);
                            let new_shape = types.intern_index(IndexExpr::Tuple(swapped));
                            let transposed_ty = types.tensor_with_shape(elem, new_shape);
                            matmul_transpose_types.insert(operand_ty, transposed_ty);
                        }
                    }
                }
            }
            // Symmetric batch-prefix matmul: the shorter operand's cotangent is
            // a matmul over the result's batch dims, reduced back to its shape.
            let operand_types: Vec<Option<TypeId>> = args
                .iter()
                .map(|arg| value_types.get(arg).copied())
                .collect();
            if let [Some(long_ty), Some(short_ty)] = operand_types.as_slice() {
                let (long_ty, short_ty) =
                    if tensor_rank(*long_ty, types) >= tensor_rank(*short_ty, types) {
                        (*long_ty, *short_ty)
                    } else {
                        (*short_ty, *long_ty)
                    };
                let long_rank = tensor_rank(long_ty, types);
                let short_rank = tensor_rank(short_ty, types);
                if short_rank >= 2 && long_rank > short_rank {
                    let (long_shape, short_shape) = match (
                        types.get(types.peel_access_marker(long_ty).1),
                        types.get(types.peel_access_marker(short_ty).1),
                    ) {
                        (Type::Tensor(_, long), Type::Tensor(_, short)) => (*long, *short),
                        _ => continue,
                    };
                    let (IndexExpr::Tuple(long_dims), IndexExpr::Tuple(short_dims)) =
                        (types.get_index(long_shape), types.get_index(short_shape))
                    else {
                        continue;
                    };
                    let mut contrib_dims = long_dims[..long_rank - 2].to_vec();
                    contrib_dims.extend_from_slice(&short_dims[short_rank - 2..]);
                    let elem = tensor_element_type(short_ty, types);
                    let contrib_ty = find_tensor_with_shape_dims(elem, &contrib_dims, types)
                        .unwrap_or_else(|| {
                            let shape = types.intern_index(IndexExpr::Tuple(contrib_dims.clone()));
                            types.tensor_with_shape(elem, shape)
                        });
                    let axes: Vec<usize> = (short_rank - 2..long_rank - 2).collect();
                    intern_reduction_chain(contrib_ty, &axes, types);
                }
            }
        }
    }

    matmul_transpose_types
}

/// How a broadcast operand's cotangent must be reduced back to the operand
/// shape before accumulation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BroadcastReduction {
    /// Operand shape equals the result shape — no cotangent reduction.
    None,
    /// Every operand axis is stretched — total reduction via scalar
    /// `Sum` + `Fill` (the scalar-grade path).
    Scalar,
    /// Rank-extension or partial broadcast — reduce the result-shaped
    /// cotangent with `SumAxis` over the listed **result-coordinate** axes,
    /// then accumulate elementwise. The axes are the broadcast axes of the
    /// result relative to the operand (the axes to sum over to recover the
    /// operand shape).
    AxisWise(Vec<usize>),
}

/// The named failure for operand/result shape pairs whose cotangent
/// reduction cannot be computed; one construction site keeps both decline
/// paths emitting identical facts.
fn broadcast_unsupported(operand_ty: TypeId, result_ty: TypeId) -> ReverseAdError {
    ReverseAdError::broadcast_not_yet(
        operand_ty,
        result_ty,
        "operand shape and result shape are not broadcast-compatible".to_string(),
        "reverse_ad_incompatible_broadcast",
        Span::default(),
    )
}

/// Check whether an operand needs broadcast cotangent reduction by
/// comparing its shape to the result shape via the semantic query.
///
/// Aliases and one access-discipline marker peel first — the same
/// normalization the companion check (`differentiates`) applies — so a
/// marked or aliased tensor operand classifies from its carrier shape
/// instead of reading as a scalar peer.
///
/// Returns the reduction strategy, or an error if the shapes are
/// incompatible (not broadcast-compatible in either direction).
pub(crate) fn classify_broadcast_reduction(
    operand_ty: TypeId,
    result_ty: TypeId,
    types: &TypeTable,
) -> Result<BroadcastReduction, ReverseAdError> {
    let operand_ty = types.peel_access_marker(operand_ty).1;
    let result_ty = types.peel_access_marker(result_ty).1;
    let Type::Tensor(_, op_shape) = types.get(operand_ty) else {
        // A non-tensor operand against a tensor result is the scalar
        // broadcast spelling (`tensor * scalar`): the operand stretched over
        // the whole result, so its cotangent is one scalar sum. Both sides
        // non-tensor (plain scalar arithmetic) needs no reduction.
        if matches!(types.get(result_ty), Type::Tensor(_, _)) {
            return Ok(BroadcastReduction::Scalar);
        }
        return Ok(BroadcastReduction::None);
    };
    let Type::Tensor(_, res_shape) = types.get(result_ty) else {
        return Ok(BroadcastReduction::None);
    };

    // Same shape → no reduction.
    if types.index_equals(*op_shape, *res_shape) {
        return Ok(BroadcastReduction::None);
    }

    let axes = compute_cotangent_reduction_axes(*op_shape, *res_shape, types)
        .ok_or_else(|| broadcast_unsupported(operand_ty, result_ty))?;

    // Empty axes with non-identical shapes means rank-extension broadcast
    // (e.g. [M] → [N,M] or [] → [N]). `compute_cotangent_reduction_axes`
    // returns empty axes for both true same-shape AND rank-extension cases
    // (it skips the left-padded operand positions), so disambiguate by rank:
    // the broadcast axes are the leading `res_rank - op_rank` result axes.
    if axes.is_empty() {
        let op_rank = tensor_rank(operand_ty, types);
        let res_rank = tensor_rank(result_ty, types);
        if res_rank <= op_rank {
            // Same-rank non-identical shapes with no stretched operand dims
            // are not broadcast-compatible: a broadcast reduction always has
            // result rank >= operand rank (the result of the forward op).
            return Err(broadcast_unsupported(operand_ty, result_ty));
        }
        return Ok(BroadcastReduction::AxisWise(
            (0..res_rank - op_rank).collect(),
        ));
    }

    if is_scalar_broadcast_reduction(&axes, operand_ty, types) {
        return Ok(BroadcastReduction::Scalar);
    }

    Ok(BroadcastReduction::AxisWise(axes))
}

/// Rank of a tensor type (dimension count); rank-1 shorthand, `Param`, and
/// `Infer` shapes count as rank 1, `Unspecified` as rank 0.
pub(crate) fn tensor_rank(ty: TypeId, types: &TypeTable) -> usize {
    match types.get(types.peel_access_marker(ty).1) {
        Type::Tensor(_, shape) => match types.get_index(*shape) {
            IndexExpr::Tuple(dims) => dims.len(),
            IndexExpr::Literal(_)
            | IndexExpr::Param(_)
            | IndexExpr::Runtime(_)
            | IndexExpr::LengthRange { .. }
            | IndexExpr::Affine { .. }
            | IndexExpr::Scale { .. }
            | IndexExpr::Add { .. }
            | IndexExpr::Subtract { .. }
            | IndexExpr::Divide { .. }
            | IndexExpr::Infer(_) => 1,
            IndexExpr::Unspecified => 0,
        },
        _ => 0,
    }
}

/// Structural tensor-shape equality for two tensor types: the same element
/// type and the same ordered dimensions. A rank-1 shorthand `Literal(n)`
/// shape and a one-element `Tuple` spelling compare equal.
pub(crate) fn tensor_shapes_equal(lhs: TypeId, rhs: TypeId, types: &TypeTable) -> bool {
    let lhs_payload = types.peel_access_marker(lhs).1;
    let rhs_payload = types.peel_access_marker(rhs).1;
    let (Type::Tensor(lhs_elem, lhs_shape), Type::Tensor(rhs_elem, rhs_shape)) =
        (types.get(lhs_payload), types.get(rhs_payload))
    else {
        return types.equals(lhs, rhs);
    };
    if !types.equals(*lhs_elem, *rhs_elem) {
        return false;
    }
    let lhs_dims = tensor_shape_dims(*lhs_shape, types);
    let rhs_dims = tensor_shape_dims(*rhs_shape, types);
    lhs_dims.len() == rhs_dims.len()
        && lhs_dims
            .iter()
            .zip(&rhs_dims)
            .all(|(&a, &b)| types.index_equals(a, b))
}

/// Present a shape root as an ordered dimension list, folding the rank-1
/// shorthand into a one-element list and `Unspecified` into an empty one.
fn tensor_shape_dims(shape: IndexId, types: &TypeTable) -> Vec<IndexId> {
    match types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims.clone(),
        IndexExpr::Unspecified => Vec::new(),
        _ => vec![shape],
    }
}

/// Compute the result type of a `SumAxis` reduction over `axis` of a tensor
/// of type `ty`: the same element type with that axis removed (rank − 1).
///
/// The walk only holds `&TypeTable` and cannot intern new types, so the
/// reduced type must already be interned. For a cotangent-reduction chain
/// the final reduced shape is exactly the operand's own shape (always in the
/// table); intermediate reduced shapes are resolved structurally. Returns
/// `None` when no such type is interned or the axis is out of range.
#[must_use]
pub(crate) fn reduced_tensor_type_after_axis(
    ty: TypeId,
    axis: usize,
    types: &TypeTable,
) -> Option<TypeId> {
    match types.get(types.peel_access_marker(ty).1) {
        Type::Tensor(elem, shape_id) => {
            let elem = *elem;
            let reduced_dims = remove_shape_axis(*shape_id, axis, types)?;
            find_tensor_with_shape_dims(elem, &reduced_dims, types)
        }
        _ => Some(ty),
    }
}

/// The input shape with the reduced axis moved last, and its output-to-input map.
pub(crate) fn sum_axis_permuted_type(
    ty: TypeId,
    axis: i64,
    types: &TypeTable,
) -> Option<(TypeId, Vec<u8>)> {
    let Type::Tensor(elem, shape) = types.get(types.peel_access_marker(ty).1) else {
        return None;
    };
    let mut dims = tensor_shape_dims(*shape, types);
    let axis = normalize_axis(axis, dims.len())?;
    let mut map = (0..dims.len())
        .map(u8::try_from)
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    let dim = dims.remove(axis);
    dims.push(dim);
    let index = map.remove(axis);
    map.push(index);
    Some((find_tensor_with_shape_dims(*elem, &dims, types)?, map))
}

/// Remove `axis` from a statically-known tuple shape, returning the reduced
/// dims; rank-1 shorthand shapes reduce to the rank-0 (scalar) dims. Returns
/// `None` for dynamic/unknown shapes or an out-of-range axis.
fn remove_shape_axis(shape_id: IndexId, axis: usize, types: &TypeTable) -> Option<Vec<IndexId>> {
    match types.get_index(shape_id) {
        IndexExpr::Tuple(dims) => {
            if axis >= dims.len() {
                return None;
            }
            let mut dims = dims.clone();
            dims.remove(axis);
            Some(dims)
        }
        IndexExpr::Literal(_) if axis == 0 => Some(Vec::new()),
        _ => None,
    }
}

/// Find an existing interned tensor type whose element type equals `elem` and
/// whose static literal dimensions equal `dims`, or `None` when absent.
#[must_use]
pub(crate) fn find_tensor_with_literal_dims(
    elem: TypeId,
    dims: &[u64],
    types: &TypeTable,
) -> Option<TypeId> {
    let expected: Vec<i64> = dims
        .iter()
        .map(|&d| i64::try_from(d).ok())
        .collect::<Option<Vec<_>>>()?;
    (0..types.type_count())
        .map(|i| {
            // TypeId is a u32-by-design id; the table stays far below
            // u32::MAX in practice, mirroring `find_tensor_with_shape_dims`.
            #[expect(clippy::cast_possible_truncation)]
            TypeId(i as u32)
        })
        .find(|&ty| match types.get(ty) {
            Type::Tensor(e, s) if types.equals(*e, elem) => {
                i64s_from_literal_index(*s, types).as_deref() == Some(expected.as_slice())
            }
            _ => false,
        })
}

fn intern_tensor_with_literal_dims(elem: TypeId, dims: &[u64], types: &mut TypeTable) -> TypeId {
    if let Some(existing) = find_tensor_with_literal_dims(elem, dims, types) {
        return existing;
    }
    let shape = if let [single] = dims {
        types.intern_index(IndexExpr::Literal(*single))
    } else {
        let ids = dims
            .iter()
            .map(|&d| types.intern_index(IndexExpr::Literal(d)))
            .collect();
        types.intern_index(IndexExpr::Tuple(ids))
    };
    types.tensor_with_shape(elem, shape)
}

/// How an `AirTensorOp::Fill(shape_ref, value)` broadcasts `value` into the
/// result shape, following the runtime/StableHLO prefix-then-suffix law.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FillBroadcast {
    /// `value` is a scalar float splatted across every element.
    Scalar,
    /// `value` is a rank-0 tensor splatted across every element.
    RankZero,
    /// `value` already has the exact result shape.
    SameShape,
    /// `result_dims` starts with `value_dims`; reduce trailing axes.
    Prefix(Vec<usize>),
    /// `result_dims` ends with `value_dims`; reduce leading axes.
    Suffix(Vec<usize>),
    /// `value_dims` is leading singleton `1`s followed by an exact suffix of
    /// `result_dims` (e.g. `[1, D] -> [B, D]` or `[1, 1] -> [B, D]`).
    LeadingSingletonSuffix,
}

/// Classify the broadcast relation between `Fill`'s value operand (`args[1]`)
/// and its result shape. Checks prefix before suffix to match `tensor_fill_values`
/// and StableHLO `lower_fill`; fails closed on flat-cycle shapes that do not
/// correspond to an axis broadcast (e.g. `[B, 1] -> [B, D]` with `B > 1, D > 1`).
pub(crate) fn classify_fill_broadcast(
    value_ty: TypeId,
    result_ty: TypeId,
    types: &TypeTable,
) -> Result<FillBroadcast, ReverseAdError> {
    let val_peeled = peel_tensor_type(value_ty, types);
    let res_peeled = peel_tensor_type(result_ty, types);
    let Type::Tensor(_, val_shape) = types.get(val_peeled) else {
        return Ok(FillBroadcast::Scalar);
    };
    let Type::Tensor(_, res_shape) = types.get(res_peeled) else {
        return Err(ReverseAdError::broadcast_not_yet(
            value_ty,
            result_ty,
            "Fill result must be a tensor type".to_owned(),
            "reverse_ad_fill_broadcast_unsupported",
            Span::default(),
        ));
    };
    if tensor_shapes_equal(val_peeled, res_peeled, types) {
        return Ok(FillBroadcast::SameShape);
    }
    let val_dims = tensor_shape_dims(*val_shape, types);
    let res_dims = tensor_shape_dims(*res_shape, types);
    if val_dims.is_empty() {
        return Ok(FillBroadcast::RankZero);
    }
    if val_dims.len() < res_dims.len()
        && val_dims
            .iter()
            .zip(&res_dims)
            .all(|(&a, &b)| types.index_equals(a, b))
    {
        return Ok(FillBroadcast::Prefix(
            (val_dims.len()..res_dims.len()).collect(),
        ));
    }
    if val_dims.len() < res_dims.len() {
        let lead = res_dims.len() - val_dims.len();
        if val_dims
            .iter()
            .zip(&res_dims[lead..])
            .all(|(&a, &b)| types.index_equals(a, b))
        {
            return Ok(FillBroadcast::Suffix((0..lead).collect()));
        }
    }
    if val_dims.len() <= res_dims.len() {
        let pad = res_dims.len() - val_dims.len();
        let first_non_one = val_dims
            .iter()
            .position(|&dim| radix_types::evaluate_index_dimension(dim, types) != Ok(Some(1)))
            .unwrap_or(val_dims.len());
        if val_dims[first_non_one..]
            .iter()
            .zip(&res_dims[pad + first_non_one..])
            .all(|(&a, &b)| types.index_equals(a, b))
        {
            return Ok(FillBroadcast::LeadingSingletonSuffix);
        }
    }
    Err(ReverseAdError::broadcast_not_yet(
        value_ty,
        result_ty,
        "Fill VJP does not support flat-cycling non-prefix/non-suffix broadcast shapes".to_owned(),
        "reverse_ad_fill_broadcast_unsupported",
        Span::default(),
    ))
}

/// Pre-intern the intermediate tensor types produced by broadcast cotangent
/// reductions (`SumAxis` chains and the `Fill` re-broadcast) into the
/// `TypeTable`, so the reverse-AD walk — which holds only `&TypeTable` and
/// cannot intern new types — can resolve them via `find_tensor_with_shape_dims`.
///
/// The operand's own shape and the result shape are always interned already,
/// so this only interns the intermediate axis-removed shapes reachable along
/// each `AxisWise` reduction chain (including `Fill` prefix/suffix broadcasts).
/// Mirrors `ensure_matmul_transpose_types` (D-BO-M-4-1); the production driver
/// calls it alongside that helper before bottom-up companion generation.
pub fn ensure_broadcast_reduction_types(primal: &AirFunction, types: &mut TypeTable) {
    let mut value_types = FxHashMap::default();
    for param in &primal.params {
        value_types.insert(param.value, param.ty);
    }
    collect_block_value_types(&primal.body, &mut value_types);
    ensure_broadcast_reduction_types_in_block(&primal.body, &value_types, types);
}

fn intern_reduction_chain(result_ty: TypeId, axes: &[usize], types: &mut TypeTable) {
    let mut cur_ty = types.peel_access_marker(result_ty).1;
    for &axis in axes.iter().rev() {
        let Some(reduced_dims) = (match types.get(cur_ty) {
            Type::Tensor(_elem, shape) => remove_shape_axis(*shape, axis, types),
            _ => None,
        }) else {
            break;
        };
        let elem = tensor_element_type(cur_ty, types);
        cur_ty = if let Some(ty) = find_tensor_with_shape_dims(elem, &reduced_dims, types) {
            ty
        } else {
            let shape = types.intern_index(IndexExpr::Tuple(reduced_dims));
            types.tensor_with_shape(elem, shape)
        };
    }
}

fn ensure_broadcast_reduction_types_in_block(
    block: &AirBlock,
    value_types: &FxHashMap<AirValueId, TypeId>,
    types: &mut TypeTable,
) {
    for binding in &block.bindings {
        match &binding.expr {
            AirExpr::TensorOp {
                op: AirTensorOp::Expand,
                args,
            } => {
                if let Some(&input_ty) = args.first().and_then(|arg| value_types.get(arg))
                    && let Some(axes) = crate::expansion_axes(input_ty, binding.ty, types)
                {
                    intern_reduction_chain(binding.ty, &axes, types);
                }
            }
            AirExpr::TensorOp {
                op: AirTensorOp::SumAxis { axis },
                args,
            } => {
                if let Some(&input_ty) = args.first().and_then(|arg| value_types.get(arg)) {
                    let input_ty = types.peel_access_marker(input_ty).1;
                    if let Type::Tensor(elem, shape) = types.get(input_ty) {
                        let elem = *elem;
                        let mut dims = tensor_shape_dims(*shape, types);
                        if let Some(axis) = normalize_axis(*axis, dims.len()) {
                            let removed = dims.remove(axis);
                            dims.push(removed);
                            let shape = types.intern_index(IndexExpr::Tuple(dims));
                            types.tensor_with_shape(elem, shape);
                        }
                    }
                }
            }
            AirExpr::TensorOp {
                op: AirTensorOp::Fill,
                args,
            } => {
                if let Some(&val_arg) = args.get(1)
                    && let Some(val_ty) = value_types.get(&val_arg).copied()
                {
                    match classify_fill_broadcast(val_ty, binding.ty, types) {
                        Ok(FillBroadcast::Prefix(axes) | FillBroadcast::Suffix(axes)) => {
                            intern_reduction_chain(binding.ty, &axes, types);
                        }
                        Ok(FillBroadcast::LeadingSingletonSuffix) => {
                            if let Ok(BroadcastReduction::AxisWise(axes)) =
                                classify_broadcast_reduction(val_ty, binding.ty, types)
                            {
                                intern_reduction_chain(binding.ty, &axes, types);
                            }
                        }
                        _ => {}
                    }
                }
            }
            AirExpr::TensorOp { op: _, args } => {
                for &arg in args {
                    let Some(operand_ty) = value_types.get(&arg).copied() else {
                        continue;
                    };
                    let Ok(BroadcastReduction::AxisWise(axes)) =
                        classify_broadcast_reduction(operand_ty, binding.ty, types)
                    else {
                        continue;
                    };
                    intern_reduction_chain(binding.ty, &axes, types);
                }
            }
            AirExpr::Block(inner) => {
                ensure_broadcast_reduction_types_in_block(inner, value_types, types);
            }
            AirExpr::If {
                then_block,
                else_block,
                ..
            } => {
                ensure_broadcast_reduction_types_in_block(then_block, value_types, types);
                if let Some(else_block) = else_block {
                    ensure_broadcast_reduction_types_in_block(else_block, value_types, types);
                }
            }
            AirExpr::Match { arms, .. } => {
                for arm in arms {
                    ensure_broadcast_reduction_types_in_block(&arm.body, value_types, types);
                }
            }
            _ => {}
        }
    }
}

/// Peel access markers and type aliases to the underlying canonical `TypeId`.
pub(crate) fn peel_tensor_type(ty: TypeId, types: &TypeTable) -> TypeId {
    let mut current = types.peel_access_marker(ty).1;
    while let Type::Alias(_, target) = types.get(current) {
        current = types.peel_access_marker(*target).1;
    }
    current
}

/// Resolve the boolean mask tensor type `tensor<bool, shape>` matching `ty`'s
/// shape (peeling access markers and aliases).
///
/// The reverse-AD walk holds `&TypeTable` and cannot intern new types, so
/// callers pre-intern boolean mask types via [`ensure_vjp_mask_types`] (or
/// [`ensure_relu_mask_types`]) before running the transform.
#[must_use]
pub(crate) fn bool_mask_type(ty: TypeId, types: &TypeTable) -> Option<TypeId> {
    let peeled = peel_tensor_type(ty, types);
    let Type::Tensor(_, shape_id) = types.get(peeled) else {
        return None;
    };
    let bool_ty = types.primitive(Primitive::Bool);
    types.find_equal(&Type::Tensor(bool_ty, *shape_id))
}

#[must_use]
pub(crate) fn relu_mask_type(ty: TypeId, types: &TypeTable) -> Option<TypeId> {
    bool_mask_type(ty, types)
}

fn intern_bool_mask_type_for_tensor(ty: TypeId, types: &mut TypeTable) {
    let peeled = peel_tensor_type(ty, types);
    let Type::Tensor(_, shape_id) = types.get(peeled) else {
        return;
    };
    let shape_id = *shape_id;
    let bool_ty = types.primitive(Primitive::Bool);
    types.tensor_with_shape(bool_ty, shape_id);
}

fn collect_block_value_types(block: &AirBlock, value_types: &mut FxHashMap<AirValueId, TypeId>) {
    for binding in &block.bindings {
        value_types.insert(binding.value, binding.ty);
        match &binding.expr {
            AirExpr::Block(inner) => collect_block_value_types(inner, value_types),
            AirExpr::If {
                then_block,
                else_block,
                ..
            } => {
                collect_block_value_types(then_block, value_types);
                if let Some(else_block) = else_block {
                    collect_block_value_types(else_block, value_types);
                }
            }
            AirExpr::Match { arms, .. } => {
                for arm in arms {
                    collect_block_value_types(&arm.body, value_types);
                }
            }
            _ => {}
        }
    }
}

fn ensure_vjp_mask_types_in_block(
    block: &AirBlock,
    value_types: &FxHashMap<AirValueId, TypeId>,
    types: &mut TypeTable,
) {
    for binding in &block.bindings {
        match &binding.expr {
            AirExpr::TensorOp {
                op: AirTensorOp::Relu,
                args,
            } => {
                intern_bool_mask_type_for_tensor(binding.ty, types);
                for &arg in args {
                    if let Some(&arg_ty) = value_types.get(&arg) {
                        intern_bool_mask_type_for_tensor(arg_ty, types);
                    }
                }
            }
            AirExpr::TensorOp {
                op: AirTensorOp::Max | AirTensorOp::Min,
                args,
            } => {
                for &arg in args {
                    if let Some(&arg_ty) = value_types.get(&arg) {
                        intern_bool_mask_type_for_tensor(arg_ty, types);
                    }
                }
            }
            AirExpr::TensorOp {
                op:
                    AirTensorOp::IndexedScatter {
                        policy:
                            IndexedScatterPolicy::Product
                            | IndexedScatterPolicy::Max
                            | IndexedScatterPolicy::Min,
                        ..
                    },
                args,
            } => {
                if let Some(&dst) = args.first()
                    && let Some(&dst_ty) = value_types.get(&dst)
                {
                    intern_bool_mask_type_for_tensor(dst_ty, types);
                }
                if let Some(&updates) = args.get(2)
                    && let Some(&updates_ty) = value_types.get(&updates)
                {
                    intern_bool_mask_type_for_tensor(updates_ty, types);
                }
            }
            AirExpr::Block(inner) => {
                ensure_vjp_mask_types_in_block(inner, value_types, types);
            }
            AirExpr::If {
                then_block,
                else_block,
                ..
            } => {
                ensure_vjp_mask_types_in_block(then_block, value_types, types);
                if let Some(else_block) = else_block {
                    ensure_vjp_mask_types_in_block(else_block, value_types, types);
                }
            }
            AirExpr::Match { arms, .. } => {
                for arm in arms {
                    ensure_vjp_mask_types_in_block(&arm.body, value_types, types);
                }
            }
            _ => {}
        }
    }
}

/// Pre-intern the boolean mask tensor types `tensor<bool, shape>` needed by
/// mask-using VJP rules (`ReLU`, `Max`, `Min`, and non-sum `IndexedScatter`)
/// into the `TypeTable`, so the immutable reverse-AD walk can resolve them via
/// [`bool_mask_type`].
pub fn ensure_vjp_mask_types(primal: &AirFunction, types: &mut TypeTable) {
    let mut value_types = FxHashMap::default();
    for param in &primal.params {
        value_types.insert(param.value, param.ty);
    }
    collect_block_value_types(&primal.body, &mut value_types);
    ensure_vjp_mask_types_in_block(&primal.body, &value_types, types);
}

/// Pre-intern the boolean mask tensor types `tensor<bool, shape>` produced by
/// `ReLU` (and other mask-using) VJPs into the `TypeTable`.
///
/// Mirrors [`ensure_matmul_transpose_types`] and
/// [`ensure_broadcast_reduction_types`]; the production driver calls it
/// alongside those helpers before bottom-up companion generation.
pub fn ensure_relu_mask_types(primal: &AirFunction, types: &mut TypeTable) {
    ensure_vjp_mask_types(primal, types);
}

/// Factor `n > 16` into `(a, b)` with `2 <= a <= b < n` and `a * b == n`,
/// choosing `a` closest to `sqrt(n)` so recursive iota construction emits
/// `O(log n)` bindings for composite sequence lengths (e.g. `4096 -> 64*64 -> 8*8`).
/// Returns `None` for `n <= 16` or prime `n`.
#[must_use]
pub(crate) fn iota_split(n: u64) -> Option<(u64, u64)> {
    if n <= 16 {
        return None;
    }
    let root = n.isqrt();
    for a in (2..=root).rev() {
        if n % a == 0 {
            return Some((a, n / a));
        }
    }
    None
}

fn intern_iota_shapes(n: u64, elem_ty: TypeId, types: &mut TypeTable) {
    intern_tensor_with_literal_dims(elem_ty, &[n], types);
    if let Some((a, b)) = iota_split(n) {
        intern_iota_shapes(a, elem_ty, types);
        if a != b {
            intern_iota_shapes(b, elem_ty, types);
        }
        intern_tensor_with_literal_dims(elem_ty, &[a, 1], types);
        intern_tensor_with_literal_dims(elem_ty, &[1, b], types);
        intern_tensor_with_literal_dims(elem_ty, &[a, b], types);
    }
}

fn ensure_batched_attention_types_in_block(
    block: &AirBlock,
    value_types: &FxHashMap<AirValueId, TypeId>,
    types: &mut TypeTable,
) {
    for binding in &block.bindings {
        match &binding.expr {
            AirExpr::TensorOp {
                op:
                    AirTensorOp::BatchedAttention {
                        policy,
                        kv_heads,
                        q_per_kv,
                        seq,
                        head_dim,
                        ..
                    },
                args,
            } => {
                let Some(elem_ty) = args
                    .first()
                    .and_then(|q| value_types.get(q).copied())
                    .map(|ty| tensor_element_type(peel_tensor_type(ty, types), types))
                else {
                    continue;
                };
                let (Ok(g), Ok(m), Ok(t), Ok(d)) = (
                    u64::try_from(*kv_heads),
                    u64::try_from(*q_per_kv),
                    u64::try_from(*seq),
                    u64::try_from(*head_dim),
                ) else {
                    continue;
                };
                if g == 0 || m == 0 || t == 0 || d == 0 {
                    continue;
                }
                let Some(mt) = m.checked_mul(t) else {
                    continue;
                };
                let Some(gm) = g.checked_mul(m) else {
                    continue;
                };
                let Some(r) = gm.checked_mul(t) else {
                    continue;
                };
                intern_tensor_with_literal_dims(elem_ty, &[g, mt, d], types);
                intern_tensor_with_literal_dims(elem_ty, &[g, d, t], types);
                intern_tensor_with_literal_dims(elem_ty, &[g, mt, t], types);
                intern_tensor_with_literal_dims(elem_ty, &[g, t, mt], types);
                intern_tensor_with_literal_dims(elem_ty, &[r, t], types);
                intern_tensor_with_literal_dims(elem_ty, &[r], types);
                intern_tensor_with_literal_dims(elem_ty, &[t, gm, d], types);
                intern_tensor_with_literal_dims(elem_ty, &[gm, t, d], types);
                if *policy == BuiltinAttentionPolicy::Causal {
                    intern_iota_shapes(t, elem_ty, types);
                    intern_tensor_with_literal_dims(elem_ty, &[t, 1], types);
                    intern_tensor_with_literal_dims(elem_ty, &[1, t], types);
                    intern_tensor_with_literal_dims(elem_ty, &[t, t], types);
                    let bool_ty = types.primitive(Primitive::Bool);
                    intern_tensor_with_literal_dims(bool_ty, &[r, t], types);
                    types.array(elem_ty);
                    let int_ty = types.primitive(Primitive::Int);
                    types.array(int_ty);
                }
            }
            AirExpr::Block(inner) => {
                ensure_batched_attention_types_in_block(inner, value_types, types);
            }
            AirExpr::If {
                then_block,
                else_block,
                ..
            } => {
                ensure_batched_attention_types_in_block(then_block, value_types, types);
                if let Some(else_block) = else_block {
                    ensure_batched_attention_types_in_block(else_block, value_types, types);
                }
            }
            AirExpr::Match { arms, .. } => {
                for arm in arms {
                    ensure_batched_attention_types_in_block(&arm.body, value_types, types);
                }
            }
            _ => {}
        }
    }
}

/// Pre-intern the intermediate tensor and mask types produced by
/// `BatchedAttention` VJP into the `TypeTable`, so the immutable reverse-AD
/// walk can resolve every reshaped, permuted, transposed, and masked binding.
pub fn ensure_batched_attention_types(primal: &AirFunction, types: &mut TypeTable) {
    let mut value_types = FxHashMap::default();
    for param in &primal.params {
        value_types.insert(param.value, param.ty);
    }
    collect_block_value_types(&primal.body, &mut value_types);
    ensure_batched_attention_types_in_block(&primal.body, &value_types, types);
}

/// Check whether the operand's rank is fully covered by the reduction
/// axes, meaning total Sum + Fill is the correct reduction strategy.
pub(crate) fn is_scalar_broadcast_reduction(
    axes: &[usize],
    operand_ty: TypeId,
    types: &TypeTable,
) -> bool {
    if axes.is_empty() {
        return false; // no reduction needed
    }
    // A non-tensor operand ranks 0, never covered by a non-empty axis set.
    axes.len() == tensor_rank(operand_ty, types)
}
