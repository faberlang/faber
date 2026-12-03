//! Tensor attention signature checks: the ruled shape/GQA model, f32 operands, and policy form.
//!
//! The catalog registers both the uncached three-argument row and the cached five-argument
//! row. This module interprets them after lookup: the uncached call checks Q, K, V, and the
//! explicit scale and returns the computed `[rows, kv * qpk * D]` shape; the cached call is
//! refused until cache execution lands. Policy-word validation and forwarding stay in
//! `intrinsics`, which owns every tensor policy row.

use super::TypeChecker;
use crate::index_infer::IndexConstraint;
use crate::{IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId};
use radix_hir::HirCallArg;
use radix_lexer::Span;

/// Check an attention call after its exact-arity row has been resolved.
///
/// The five-argument cached form fails closed with `attention_cached_pending` and does not
/// inspect cache semantics. The three-argument form requires a rank-four f32 Q
/// `[kv, qpk, rows, D]`, rank-three f32 K and V sharing `[kv, T, D]`, and an f32 scalar scale;
/// it returns an f32 tensor whose second extent is `kv * qpk * D`. Static contradictions use
/// `attention_shape_unsupported`, and non-f32 operands use `attention_element_unsupported`.
/// Every argument is still typechecked before an early refusal returns the error type.
pub(super) fn check_tensor_attention(
    checker: &mut TypeChecker<'_>,
    receiver_ty: TypeId,
    args: &mut [HirCallArg],
    span: Span,
) -> TypeId {
    if args.len() == 5 {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::AttentionCachedPending,
            span,
        );
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    }
    if args.len() != 3 {
        checker.wrong_arity(
            radix_diagnostics::DiagnosticId::WrongNumberOfArguments,
            span,
        );
        checker.typecheck_call_arg_exprs(args);
        return checker.error_type;
    }
    let f32_ty = checker
        .types
        .sized_numeric(Primitive::Float, NumericWidth::F32);
    let key_ty = checker.check_expr(&mut args[0].expr);
    let value_ty = checker.check_expr(&mut args[1].expr);
    let scale_ty = checker.check_expr_with_expected(&mut args[2].expr, Some(f32_ty));
    let Some((query_element, query_dims)) = tensor_element_and_dims(checker, receiver_ty) else {
        return attention_shape_error(checker, span);
    };
    if query_dims.len() != 4 {
        return attention_shape_error(checker, span);
    }
    let Some((key_element, key_dims)) = tensor_element_and_dims(checker, key_ty) else {
        return attention_shape_error(checker, span);
    };
    if key_dims.len() != 3 {
        return attention_shape_error(checker, span);
    }
    let Some((value_element, value_dims)) = tensor_element_and_dims(checker, value_ty) else {
        return attention_shape_error(checker, span);
    };
    if value_dims.len() != 3 {
        return attention_shape_error(checker, span);
    }
    if !is_f32(checker, query_element)
        || !is_f32(checker, key_element)
        || !is_f32(checker, value_element)
        || !is_f32(checker, scale_ty)
    {
        checker.invalid_operand_types(
            radix_diagnostics::DiagnosticId::AttentionElementUnsupported,
            span,
        );
        return checker.error_type;
    }
    let coherent = checker.solve_index_constraints(&[
        IndexConstraint::Equal(query_dims[0], key_dims[0]),
        IndexConstraint::Equal(query_dims[3], key_dims[2]),
        IndexConstraint::Equal(query_dims[0], value_dims[0]),
        IndexConstraint::Equal(query_dims[3], value_dims[2]),
        IndexConstraint::Equal(key_dims[1], value_dims[1]),
    ]);
    if !coherent {
        return attention_shape_error(checker, span);
    }
    let kv_qpk_d = product_extent(checker, &[query_dims[0], query_dims[1], query_dims[3]]);
    let result_shape = checker
        .types
        .intern_index(IndexExpr::Tuple(vec![query_dims[2], kv_qpk_d]));
    checker.types.tensor_with_shape(f32_ty, result_shape)
}

fn attention_shape_error(checker: &mut TypeChecker<'_>, span: Span) -> TypeId {
    checker.invalid_operand_types(
        radix_diagnostics::DiagnosticId::AttentionShapeUnsupported,
        span,
    );
    checker.error_type
}

fn is_f32(checker: &TypeChecker<'_>, ty: TypeId) -> bool {
    matches!(
        checker.types.get(checker.resolve_inferred_type(ty)),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    )
}

/// Read a tensor's element and rank-known dimension tuple, peeling access markers.
///
/// A non-tensor, a whole-shape hole, or any shape that does not name its rank returns
/// `None` so the caller reports the attention shape issue instead of inventing a rank.
fn tensor_element_and_dims(
    checker: &mut TypeChecker<'_>,
    ty: TypeId,
) -> Option<(TypeId, Vec<IndexId>)> {
    let resolved = checker.value_carrier_type(ty);
    let resolved = checker.types.peel_access_marker(resolved).1;
    let (element, shape) = match checker.types.get(resolved).clone() {
        Type::Tensor(element, shape) => (element, shape),
        _ => return None,
    };
    let shape = checker.resolve_index(shape);
    match checker.types.get_index(shape).clone() {
        IndexExpr::Tuple(dims) => Some((element, dims)),
        _ => None,
    }
}

/// Fold the literal factors of the output head extent and keep one symbolic term.
///
/// Several symbolic factors have no product term in the index language, so that case (like an
/// overflowing literal product) stays a fresh inference hole rather than inventing an extent.
fn product_extent(checker: &mut TypeChecker<'_>, factors: &[IndexId]) -> IndexId {
    let mut literal = 1u64;
    let mut symbolic = Vec::new();
    for &factor in factors {
        let factor = checker.canonicalize_index(factor);
        match checker.types.get_index(factor).clone() {
            IndexExpr::Literal(value) => {
                let Some(product) = literal.checked_mul(value) else {
                    return checker.fresh_index_hole();
                };
                literal = product;
            }
            _ => symbolic.push(factor),
        }
    }
    if literal == 0 {
        return checker.types.intern_index(IndexExpr::Literal(0));
    }
    match symbolic.as_slice() {
        [] => checker.types.intern_index(IndexExpr::Literal(literal)),
        [only] if literal == 1 => *only,
        [only] => checker.types.intern_index(IndexExpr::Scale {
            base: *only,
            factor: literal,
        }),
        _ => checker.fresh_index_hole(),
    }
}
