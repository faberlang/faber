//! The lazy block-scaled view `w.scaled(scales[, biases])` and its `⋅`.
//!
//! The view alone checks its typed operands and takes the surface type
//! `tensor<S, [N, K]>` (`S` is the scales' element). `⋅` recognizes the view
//! on either side, through at most one transpose, validates the contraction
//! with the dominating group facts, and records the proof for AIR lowering.

use radix_diagnostics::DiagnosticId;
use radix_types::{Type, TypeId};

use crate::passes::typecheck::TypeChecker;
use crate::scaled_contraction::{
    ScaledOperand, ScaledOrientation, validate_scaled_contraction, validate_scaled_operand,
};
use radix_hir::{HirBinOp, HirCallArg, HirExpression, HirExpressionKind};

/// Which side of `⋅` the view occupies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Side {
    Left,
    Right,
}

/// A recognized `scaled` view: its call expression, operands, and whether a
/// transpose sits between it and `⋅`.
struct ScaledView<'a> {
    call: &'a HirExpression,
    receiver: &'a HirExpression,
    args: &'a [HirCallArg],
    transposed: bool,
    side: Side,
}

/// The weights as a `tensor<Q, [N, K]>`: a transposed view is typed as a
/// matrix with the same shape, and the validator reads physical axes from the
/// tensor form.
fn weights_tensor_type(checker: &mut TypeChecker<'_>, ty: TypeId) -> TypeId {
    match checker.types.get(ty) {
        Type::Matrix(element, shape) => checker.types.tensor_with_shape(*element, *shape),
        _ => ty,
    }
}

/// The operand type of a call argument, without carriers or access markers.
fn operand_type(checker: &mut TypeChecker<'_>, expr: &mut HirExpression) -> TypeId {
    let ty = checker.check_expr(expr);
    let ty = checker.value_carrier_type(ty);
    checker.types.peel_access_marker(ty).1
}

/// Unwrap a `⋅` operand that is a `scaled` view, optionally transposed.
fn scaled_view<'a>(
    expr: &'a HirExpression,
    side: Side,
    method_name: &dyn Fn(&radix_lexer::Symbol) -> String,
) -> Option<ScaledView<'a>> {
    let (target, transposed) = match &expr.kind {
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if method_name(method) == "transpose" && args.is_empty() =>
        {
            (receiver.as_ref(), true)
        }
        _ => (expr, false),
    };
    match &target.kind {
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if method_name(method) == "scaled" =>
        {
            Some(ScaledView {
                call: target,
                receiver: receiver.as_ref(),
                args: args.as_slice(),
                transposed,
                side,
            })
        }
        _ => None,
    }
}

/// Typecheck `w.scaled(scales[, biases])`: validate the typed operands and
/// return the surface type `tensor<S, [N, K]>`. The peer extent and the
/// divisibility proof belong to the `⋅` that consumes the view.
pub(super) fn check_tensor_scaled(
    checker: &mut TypeChecker<'_>,
    weights_ty: TypeId,
    args: &mut [HirCallArg],
    span: radix_lexer::Span,
) -> TypeId {
    let Some(first) = args.first_mut() else {
        return checker.error_type;
    };
    let scales_ty = operand_type(checker, &mut first.expr);
    let biases_ty = args
        .get_mut(1)
        .map(|arg| operand_type(checker, &mut arg.expr));
    let is_error = |ty: TypeId| checker.resolve_inferred_type(ty) == checker.error_type;
    if is_error(weights_ty) || is_error(scales_ty) || biases_ty.is_some_and(is_error) {
        return checker.error_type;
    }
    let weights_ty = weights_tensor_type(checker, weights_ty);
    let operand = ScaledOperand {
        weights: weights_ty,
        scales: scales_ty,
        biases: biases_ty,
    };
    match validate_scaled_operand(checker.types, operand) {
        Ok(evidence) => match checker.types.get(weights_ty) {
            Type::Tensor(_, shape) => checker.types.tensor_with_shape(evidence.element, *shape),
            _ => checker.error_type,
        },
        Err(error) => {
            checker.invalid_operand_types(error.diagnostic(), span);
            checker.error_type
        }
    }
}

/// Validate a `⋅` whose left or right operand is a `scaled` view. Returns the
/// result type when the check owns the operator (`Some`), and `None` when no
/// view is present and the ordinary product rules decide.
pub(super) fn check_scaled_dot(
    checker: &mut TypeChecker<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<TypeId> {
    if op != HirBinOp::Dot {
        return None;
    }
    let resolve = |symbol: &radix_lexer::Symbol| {
        checker.interner.map_or_else(
            || String::new(),
            |interner| interner.resolve(*symbol).to_owned(),
        )
    };
    let name = &resolve;
    let left = scaled_view(lhs, Side::Left, name);
    let right = scaled_view(rhs, Side::Right, name);
    let (view, peer) = match (left, right) {
        (None, None) => return None,
        (Some(view), None) => (view, rhs),
        (None, Some(view)) => (view, lhs),
        (Some(_), Some(_)) => {
            checker.invalid_operand_types(DiagnosticId::GlyphOperandsUnsupported, lhs.span);
            return Some(checker.error_type);
        }
    };
    let Some(peer_ty) = peer.ty else {
        return Some(checker.error_type);
    };
    let carrier = checker.value_carrier_type(peer_ty);
    let peer_ty = checker.types.peel_access_marker(carrier).1;
    let operand_types: Option<Vec<TypeId>> = std::iter::once(view.receiver.ty)
        .chain(view.args.iter().map(|arg| arg.expr.ty))
        .collect();
    let Some(mut types) = operand_types else {
        return Some(checker.error_type);
    };
    for ty in &mut types {
        let carrier = checker.value_carrier_type(*ty);
        *ty = checker.types.peel_access_marker(carrier).1;
    }
    let operand = ScaledOperand {
        weights: weights_tensor_type(checker, types[0]),
        scales: types[1],
        biases: types.get(2).copied(),
    };
    let orientation = match (view.side, view.transposed) {
        (Side::Left, false) => ScaledOrientation::Left,
        (Side::Left, true) => ScaledOrientation::TransposedLeft,
        (Side::Right, true) => ScaledOrientation::TransposedRight,
        (Side::Right, false) => ScaledOrientation::UntransposedRight,
    };
    match validate_scaled_contraction(
        checker.types,
        operand,
        peer_ty,
        orientation,
        &checker.flow.range_flow,
    ) {
        Ok(contract) => {
            checker
                .types
                .scaled_contractions
                .insert(view.call.id.0, Box::new(contract));
            // The surface type is an ordinary tensor: the product rules decide
            // the result shape exactly as for a dequantized operand.
            None
        }
        Err(error) => {
            checker.invalid_operand_types(error.diagnostic(), lhs.span);
            Some(checker.error_type)
        }
    }
}
