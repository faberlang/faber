//! Typed classification shared by region inference and writable-place checks.

use crate::{Type, TypeTable, tensor_bracket::is_tensor_type};
use radix_hir::{HirExpression, HirExpressionKind};
use radix_intrinsics::{IntrinsicId, IntrinsicMirKind, MethodIntrinsic, lookup_method_for_type_id};
use radix_lexer::Interner;

pub(super) fn leading_axis_receiver<'a>(
    expr: &'a HirExpression,
    types: &TypeTable,
) -> Option<&'a HirExpression> {
    let HirExpressionKind::Index(receiver, index) = &expr.kind else {
        return None;
    };
    if !is_tensor_type(types, receiver.ty?)
        || !is_tensor_type(types, expr.ty?)
        || matches!(
            index.kind,
            HirExpressionKind::Range { .. } | HirExpressionKind::Array(_)
        )
        || matches!(
            types.get(types.peel_access_marker(index.ty?).1),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. } | Type::Range(..)
        )
    {
        return None;
    }
    Some(receiver)
}

fn window_method<'a>(
    expr: &'a HirExpression,
    types: &TypeTable,
    interner: &Interner,
) -> Option<(&'a HirExpression, &'static MethodIntrinsic)> {
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
        return None;
    };
    let ty = receiver.ty?;
    if !is_tensor_type(types, ty) {
        return None;
    }
    let name = interner.strings().get(method.0 as usize)?;
    Some((
        receiver,
        lookup_method_for_type_id(ty, types, name, args.len())?,
    ))
}

pub(super) fn sized_slice_receiver<'a>(
    expr: &'a HirExpression,
    types: &TypeTable,
    interner: &Interner,
) -> Option<&'a HirExpression> {
    let (receiver, entry) = window_method(expr, types, interner)?;
    matches!(entry.mir_kind, IntrinsicMirKind::TensorSliceView).then_some(receiver)
}

/// An explicit reshape is considered only at a write site, never as a value view.
pub(super) fn writable_window_receiver<'a>(
    expr: &'a HirExpression,
    types: &TypeTable,
    interner: &Interner,
) -> Option<&'a HirExpression> {
    if let Some(receiver) = leading_axis_receiver(expr, types) {
        return Some(receiver);
    }
    let (receiver, entry) = window_method(expr, types, interner)?;
    let HirExpressionKind::MethodCall(_, _, generics, args, _) = &expr.kind else {
        return None;
    };
    (matches!(entry.mir_kind, IntrinsicMirKind::TensorSliceView)
        || (!generics.is_empty()
            && args.is_empty()
            && IntrinsicId::from_canonical_key(entry.faber_name) == Some(IntrinsicId::View)))
    .then_some(receiver)
}
