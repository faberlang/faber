//! Exact integer emission for the Swift backend (d11-6 rulings 14, 15, 17, 19,
//! 22, 23; unit U6s).
//!
//! An integer expression computes the exact mathematical result, whose type
//! comes from typecheck (`expr.ty`), never from the destination. A tree of
//! integer operators is emitted as calls into the `faberX*` helper block
//! (`crate::exact_int`): native `Int` operands use checked native arithmetic,
//! widening only on overflow; every other operand enters an `Int128` carrier.
//! Every operator checks the `[-2^63, 2^64 - 1]` range, and only the root
//! leaves the carrier: through the expression's own type (a plain range
//! check) or through an implicit store node (the slot's policy: trap, reduce,
//! or clamp).

use super::{generate_expr, generate_narrowed_use_expr};
use crate::SwiftCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{
    HirBinOp, HirConversionTarget, HirExpression, HirExpressionKind, HirLiteral, HirStoreKind,
    HirStoreSite, HirUnOp,
};
use radix_types::{NumericWidth, Primitive, Type, TypeId};

/// Overflow policy of an integer slot or expression type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Policy {
    Trapping,
    Wrapping,
    Saturating,
}

/// The integer shape of a type: its width, policy and whether it is bare `int`.
#[derive(Debug, Clone, Copy)]
pub(super) struct IntShape {
    bare: bool,
    width: NumericWidth,
    policy: Policy,
}

impl IntShape {
    fn swift_type(self) -> Result<String, CodegenError> {
        if self.bare {
            return Ok("Int".to_owned());
        }
        crate::types::sized_numeric_to_swift(Primitive::Int, self.width)
    }

    fn bounds(self) -> Option<(i128, i128)> {
        self.width.integer_range()
    }
}

fn normalize<'a>(mut ty: &'a Type, types: &'a radix_types::TypeTable) -> &'a Type {
    while let Type::Alias(_, inner) | Type::Ref(_, inner) = ty {
        ty = types.get(*inner);
    }
    crate::types::bare_float(ty)
}

fn type_shape(ty: &Type) -> Option<IntShape> {
    let (bare, width, policy) = match ty {
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            (true, NumericWidth::I64, Policy::Trapping)
        }
        Type::Primitive(Primitive::Unsigned) => (false, NumericWidth::U64, Policy::Trapping),
        Type::SizedNumeric(Primitive::Int, width) => (false, *width, Policy::Trapping),
        Type::ModularWord(width) => (false, *width, Policy::Wrapping),
        Type::SaturatingWord(width) => (false, *width, Policy::Saturating),
        _ => return None,
    };
    if !width.is_fixed_int() {
        return None;
    }
    Some(IntShape {
        bare,
        width,
        policy,
    })
}

pub(super) fn shape_of_type_id(codegen: &SwiftCodegen<'_>, ty: TypeId) -> Option<IntShape> {
    type_shape(normalize(codegen.ty(ty), codegen.types))
}

fn int_shape(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> Option<IntShape> {
    expr.ty.and_then(|ty| shape_of_type_id(codegen, ty))
}

/// An operand that lifts into the exact carrier: an integer-typed expression,
/// words included, or a bare integer literal the checker left untyped.
pub(super) fn is_int_operand(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    match expr.ty {
        Some(_) => int_shape(codegen, expr).is_some(),
        None => matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(_))),
    }
}

pub(super) fn is_float_operand(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    matches!(
        expr.ty.map(|ty| normalize(codegen.ty(ty), codegen.types)),
        Some(
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64)
        )
    )
}

fn exact_fn(op: HirBinOp) -> Option<&'static str> {
    Some(match op {
        HirBinOp::Add => "faberXAdd",
        HirBinOp::Sub => "faberXSub",
        HirBinOp::Mul => "faberXMul",
        HirBinOp::Div => "faberXDiv",
        HirBinOp::Mod => "faberXMod",
        HirBinOp::Shl => "faberXShl",
        HirBinOp::Shr => "faberXShr",
        HirBinOp::BitAnd => "faberXAnd",
        HirBinOp::BitOr => "faberXOr",
        HirBinOp::BitXor => "faberXXor",
        _ => return None,
    })
}

fn exact_wide_fn(op: HirBinOp) -> Option<&'static str> {
    Some(match op {
        HirBinOp::Add => "faberXAddWide",
        HirBinOp::Sub => "faberXSubWide",
        HirBinOp::Mul => "faberXMulWide",
        HirBinOp::Div => "faberXDivWide",
        HirBinOp::Mod => "faberXModWide",
        HirBinOp::Shl => "faberXShlWide",
        HirBinOp::Shr => "faberXShr",
        HirBinOp::BitAnd => "faberXAndWide",
        HirBinOp::BitOr => "faberXOrWide",
        HirBinOp::BitXor => "faberXXorWide",
        _ => return None,
    })
}

/// A plain `wrapping<u64>` value, or arithmetic built on one.
fn has_wrapping_u64_origin(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    if expr.ty.is_some_and(|ty| {
        matches!(
            normalize(codegen.ty(ty), codegen.types),
            Type::ModularWord(NumericWidth::U64)
        )
    }) {
        return true;
    }
    match &expr.kind {
        HirExpressionKind::Binary(_, lhs, rhs) => {
            has_wrapping_u64_origin(codegen, lhs) || has_wrapping_u64_origin(codegen, rhs)
        }
        HirExpressionKind::Unary(_, operand) => has_wrapping_u64_origin(codegen, operand),
        _ => false,
    }
}

/// Static interval of a wrapping-word arithmetic tree. `None` when a leaf is
/// not a word or an integer literal, or a divisor crosses zero.
fn wrapping_origin_interval(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
) -> Option<(i128, i128)> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => {
            let value = i128::from(*value);
            Some((value, value))
        }
        HirExpressionKind::Path(_) => {
            let shape = int_shape(codegen, expr)?;
            if shape.policy == Policy::Trapping {
                return None;
            }
            shape.bounds()
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => {
            let (lo, hi) = wrapping_origin_interval(codegen, operand)?;
            Some((hi.checked_neg()?, lo.checked_neg()?))
        }
        HirExpressionKind::Binary(op, lhs, rhs)
            if matches!(
                *op,
                HirBinOp::Add | HirBinOp::Sub | HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod
            ) =>
        {
            let (al, ah) = wrapping_origin_interval(codegen, lhs)?;
            let (bl, bh) = wrapping_origin_interval(codegen, rhs)?;
            match op {
                HirBinOp::Add => Some((al.checked_add(bl)?, ah.checked_add(bh)?)),
                HirBinOp::Sub => Some((al.checked_sub(bh)?, ah.checked_sub(bl)?)),
                HirBinOp::Mul => {
                    let corners = [
                        al.checked_mul(bl)?,
                        al.checked_mul(bh)?,
                        ah.checked_mul(bl)?,
                        ah.checked_mul(bh)?,
                    ];
                    Some((
                        corners.iter().copied().min()?,
                        corners.iter().copied().max()?,
                    ))
                }
                HirBinOp::Div if bl > 0 => {
                    let corners = [al / bl, al / bh, ah / bl, ah / bh];
                    Some((
                        corners.iter().copied().min()?,
                        corners.iter().copied().max()?,
                    ))
                }
                HirBinOp::Mod if bl > 0 => {
                    let bound = bh.checked_sub(1)?;
                    let lo = if al < 0 { -bound } else { 0 };
                    Some((lo, bound))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// An inferred plain slot whose wrapping-`u64` initializer fits `u64` but not
/// `i64` stores the nonnegative `u64` carrier (`2^63` exceeds bare `int`).
fn wrapping_origin_u64_shape(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    site: &HirStoreSite,
    shape: IntShape,
) -> Option<IntShape> {
    if site.kind != HirStoreKind::Declaration || site.inferred_from.is_none() {
        return None;
    }
    if shape.width != NumericWidth::I64 || shape.policy != Policy::Trapping {
        return None;
    }
    if !has_wrapping_u64_origin(codegen, source) {
        return None;
    }
    let (lo, hi) = wrapping_origin_interval(codegen, source)?;
    let (slot_lo, slot_hi) = shape.bounds()?;
    if (lo >= slot_lo && hi <= slot_hi) || lo < 0 || hi > i128::from(u64::MAX) {
        return None;
    }
    Some(IntShape {
        bare: false,
        width: NumericWidth::U64,
        policy: Policy::Trapping,
    })
}

/// Swift type of a local whose initializer promotes from inferred `int` to `u64`.
pub(crate) fn promoted_wrapping_local_swift<'a>(
    codegen: &SwiftCodegen<'a>,
    init: &HirExpression,
) -> Option<&'static str> {
    let HirExpressionKind::Conversion {
        route: None,
        source,
        target: HirConversionTarget::Type(target),
        implicit: Some(site),
        ..
    } = &init.kind
    else {
        return None;
    };
    let shape = shape_of_type_id(codegen, *target)?;
    wrapping_origin_u64_shape(codegen, source, site, shape).map(|_| "UInt64")
}

fn has_wrapping_leaf(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    if int_shape(codegen, expr).is_some_and(|shape| shape.policy == Policy::Wrapping) {
        return true;
    }
    match &expr.kind {
        HirExpressionKind::Binary(_, lhs, rhs) => {
            has_wrapping_leaf(codegen, lhs) || has_wrapping_leaf(codegen, rhs)
        }
        HirExpressionKind::Unary(_, operand) => has_wrapping_leaf(codegen, operand),
        _ => false,
    }
}

/// Carrier width required to evaluate an exact integer expression tree without
/// spuriously trapping a valid intermediate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExactWidth {
    /// Every intermediate fits in the legacy `[-2^63, 2^64 - 1]` cap.
    Cap64,
    /// Exceeds the 64-bit cap (or reads a wrapping word), but fits signed `Int128`.
    Wide128,
    /// At least one intermediate exceeds `Int128` or envelope analysis is unbounded;
    /// evaluate through `FaberRuntime.Magnus`.
    Magnus,
}

/// Classify the exact-integer carrier width needed for `expr`.
fn classify_exact_width(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> ExactWidth {
    if radix_codegen_shared::exact_int_envelope::child_exceeds_i128(expr, codegen.types).is_some() {
        return ExactWidth::Magnus;
    }
    match radix_codegen_shared::exact_int_envelope::analyze_exact_int_envelope(expr, codegen.types)
    {
        radix_codegen_shared::exact_int_envelope::EnvelopeAnalysis::Bounded(env) => {
            if !env.fits_i128() {
                // This node's own envelope (e.g. a wrapping `a * b` under a
                // word-route division, which never reaches the child check
                // above) exceeds `Int128`: promote to `Magnus`.
                ExactWidth::Magnus
            } else if env.exceeds_exact_64_cap() || has_wrapping_leaf(codegen, expr) {
                // A wrapping leaf keeps the exact wide value (past the 64-bit
                // cap, inside `Int128`) until a narrowing store; the capped
                // helpers would trap the sum itself.
                ExactWidth::Wide128
            } else {
                ExactWidth::Cap64
            }
        }
        radix_codegen_shared::exact_int_envelope::EnvelopeAnalysis::Unbounded => ExactWidth::Magnus,
        radix_codegen_shared::exact_int_envelope::EnvelopeAnalysis::NonInteger => ExactWidth::Cap64,
    }
}

/// Whether `expr` is an exact integer operation whose evaluation requires the
/// arbitrary-precision `Magnus` carrier.
pub(super) fn is_magnus_exact_operand(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    let exact_form = match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) => {
            is_exact_binary(codegen, expr, *op, lhs, rhs) && codegen.word_route(expr.id).is_none()
        }
        HirExpressionKind::Unary(op, operand) => is_exact_unary(codegen, expr, *op, operand),
        HirExpressionKind::MethodCall(receiver, ..) => {
            exact_method_fn(codegen, expr) == Some("faberXAbs")
                && classify_exact_width(codegen, receiver) == ExactWidth::Magnus
        }
        HirExpressionKind::If {
            then_block,
            then_catch: None,
            else_block: Some(else_block),
            ..
        } => {
            is_int_operand(codegen, expr)
                && int_tail(codegen, then_block).is_some()
                && int_tail(codegen, else_block).is_some()
        }
        _ => false,
    };
    exact_form && classify_exact_width(codegen, expr) == ExactWidth::Magnus
}

/// Whether emitting `expr` through the exact integer path uses the `faberM*` /
/// `Magnus` runtime helper block.
pub(crate) fn expr_uses_magnus_exact(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    if is_magnus_exact_operand(codegen, expr) {
        return true;
    }
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs)
            if compare_plan(codegen, *op, lhs, rhs).is_some()
                || (*op == HirBinOp::TrueDiv
                    && is_int_operand(codegen, lhs)
                    && is_int_operand(codegen, rhs)) =>
        {
            is_magnus_exact_operand(codegen, lhs) || is_magnus_exact_operand(codegen, rhs)
        }
        _ => false,
    }
}

fn is_native_int_operand(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => i64::try_from(*value).is_ok(),
        _ => {
            !is_exact_node(codegen, expr)
                && int_shape(codegen, expr).is_some_and(|shape| shape.bare)
        }
    }
}

/// PERF: Native `Int` arithmetic avoids software `Int128` on the common path.
/// An exact nested operand must stay in the carrier rather than narrow to `Int`.
fn native_int_fn(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<&'static str> {
    let helper = match op {
        HirBinOp::Add => "faberXAddInt",
        HirBinOp::Mul => "faberXMulInt",
        _ => return None,
    };
    (is_native_int_operand(codegen, lhs)
        && is_native_int_operand(codegen, rhs)
        && (!matches!(lhs.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
            || !matches!(rhs.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))))
    .then_some(helper)
}

fn generate_native_int_operand(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Literal(HirLiteral::Int(value)) = &expr.kind {
        writer.write(&value.to_string());
        Ok(())
    } else {
        generate_narrowed_use_expr(codegen, expr, writer)
    }
}

/// Whether `expr = lhs op rhs` is an exact integer operation: the checker
/// typed it as a trapping integer and both operands are integers.
pub(super) fn is_exact_binary(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    exact_fn(op).is_some()
        && int_shape(codegen, expr).is_some_and(|shape| shape.policy == Policy::Trapping)
        && is_int_operand(codegen, lhs)
        && is_int_operand(codegen, rhs)
}

/// The exact integer method twins with no operator: `absolutum` and
/// `potentia`. The checker types the call with its range (`|i8|` is `u8`, `xⁿ`
/// its interval, a variable exponent the 64-bit cap); the value itself is
/// computed exactly in `Int128`.
pub(super) fn exact_method_fn(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
) -> Option<&'static str> {
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
        return None;
    };
    let name = match (
        radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method)),
        args.len(),
    ) {
        (Some(radix_intrinsics::IntrinsicId::Abs), 0) => "faberXAbs",
        _ => return None,
    };
    (int_shape(codegen, expr).is_some_and(|shape| shape.policy == Policy::Trapping)
        && int_shape(codegen, receiver).is_some()
        && args.iter().all(|arg| is_int_operand(codegen, &arg.expr)))
    .then_some(name)
}

/// Whether `expr = op operand` is an exact integer `-x` or `∼x`. A negated
/// literal stays a plain Swift constant.
pub(super) fn is_exact_unary(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    op: HirUnOp,
    operand: &HirExpression,
) -> bool {
    matches!(op, HirUnOp::Neg | HirUnOp::BitNot)
        && !(op == HirUnOp::Neg
            && matches!(operand.kind, HirExpressionKind::Literal(HirLiteral::Int(_))))
        && int_shape(codegen, expr).is_some_and(|shape| shape.policy == Policy::Trapping)
        && is_int_operand(codegen, operand)
}

/// A list `.sum()` over integers (ruling 21): trapping inputs and word-element
/// wrapping/saturating inputs fold exactly in `Int128`, checked against the
/// 64-bit cap per addition and typed by the range rule (`i64` or `u64`). The
/// following store node applies the word's reduce or clamp policy, never the fold.
pub(super) fn is_list_sum(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
        return false;
    };
    if radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
        != Some(radix_intrinsics::IntrinsicId::Sum)
        || !args.is_empty()
        || !int_shape(codegen, expr).is_some_and(|shape| shape.policy == Policy::Trapping)
    {
        return false;
    }
    let Some(receiver_ty) = receiver.ty else {
        return false;
    };
    let Type::Array(elem) = normalize(codegen.ty(receiver_ty), codegen.types) else {
        return false;
    };
    shape_of_type_id(codegen, *elem).is_some()
}

/// Whether a range sum or product is an exact integer operation whose
/// enclosing expression can keep the fold in the carrier.
pub(super) fn is_exact_reduction(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Reduction {
        op: radix_hir::HirReductionOp::Sum | radix_hir::HirReductionOp::Product,
        source,
        body,
        ..
    } = &expr.kind
    else {
        return false;
    };
    matches!(&source.kind, HirExpressionKind::Range { .. })
        && expr
            .ty
            .and_then(|ty| shape_of_type_id(codegen, ty))
            .is_some_and(|shape| shape.policy == Policy::Trapping)
        && match body {
            Some(body) => {
                super::reduction::term_value(body).is_some_and(|term| is_int_operand(codegen, term))
            }
            None => source.ty.is_some_and(|ty| match codegen.types.get(ty) {
                Type::Range(element, _) => shape_of_type_id(codegen, *element).is_some(),
                _ => false,
            }),
        }
}

fn is_exact_method(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    exact_method_fn(codegen, expr).is_some() || is_list_sum(codegen, expr)
}

/// An exact integer operation node (its value is not clipped to its type).
pub(super) fn is_exact_node(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) => is_exact_binary(codegen, expr, *op, lhs, rhs),
        HirExpressionKind::Unary(op, operand) => is_exact_unary(codegen, expr, *op, operand),
        HirExpressionKind::MethodCall(..) => is_exact_method(codegen, expr),
        HirExpressionKind::Reduction { .. } => is_exact_reduction(codegen, expr),
        _ => false,
    }
}

/// Whether a `Conversio { implicit }` node stores an integer into an integer
/// slot (the slot's policy applies), or one tensor into another (the
/// element's scalar store rule applies per cell).
pub(super) fn implicit_store_applies(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
) -> bool {
    inf_conversio_applies(codegen, source, target)
        || (shape_of_type_id(codegen, target).is_some() && is_int_operand(codegen, source))
        || tensor_store_applies(codegen, source, target)
}

/// Whether `target` is the bounded trapping integer slot an `inf` value
/// narrows into (`inf` itself is total and policy words need an authored
/// conversion).
pub(super) fn inf_target_applies(codegen: &SwiftCodegen<'_>, target: TypeId) -> bool {
    shape_of_type_id(codegen, target).is_some_and(|shape| {
        shape.policy == Policy::Trapping && shape.width.integer_range().is_some()
    })
}

/// Whether `source ↦ target` is the checked narrowing of an `inf` into a
/// bounded trapping integer.
pub(super) fn inf_conversio_applies(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
) -> bool {
    super::inf::is_inf_expr(codegen, source) && inf_target_applies(codegen, target)
}

/// Whether the node lands one tensor in another with an integer element:
/// the checker keeps the container kind and shape, so the element's scalar
/// store rule carries over per cell.
fn tensor_store_applies(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
) -> bool {
    let Some(element) = super::collection::tensor_element_type(codegen, Some(target)) else {
        return false;
    };
    shape_of_type_id(codegen, element).is_some()
        && super::collection::tensor_element_type(codegen, source.ty).is_some()
}

/// Whether this expression emits through the `faberX*` helper block.
pub(crate) fn expr_uses_exact_helper(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    if super::tensor_lift::classify_select(codegen, expr)
        .is_some_and(|plan| plan.result_kind == super::tensor_lift::ElementKind::Integer)
    {
        return true;
    }
    if super::tensor_lift::classify_lift(codegen, expr).is_some_and(|plan| {
        (matches!(plan.operation, super::tensor_lift::LiftOp::Compare(_))
            && (plan.lhs_kind == super::tensor_lift::ElementKind::Integer
                || plan.rhs_kind == Some(super::tensor_lift::ElementKind::Integer)))
            || plan.result_kind == super::tensor_lift::ElementKind::Integer
            || (plan.operation == super::tensor_lift::LiftOp::TrueDiv
                && plan.lhs_kind == super::tensor_lift::ElementKind::Integer
                && plan.rhs_kind == Some(super::tensor_lift::ElementKind::Integer))
    }) {
        return true;
    }
    if super::glyph_product::uses_exact_helper(codegen, expr)
        || super::list_arithmetic::uses_exact_helper(codegen, expr)
    {
        return true;
    }
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs) => {
            is_exact_binary(codegen, expr, *op, lhs, rhs)
                || compare_plan(codegen, *op, lhs, rhs).is_some()
                || (*op == HirBinOp::TrueDiv
                    && is_int_operand(codegen, lhs)
                    && is_int_operand(codegen, rhs))
        }
        HirExpressionKind::Unary(op, operand) => is_exact_unary(codegen, expr, *op, operand),
        HirExpressionKind::MethodCall(..) => is_exact_method(codegen, expr),
        HirExpressionKind::Reduction { .. } => is_exact_reduction(codegen, expr),
        HirExpressionKind::Conversion {
            implicit: Some(_),
            source,
            target: HirConversionTarget::Type(target),
            route: None,
            ..
        } => implicit_store_applies(codegen, source, *target),
        HirExpressionKind::Conversion {
            source,
            target: HirConversionTarget::Type(target),
            route: None,
            ..
        } => inf_conversio_applies(codegen, source, *target),
        HirExpressionKind::ConversionAssign { source, target, .. } => {
            super::inf::is_inf_expr(codegen, source)
                && target.ty.is_some_and(|ty| inf_target_applies(codegen, ty))
        }
        _ => false,
    }
}

/// An index operand. Swift subscripts take `Int`, so a computed integer index
/// (typed by the range rule, e.g. `u16`) converts its exact value to `Int`; the
/// subscript's own bounds check still applies. Map keys keep their key type.
pub(super) fn generate_index_operand(
    codegen: &SwiftCodegen<'_>,
    object: &HirExpression,
    index: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if object.ty.is_some_and(
        |ty| matches!(codegen.ty(ty), Type::Map(key, _) if super::inf::is_inf_type(codegen, *key)),
    ) {
        return super::inf::write_inf_operand(codegen, index, writer);
    }
    let map_object = object
        .ty
        .is_some_and(|ty| matches!(codegen.ty(ty), Type::Map(_, _)));
    if !map_object && is_exact_node(codegen, index) {
        if is_magnus_exact_operand(codegen, index) {
            writer.write("faberInfNarrow(");
            generate_magnus_exact_operand(codegen, index, writer)?;
            writer.write(", Int.self, \"i64\")");
        } else {
            writer.write("Int(");
            generate_exact_operand(codegen, index, writer)?;
            writer.write(")");
        }
        return Ok(());
    }
    generate_expr(codegen, index, writer)
}

/// The integer tail of a statement-free branch block.
fn int_tail<'a>(
    codegen: &SwiftCodegen<'_>,
    block: &'a radix_hir::HirBlock,
) -> Option<&'a HirExpression> {
    if !block.statements.is_empty() {
        return None;
    }
    block
        .expr
        .as_deref()
        .filter(|tail| is_int_operand(codegen, tail))
}

fn write_int128_as_magnus(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("({ (value: Int128) in Magnus(signedHigh: Int64(truncatingIfNeeded: value >> 64), low: UInt64(truncatingIfNeeded: value)) })(");
    generate_exact_operand(codegen, expr, writer)?;
    writer.write(")");
    Ok(())
}

/// The exact value of an integer expression as a `FaberRuntime.Magnus` Swift expression.
pub(super) fn generate_magnus_exact_operand(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Binary(op @ (HirBinOp::Div | HirBinOp::Mod), lhs, rhs)
            if codegen.word_route(expr.id).is_some() =>
        {
            let Some((word_ty, signed)) = super::ops::modular_word_division_shape(
                codegen.word_route(expr.id).ok_or_else(|| CodegenError {
                    message: "word-operand division route is missing".to_owned(),
                    args: Vec::new(),
                })?,
            ) else {
                return Err(CodegenError {
                    message: "modular-word division operand has no Swift word type".to_owned(),
                    args: Vec::new(),
                });
            };
            writer.write(if signed {
                "Magnus(Int64("
            } else {
                "Magnus(UInt64("
            });
            super::ops::generate_modular_word_division(
                codegen, *op, word_ty, signed, lhs, rhs, writer,
            )?;
            writer.write("))");
        }
        HirExpressionKind::Binary(op, lhs, rhs)
            if is_exact_binary(codegen, expr, *op, lhs, rhs) =>
        {
            match op {
                HirBinOp::Add | HirBinOp::Sub => {
                    writer.write("(");
                    generate_magnus_exact_operand(codegen, lhs, writer)?;
                    writer.write(if *op == HirBinOp::Add { " + " } else { " - " });
                    generate_magnus_exact_operand(codegen, rhs, writer)?;
                    writer.write(")");
                }
                HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod | HirBinOp::Shl | HirBinOp::Shr => {
                    writer.write(match op {
                        HirBinOp::Mul => "faberMMul(",
                        HirBinOp::Div => "faberMDiv(",
                        HirBinOp::Mod => "faberMRem(",
                        HirBinOp::Shl => "faberMShl(",
                        _ => "faberMShr(",
                    });
                    generate_magnus_exact_operand(codegen, lhs, writer)?;
                    writer.write(", ");
                    generate_magnus_exact_operand(codegen, rhs, writer)?;
                    writer.write(")");
                }
                HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => {
                    writer.write("(");
                    generate_magnus_exact_operand(codegen, lhs, writer)?;
                    writer.write(match op {
                        HirBinOp::BitAnd => ".bitwiseAnd(",
                        HirBinOp::BitOr => ".bitwiseOr(",
                        _ => ".bitwiseXor(",
                    });
                    generate_magnus_exact_operand(codegen, rhs, writer)?;
                    writer.write("))");
                }
                _ => write_int128_as_magnus(codegen, expr, writer)?,
            }
        }
        HirExpressionKind::MethodCall(receiver, ..)
            if exact_method_fn(codegen, expr) == Some("faberXAbs") =>
        {
            writer.write("(");
            generate_magnus_exact_operand(codegen, receiver, writer)?;
            writer.write(").absoluteValue()");
        }
        HirExpressionKind::MethodCall(..) if is_list_sum(codegen, expr) => {
            write_int128_as_magnus(codegen, expr, writer)?;
        }
        HirExpressionKind::Unary(op, operand) if is_exact_unary(codegen, expr, *op, operand) => {
            match op {
                HirUnOp::Neg => {
                    writer.write("(-(");
                    generate_magnus_exact_operand(codegen, operand, writer)?;
                    writer.write("))");
                }
                _ => {
                    writer.write("(");
                    generate_magnus_exact_operand(codegen, operand, writer)?;
                    writer.write(").bitwiseNot()");
                }
            }
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand)
            if matches!(operand.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
                && is_int_operand(codegen, expr) =>
        {
            if let HirExpressionKind::Literal(HirLiteral::Int(value)) = &operand.kind {
                if i64::try_from(*value).is_ok() {
                    writer.write(&format!("(-Magnus(Int64({value})))"));
                } else {
                    writer.write(&format!("(-Magnus(UInt64({value})))"));
                }
            }
        }
        HirExpressionKind::Reduction { .. } if is_exact_reduction(codegen, expr) => {
            write_int128_as_magnus(codegen, expr, writer)?;
        }
        HirExpressionKind::Literal(HirLiteral::Int(value)) => {
            if i64::try_from(*value).is_ok() {
                writer.write(&format!("Magnus(Int64({value}))"));
            } else {
                writer.write(&format!("Magnus(UInt64({value}))"));
            }
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block: Some(else_block),
        } if is_int_operand(codegen, expr)
            && int_tail(codegen, then_block).is_some()
            && int_tail(codegen, else_block).is_some() =>
        {
            writer.write("{ () -> Magnus in if ");
            super::generate_expr(codegen, cond, writer)?;
            for (index, block) in [then_block, else_block].into_iter().enumerate() {
                writer.write(if index == 0 {
                    " { return "
                } else {
                    " } else { return "
                });
                if let Some(tail) = int_tail(codegen, block) {
                    generate_magnus_exact_operand(codegen, tail, writer)?;
                }
            }
            writer.write(" } }()");
        }
        _ => match int_shape(codegen, expr) {
            Some(shape) if shape.width == NumericWidth::SignedBits(128) => {
                writer.write("({ (value: Int128) in Magnus(signedHigh: Int64(truncatingIfNeeded: value >> 64), low: UInt64(truncatingIfNeeded: value)) })(");
                generate_narrowed_use_expr(codegen, expr, writer)?;
                writer.write(")");
            }
            Some(shape) if shape.width == NumericWidth::UnsignedBits(128) => {
                writer.write("({ (value: UInt128) in Magnus(unsignedHigh: UInt64(truncatingIfNeeded: value >> 64), low: UInt64(truncatingIfNeeded: value)) })(");
                generate_narrowed_use_expr(codegen, expr, writer)?;
                writer.write(")");
            }
            Some(shape) if shape.bounds().is_some_and(|(lo, _)| lo >= 0) => {
                writer.write("Magnus(UInt64(");
                generate_narrowed_use_expr(codegen, expr, writer)?;
                writer.write("))");
            }
            _ => {
                writer.write("Magnus(Int64(");
                generate_narrowed_use_expr(codegen, expr, writer)?;
                writer.write("))");
            }
        },
    }
    Ok(())
}

/// The exact value of an integer expression as an `Int128` Swift expression.
pub(super) fn generate_exact_operand(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if is_magnus_exact_operand(codegen, expr) {
        writer.write("faberInfNarrow(");
        generate_magnus_exact_operand(codegen, expr, writer)?;
        writer.write(", Int128.self, \"i128\")");
        return Ok(());
    }
    match &expr.kind {
        HirExpressionKind::Binary(op @ (HirBinOp::Div | HirBinOp::Mod), lhs, rhs)
            if codegen.word_route(expr.id).is_some() =>
        {
            // A word-operand division keeps the word's semantics and fault
            // text (`modular division failed`), never the exact carrier's
            // division; the word result re-enters the exact carrier.
            let Some((word_ty, signed)) = super::ops::modular_word_division_shape(
                codegen.word_route(expr.id).ok_or_else(|| CodegenError {
                    message: "word-operand division route is missing".to_owned(),
                    args: Vec::new(),
                })?,
            ) else {
                return Err(CodegenError {
                    message: "modular-word division operand has no Swift word type".to_owned(),
                    args: Vec::new(),
                });
            };
            writer.write("Int128(");
            super::ops::generate_modular_word_division(
                codegen, *op, word_ty, signed, lhs, rhs, writer,
            )?;
            writer.write(")");
        }
        HirExpressionKind::Binary(op, lhs, rhs)
            if is_exact_binary(codegen, expr, *op, lhs, rhs) =>
        {
            let wide = classify_exact_width(codegen, expr) == ExactWidth::Wide128;
            if !wide && let Some(native) = native_int_fn(codegen, *op, lhs, rhs) {
                writer.write(native);
                writer.write("(");
                generate_native_int_operand(codegen, lhs, writer)?;
                writer.write(", ");
                generate_native_int_operand(codegen, rhs, writer)?;
                writer.write(")");
                return Ok(());
            }
            let helper = if wide {
                exact_wide_fn(*op).unwrap_or("faberXAddWide")
            } else {
                exact_fn(*op).unwrap_or("faberXAdd")
            };
            writer.write(helper);
            writer.write("(");
            // The product of two native signed integers always fits Int128.
            // A remainder consumes that wide value before the narrow result
            // is checked; checking the product against the 64-bit carrier
            // would reject a perfectly fitting remainder.
            if !wide
                && *op == HirBinOp::Mod
                && let HirExpressionKind::Binary(HirBinOp::Mul, a, b) = &lhs.kind
                && native_int_fn(codegen, HirBinOp::Mul, a, b).is_some()
            {
                writer.write("(Int128(");
                generate_native_int_operand(codegen, a, writer)?;
                writer.write(") * Int128(");
                generate_native_int_operand(codegen, b, writer)?;
                writer.write("))");
            } else {
                generate_exact_operand(codegen, lhs, writer)?;
            }
            writer.write(", ");
            generate_exact_operand(codegen, rhs, writer)?;
            writer.write(")");
        }
        HirExpressionKind::MethodCall(receiver, _, _, args, _)
            if exact_method_fn(codegen, expr).is_some() =>
        {
            let method = exact_method_fn(codegen, expr).unwrap_or("faberXAbs");
            let name = if method == "faberXAbs"
                && classify_exact_width(codegen, receiver) == ExactWidth::Wide128
            {
                "faberXAbsWide"
            } else {
                method
            };
            writer.write(name);
            writer.write("(");
            generate_exact_operand(codegen, receiver, writer)?;
            for arg in args {
                writer.write(", ");
                generate_exact_operand(codegen, &arg.expr, writer)?;
            }
            writer.write(")");
        }
        HirExpressionKind::MethodCall(receiver, ..) if is_list_sum(codegen, expr) => {
            writer.write("faberXSum(");
            generate_narrowed_use_expr(codegen, receiver, writer)?;
            writer.write(")");
        }
        HirExpressionKind::Unary(op, operand) if is_exact_unary(codegen, expr, *op, operand) => {
            let wide = classify_exact_width(codegen, expr) == ExactWidth::Wide128;
            let name = match (*op, wide) {
                (HirUnOp::Neg, true) => "faberXNegWide(",
                (HirUnOp::Neg, false) => "faberXNeg(",
                (_, true) => "faberXNotWide(",
                (_, false) => "faberXNot(",
            };
            writer.write(name);
            generate_exact_operand(codegen, operand, writer)?;
            writer.write(")");
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand)
            if matches!(operand.kind, HirExpressionKind::Literal(HirLiteral::Int(_)))
                && is_int_operand(codegen, expr) =>
        {
            if let HirExpressionKind::Literal(HirLiteral::Int(value)) = &operand.kind {
                writer.write(&format!("(-{value} as Int128)"));
            }
        }
        HirExpressionKind::Reduction { .. } if is_exact_reduction(codegen, expr) => {
            super::reduction::generate_exact(codegen, expr, writer)?;
        }
        // A bare literal takes the `Int128` parameter type at the call site.
        HirExpressionKind::Literal(HirLiteral::Int(value)) => {
            writer.write(&value.to_string());
        }
        // A value conditional over integers: each branch stays an exact value
        // and the enclosing store applies the slot policy once to the chosen one.
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block: Some(else_block),
        } if is_int_operand(codegen, expr)
            && int_tail(codegen, then_block).is_some()
            && int_tail(codegen, else_block).is_some() =>
        {
            writer.write("{ () -> Int128 in if ");
            super::generate_expr(codegen, cond, writer)?;
            for (index, block) in [then_block, else_block].into_iter().enumerate() {
                writer.write(if index == 0 {
                    " { return "
                } else {
                    " } else { return "
                });
                if let Some(tail) = int_tail(codegen, block) {
                    generate_exact_operand(codegen, tail, writer)?;
                }
            }
            writer.write(" } }()");
        }
        _ => {
            writer.write("Int128(");
            generate_narrowed_use_expr(codegen, expr, writer)?;
            writer.write(")");
        }
    }
    Ok(())
}

pub(super) fn swift_string(text: &str) -> String {
    let mut out = String::from("\"");
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

/// Leave the exact carrier through a trapping range check for `shape`.
fn write_range_checked(
    shape: IntShape,
    position: &str,
    extra: &str,
    writer: &mut CodeWriter,
    exact: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let swift_ty = shape.swift_type()?;
    writer.write("faberXStore(");
    exact(writer)?;
    writer.write(&format!(
        ", {swift_ty}.self, {}, {}, {})",
        swift_string(shape.width.rust_type()),
        swift_string(position),
        swift_string(extra)
    ));
    Ok(())
}

/// Leave the `Magnus` carrier through a trapping range check for `shape`.
fn write_magnus_range_checked(
    shape: IntShape,
    position: &str,
    extra: &str,
    writer: &mut CodeWriter,
    magnus: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let swift_ty = shape.swift_type()?;
    writer.write("faberInfStore(");
    magnus(writer)?;
    writer.write(&format!(
        ", {swift_ty}.self, {:?}, {:?}, {:?})",
        shape.width.rust_type(),
        position,
        extra
    ));
    Ok(())
}

/// An exact integer operation used as an ordinary value: its result leaves the
/// carrier through the expression's own type.
pub(super) fn generate_exact_root(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut shape = int_shape(codegen, expr).ok_or_else(|| CodegenError {
        message: "exact integer expression lost its integer type".to_owned(),
        args: Vec::new(),
    })?;
    if shape.width.integer_range().is_none() {
        // Widened static intermediate types (e.g. `SignedBits(256)` for
        // `cp * 16 + hex_val(h)`) still lower through `Int128` whenever
        // exact envelope analysis proves every intermediate fits `i128`,
        // and evaluate through `Magnus` otherwise.
        shape = IntShape {
            bare: false,
            width: NumericWidth::SignedBits(128),
            policy: Policy::Trapping,
        };
    }
    if is_magnus_exact_operand(codegen, expr) {
        return write_magnus_range_checked(shape, "expression result", "", writer, |writer| {
            generate_magnus_exact_operand(codegen, expr, writer)
        });
    }
    write_range_checked(shape, "expression result", "", writer, |writer| {
        generate_exact_operand(codegen, expr, writer)
    })
}

/// Whether `place ↑` / `place ↓` needs the policy store: trapping and
/// saturating integer slots. Wrapping words keep `&+=` / `&-=`.
pub(crate) fn inc_dec_applies(codegen: &SwiftCodegen<'_>, target: &HirExpression) -> bool {
    int_shape(codegen, target).is_some_and(|shape| shape.policy != Policy::Wrapping)
}

/// `place ↑` / `place ↓` (d11-6 row 4): the place plus or minus one, computed
/// exactly and stored back under the slot's policy. A trapping slot traps with
/// the runner's assignment text; `saturating<W>` clamps.
pub(crate) fn generate_inc_dec(
    codegen: &SwiftCodegen<'_>,
    target: &HirExpression,
    increment: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut shape = int_shape(codegen, target).ok_or_else(|| CodegenError {
        message: "increment target is not an integer slot".to_owned(),
        args: Vec::new(),
    })?;
    if let HirExpressionKind::Path(def) = &target.kind
        && shape.bare
        && shape.width == NumericWidth::I64
        && shape.policy == Policy::Trapping
        && codegen.promoted_wrapping_u64_locals.borrow().contains(def)
    {
        shape = IntShape {
            bare: false,
            width: NumericWidth::U64,
            policy: Policy::Trapping,
        };
    }
    // An indexed place with an effectful index or receiver (`xs[idx()] ↑`)
    // binds those components once (the `_fabidx`/`_fabrecv` convention), so the
    // read and the store below share one evaluation. A pure place is written
    // twice, which is unobservable.
    let mut bound_place = None;
    if let HirExpressionKind::Index(object, index) = &target.kind
        && !matches!(index.kind, HirExpressionKind::Range { .. })
        && (super::is_effectful(index) || super::is_effectful(object))
    {
        writer.write("do { ");
        let mut receiver = CodeWriter::new();
        if super::is_effectful(object) {
            writer.write(&format!(
                "let {} = ",
                super::collection::NIL_SAFE_RECEIVER_TEMP
            ));
            generate_expr(codegen, object, writer)?;
            writer.write("; ");
            receiver.write(super::collection::NIL_SAFE_RECEIVER_TEMP);
        } else {
            generate_expr(codegen, object, &mut receiver)?;
        }
        let mut subscript = CodeWriter::new();
        if super::is_effectful(index) {
            writer.write(&format!(
                "let {} = ",
                super::collection::NIL_SAFE_INDEX_TEMP
            ));
            generate_index_operand(codegen, object, index, writer)?;
            writer.write("; ");
            subscript.write(super::collection::NIL_SAFE_INDEX_TEMP);
        } else {
            generate_index_operand(codegen, object, index, &mut subscript)?;
        }
        let prefix = if super::collection::is_checked_array_object(codegen, object) {
            codegen.uses_trap_helpers.set(true);
            "faberChecked: "
        } else {
            ""
        };
        bound_place = Some(format!(
            "{}[{}{}]",
            receiver.finish(),
            prefix,
            subscript.finish()
        ));
    }
    if let Some(place) = &bound_place {
        writer.write(place);
    } else {
        super::generate_place_expr(codegen, target, writer)?;
    }
    writer.write(" = ");
    let exact = |writer: &mut CodeWriter| {
        if let Some(place) = &bound_place {
            writer.write(&format!("Int128({place})"));
        } else {
            generate_exact_operand(codegen, target, writer)?;
        }
        writer.write(if increment { " + 1" } else { " - 1" });
        Ok(())
    };
    if shape.policy == Policy::Saturating {
        writer.write(&format!("{}(clamping: ", shape.swift_type()?));
        exact(writer)?;
        writer.write(")");
    } else {
        let position = match &target.kind {
            HirExpressionKind::Path(def) => {
                format!("assignment to `{}`", codegen.resolve_def_raw(*def))
            }
            HirExpressionKind::Field(_, field) => {
                format!("assignment to `{}`", codegen.resolve_symbol(*field))
            }
            _ => "assignment".to_owned(),
        };
        write_range_checked(shape, &position, "", writer, exact)?;
    }
    if bound_place.is_some() {
        writer.write(" }");
    }
    Ok(())
}

/// `(a op b) ↦ T` over a computed integer root: the conversion consumes the
/// exact `Int128` value, not the root narrowed to its range-rule type. Textus
/// and float targets read it directly; a trapping integer target narrows it
/// with a range check (`⊥` recovers, otherwise the initializer traps).
pub(super) fn try_generate_exact_root_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !is_exact_node(codegen, source) {
        return Ok(false);
    }
    let use_magnus = is_magnus_exact_operand(codegen, source);
    match normalize(codegen.ty(target), codegen.types) {
        Type::Primitive(Primitive::String) => {
            writer.write("String(describing: ");
            if use_magnus {
                generate_magnus_exact_operand(codegen, source, writer)?;
            } else {
                generate_exact_operand(codegen, source, writer)?;
            }
            writer.write(")");
        }
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64) => {
            writer.write(&crate::types::type_to_swift(codegen, target)?);
            writer.write("(");
            if use_magnus {
                writer.write("(");
                generate_magnus_exact_operand(codegen, source, writer)?;
                writer.write(").toDouble()");
            } else {
                generate_exact_operand(codegen, source, writer)?;
            }
            writer.write(")");
        }
        ty => {
            let Some(shape) = type_shape(ty).filter(|shape| shape.policy == Policy::Trapping)
            else {
                return Ok(false);
            };
            let swift_ty = shape.swift_type()?;
            if use_magnus {
                if let Some(rec) = recovery {
                    writer.write("(faberInfNarrowed(");
                    generate_magnus_exact_operand(codegen, source, writer)?;
                    writer.write(&format!(", {swift_ty}.self) ?? "));
                    generate_expr(codegen, rec, writer)?;
                    writer.write(")");
                } else {
                    writer.write("faberInfNarrow(");
                    generate_magnus_exact_operand(codegen, source, writer)?;
                    writer.write(&format!(
                        ", {swift_ty}.self, {:?})",
                        shape.width.rust_type()
                    ));
                }
            } else if let Some(rec) = recovery {
                writer.write(&format!("({swift_ty}(exactly: "));
                generate_exact_operand(codegen, source, writer)?;
                writer.write(") ?? ");
                generate_expr(codegen, rec, writer)?;
                writer.write(")");
            } else {
                writer.write(&format!("{swift_ty}("));
                generate_exact_operand(codegen, source, writer)?;
                writer.write(")");
            }
        }
    }
    Ok(true)
}

/// The exact source family for a ruling-24 conversio into a word type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum WordConversioSource {
    Integer,
    Decimal,
}

/// Ruling 24: `x ↦ wrapping<W>` / `saturating<W>` never fails. The source
/// is an integer of any family (words included) or a decimal.
pub(super) fn word_conversio_source(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
) -> Option<WordConversioSource> {
    let target_shape = shape_of_type_id(codegen, target)?;
    if target_shape.policy == Policy::Trapping {
        return None;
    }
    if let Some(Type::SizedNumeric(Primitive::Int, width)) =
        source.ty.map(|ty| normalize(codegen.ty(ty), codegen.types))
        && width.is_decimal()
    {
        return Some(WordConversioSource::Decimal);
    }
    is_int_operand(codegen, source).then_some(WordConversioSource::Integer)
}

/// Emit a ruling-24 conversio into a word type: reduce mod 2^W or clamp the
/// exact source value (a decimal first rounds half-even to an integer).
pub(super) fn generate_word_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    decimal: WordConversioSource,
    rounding: Option<super::control::Rounding>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = shape_of_type_id(codegen, target).ok_or_else(|| CodegenError {
        message: "word conversio target is not an integer word".to_owned(),
        args: Vec::new(),
    })?;
    if !matches!(decimal, WordConversioSource::Decimal) && is_magnus_exact_operand(codegen, source)
    {
        let helper = if matches!(shape.policy, Policy::Wrapping) {
            "faberMWrap"
        } else {
            "faberMClamp"
        };
        writer.write(&format!("{helper}("));
        generate_magnus_exact_operand(codegen, source, writer)?;
        writer.write(&format!(", {}.self)", shape.swift_type()?));
        return Ok(());
    }
    let init = policy_init(shape.policy);
    writer.write(&format!("{}({init}: ", shape.swift_type()?));
    if let WordConversioSource::Decimal = decimal {
        let suffix = rounding.map_or("", super::control::Rounding::dec_suffix);
        writer.write(&format!("faberDecRound{suffix}("));
        super::decimal::write_dec(codegen, source, writer)?;
        writer.write(")");
    } else if let HirExpressionKind::Literal(HirLiteral::Int(value)) = &source.kind {
        writer.write(&format!("({value} as Int128)"));
    } else {
        generate_exact_operand(codegen, source, writer)?;
    }
    writer.write(")");
    Ok(())
}

/// The Swift initializer applying a word policy: `wrapping<W>` reduces mod
/// 2^W, `saturating<W>` clamps.
fn policy_init(policy: Policy) -> &'static str {
    if matches!(policy, Policy::Wrapping) {
        "truncatingIfNeeded"
    } else {
        "clamping"
    }
}

fn store_kind_phrase(kind: HirStoreKind) -> &'static str {
    match kind {
        HirStoreKind::Declaration => "declaration",
        HirStoreKind::Assignment => "assignment",
        HirStoreKind::Argument => "argument",
        HirStoreKind::ParameterDefault => "parameter default",
        HirStoreKind::Return => "return",
        HirStoreKind::Yield => "yield",
        HirStoreKind::Throw => "throw",
        HirStoreKind::Field => "field",
        HirStoreKind::Element => "collection element",
        HirStoreKind::TuplePosition => "tuple position",
        HirStoreKind::ConversionDefault => "conversion default",
        HirStoreKind::AwaitBinding => "await-binding",
    }
}

/// The slot position phrase and the inferred-slot suffix of a store trap
/// message, shared by every store check (`ty` is the slot's type spelling).
pub(super) fn store_text(
    codegen: &SwiftCodegen<'_>,
    site: &HirStoreSite,
    ty: &str,
) -> (String, String) {
    let slot = site
        .slot
        .map(|slot| codegen.resolve_symbol(slot).to_owned());
    let position = match (site.kind, &slot) {
        (HirStoreKind::Declaration, Some(slot)) => format!("declaration of `{slot}`"),
        (HirStoreKind::Assignment, Some(slot)) => format!("assignment to `{slot}`"),
        (HirStoreKind::Argument, Some(slot)) => format!("argument `{slot}`"),
        (HirStoreKind::Field, Some(slot)) => format!("field `{slot}`"),
        (HirStoreKind::AwaitBinding, Some(slot)) => format!("await-binding `{slot}`"),
        (kind, _) => store_kind_phrase(kind).to_owned(),
    };
    let extra = site.inferred_origin().map_or_else(String::new, |origin| {
        let name = slot.as_deref().unwrap_or("the slot");
        format!("; `{name}` was inferred as `{ty}` from {origin}, declare its type")
    });
    (position, extra)
}

/// The width of a `trapping<f16>`, `trapping<f32>` or `trapping<f64>` float
/// cell, looking through aliases. A `bf16` or parameterized float cell has no
/// Swift carrier and fails closed in the type speller before a store is
/// reached.
pub(super) fn trapping_float_cell(codegen: &SwiftCodegen<'_>, ty: TypeId) -> Option<NumericWidth> {
    let mut ty = ty;
    while let Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    match codegen.types.get(ty) {
        Type::PolicyFloat(radix_types::FloatPolicy::Trapping, width) => Some(*width),
        _ => None,
    }
}

/// The width of a `saturating<f16>`, `saturating<f32>` or `saturating<f64>`
/// float cell, looking through aliases. A `bf16` or parameterized float cell
/// has no Swift carrier and fails closed in the type speller before a store is
/// reached.
pub(super) fn saturating_float_cell(
    codegen: &SwiftCodegen<'_>,
    ty: TypeId,
) -> Option<NumericWidth> {
    let mut ty = ty;
    while let Type::Alias(_, inner) = codegen.types.get(ty) {
        ty = *inner;
    }
    match codegen.types.get(ty) {
        Type::PolicyFloat(radix_types::FloatPolicy::Saturating, width) => Some(*width),
        _ => None,
    }
}

fn is_float_store_source(codegen: &SwiftCodegen<'_>, source: &HirExpression) -> bool {
    is_float_operand(codegen, source)
        || matches!(
            source.ty.map(|ty| normalize(codegen.ty(ty), codegen.types)),
            Some(Type::SizedNumeric(Primitive::Float, NumericWidth::F16))
        )
        || matches!(
            (&source.ty, &source.kind),
            (
                None,
                HirExpressionKind::Literal(
                    HirLiteral::Int(_)
                        | HirLiteral::Infinity
                        | HirLiteral::NaN
                        | HirLiteral::Float(_)
                        | HirLiteral::FloatText { .. },
                )
            )
        )
        || matches!(
            (&source.ty, &source.kind),
            (None, HirExpressionKind::Unary(HirUnOp::Neg, inner))
                if is_float_store_source(codegen, inner)
        )
}

/// Whether a `Conversio { implicit }` node stores a float (or an untyped
/// numeric literal) into a `trapping` or `saturating` float cell: the one
/// place the cell is checked (N7e D1).
pub(super) fn float_store_applies(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
) -> bool {
    (trapping_float_cell(codegen, target).is_some()
        || saturating_float_cell(codegen, target).is_some())
        && is_float_store_source(codegen, source)
}

/// The Swift expression of the check that a converted float is finite, as an
/// inline closure result: `fail` runs when it is infinite or NaN.
pub(super) fn write_finite_check(
    swift_ty: &str,
    value: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    fail: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&format!("{{ () -> {swift_ty} in let v = "));
    value(writer)?;
    writer.write("; if !v.isFinite { ");
    fail(writer)?;
    writer.write(" }; return v }()");
    Ok(())
}

/// The Swift expression enforcing a bare `saturating<W>` float cell: evaluates
/// `value` once, runs `fail` when it is NaN, clamps `±∞` and overflow to
/// `±T.greatestFiniteMagnitude` using ordered comparisons so `-0.0` preserves
/// its sign, and returns the finite value.
pub(super) fn write_saturating_float_check(
    swift_ty: &str,
    value: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    fail: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut value_writer = CodeWriter::new();
    value(&mut value_writer)?;
    let value_code = value_writer.finish();
    let mut fail_writer = CodeWriter::new();
    fail(&mut fail_writer)?;
    let fail_code = fail_writer.finish();
    let (val_try, val_await) = super::collection::swift_expr_escaping_effects(&value_code);
    let (fail_try, fail_await) = super::collection::swift_expr_escaping_effects(&fail_code);
    let has_try = val_try || fail_try;
    let has_await = val_await || fail_await;
    if has_try {
        writer.write("try ");
    }
    if has_await {
        writer.write("await ");
    }
    let async_kw = if has_await { " async" } else { "" };
    let throws_kw = if has_try { " throws" } else { "" };
    writer.write(&format!(
        "{{ (){async_kw}{throws_kw} -> {swift_ty} in let v: {swift_ty} = {value_code}; if v.isNaN {{ {fail_code} }}; if v < -{swift_ty}.greatestFiniteMagnitude {{ return -{swift_ty}.greatestFiniteMagnitude }}; if v > {swift_ty}.greatestFiniteMagnitude {{ return {swift_ty}.greatestFiniteMagnitude }}; return v }}()"
    ));
    Ok(())
}

/// The implicit float store node: the value converts to the cell's width and
/// applies the cell's policy inline (no prelude helper).
///
/// - `trapping<W>`: a non-finite result traps naming value, type and slot
///   (`inf does not fit in `f32` (declaration of `u`)`).
/// - `saturating<W>`: NaN traps naming the saturating cell and slot, while
///   `±∞` and overflow clamp to `±T.greatestFiniteMagnitude` (preserving `-0.0`).
pub(super) fn generate_float_store(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(width) = saturating_float_cell(codegen, target) {
        let swift_ty = crate::types::type_to_swift(codegen, target)?;
        let (position, extra) = store_text(codegen, site, width.rust_type());
        let message = swift_string(&format!(
            "NaN does not fit in `saturating<{}>` ({position}){extra}",
            width.faber_spelling("float")
        ));
        codegen.uses_trap_helpers.set(true);
        return write_saturating_float_check(
            &swift_ty,
            |writer| {
                writer.write(&format!("{swift_ty}("));
                generate_expr(codegen, source, writer)?;
                writer.write(")");
                Ok(())
            },
            |writer| {
                writer.write(&format!("faberFail({message}, 70)"));
                Ok(())
            },
            writer,
        );
    }
    let width = trapping_float_cell(codegen, target).ok_or_else(|| CodegenError {
        message: "implicit store target is not a policy float cell".to_owned(),
        args: Vec::new(),
    })?;
    let swift_ty = crate::types::type_to_swift(codegen, target)?;
    let (position, extra) = store_text(codegen, site, width.rust_type());
    let tail = swift_string(&format!(
        " does not fit in `{}` ({position}){extra}",
        width.rust_type()
    ));
    write_finite_check(
        &swift_ty,
        |writer| {
            writer.write(&format!("{swift_ty}("));
            generate_expr(codegen, source, writer)?;
            writer.write(")");
            Ok(())
        },
        |writer| {
            writer.write(&format!(
                "faberFail((v.isNaN ? \"NaN\" : v < 0 ? \"-inf\" : \"inf\") + {tail}, 70)"
            ));
            Ok(())
        },
        writer,
    )
}

/// Whether a `Conversio { implicit }` node lands a decimal in a `d64` slot.
pub(super) fn decimal_store_applies(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
) -> bool {
    super::decimal::is_decimal(codegen, source)
        && radix_types::numeric_width::effective_width(codegen.types, target)
            .is_some_and(NumericWidth::is_decimal)
}

/// The implicit decimal store node (D11.7): the exact value rounds half-even
/// to scale 8 and traps outside the `d64` carrier.
pub(super) fn generate_decimal_store(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (position, extra) = store_text(codegen, site, "d64");
    super::decimal::write_stored(codegen, source, &position, &extra, writer)
}

fn try_generate_native_int_store(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    position: &str,
    extra: &str,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Binary(op, lhs, rhs) = &source.kind else {
        return Ok(false);
    };
    if !is_exact_binary(codegen, source, *op, lhs, rhs) {
        return Ok(false);
    }
    let Some(native) = native_int_fn(codegen, *op, lhs, rhs) else {
        return Ok(false);
    };
    writer.write(native);
    writer.write("Store(");
    generate_native_int_operand(codegen, lhs, writer)?;
    writer.write(", ");
    generate_native_int_operand(codegen, rhs, writer)?;
    writer.write(&format!(
        ", {}, {})",
        swift_string(position),
        swift_string(extra)
    ));
    Ok(true)
}

/// The implicit store node (d11-6 ruling 17b): the exact source value lands
/// in the slot under the slot's policy. Trapping checks the range and traps
/// naming value, type and slot (the runner's `implicit_store_out_of_range`
/// text), `wrapping<W>` reduces, `saturating<W>` clamps.
pub(super) fn generate_implicit_store(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if inf_conversio_applies(codegen, source, target) {
        return generate_inf_implicit_store(codegen, source, target, site, writer);
    }
    if tensor_store_applies(codegen, source, target) {
        return generate_tensor_store(codegen, source, target, site, writer);
    }
    let mut shape = shape_of_type_id(codegen, target).ok_or_else(|| CodegenError {
        message: "implicit store target is not an integer slot".to_owned(),
        args: Vec::new(),
    })?;
    if let Some(promoted) = wrapping_origin_u64_shape(codegen, source, site, shape) {
        shape = promoted;
    } else if site.kind == HirStoreKind::Assignment
        && shape.bare
        && shape.width == NumericWidth::I64
        && shape.policy == Policy::Trapping
        && codegen
            .promoted_assignment_target
            .get()
            .is_some_and(|def| codegen.promoted_wrapping_u64_locals.borrow().contains(&def))
    {
        // The local was declared `UInt64` (see `stmt.rs`); a later
        // assignment must land through the same `UInt64` store shape,
        // whatever the source expression's own interval is.
        shape = IntShape {
            bare: false,
            width: NumericWidth::U64,
            policy: Policy::Trapping,
        };
    }
    if is_magnus_exact_operand(codegen, source) {
        return match shape.policy {
            Policy::Trapping => {
                let (position, extra) = store_text(codegen, site, shape.width.rust_type());
                write_magnus_range_checked(shape, &position, &extra, writer, |writer| {
                    generate_magnus_exact_operand(codegen, source, writer)
                })
            }
            Policy::Wrapping | Policy::Saturating => {
                let helper = if matches!(shape.policy, Policy::Wrapping) {
                    "faberMWrap"
                } else {
                    "faberMClamp"
                };
                writer.write(&format!("{helper}("));
                generate_magnus_exact_operand(codegen, source, writer)?;
                writer.write(&format!(", {}.self)", shape.swift_type()?));
                Ok(())
            }
        };
    }
    let exact = |writer: &mut CodeWriter| generate_exact_operand(codegen, source, writer);
    match shape.policy {
        Policy::Trapping => {
            let (position, extra) = store_text(codegen, site, shape.width.rust_type());
            if shape.bare
                && try_generate_native_int_store(codegen, source, &position, &extra, writer)?
            {
                return Ok(());
            }
            write_range_checked(shape, &position, &extra, writer, exact)
        }
        Policy::Wrapping | Policy::Saturating => {
            let init = policy_init(shape.policy);
            writer.write(&format!("{}({init}: ", shape.swift_type()?));
            if let HirExpressionKind::Literal(HirLiteral::Int(value)) = &source.kind {
                // A bare literal argument would default to `Int`.
                writer.write(&format!("({value} as Int128)"));
            } else {
                exact(writer)?;
            }
            writer.write(")");
            Ok(())
        }
    }
}

/// Land an exact integer cell in an element slot under its overflow policy.
pub(super) fn write_cell_landing(
    codegen: &SwiftCodegen<'_>,
    element: TypeId,
    site: &HirStoreSite,
    value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = shape_of_type_id(codegen, element).ok_or_else(|| CodegenError {
        message: "tensor lift result element is not an integer slot".to_owned(),
        args: Vec::new(),
    })?;
    let cell_ty = crate::types::type_to_swift(codegen, element)?;
    let (position, extra) = store_text(codegen, site, shape.width.rust_type());
    match shape.policy {
        Policy::Trapping => writer.write(&format!(
            "faberXStore(Int128({value}), {cell_ty}.self, {}, {}, {})",
            swift_string(shape.width.rust_type()),
            swift_string(&position),
            swift_string(&extra)
        )),
        Policy::Wrapping => {
            writer.write(&format!("{cell_ty}(truncatingIfNeeded: Int128({value}))"))
        }
        Policy::Saturating => writer.write(&format!("{cell_ty}(clamping: Int128({value}))")),
    }
    Ok(())
}

/// The checked narrowing of an `inf` into a bounded trapping slot. The
/// `Magnus` value can exceed the exact carrier, so the width fit is checked
/// on the bignum itself and traps with the store's own wording.
fn generate_inf_implicit_store(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let shape = shape_of_type_id(codegen, target).ok_or_else(|| CodegenError {
        message: "implicit store target is not an integer slot".to_owned(),
        args: Vec::new(),
    })?;
    let (position, extra) = store_text(codegen, site, shape.width.rust_type());
    writer.write("faberInfStore(");
    generate_expr(codegen, source, writer)?;
    writer.write(&format!(
        ", {}.self, {:?}, {:?}, {:?})",
        shape.swift_type()?,
        shape.width.rust_type(),
        position,
        extra
    ));
    Ok(())
}

/// Emit an authored `inf ↦ bounded trapping integer` conversion: the checked
/// narrowing traps in the conversion class unless a `⊥` recovery is present.
pub(super) fn generate_inf_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !inf_conversio_applies(codegen, source, target) {
        return Ok(false);
    }
    let shape = shape_of_type_id(codegen, target).ok_or_else(|| CodegenError {
        message: "inf conversion target is not an integer slot".to_owned(),
        args: Vec::new(),
    })?;
    let swift_ty = shape.swift_type()?;
    if let Some(recovery) = recovery {
        writer.write("(faberInfNarrowed(");
        generate_expr(codegen, source, writer)?;
        writer.write(&format!(", {swift_ty}.self) ?? "));
        generate_expr(codegen, recovery, writer)?;
        writer.write(")");
    } else {
        writer.write("faberInfNarrow(");
        generate_expr(codegen, source, writer)?;
        writer.write(&format!(
            ", {swift_ty}.self, {:?})",
            shape.width.rust_type()
        ));
    }
    Ok(true)
}

/// The elementwise implicit store into a tensor: every source cell lands in
/// the element slot under its policy, once, at this store, with the scalar
/// store's trap wording and sysexits status.
fn generate_tensor_store(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let element =
        super::collection::tensor_element_type(codegen, Some(target)).ok_or_else(|| {
            CodegenError {
                message: "implicit tensor store target is not a tensor".to_owned(),
                args: Vec::new(),
            }
        })?;
    let _shape = shape_of_type_id(codegen, element).ok_or_else(|| CodegenError {
        message: "implicit tensor store element is not an integer slot".to_owned(),
        args: Vec::new(),
    })?;
    let cell_ty = crate::types::type_to_swift(codegen, element)?;
    writer.write("{ () -> FaberTensor<");
    writer.write(&cell_ty);
    writer.write("> in let _fabtsrc = ");
    generate_expr(codegen, source, writer)?;
    writer.write("; return FaberTensor<");
    writer.write(&cell_ty);
    writer.write(">(data: _fabtsrc.data.map { ");
    write_cell_landing(codegen, element, site, "$0", writer)?;
    writer.write(" }, shape: _fabtsrc.shape) }()");
    Ok(())
}

/// How a cross-family or exact-operand comparison is emitted.
enum ComparePlan {
    /// Two integers, at least one an exact node: compare in the carrier.
    IntInt,
    /// Integer on the left, float on the right.
    IntFloat,
    /// Float on the left, integer on the right.
    FloatInt,
    /// `≈` / `≉` between two integers: the exact tolerance rule.
    IntApprox,
}

fn compare_plan(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<ComparePlan> {
    if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
        // xt-ap: `≈` between integers is exact; a float or decimal operand
        // keeps the caller's float tolerance formula.
        return (is_int_operand(codegen, lhs) && is_int_operand(codegen, rhs))
            .then_some(ComparePlan::IntApprox);
    }
    let ordering = matches!(
        op,
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
    );
    let equality = matches!(
        op,
        HirBinOp::Eq
            | HirBinOp::NotEq
            | HirBinOp::StrictEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
    );
    if !(ordering || equality) {
        return None;
    }
    let (lhs_int, rhs_int) = (is_int_operand(codegen, lhs), is_int_operand(codegen, rhs));
    if lhs_int && rhs_int {
        // An exact operation may lie past its own type (`i64::MIN / -1`), so
        // compare through the carrier. Swift's heterogeneous `BinaryInteger`
        // comparison is already exact for plain operands. Value equality
        // (`≡`) stays on that carrier only for a wrapping-`u64` origin; other
        // exact equalities still narrow through their own type.
        if !(is_exact_node(codegen, lhs) || is_exact_node(codegen, rhs)) {
            return None;
        }
        if matches!(
            op,
            HirBinOp::Eq | HirBinOp::NotEq | HirBinOp::StrictEq | HirBinOp::StrictNotEq
        ) && !has_wrapping_u64_origin(codegen, lhs)
            && !has_wrapping_u64_origin(codegen, rhs)
        {
            return None;
        }
        return Some(ComparePlan::IntInt);
    }
    if lhs_int && is_float_operand(codegen, rhs) {
        return Some(ComparePlan::IntFloat);
    }
    if rhs_int && is_float_operand(codegen, lhs) {
        return Some(ComparePlan::FloatInt);
    }
    None
}

pub(super) fn comparison_glyph(op: HirBinOp) -> &'static str {
    match op {
        HirBinOp::ApproxEq | HirBinOp::Eq | HirBinOp::StrictEq => "==",
        HirBinOp::ApproxNotEq | HirBinOp::NotEq | HirBinOp::StrictNotEq => "!=",
        HirBinOp::Lt => "<",
        HirBinOp::Gt => ">",
        HirBinOp::LtEq => "<=",
        _ => ">=",
    }
}

/// Exact comparisons of exact operations and against floats (ruling 22): the
/// integer is never rounded to `Double`. NaN is false under every ordering
/// and under `≅`.
pub(super) fn try_generate_exact_compare(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(plan) = compare_plan(codegen, op, lhs, rhs) else {
        return Ok(false);
    };
    match plan {
        ComparePlan::IntApprox => {
            let use_magnus =
                is_magnus_exact_operand(codegen, lhs) || is_magnus_exact_operand(codegen, rhs);
            if op == HirBinOp::FuzzyNotEq {
                writer.write("!");
            }
            if use_magnus {
                writer.write("faberMApprox(");
                generate_magnus_exact_operand(codegen, lhs, writer)?;
                writer.write(", ");
                generate_magnus_exact_operand(codegen, rhs, writer)?;
                writer.write(")");
            } else {
                writer.write("faberXApprox(");
                generate_exact_operand(codegen, lhs, writer)?;
                writer.write(", ");
                generate_exact_operand(codegen, rhs, writer)?;
                writer.write(")");
            }
        }
        ComparePlan::IntInt => {
            let use_magnus =
                is_magnus_exact_operand(codegen, lhs) || is_magnus_exact_operand(codegen, rhs);
            writer.write("(");
            if use_magnus {
                generate_magnus_exact_operand(codegen, lhs, writer)?;
                writer.write(&format!(" {} ", comparison_glyph(op)));
                generate_magnus_exact_operand(codegen, rhs, writer)?;
            } else {
                generate_exact_operand(codegen, lhs, writer)?;
                writer.write(&format!(" {} ", comparison_glyph(op)));
                generate_exact_operand(codegen, rhs, writer)?;
            }
            writer.write(")");
        }
        ComparePlan::IntFloat | ComparePlan::FloatInt => {
            let int_left = matches!(plan, ComparePlan::IntFloat);
            let (int, float) = if int_left { (lhs, rhs) } else { (rhs, lhs) };
            let use_magnus = is_magnus_exact_operand(codegen, int);
            // `f op x` is `x op' f` with the ordering mirrored.
            let effective = if int_left {
                op
            } else {
                match op {
                    HirBinOp::Lt => HirBinOp::Gt,
                    HirBinOp::Gt => HirBinOp::Lt,
                    HirBinOp::LtEq => HirBinOp::GtEq,
                    HirBinOp::GtEq => HirBinOp::LtEq,
                    other => other,
                }
            };
            let (negate, name) = if use_magnus {
                match effective {
                    HirBinOp::Lt => (false, "faberMLtF"),
                    HirBinOp::Gt => (false, "faberMGtF"),
                    HirBinOp::LtEq => (false, "faberMLeF"),
                    HirBinOp::GtEq => (false, "faberMGeF"),
                    HirBinOp::ApproxNotEq => (true, "faberMEqF"),
                    _ => (false, "faberMEqF"),
                }
            } else {
                match effective {
                    HirBinOp::Lt => (false, "faberXLtF"),
                    HirBinOp::Gt => (false, "faberXGtF"),
                    HirBinOp::LtEq => (false, "faberXLeF"),
                    HirBinOp::GtEq => (false, "faberXGeF"),
                    HirBinOp::ApproxNotEq => (true, "faberXEqF"),
                    _ => (false, "faberXEqF"),
                }
            };
            if negate {
                writer.write("!");
            }
            writer.write(name);
            writer.write("(");
            if use_magnus {
                generate_magnus_exact_operand(codegen, int, writer)?;
            } else {
                generate_exact_operand(codegen, int, writer)?;
            }
            writer.write(", Double(");
            generate_expr(codegen, float, writer)?;
            writer.write("))");
        }
    }
    Ok(true)
}

/// `÷` on integers (ruling 23): both operands convert to the float type the
/// checker chose (`Float` for 8/16-bit operands, else `Double`) and divide. An
/// integer zero divisor traps. `false` when either operand is not an integer;
/// float and decimal `÷` then lowers exactly like `/`.
pub(super) fn try_generate_true_division(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !(is_int_operand(codegen, lhs) && is_int_operand(codegen, rhs)) {
        return Ok(false);
    }
    if is_magnus_exact_operand(codegen, lhs) || is_magnus_exact_operand(codegen, rhs) {
        let is_f32 = matches!(
            expr.ty.map(|ty| normalize(codegen.ty(ty), codegen.types)),
            Some(Type::SizedNumeric(Primitive::Float, NumericWidth::F32))
        );
        if is_f32 {
            writer.write("Float(");
        }
        writer.write("faberMTrueDiv(");
        generate_magnus_exact_operand(codegen, lhs, writer)?;
        writer.write(", ");
        generate_magnus_exact_operand(codegen, rhs, writer)?;
        writer.write(")");
        if is_f32 {
            writer.write(")");
        }
        return Ok(true);
    }
    let float_ty = match expr.ty.map(|ty| normalize(codegen.ty(ty), codegen.types)) {
        Some(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)) => "Float",
        _ => "Double",
    };
    writer.write("faberXDivF(");
    generate_exact_operand(codegen, lhs, writer)?;
    writer.write(", ");
    generate_exact_operand(codegen, rhs, writer)?;
    writer.write(&format!(", {float_ty}.self)"));
    Ok(true)
}

#[cfg(test)]
#[path = "exact_wide_test.rs"]
mod tests;
