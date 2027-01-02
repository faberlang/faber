//! The unbounded integer `inf` on the TypeScript backend (inf-delivery rulings
//! 32-46, unit U6t).
//!
//! `inf` is the native `bigint`: exact, never a size trap. Arithmetic on an
//! `inf` result emits `bigint` operators and the `inf` runtime namespace
//! (`inf.div`, `inf.store`, ...): `/` and `%` floor, `⇐`/`⇒` and `potentia` are exact,
//! `∧ ∨ ⊻ ∼` are the two's-complement `bigint` operators. A bounded operand
//! is widened with `BigInt(..)` (`int` itself stays `number`, ruling 19h).
//! Comparisons against any integer, `d64` or float are the exact mathematical
//! comparison; `≈` uses the exact relative-1e-9 rule. Narrowing out of `inf`
//! is a checked store or a failable `↦`; `float ↦ inf` truncates and fails on
//! NaN and infinities.

use super::exact::{Policy, js_string, peel, shape_of_type_id, store_text};
#[allow(clippy::wildcard_imports)]
use super::*;
use radix_codegen_shared::runtime_api::{
    EXACT_STORE, INF_ABS, INF_APPROX, INF_CMP_FLOAT, INF_DIV, INF_FROM_BYTES, INF_FROM_VALOR,
    INF_MOD, INF_PACK, INF_PARSE, INF_POW, INF_SHL, INF_SHR, INF_STORE, INF_TO_BYTES, INF_TO_DEC,
    INF_TO_NUMBER, INF_TRUE_DIV, RuntimeItem,
};
use radix_hir::HirStoreSite;

/// Whether `ty` is the unbounded integer.
pub(crate) fn is_inf_type(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        peel(types.get(ty), types),
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded()
    )
}

/// Whether `ty` is `inf` or `inf ∪ none` (`bigint` or `bigint | null`).
pub(crate) fn is_inf_or_nullable_inf(types: &TypeTable, ty: TypeId) -> bool {
    let inner = types.nullable_inner(ty).unwrap_or(ty);
    is_inf_type(types, inner)
}

/// Emit `value` into a slot typed `target_ty` when that slot is `inf` or
/// `inf ∪ none` and `value` is an integer literal or bounded integer expression
/// that has not yet been widened to `bigint`. Returns `false` for `null`,
/// already-nullable values, or non-`inf` slots.
pub(crate) fn write_stored_inf(
    codegen: &TsCodegen<'_>,
    target_ty: TypeId,
    value: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !is_inf_or_nullable_inf(codegen.types, target_ty) || !is_integer_operand(codegen, value) {
        return Ok(false);
    }
    write_big_operand(codegen, value, writer)?;
    Ok(true)
}

/// Whether `expr` has the unbounded integer type.
pub(crate) fn is_inf_expr(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| is_inf_type(codegen.types, ty))
}

/// How an integer operand reaches a `bigint` expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Big {
    /// Already a `bigint` (an `inf`, or a `bigint`-carried 64-bit word).
    Native,
    /// An integer literal: written as a `bigint` literal.
    Literal,
    /// A `number`-carried integer: widened with `BigInt(..)`.
    Number,
}

fn is_float_ty(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    )
}

/// The text of an integer literal operand (`7`, or `-7` under a negation).
fn literal_text(expr: &HirExpression) -> Option<String> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(value.to_string()),
        HirExpressionKind::Literal(HirLiteral::BigInt(digits)) => Some(digits.to_string()),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => match &inner.kind {
            HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(format!("-{value}")),
            HirExpressionKind::Literal(HirLiteral::BigInt(digits)) => Some(format!("-{digits}")),
            _ => None,
        },
        _ => None,
    }
}

/// Whether a `coalesce` arm is an integer (bounded or `inf`), possibly behind `none`.
fn coalesce_arm_is_integer(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    let types = codegen.types;
    if let HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) = &expr.kind {
        return coalesce_arm_is_integer(codegen, lhs) && coalesce_arm_is_integer(codegen, rhs);
    }
    if big_kind(codegen, expr).is_some() {
        return true;
    }
    let Some(ty) = expr.ty else {
        return false;
    };
    let inner = types.nullable_inner(ty).unwrap_or(ty);
    is_inf_type(types, inner) || shape_of_type_id(types, inner).is_some()
}

/// Whether `expr` is a non-null `coalesce` carrying an `inf` arm whose HIR
/// type may still be `inf ∪ none`.
pub(crate) fn is_inf_coalesce(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) = &expr.kind else {
        return false;
    };
    let types = codegen.types;
    let arm_has_inf = |arm: &HirExpression| {
        arm.ty.is_some_and(|ty| {
            let inner = types.nullable_inner(ty).unwrap_or(ty);
            is_inf_type(types, inner)
        }) || is_inf_coalesce(codegen, arm)
    };
    coalesce_arm_is_integer(codegen, lhs)
        && big_kind(codegen, rhs).is_some()
        && (arm_has_inf(lhs) || arm_has_inf(rhs))
}

fn big_kind(codegen: &TsCodegen<'_>, expr: &HirExpression) -> Option<Big> {
    let types = codegen.types;
    let ty = expr.ty.map(|ty| peel(types.get(ty), types));
    if ty.is_some_and(is_float_ty) {
        return None;
    }
    if literal_text(expr).is_some() {
        return Some(Big::Literal);
    }
    if super::exact::is_wide_exact_expr(codegen, expr) {
        return Some(Big::Native);
    }
    // `acc coalesce 0` is one integer. Its HIR type can stay `int ∪ none` or
    // `inf ∪ none`, which cannot enter a `bigint` op directly until `BigInt`
    // joins the split carrier.
    if let HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) = &expr.kind
        && coalesce_arm_is_integer(codegen, lhs)
        && big_kind(codegen, rhs).is_some()
    {
        return Some(Big::Number);
    }
    match ty? {
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded() => Some(Big::Native),
        Type::SizedNumeric(Primitive::Int, width) => width.is_fixed_int().then_some(Big::Number),
        Type::ModularWord(word) if crate::types::is_bigint_word(*word) => Some(Big::Number),
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_) => Some(Big::Number),
        // A ranged cell (`wrapping<u32, lo ‥ hi>`, `saturating<u8, lo ‥ hi>`)
        // is an integer. Narrow widths are `number`; 64-bit widths are the
        // split carrier. Both enter a bigint expression through `BigInt`.
        _ => expr
            .ty
            .and_then(|id| shape_of_type_id(types, id))
            .map(|_| Big::Number),
    }
}

fn is_integer_operand(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    big_kind(codegen, expr).is_some()
}

/// Emit a non-null `inf` coalesce as one `bigint` expression: each arm joins
/// to `bigint` on its own carrier, so the fallback is never evaluated eagerly
/// and a null arm is never widened to `0n`.
fn write_inf_coalesce(
    codegen: &TsCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(");
    write_inf_coalesce_arm(codegen, lhs, writer)?;
    writer.write(" ?? ");
    write_inf_coalesce_arm(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// Whether `expr` is an `inf` (or `inf ∪ none`) node.
fn arm_is_inf_carried(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    let types = codegen.types;
    expr.ty
        .is_some_and(|ty| is_inf_type(types, types.nullable_inner(ty).unwrap_or(ty)))
}

/// Emit one arm of a non-null `inf` coalesce as a `bigint`, or as a lazy
/// `bigint | null` when the arm is a nullable bounded integer: the widening
/// stays behind a null check, so `null` reaches the fallback instead of
/// `BigInt(null)` throwing. A nested coalesce recurses through its own arms.
fn write_inf_coalesce_arm(
    codegen: &TsCodegen<'_>,
    arm: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) = &arm.kind
        && (is_inf_coalesce(codegen, arm) || arm_is_inf_carried(codegen, arm))
    {
        return write_inf_coalesce(codegen, lhs, rhs, writer);
    }
    let types = codegen.types;
    let Some(inner) = arm.ty.and_then(|ty| types.nullable_inner(ty)) else {
        return write_big_operand(codegen, arm, writer);
    };
    // A nullable `inf` arm already has the `bigint` carrier; every bounded
    // integer arm (a `number`, or a split `number | bigint` word) needs the
    // join that `write_big_operand` gives a non-null arm.
    let needs_join = !is_inf_type(types, inner) && shape_of_type_id(types, inner).is_some();
    if !needs_join {
        return generate_expr(codegen, arm, writer);
    }
    writer.write("((v: number | bigint | null) => v === null ? null : BigInt(v))(");
    generate_expr(codegen, arm, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit an integer operand as a `bigint` expression.
fn write_big_operand(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if super::exact::is_wide_exact_expr(codegen, expr) {
        match &expr.kind {
            HirExpressionKind::Binary(op, lhs, rhs) => {
                if write_integer_binary(codegen, *op, lhs, rhs, writer)? {
                    return Ok(());
                }
            }
            HirExpressionKind::Unary(op, operand) => {
                writer.write(if *op == HirUnOp::Neg { "(-" } else { "(~" });
                write_big_operand(codegen, operand, writer)?;
                writer.write(")");
                return Ok(());
            }
            _ => {}
        }
    }
    match big_kind(codegen, expr) {
        Some(Big::Literal) => {
            let text = literal_text(expr).unwrap_or_default();
            if let Some(magnitude) = text.strip_prefix('-') {
                writer.write(&format!("(-{magnitude}n)"));
            } else {
                writer.write(&format!("{text}n"));
            }
        }
        Some(Big::Number) => {
            writer.write("BigInt(");
            super::exact::generate_integer_value(codegen, expr, writer)?;
            writer.write(")");
        }
        Some(Big::Native) | None => super::exact::generate_integer_value(codegen, expr, writer)?,
    }
    Ok(())
}

/// Emit an integer operator tree as one `bigint` expression: every operator
/// node runs on `bigint`, so nothing leaves the exact range before the store
/// that reduces it. Leaves enter through [`write_big_operand`].
pub(crate) fn write_wide(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    use super::exact::{is_chain_operand, is_wrapping_commuting_op};
    let types = codegen.types;
    if literal_text(expr).is_some() {
        return write_big_operand(codegen, expr, writer);
    }
    match &expr.kind {
        HirExpressionKind::Binary(HirBinOp::Shl, lhs, rhs)
            if codegen.wide_int_value()
                && expr
                    .ty
                    .and_then(|ty| shape_of_type_id(types, ty))
                    .is_some_and(|shape| shape.policy == Policy::Trapping)
                && is_chain_operand(types, lhs)
                && is_chain_operand(types, rhs) =>
        {
            writer.write(&format!("{}(", codegen.runtime_helper(&INF_SHL)));
            write_wide(codegen, lhs, writer)?;
            writer.write(", ");
            write_wide(codegen, rhs, writer)?;
            writer.write(")");
            Ok(())
        }
        HirExpressionKind::Binary(op, lhs, rhs)
            if is_wrapping_commuting_op(*op)
                && is_chain_operand(types, lhs)
                && is_chain_operand(types, rhs) =>
        {
            if let Some(operator) = arithmetic_operator(*op) {
                writer.write("(");
                write_wide(codegen, lhs, writer)?;
                writer.write(&format!(" {operator} "));
                write_wide(codegen, rhs, writer)?;
                writer.write(")");
            } else {
                write_big_operand(codegen, expr, writer)?;
            }
            Ok(())
        }
        HirExpressionKind::Unary(op, operand)
            if matches!(op, HirUnOp::Neg | HirUnOp::BitNot) && is_chain_operand(types, operand) =>
        {
            writer.write(if *op == HirUnOp::Neg { "(-" } else { "(~" });
            write_wide(codegen, operand, writer)?;
            writer.write(")");
            Ok(())
        }
        _ => write_big_operand(codegen, expr, writer),
    }
}

/// Emit the implicit bounded → `inf` widening (ruling 38: total, no check).
/// The operand keeps its real bounded type, so a `number`-carried integer
/// becomes a `bigint` and a literal or already-`bigint` operand is unchanged.
pub(crate) fn write_widen(
    codegen: &TsCodegen<'_>,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_big_operand(codegen, operand, writer)
}

fn is_float_expr(types: &TypeTable, expr: &HirExpression) -> bool {
    match expr.ty {
        Some(ty) => is_float_ty(peel(types.get(ty), types)),
        None => matches!(
            expr.kind,
            HirExpressionKind::Literal(
                HirLiteral::Infinity | HirLiteral::NaN | HirLiteral::Float(_)
            )
        ),
    }
}

fn is_f32_expr(types: &TypeTable, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            peel(types.get(ty), types),
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
        )
    })
}

fn is_decimal(codegen: &TsCodegen<'_>, expr: &HirExpression) -> bool {
    radix_codegen_shared::decimal::decimal_expr_width(expr, codegen.types).is_some()
}

fn arithmetic_fn(op: HirBinOp) -> Option<&'static RuntimeItem> {
    Some(match op {
        HirBinOp::Div => &INF_DIV,
        HirBinOp::Mod => &INF_MOD,
        HirBinOp::Shl => &INF_SHL,
        HirBinOp::Shr => &INF_SHR,
        _ => return None,
    })
}

fn arithmetic_operator(op: HirBinOp) -> Option<&'static str> {
    Some(match op {
        HirBinOp::Add => "+",
        HirBinOp::Sub => "-",
        HirBinOp::Mul => "*",
        HirBinOp::BitAnd => "&",
        HirBinOp::BitOr => "|",
        HirBinOp::BitXor => "^",
        _ => return None,
    })
}

/// Exact bigint arithmetic, shared with unstored 64-bit wrapping values.
/// The callers prove integer operands; no cell width is applied here.
pub(super) fn write_integer_binary(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if let Some(operator) = arithmetic_operator(op) {
        writer.write("(");
        write_big_operand(codegen, lhs, writer)?;
        writer.write(&format!(" {operator} "));
        write_big_operand(codegen, rhs, writer)?;
        writer.write(")");
        return Ok(true);
    }
    if let Some(row) = arithmetic_fn(op) {
        writer.write(&format!("{}(", codegen.runtime_helper(row)));
        write_big_operand(codegen, lhs, writer)?;
        writer.write(", ");
        write_big_operand(codegen, rhs, writer)?;
        writer.write(")");
        return Ok(true);
    }
    Ok(false)
}

/// Emit the `inf` forms of a binary, unary, method-call or implicit-store
/// node. `false` when `expr` is none of them.
pub(crate) fn try_generate_inf(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let types = codegen.types;
    match &expr.kind {
        // A non-null `inf` coalesce read by a direct consumer (a return, a
        // method receiver): the fallback joins to `bigint`, the left arm keeps
        // its own carrier and stays lazy.
        HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs)
            if is_inf_coalesce(codegen, expr)
                && expr.ty.is_some_and(|ty| types.nullable_inner(ty).is_none()) =>
        {
            write_inf_coalesce(codegen, lhs, rhs, writer)?;
            Ok(true)
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            try_generate_inf_binary(codegen, expr, *op, lhs, rhs, writer)
        }
        HirExpressionKind::Unary(op, operand)
            if matches!(op, HirUnOp::Neg | HirUnOp::BitNot)
                && (is_inf_expr(codegen, expr)
                    || (expr.ty.is_some_and(|ty| is_inf_or_nullable_inf(types, ty))
                        && (is_inf_expr(codegen, operand)
                            || is_inf_coalesce(codegen, operand))))
                && is_integer_operand(codegen, operand) =>
        {
            writer.write(if *op == HirUnOp::Neg { "(-" } else { "(~" });
            write_big_operand(codegen, operand, writer)?;
            writer.write(")");
            Ok(true)
        }
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if is_inf_expr(codegen, receiver) =>
        {
            try_generate_inf_method(
                codegen,
                receiver,
                codegen.resolve_symbol(*method),
                args,
                writer,
            )
        }
        HirExpressionKind::Conversion {
            route: None,
            source,
            target: HirConversionTarget::Type(target),
            implicit: Some(site),
            ..
        } if is_inf_expr(codegen, source) && !is_inf_type(types, *target) => {
            generate_inf_store(codegen, source, *target, site, writer)
        }
        _ => Ok(false),
    }
}

fn try_generate_inf_binary(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // A result typed `inf` makes the whole operation `bigint` even when both
    // operands are bounded or literals (`2 ⇐ 200`).
    let any_inf = is_inf_expr(codegen, expr)
        || is_inf_expr(codegen, lhs)
        || is_inf_expr(codegen, rhs)
        || is_inf_coalesce(codegen, lhs)
        || is_inf_coalesce(codegen, rhs);
    if !any_inf {
        return Ok(false);
    }
    let both_integers = is_integer_operand(codegen, lhs) && is_integer_operand(codegen, rhs);
    // Arithmetic with an `inf` result: exact, never a size trap (ruling 36).
    let inf_result = is_inf_expr(codegen, expr)
        || (expr
            .ty
            .is_some_and(|ty| is_inf_or_nullable_inf(codegen.types, ty))
            && (is_inf_expr(codegen, lhs)
                || is_inf_expr(codegen, rhs)
                || is_inf_coalesce(codegen, lhs)
                || is_inf_coalesce(codegen, rhs)));
    if inf_result && both_integers {
        return write_integer_binary(codegen, op, lhs, rhs, writer);
    }
    // `÷` on `inf` operands is true division in `f64` (ruling 36).
    if op == HirBinOp::TrueDiv && both_integers {
        writer.write(&format!("{}(", codegen.runtime_helper(&INF_TRUE_DIV)));
        write_big_operand(codegen, lhs, writer)?;
        writer.write(", ");
        write_big_operand(codegen, rhs, writer)?;
        writer.write(")");
        return Ok(true);
    }
    // A decimal operand takes the exact decimal paths, where an `inf` leaf
    // enters through `BigInt`.
    if is_decimal(codegen, lhs) || is_decimal(codegen, rhs) {
        return Ok(false);
    }
    try_generate_inf_comparison(codegen, op, lhs, rhs, writer)
}

/// Comparisons with an `inf` operand (ruling 37).
fn try_generate_inf_comparison(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let types = codegen.types;
    let ordering_tail = |flip: bool| -> Option<&'static str> {
        Some(match (op, flip) {
            (HirBinOp::Lt, false) | (HirBinOp::Gt, true) => "< 0",
            (HirBinOp::Gt, false) | (HirBinOp::Lt, true) => "> 0",
            (HirBinOp::LtEq, false) | (HirBinOp::GtEq, true) => "<= 0",
            (HirBinOp::GtEq, false) | (HirBinOp::LtEq, true) => ">= 0",
            (HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq, _) => "=== 0",
            (HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq, _) => "!== 0",
            _ => return None,
        })
    };
    let both_integers = is_integer_operand(codegen, lhs) && is_integer_operand(codegen, rhs);
    if both_integers {
        let operator = match op {
            HirBinOp::Lt => "<",
            HirBinOp::Gt => ">",
            HirBinOp::LtEq => "<=",
            HirBinOp::GtEq => ">=",
            HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "===",
            HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => "!==",
            HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq => {
                // inf-ap: one exact rule, 10^9 * |a - b| <= max(|a|, |b|).
                if op == HirBinOp::FuzzyNotEq {
                    writer.write("!");
                }
                writer.write(&format!("{}(", codegen.runtime_helper(&INF_APPROX)));
                write_big_operand(codegen, lhs, writer)?;
                writer.write(", ");
                write_big_operand(codegen, rhs, writer)?;
                writer.write(")");
                return Ok(true);
            }
            _ => return Ok(false),
        };
        writer.write("(");
        write_big_operand(codegen, lhs, writer)?;
        writer.write(&format!(" {operator} "));
        write_big_operand(codegen, rhs, writer)?;
        writer.write(")");
        return Ok(true);
    }
    // `inf` against a float: the exact value comparison, NaN orders nothing;
    // `≈` computes in the float's width (inf-ap).
    let lhs_inf = is_inf_expr(codegen, lhs) || is_inf_coalesce(codegen, lhs);
    let rhs_inf = is_inf_expr(codegen, rhs) || is_inf_coalesce(codegen, rhs);
    let (big, float, flip) = if lhs_inf && is_float_expr(types, rhs) {
        (lhs, rhs, false)
    } else if rhs_inf && is_float_expr(types, lhs) {
        (rhs, lhs, true)
    } else {
        return Ok(false);
    };
    if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
        if op == HirBinOp::FuzzyNotEq {
            writer.write("!");
        }
        let f32 = is_f32_expr(types, float);
        writer.write(if f32 {
            "((a: number, b: number) => { const x = Math.fround(a), y = Math.fround(b); return Math.abs(Math.fround(x - y)) <= Math.fround(Math.fround(1e-9) * Math.max(Math.abs(x), Math.abs(y))); })("
        } else {
            "((a: number, b: number) => Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b)))("
        });
        let operands = if flip { [float, big] } else { [big, float] };
        for (index, operand) in operands.into_iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            if is_inf_expr(codegen, operand) || is_inf_coalesce(codegen, operand) {
                writer.write("Number(");
                write_big_operand(codegen, operand, writer)?;
                writer.write(")");
            } else {
                generate_expr(codegen, operand, writer)?;
            }
        }
        writer.write(")");
        return Ok(true);
    }
    let Some(tail) = ordering_tail(flip) else {
        return Ok(false);
    };
    writer.write(&format!("({}(", codegen.runtime_helper(&INF_CMP_FLOAT)));
    write_big_operand(codegen, big, writer)?;
    writer.write(", ");
    generate_expr(codegen, float, writer)?;
    writer.write(&format!(") {tail})"));
    Ok(true)
}

/// Methods on an `inf` receiver that have no `number` spelling.
fn try_generate_inf_method(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method: &str,
    args: &[HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let canonical = if method == "__faber_glyph_power:direct" {
        "power"
    } else {
        method
    };
    match (
        radix_intrinsics::IntrinsicId::from_canonical_key(canonical),
        args,
    ) {
        (Some(radix_intrinsics::IntrinsicId::Abs), []) => {
            writer.write(&format!("{}(", codegen.runtime_helper(&INF_ABS)));
            generate_expr(codegen, receiver, writer)?;
            writer.write(")");
        }
        (Some(radix_intrinsics::IntrinsicId::Sign), []) => {
            writer.write("((x: bigint) => x < 0n ? -1n : x > 0n ? 1n : 0n)(");
            write_big_operand(codegen, receiver, writer)?;
            writer.write(")");
        }
        (
            Some(
                method @ (radix_intrinsics::IntrinsicId::Minimum
                | radix_intrinsics::IntrinsicId::Maximum),
            ),
            [other],
        ) if is_integer_operand(codegen, &other.expr) => {
            let op = if method == radix_intrinsics::IntrinsicId::Minimum {
                "<="
            } else {
                ">="
            };
            writer.write(&format!("((x: bigint, y: bigint) => x {op} y ? x : y)("));
            write_big_operand(codegen, receiver, writer)?;
            writer.write(", ");
            write_big_operand(codegen, &other.expr, writer)?;
            writer.write(")");
        }
        (Some(radix_intrinsics::IntrinsicId::Power), [exponent])
            if is_integer_operand(codegen, &exponent.expr) =>
        {
            writer.write(&format!("{}(", codegen.runtime_helper(&INF_POW)));
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            write_big_operand(codegen, &exponent.expr, writer)?;
            writer.write(")");
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// An implicit store of an `inf` into a bounded trapping slot (ruling 38): the
/// value must fit the slot's declared bounds (intersected with its width), else
/// the ruled store trap. `number`-carried slots use `inf.store` and additionally
/// trap past 2^53 (ruling 19h); 64-bit slots use the split `number | bigint`
/// carrier via `exact.store` with `bigint` bounds so in-range values past 2^53
/// pass through without narrowing through `toNumber`.
fn generate_inf_store(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(shape) = shape_of_type_id(codegen.types, target) else {
        return Ok(false);
    };
    if shape.policy != Policy::Trapping {
        return Ok(false);
    }
    let (lo, hi) = shape.bounds();
    let (position, extra) = store_text(codegen, site, shape.width.rust_type());
    let helper = if types::is_bigint_word(shape.width) {
        &EXACT_STORE
    } else {
        &INF_STORE
    };
    writer.write(&format!("{}(", codegen.runtime_store_helper(helper, site)));
    generate_expr(codegen, source, writer)?;
    writer.write(&format!(
        ", {lo}n, {hi}n, {}, {}, {})",
        js_string(&shape.trap_name()),
        js_string(&position),
        js_string(&extra)
    ));
    Ok(true)
}

/// The recovery expression of a failable conversion, or a throw of `message`.
fn write_recovery_or_throw(
    codegen: &TsCodegen<'_>,
    recovery: Option<&HirExpression>,
    message: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(fallback) = recovery {
        generate_expr(codegen, fallback, writer)?;
    } else {
        writer.write(&format!(
            "(() => {{ throw __faberRaise({message:?},70,false); }})()"
        ));
    }
    Ok(())
}

/// The runner's failure text for a `value` that is not an integer.
const VALOR_TO_NUMERUS: &str = "value to integer conversion failed";

fn radix_of(codegen: &TsCodegen<'_>, params: &[Symbol]) -> u32 {
    conversion_radix(codegen, params).unwrap_or(10)
}

/// Emit the `↦` rows that have `inf` on either side (ruling 40). `false` for a
/// conversion the ordinary rows own.
pub(crate) fn try_write_inf_conversion(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    target_id: TypeId,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let types = codegen.types;
    // `list<b8>` reads as the byte list the retired `bytes` word named
    // (need 6a13d711), so the `via be|le` rows see one target either way.
    let target = normalize_receiver_type(peel(types.get(target_id), types), codegen);
    if is_inf_type(types, target_id) {
        return write_into_inf(codegen, source, params, recovery, writer);
    }
    if !is_inf_expr(codegen, source) {
        return Ok(false);
    }
    match target {
        // `inf ↦ int<W>`: magnitude-checked narrowing (failable).
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int, _)
            if !is_decimal_type(target) =>
        {
            let width = match target {
                Type::Primitive(Primitive::Unsigned) => NumericWidth::U64,
                Type::SizedNumeric(_, width) => *width,
                _ => NumericWidth::I64,
            };
            let Some((lo, hi)) = width.integer_range() else {
                return Ok(false);
            };
            let wide = types::is_bigint_word(width);
            let carrier = if wide { "number | bigint" } else { "number" };
            writer.write(&format!(
                "((__v: bigint): {carrier} => (__v < {lo}n || __v > {hi}n) ? "
            ));
            write_recovery_or_throw(codegen, recovery, "integer conversion out of range", writer)?;
            if wide {
                writer.write(" : (__v > 9007199254740991n || __v < -9007199254740991n ? __v : Number(__v)))(");
            } else {
                writer.write(&format!(
                    " : {}(__v))(",
                    codegen.runtime_helper(&INF_TO_NUMBER)
                ));
            }
            generate_expr(codegen, source, writer)?;
            writer.write(")");
            Ok(true)
        }
        // `inf ↦ d64`: checked into the 64-bit scaled carrier.
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
            let scale =
                radix_codegen_shared::decimal::decimal_scale_factor(*width).ok_or_else(|| {
                    CodegenError {
                        message: "decimal conversio requires a decimal scale".to_owned(),
                        args: Vec::new(),
                    }
                })?;
            writer.write(&format!("({}(", codegen.runtime_helper(&INF_TO_DEC)));
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(", {scale}n) ?? "));
            if let Some(fallback) = recovery {
                generate_expr(codegen, fallback, writer)?;
            } else {
                writer.write("(() => { throw __faberRaise(\"text to integer conversion out of range\",65,false); })()");
            }
            writer.write(")");
            Ok(true)
        }
        // Half-float targets round directly from BigInt in `convert.rs`.
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16 | NumericWidth::BF16) => Ok(false),
        // `inf ↦ float`: nearest-even, ±∞ beyond the float's finite range.
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            writer.write("Number(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
            Ok(true)
        }
        // `inf ↦ text`: digits, or `via hex/bin/oct` digits at the radix.
        Type::Primitive(Primitive::String | Primitive::Ascii) => {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(").toString({})", radix_of(codegen, params)));
            Ok(true)
        }
        // `inf ↦ ascii<N> via hex/bin/oct`: the fixed-width pack.
        Type::BoundedAscii { capacity } if conversion_radix(codegen, params).is_some() => {
            let IndexExpr::Literal(width) = types.get_index(*capacity) else {
                return Ok(false);
            };
            writer.write(&format!("{}(", codegen.runtime_helper(&INF_PACK)));
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(", {}, {width}, ", radix_of(codegen, params)));
            if let Some(fallback) = recovery {
                writer.write("() => ");
                generate_expr(codegen, fallback, writer)?;
            } else {
                writer.write("undefined");
            }
            writer.write(")");
            Ok(true)
        }
        // `inf ↦ bytes via be/le`: minimal two's complement.
        Type::Primitive(Primitive::Bytes) => {
            let Some(hint) = endian_hint(codegen, params) else {
                return Ok(false);
            };
            writer.write(&format!("{}(", codegen.runtime_helper(&INF_TO_BYTES)));
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(", {})", hint == EndianHint::Le));
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn is_decimal_type(ty: &Type) -> bool {
    matches!(ty, Type::SizedNumeric(Primitive::Int, width) if width.is_decimal())
}

/// Whether the source is a `value` (a boxed carrier or a JSON-root value).
fn is_value_source(source: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    source
        .ty
        .map(|ty| codegen.types.nullable_inner(ty).unwrap_or(ty))
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen))
        .is_some_and(|ty| matches!(ty, Type::Primitive(Primitive::Value)))
}

/// Any source `↦ inf`: bounded integers widen, a float truncates (NaN and
/// infinities fail), a `d64` rounds half-even, text parses any length,
/// `octeti via be/le` decodes two's complement, a `value` carrying an integer
/// (a JS integer `number`, a `bigint`, a boxed `Numerus`) extracts exactly.
fn write_into_inf(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    params: &[Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let types = codegen.types;
    if is_value_source(source, codegen) {
        writer.write(&format!("({}(", codegen.runtime_helper(&INF_FROM_VALOR)));
        generate_expr(codegen, source, writer)?;
        writer.write(") ?? ");
        write_recovery_or_throw(codegen, recovery, VALOR_TO_NUMERUS, writer)?;
        writer.write(")");
        return Ok(true);
    }
    if is_integer_operand(codegen, source) {
        write_big_operand(codegen, source, writer)?;
        return Ok(true);
    }
    if is_decimal(codegen, source) {
        let rounding = super::rounding_hint(codegen, params);
        writer.write(&format!("{}(", super::dec_to_int_helper(codegen, rounding)));
        write_dec(codegen, source, writer)?;
        writer.write(")");
        return Ok(true);
    }
    if is_float_expr(types, source) {
        let rounding = super::rounding_hint(codegen, params);
        let open = rounding.map_or("Math.trunc(", super::Rounding::float_open);
        writer.write(&format!(
            "((__v: number): bigint => Number.isFinite(__v) ? BigInt({open}__v)) : "
        ));
        write_recovery_or_throw(
            codegen,
            recovery,
            radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE,
            writer,
        )?;
        writer.write(")(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
        return Ok(true);
    }
    if is_text_source(source, codegen) {
        writer.write(&format!("({}(String(", codegen.runtime_helper(&INF_PARSE)));
        generate_expr(codegen, source, writer)?;
        writer.write(&format!("), {}) ?? ", radix_of(codegen, params)));
        write_recovery_or_throw(
            codegen,
            recovery,
            "text to integer conversion failed",
            writer,
        )?;
        writer.write(")");
        return Ok(true);
    }
    if is_bytes_expr(source, codegen)
        && let Some(hint) = endian_hint(codegen, params)
    {
        writer.write(&format!("{}(", codegen.runtime_helper(&INF_FROM_BYTES)));
        generate_expr(codegen, source, writer)?;
        writer.write(&format!(", {})", hint == EndianHint::Le));
        return Ok(true);
    }
    Ok(false)
}
