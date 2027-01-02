//! Unbounded integer (`inf`) emission for the Rust backend (inf-delivery-spec
//! rulings 32, 36-38, 40-42 and 46).
//!
//! An `inf` value is a `faber::Magnus`, the std-only bignum in
//! `faber/runtime/rust/src/magnus.rs` (a parity-gated twin of the compiler's
//! `handroll::Magnus`). Every operation on it is exact: `+ - *`, `⇐` and
//! `potentia` never trap on size; `/` and `%` floor; `∧ ∨ ⊻ ∼` act on infinite
//! two's complement. The failures are the ruled ones only (a zero divisor, a
//! negative shift count or exponent). The MIR runner (`radix-mir-interpreter`'s
//! `inf` and `conversio/inf` modules) is the golden authority for every rule.
//!
//! Operands are borrowed (`&Magnus`), results are owned: an operator never
//! moves a binding, so the ownership plan's clone decisions stay with the
//! generic emitter. A bounded-integer operand (or an untyped constant) enters
//! through its exact `i128` value (`write_exact`), which is lossless for every
//! bounded width.

use super::conversion_outcome::{begin_handled_conversion_match, write_option_conversion_outcome};
use super::exact_int::{
    helper, integer_width, is_float_operand, is_integer_value, store_helper, write_exact,
};
use super::ops::write_narrowed_binary_operand;
use super::trap_wrap::{ReceiverMark, wrap_some};
use super::{
    CodegenError, ExprEmitter, HirBinOp, HirExpression, HirExpressionKind, HirLiteral, HirUnOp,
    Primitive, Type, TypeId, TypeTable, type_from_id,
};
use crate::float_cell::effective_width;
use radix_codegen_shared::runtime_api::{
    DEC_F64, EXACT_APPROX_F32, EXACT_APPROX_F64, INF_APPROX, INF_BIG, INF_CMP_DEC, INF_CMP_FLOAT,
    INF_DIV, INF_F32, INF_NARROW, INF_POW, INF_REM, INF_SHL, INF_SHR, INF_STORE, INF_TO_DEC,
    INF_TRUE_DIV,
};
use radix_hir::HirStoreSite;
use radix_intrinsics::IntrinsicId;
use radix_types::numeric_width::{NumericWidth, numerus_integer_width};

/// Whether `ty` is the unbounded integer `inf`.
pub(super) fn is_inf_type(types: &TypeTable, ty: TypeId) -> bool {
    numerus_integer_width(types, types.peel_access_marker(ty).1) == Some(NumericWidth::Inf)
}

/// Whether `expr` holds an `inf`. A bounded integer that flows into an `inf`
/// slot is wrapped in a widening node by typecheck, so an expression's own
/// type is what its value really is.
pub(super) fn is_inf_expr(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| is_inf_type(emitter.types, ty))
}

/// How the non-`inf` side of a mixed expression joins an `inf` exactly.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Integer,
    Float,
    Decimal,
}

fn family(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> Option<Family> {
    if is_integer_value(expr, emitter.types) {
        Some(Family::Integer)
    } else if is_float_operand(expr, emitter.types) {
        Some(Family::Float)
    } else if super::decimal::is_decimal(emitter, expr) {
        Some(Family::Decimal)
    } else {
        None
    }
}

/// The Rust token of a comparison operator over two totally ordered values.
fn comparison_token(op: HirBinOp) -> Option<&'static str> {
    match op {
        HirBinOp::Lt => Some("<"),
        HirBinOp::Gt => Some(">"),
        HirBinOp::LtEq => Some("<="),
        HirBinOp::GtEq => Some(">="),
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq | HirBinOp::FuzzyEq => Some("=="),
        HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq | HirBinOp::FuzzyNotEq => {
            Some("!=")
        }
        _ => None,
    }
}

fn mirror(op: HirBinOp) -> HirBinOp {
    match op {
        HirBinOp::Lt => HirBinOp::Gt,
        HirBinOp::Gt => HirBinOp::Lt,
        HirBinOp::LtEq => HirBinOp::GtEq,
        HirBinOp::GtEq => HirBinOp::LtEq,
        other => other,
    }
}

/// Whether a binary expression is unbounded-integer arithmetic or a
/// comparison involving an `inf` operand.
pub(super) fn binary_is_big_integer(
    emitter: &ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
) -> bool {
    if emitter.policy.in_const_item {
        return false;
    }
    let inf_operand = is_inf_expr(emitter, lhs) || is_inf_expr(emitter, rhs);
    match op {
        HirBinOp::Add
        | HirBinOp::Sub
        | HirBinOp::Mul
        | HirBinOp::Div
        | HirBinOp::Mod
        | HirBinOp::BitAnd
        | HirBinOp::BitOr
        | HirBinOp::BitXor
        | HirBinOp::Shl
        | HirBinOp::Shr => result_ty.is_some_and(|ty| is_inf_type(emitter.types, ty)),
        HirBinOp::TrueDiv => {
            inf_operand
                && family(emitter, lhs) == Some(Family::Integer)
                && family(emitter, rhs) == Some(Family::Integer)
        }
        _ => {
            comparison_token(op).is_some()
                && inf_operand
                && family(emitter, lhs).is_some()
                && family(emitter, rhs).is_some()
        }
    }
}

/// Whether a unary `-`/`∼` produces an `inf`.
pub(super) fn unary_is_big_integer(
    emitter: &ExprEmitter<'_, '_>,
    op: HirUnOp,
    result_ty: Option<TypeId>,
) -> bool {
    !emitter.policy.in_const_item
        && matches!(op, HirUnOp::Neg | HirUnOp::BitNot)
        && result_ty.is_some_and(|ty| is_inf_type(emitter.types, ty))
}

/// `&Magnus` for an operand: a borrowed `inf` place, a borrowed temporary, or
/// the exact value of a bounded integer or untyped constant.
pub(super) fn write_ref(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    if !is_inf_expr(emitter, expr) {
        emitter.writer.write("&faber::Magnus::from_i128(");
        write_exact(emitter, expr, false)?;
        emitter.writer.write(")");
        return Ok(());
    }
    // Places, calls and literals bind tighter than `&`; an operator does not.
    let bare = matches!(
        expr.kind,
        HirExpressionKind::Path(_)
            | HirExpressionKind::Field(..)
            | HirExpressionKind::Call(..)
            | HirExpressionKind::Literal(_)
    );
    emitter.writer.write(if bare { "&" } else { "&(" });
    write_narrowed_binary_operand(emitter, expr)?;
    if !bare {
        emitter.writer.write(")");
    }
    Ok(())
}

/// An owned `Magnus` from any integer-valued expression: the exact value of a
/// bounded integer widens losslessly (the operand of a widening node).
pub(super) fn write_owned(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    if is_inf_expr(emitter, expr) {
        if super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, expr) {
            return emitter.generate_narrowed_owned(expr);
        }
        emitter.expr(expr)?;
        if matches!(
            expr.kind,
            HirExpressionKind::Path(_)
                | HirExpressionKind::Field(..)
                | HirExpressionKind::Index(..)
        ) {
            emitter.writer.write(".clone()");
        }
        return Ok(());
    }
    emitter.writer.write("faber::Magnus::from_i128(");
    write_exact(emitter, expr, false)?;
    emitter.writer.write(")");
    Ok(())
}

fn write_two_refs(
    emitter: &mut ExprEmitter<'_, '_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    write_ref(emitter, lhs)?;
    emitter.writer.write(", ");
    write_ref(emitter, rhs)
}

/// An `inf`-typed binary operation or a comparison involving an `inf`.
pub(super) fn generate_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    result_ty: Option<TypeId>,
    wrap: bool,
) -> Result<(), CodegenError> {
    if comparison_token(op).is_some() {
        return generate_comparison(emitter, op, lhs, rhs, wrap);
    }
    if matches!(op, HirBinOp::TrueDiv) {
        let suffix = true_division_suffix(result_ty, emitter.types);
        if !suffix.is_empty() {
            emitter.writer.write("(");
        }
        emitter
            .writer
            .write(&format!("{}(", helper(&INF_TRUE_DIV)?));
        write_two_refs(emitter, lhs, rhs)?;
        emitter.writer.write(")");
        if !suffix.is_empty() {
            emitter.writer.write(suffix);
            emitter.writer.write(")");
        }
        return Ok(());
    }
    let infix = match op {
        HirBinOp::Add => Some("+"),
        HirBinOp::Sub => Some("-"),
        HirBinOp::Mul => Some("*"),
        _ => None,
    };
    if let Some(token) = infix {
        if wrap {
            emitter.writer.write("(");
        }
        write_ref(emitter, lhs)?;
        emitter.writer.write(&format!(" {token} "));
        write_ref(emitter, rhs)?;
        if wrap {
            emitter.writer.write(")");
        }
        return Ok(());
    }
    let callee = match op {
        HirBinOp::Div => helper(&INF_DIV)?,
        HirBinOp::Mod => helper(&INF_REM)?,
        HirBinOp::Shl => helper(&INF_SHL)?,
        HirBinOp::Shr => helper(&INF_SHR)?,
        HirBinOp::BitAnd => "faber::Magnus::bit_and".to_owned(),
        HirBinOp::BitOr => "faber::Magnus::bit_or".to_owned(),
        HirBinOp::BitXor => "faber::Magnus::bit_xor".to_owned(),
        _ => {
            return Err(CodegenError {
                message: "inf binary called for a non-integer operator".to_owned(),
                args: Vec::new(),
            });
        }
    };
    emitter.writer.write(&callee);
    emitter.writer.write("(");
    write_two_refs(emitter, lhs, rhs)?;
    emitter.writer.write(")");
    Ok(())
}

/// Float result width of an `inf` `÷` (ruling 23): `f32` only when typechecked.
pub(super) fn true_division_suffix(result_ty: Option<TypeId>, types: &TypeTable) -> &'static str {
    match result_ty.and_then(|ty| effective_width(types, ty)) {
        Some(NumericWidth::F32) => " as f32",
        _ => "",
    }
}

/// Unary `-x` and `∼x` (`-x - 1`) on an `inf`.
pub(super) fn generate_unary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirUnOp,
    operand: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    if matches!(op, HirUnOp::BitNot) {
        emitter.writer.write("faber::Magnus::bit_not(");
        write_ref(emitter, operand)?;
        emitter.writer.write(")");
        return Ok(());
    }
    if wrap {
        emitter.writer.write("(");
    }
    emitter.writer.write("-");
    write_ref(emitter, operand)?;
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

fn predicate_of(op: HirBinOp) -> (&'static str, bool) {
    match op {
        HirBinOp::Lt => ("Less", false),
        HirBinOp::Gt => ("Greater", false),
        HirBinOp::LtEq => ("Less | ::std::cmp::Ordering::Equal", false),
        HirBinOp::GtEq => ("Greater | ::std::cmp::Ordering::Equal", false),
        HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq | HirBinOp::FuzzyNotEq => {
            ("Equal", true)
        }
        _ => ("Equal", false),
    }
}

/// `lhs <op> rhs` where at least one side is `inf`, comparing exact values
/// across integer, float and decimal families (ruling 37).
fn generate_comparison(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    let lhs_family = family(emitter, lhs);
    let rhs_family = family(emitter, rhs);
    let inexact = |family| matches!(family, Some(Family::Float | Family::Decimal));
    if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq)
        && (inexact(lhs_family) || inexact(rhs_family))
    {
        return generate_fuzzy_float(emitter, op, lhs, rhs, wrap);
    }
    match (lhs_family, rhs_family) {
        (Some(Family::Float), _) => generate_float_comparison(emitter, mirror(op), rhs, lhs, wrap),
        (_, Some(Family::Float)) => generate_float_comparison(emitter, op, lhs, rhs, wrap),
        (Some(Family::Decimal), _) => {
            generate_decimal_comparison(emitter, mirror(op), rhs, lhs, wrap)
        }
        (_, Some(Family::Decimal)) => generate_decimal_comparison(emitter, op, lhs, rhs, wrap),
        _ => {
            if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
                return generate_fuzzy(emitter, op, lhs, rhs, wrap);
            }
            let Some(token) = comparison_token(op) else {
                return Err(CodegenError {
                    message: "inf comparison called for a non-comparison operator".to_owned(),
                    args: Vec::new(),
                });
            };
            if wrap {
                emitter.writer.write("(");
            }
            write_ref(emitter, lhs)?;
            emitter.writer.write(&format!(" {token} "));
            write_ref(emitter, rhs)?;
            if wrap {
                emitter.writer.write(")");
            }
            Ok(())
        }
    }
}

/// `!` around a comparison result: `wrap` parenthesizes so the negation binds
/// over a larger enclosing expression.
fn write_negated(
    emitter: &mut ExprEmitter<'_, '_>,
    negated: bool,
    wrap: bool,
    inner: impl FnOnce(&mut ExprEmitter<'_, '_>) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    if negated && wrap {
        emitter.writer.write("(");
    }
    if negated {
        emitter.writer.write("!");
    }
    inner(emitter)?;
    if negated && wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

/// Integer-family `≈` / `≉` with an `inf` operand (inf-ap): the exact rule
/// `10^9 * |a - b| <= max(|a|, |b|)`, the same answer as between bounded
/// integers.
fn generate_fuzzy(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    let negated = matches!(op, HirBinOp::FuzzyNotEq);
    write_negated(emitter, negated, wrap, |emitter| {
        emitter.writer.write(&format!("{}(", helper(&INF_APPROX)?));
        write_ref(emitter, lhs)?;
        emitter.writer.write(", ");
        write_ref(emitter, rhs)?;
        emitter.writer.write(")");
        Ok(())
    })
}

/// `≈` / `≉` between an `inf` and a float or a decimal (inf-rx-fl): the runner
/// converts the `inf` to a float (nearest even, `±∞` beyond range) and a
/// decimal to its unscaled float, then applies the `1e-9` tolerance at the
/// float's width (`f32` only when the float operand is `f32`; `f64` otherwise).
/// Never the exact predicate, which is the `≅` tier.
fn generate_fuzzy_float(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    let is_f32 = |operand: &HirExpression| {
        operand.ty.and_then(|ty| effective_width(emitter.types, ty)) == Some(NumericWidth::F32)
    };
    let floats: Vec<&HirExpression> = [lhs, rhs]
        .into_iter()
        .filter(|operand| is_float_operand(operand, emitter.types))
        .collect();
    let single = !floats.is_empty() && floats.iter().all(|operand| is_f32(operand));
    let negated = matches!(op, HirBinOp::FuzzyNotEq);
    write_negated(emitter, negated, wrap, |emitter| {
        let approx = if single {
            &EXACT_APPROX_F32
        } else {
            &EXACT_APPROX_F64
        };
        emitter
            .writer
            .write(&format!("{}(", super::exact_int::helper(approx)?));
        write_fuzzy_float_operand(emitter, lhs)?;
        emitter.writer.write(", ");
        write_fuzzy_float_operand(emitter, rhs)?;
        emitter.writer.write(")");
        Ok(())
    })
}

/// One `≈` operand as the `f64` the helper narrows: an `inf` converts, a
/// decimal unscales, an `f32` widens exactly, an `f64` passes through.
fn write_fuzzy_float_operand(
    emitter: &mut ExprEmitter<'_, '_>,
    operand: &HirExpression,
) -> Result<(), CodegenError> {
    if is_inf_expr(emitter, operand) {
        emitter.writer.write("faber::Magnus::to_f64(");
        write_ref(emitter, operand)?;
        emitter.writer.write(")");
    } else if super::decimal::is_decimal(emitter, operand) {
        emitter
            .writer
            .write(&format!("{}(", super::exact_int::helper(&DEC_F64)?));
        super::decimal::write_dec(emitter, operand)?;
        emitter.writer.write(")");
    } else if is_float_operand(operand, emitter.types)
        && operand.ty.and_then(|ty| effective_width(emitter.types, ty)) == Some(NumericWidth::F32)
    {
        emitter.writer.write("f64::from(");
        write_narrowed_binary_operand(emitter, operand)?;
        emitter.writer.write(")");
    } else {
        write_narrowed_binary_operand(emitter, operand)?;
    }
    Ok(())
}

/// `integer <op> float`, the integer never rounded to the float's width; NaN
/// is unordered so every predicate except `≇` is false.
fn generate_float_comparison(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    integer: &HirExpression,
    float: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    let (predicate, negated) = predicate_of(op);
    write_negated(emitter, negated, wrap, |emitter| {
        emitter
            .writer
            .write(&format!("matches!({}(", helper(&INF_CMP_FLOAT)?));
        write_ref(emitter, integer)?;
        emitter.writer.write(", ");
        write_narrowed_binary_operand(emitter, float)?;
        emitter.writer.write(&format!(
            " as f64), Some(::std::cmp::Ordering::{predicate}))"
        ));
        Ok(())
    })
}

/// `integer <op> decimal`: the integer times the scale against the carrier.
fn generate_decimal_comparison(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    integer: &HirExpression,
    decimal: &HirExpression,
    wrap: bool,
) -> Result<(), CodegenError> {
    let Some(token) = comparison_token(op) else {
        return Err(CodegenError {
            message: "inf comparison called for a non-comparison operator".to_owned(),
            args: Vec::new(),
        });
    };
    if wrap {
        emitter.writer.write("(");
    }
    emitter.writer.write(&format!("{}(", helper(&INF_CMP_DEC)?));
    write_ref(emitter, integer)?;
    emitter.writer.write(", ");
    super::decimal::write_dec(emitter, decimal)?;
    emitter
        .writer
        .write(&format!(") {token} ::std::cmp::Ordering::Equal"));
    if wrap {
        emitter.writer.write(")");
    }
    Ok(())
}

/// A literal typed `inf`: a small one widens, a big one parses its digits.
pub(super) fn write_inf_literal(
    lit: &HirLiteral,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<bool, CodegenError> {
    match lit {
        HirLiteral::Int(n) => {
            writer.write(&format!("faber::Magnus::from_u64({n}_u64)"));
            Ok(true)
        }
        HirLiteral::BigInt(digits) => {
            writer.write(&format!("{}(\"{digits}\")", helper(&INF_BIG)?));
            Ok(true)
        }
        _ => Ok(false),
    }
}

// ---------------------------------------------------------------------------
// stores, inc/dec and integer methods
// ---------------------------------------------------------------------------

/// An implicit store into an `inf` slot: every integer widens exactly, so the
/// slot policy words (`trapping`, `wrapping`, `saturating`) are all inert.
pub(super) fn generate_store(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
) -> Result<(), CodegenError> {
    write_owned(emitter, source)
}

/// How a bounded slot receives an `inf` (ruling 38) when it does not trap: the
/// policy words reduce or clamp it. A trapping slot is
/// [`generate_trapping_store`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Policy {
    Wrapping,
    Saturating,
}

/// An `inf` landing in a trapping bounded slot: it traps when the value does
/// not fit. `at` and `inferred` are the Rust string literals of the trap
/// position and the inferred-slot note; the [`HirStoreSite`] is the witness that
/// the call sits at a store site, where a width limit applies.
pub(super) fn generate_trapping_store(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    width: NumericWidth,
    at: &str,
    inferred: &str,
    site: &HirStoreSite,
) -> Result<(), CodegenError> {
    let callee = store_helper(&INF_STORE, site)?;
    emitter.writer.write(&format!(
        "{callee}::<{}>(",
        crate::types::numeric_carrier_rust_type(width)
    ));
    write_ref(emitter, source)?;
    emitter.writer.write(&format!(", {at}, {inferred})"));
    Ok(())
}

/// An `inf` landing in a wrapping or saturating bounded slot (neither policy
/// traps, so there is no trap position to name).
pub(super) fn generate_store_into_bounded(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    policy: Policy,
    width: NumericWidth,
) -> Result<(), CodegenError> {
    let ty = crate::types::numeric_carrier_rust_type(width);
    // A non-native word applies its policy at the width's own K-bit bounds
    // before the native register carrier narrows. The wrap mask is the
    // width's full pattern width (2^K - 1), not its signed maximum.
    if let Some(bits) = width
        .is_non_native_int()
        .then(|| width.int_bit_width())
        .flatten()
    {
        let (lo, hi) = width.integer_range().ok_or_else(|| CodegenError {
            message: "non-native integer width has no range".to_owned(),
            args: Vec::new(),
        })?;
        let mask = (1i128 << bits) - 1;
        match policy {
            Policy::Wrapping => {
                // Two's-complement reduction at the width's own pattern
                // width: the low K bits of the exact value. A signed width
                // then sign-extends from bit K-1 (`-3` into `wrapping<i24>`
                // is -3, not the unsigned u24 pattern; `-3` into
                // `wrapping<i2>` is 1); an unsigned width keeps the
                // pattern. Applied once, at the store.
                if width.is_signed_int() {
                    let sign_bound = 1i128 << (bits - 1);
                    let span = mask + 1;
                    emitter
                        .writer
                        .write("({ let __p = (faber::Magnus::low_u128_wrapping(");
                    write_ref(emitter, source)?;
                    emitter.writer.write(&format!(
                        ") & {mask}) as i128; if __p >= {sign_bound}_i128 {{ __p - {span}_i128 }} else {{ __p }} }}) as {ty}"
                    ));
                } else {
                    emitter.writer.write("(faber::Magnus::low_u128_wrapping(");
                    write_ref(emitter, source)?;
                    emitter.writer.write(&format!(") & {mask}) as {ty}"));
                }
            }
            Policy::Saturating => {
                emitter.writer.write("{ let __m = ");
                write_ref(emitter, source)?;
                emitter.writer.write(&format!(
                    "; match __m.to_i128() {{ Some(__v) => __v.clamp({lo}_i128, {hi}_i128) as {ty}, None if __m.is_negative() => ({lo}_i128) as {ty}, None => ({hi}_i128) as {ty} }} }}"
                ));
            }
        }
        return Ok(());
    }
    match policy {
        Policy::Wrapping => {
            emitter.writer.write("(faber::Magnus::low_u128_wrapping(");
            write_ref(emitter, source)?;
            emitter.writer.write(&format!(") as {ty})"));
        }
        Policy::Saturating => {
            emitter.writer.write("{ let __m = ");
            write_ref(emitter, source)?;
            emitter.writer.write(&format!(
                "; match __m.to_i128() {{ Some(__v) => __v.clamp(i128::from({ty}::MIN), i128::from({ty}::MAX)) as {ty}, None if __m.is_negative() => {ty}::MIN, None => {ty}::MAX }} }}"
            ));
        }
    }
    Ok(())
}

/// `inf ↦ saturating|wrapping<W, lo‥hi>`: the exact value clamps to the range
/// or reduces into it (`lo + (v - lo) mod span`). Neither can fail. A trapping
/// range narrows through [`write_narrow`] instead, which can.
pub(super) fn generate_into_ranged_word(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    policy: Policy,
    width: NumericWidth,
    (lo, hi): (i128, i128),
) -> Result<(), CodegenError> {
    let ty = crate::types::numeric_carrier_rust_type(width);
    emitter.writer.write("{ let __m = ");
    write_ref(emitter, source)?;
    match policy {
        Policy::Saturating => emitter.writer.write(&format!(
            "; match __m.to_i128() {{ Some(__v) => __v.clamp({lo}_i128, {hi}_i128) as {ty}, None if __m.is_negative() => {lo}_i128 as {ty}, None => {hi}_i128 as {ty} }} }}"
        )),
        Policy::Wrapping => emitter.writer.write(&format!(
            "; ({lo}_i128 + (__m - &faber::Magnus::from_i128({lo}_i128)).mod_floor(&faber::Magnus::from_i128({}_i128)).ok().and_then(|__r| __r.to_i128()).unwrap_or(0)) as {ty} }}",
            hi - lo + 1
        )),
    }
    Ok(())
}

/// `faber::inf::narrow::<W>(&inf)`: the `Option<W>` of an `inf` that fits the
/// width, the first step of a checked narrowing into a trapping range.
pub(super) fn write_narrow(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    width: NumericWidth,
) -> Result<(), CodegenError> {
    emitter.writer.write(&format!(
        "{}::<{}>(",
        helper(&INF_NARROW)?,
        crate::types::numeric_carrier_rust_type(width)
    ));
    write_ref(emitter, source)?;
    emitter.writer.write(")");
    Ok(())
}

/// `place ↑` / `↓` on an `inf` place: an exact step, never a trap.
pub(super) fn generate_inc_dec(
    emitter: &mut ExprEmitter<'_, '_>,
    target: &HirExpression,
    increment: bool,
) -> Result<(), CodegenError> {
    let step = if increment { "+" } else { "-" };
    super::ops::write_modular_mutation(
        emitter,
        target,
        |_| Ok(()),
        |emitter, value| {
            emitter
                .writer
                .write(&format!("&*{value} {step} &faber::Magnus::from_u64(1_u64)"));
            Ok(())
        },
    )
}

/// An integer method on an `inf` receiver with no operator: `abs` and
/// `potentia`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Method {
    Absolute,
    Power,
}

/// Whether `receiver.method(args)` is an `inf` `abs`/`potentia`.
pub(super) fn method_kind(
    emitter: &ExprEmitter<'_, '_>,
    receiver: &HirExpression,
    method: &str,
    args: &[radix_hir::HirCallArg],
    result_ty: Option<TypeId>,
) -> Option<Method> {
    if emitter.policy.in_const_item
        || !(is_inf_expr(emitter, receiver)
            || result_ty.is_some_and(|ty| is_inf_type(emitter.types, ty)))
        || integer_width(receiver, emitter.types).is_none()
    {
        return None;
    }
    let canonical = if method == "__faber_glyph_power:direct" {
        "power"
    } else {
        method
    };
    match (IntrinsicId::from_canonical_key(canonical), args.len()) {
        (Some(IntrinsicId::Abs), 0) => Some(Method::Absolute),
        (Some(IntrinsicId::Power), 1) => Some(Method::Power),
        _ => None,
    }
}

pub(super) fn generate_method(
    emitter: &mut ExprEmitter<'_, '_>,
    kind: Method,
    receiver: &HirExpression,
    args: &[radix_hir::HirCallArg],
) -> Result<(), CodegenError> {
    match kind {
        Method::Absolute => {
            emitter.writer.write("faber::Magnus::abs(");
            write_ref(emitter, receiver)?;
            emitter.writer.write(")");
        }
        Method::Power => {
            emitter.writer.write(&format!("{}(", helper(&INF_POW)?));
            write_two_refs(emitter, receiver, &args[0].expr)?;
            emitter.writer.write(")");
        }
    }
    Ok(())
}

/// A list `.summa()` over `inf` elements: the exact total.
pub(super) fn write_list_sum(
    emitter: &mut ExprEmitter<'_, '_>,
    receiver: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.generate_narrowed_use(receiver)?;
    emitter
        .writer
        .write(".iter().fold(faber::Magnus::zero(), |__acc, __v| &__acc + __v)");
    Ok(())
}

// ---------------------------------------------------------------------------
// conversions (ruling 40)
// ---------------------------------------------------------------------------

const NARROW_FAILED: &str = "integer conversion out of range";
const FLOAT_FAILED: &str = radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE;
const TEXT_FAILED: &str = "text to integer conversion failed";
const DECIMAL_FAILED: &str = "text to integer conversion out of range";

fn radix_path(radix: Option<u32>) -> &'static str {
    match radix {
        Some(16) => "faber::Radix::Hex",
        Some(2) => "faber::Radix::Bin",
        Some(8) => "faber::Radix::Oct",
        _ => "faber::Radix::Dec",
    }
}

/// `source ↦ target` where `source` or `target` is `inf`. `Ok(false)` hands
/// the conversion back to the generic emitter (the `ascii<N> via hex` pack is
/// shared with the bounded integers).
pub(super) fn try_generate_conversion(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    let source_inf = is_inf_expr(emitter, source);
    if is_inf_type(emitter.types, target) {
        generate_into_inf(emitter, source, params, recovery)?;
        return Ok(true);
    }
    if !source_inf {
        return Ok(false);
    }
    generate_out_of_inf(emitter, source, target, params, recovery)
}

fn generate_into_inf(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
) -> Result<(), CodegenError> {
    if is_integer_value(source, emitter.types) {
        return write_owned(emitter, source);
    }
    // Byte scalar lists share the byte carrier used by the retired `octeti` word.
    let source_ty = source.ty.map(|ty| match type_from_id(ty, emitter.types) {
        Type::Array(element)
            if matches!(
                type_from_id(element, emitter.types),
                Type::Bits(radix_types::BitsWidth::B8)
                    | Type::SizedNumeric(Primitive::Int, NumericWidth::U8)
            ) =>
        {
            Type::Primitive(Primitive::Bytes)
        }
        other => other,
    });
    if super::decimal::is_decimal(emitter, source) {
        // `d64 ↦ inf` rounds half-even, as `d64 ↦ i64` does; the carrier's
        // integer part always fits `i128`.
        emitter.writer.write("faber::Magnus::from_i128(");
        let mark = ReceiverMark::here(emitter.writer);
        let rounding = super::convert::rounding_hint_of(emitter, params);
        emitter
            .writer
            .write(&format!("{}(", super::convert::dec_round_helper(rounding)?));
        super::decimal::write_dec(emitter, source)?;
        emitter.writer.write(")");
        wrap_some(
            emitter.writer,
            mark,
            "decimal to integer conversion out of range",
        );
        emitter.writer.write(")");
        return Ok(());
    }
    match source_ty {
        Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)) => {
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            let rounding = super::convert::rounding_hint_of(emitter, params);
            emitter.writer.write("faber::Magnus::from_f64((");
            if rounding.is_some() {
                emitter.writer.write("(");
            }
            write_narrowed_binary_operand(emitter, source)?;
            match rounding {
                Some(rounding) => emitter
                    .writer
                    .write(&format!(") as f64).{}()).ok()", rounding.float_method())),
                None => emitter.writer.write(") as f64).ok()"),
            }
            write_option_conversion_outcome(emitter, mark, recovery, FLOAT_FAILED)
        }
        Some(Type::Primitive(Primitive::String)) => {
            super::conversion_outcome::refuse_unsupported_handled_parse(emitter, recovery)?;
            let radix = super::convert::radix_hint_of(emitter, params);
            let mark = begin_handled_conversion_match(emitter, recovery);
            let bare = matches!(
                source.kind,
                HirExpressionKind::Path(_)
                    | HirExpressionKind::Field(..)
                    | HirExpressionKind::Call(..)
                    | HirExpressionKind::Literal(_)
            );
            emitter.writer.write(if bare {
                "faber::Magnus::parse_radix(&"
            } else {
                "faber::Magnus::parse_radix(&("
            });
            emitter.generate_narrowed_owned(source)?;
            emitter.writer.write(&format!(
                "{}, {}).ok()",
                if bare { "" } else { ")" },
                radix_path(radix)
            ));
            write_option_conversion_outcome(emitter, mark, recovery, TEXT_FAILED)
        }
        Some(Type::Primitive(Primitive::Value)) => {
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter
                .writer
                .write("<faber::Magnus as faber::FromValor>::from_valor(");
            emitter.generate_narrowed_ref(source)?;
            emitter.writer.write(")");
            write_option_conversion_outcome(
                emitter,
                mark,
                recovery,
                "value to integer conversion failed",
            )
        }
        // `valor ∪ none ↦ inf`: an absent payload is not an integer and fails
        // like any other non-integer one.
        Some(Type::Option(inner))
            if matches!(
                type_from_id(inner, emitter.types),
                Type::Primitive(Primitive::Value)
            ) =>
        {
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write("(");
            emitter.expr(source)?;
            emitter.writer.write(
                ").as_ref().and_then(|payload| <faber::Magnus as faber::FromValor>::from_valor(payload))",
            );
            write_option_conversion_outcome(
                emitter,
                mark,
                recovery,
                "value to integer conversion failed",
            )
        }
        Some(Type::Primitive(Primitive::Bool)) => {
            emitter.writer.write("faber::Magnus::from_i64(i64::from(");
            emitter.expr(source)?;
            emitter.writer.write("))");
            Ok(())
        }
        Some(Type::Primitive(Primitive::Bytes)) => {
            let Some(endian) = super::convert::endian_hint_of(emitter, params) else {
                return Err(unsupported("list<b8> to inf needs Be or Le"));
            };
            let decode = match endian {
                radix_codegen_shared::hints::EndianHint::Be => "from_bytes_be",
                radix_codegen_shared::hints::EndianHint::Le => "from_bytes_le",
            };
            emitter.writer.write(&format!("faber::Magnus::{decode}(&("));
            emitter.generate_narrowed_owned(source)?;
            emitter.writer.write("))");
            Ok(())
        }
        _ => Err(not_yet("this source type has no conversion into inf")),
    }
}

fn unsupported(message: &str) -> CodegenError {
    CodegenError {
        message: format!("inf conversion: {message}"),
        args: vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "inf_conversio_unsupported",
        )],
    }
}

/// A valid feature this crate has not implemented yet.
fn not_yet(message: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("inf conversion: {message}"),
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "inf_conversio_unsupported",
        )],
    )
}

fn generate_out_of_inf(
    emitter: &mut ExprEmitter<'_, '_>,
    source: &HirExpression,
    target: TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
) -> Result<bool, CodegenError> {
    let types = emitter.types;
    match crate::float_cell::bare_view(types, target) {
        Type::Primitive(Primitive::String) => {
            emitter.writer.write("faber::Magnus::to_string(");
            write_ref(emitter, source)?;
            emitter.writer.write(")");
            Ok(true)
        }
        Type::Primitive(Primitive::Value) => {
            emitter
                .writer
                .write("faber::Valor::from(faber::Magnus::clone(");
            write_ref(emitter, source)?;
            emitter.writer.write("))");
            Ok(true)
        }
        // `inf ↦ octeti via be/le`: minimal two's complement, most or least
        // significant byte first. Without a hint the generic emitter reports it.
        Type::Primitive(Primitive::Bytes) => {
            let Some(endian) = super::convert::endian_hint_of(emitter, params) else {
                return Ok(false);
            };
            let encode = match endian {
                radix_codegen_shared::hints::EndianHint::Be => "to_bytes_be",
                radix_codegen_shared::hints::EndianHint::Le => "to_bytes_le",
            };
            emitter.writer.write(&format!("faber::Magnus::{encode}("));
            write_ref(emitter, source)?;
            emitter.writer.write(")");
            Ok(true)
        }
        Type::Primitive(Primitive::Bool) => {
            emitter.writer.write("!faber::Magnus::is_zero(");
            write_ref(emitter, source)?;
            emitter.writer.write(")");
            Ok(true)
        }
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            let f32 = matches!(effective_width(types, target), Some(NumericWidth::F32));
            let callee = if f32 {
                helper(&INF_F32)?
            } else {
                "faber::Magnus::to_f64".to_owned()
            };
            emitter.writer.write(&format!("{callee}("));
            write_ref(emitter, source)?;
            emitter.writer.write(")");
            Ok(true)
        }
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
            let Some(carrier) = radix_codegen_shared::decimal::decimal_carrier_rust_type(*width)
            else {
                return Err(unsupported("decimal target has no carrier"));
            };
            let scale = radix_codegen_shared::decimal::decimal_scale_factor(*width)
                .ok_or_else(|| unsupported("decimal target has no scale"))?;
            debug_assert_eq!(carrier, "i64");
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter.writer.write(&format!("{}(", helper(&INF_TO_DEC)?));
            write_ref(emitter, source)?;
            emitter.writer.write(&format!(", {scale}i128)"));
            write_option_conversion_outcome(emitter, mark, recovery, DECIMAL_FAILED)?;
            Ok(true)
        }
        Type::ModularWord(width) => {
            generate_store_into_bounded(emitter, source, Policy::Wrapping, *width)?;
            Ok(true)
        }
        Type::SaturatingWord(width) => {
            generate_store_into_bounded(emitter, source, Policy::Saturating, *width)?;
            Ok(true)
        }
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
        | Type::SizedNumeric(Primitive::Int, _)
            if numerus_integer_width(types, target)
                .is_some_and(|width| width.integer_range().is_some()) =>
        {
            let width = numerus_integer_width(types, target);
            let carrier = width.map_or("i64", crate::types::numeric_carrier_rust_type);
            let exact_filter = width
                .filter(|width| width.is_non_native_int())
                .and_then(|width| width.integer_range())
                .map(|(lo, hi)| {
                    format!(
                        ".filter(|__v| (*__v as i128) >= {lo}_i128 && (*__v as i128) <= {hi}_i128)"
                    )
                })
                .unwrap_or_default();
            super::conversion_outcome::refuse_unsupported_handled_conversion(emitter, recovery)?;
            let mark = begin_handled_conversion_match(emitter, recovery);
            emitter
                .writer
                .write(&format!("{}::<{carrier}>(", helper(&INF_NARROW)?));
            write_ref(emitter, source)?;
            emitter.writer.write(")");
            emitter.writer.write(&exact_filter);
            write_option_conversion_outcome(emitter, mark, recovery, NARROW_FAILED)?;
            Ok(true)
        }
        // `ascii<N> via hex/bin/oct` and any other target: the shared rows.
        _ => Ok(false),
    }
}
