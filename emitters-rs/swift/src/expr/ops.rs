//! Operator expression lowering for the Swift backend.
//!
//! Most Faber operators map directly to Swift infix or prefix syntax. Swift
//! uses the same operator characters as Faber for arithmetic, comparison,
//! and logical operations, so lowering is nearly one-to-one.

use crate::SwiftCodegen;
use radix_codegen_shared::unsupported::{self, Target};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirArgMarker, HirBinOp, HirExpression, HirExpressionKind, HirLiteral, HirUnOp,
};
use radix_types::{NumericWidth, Primitive, SemanticParamMode, Type, TypeId};

use super::generate_expr;

/// Whether an expression's type is an `ascii` byte carrier (`[UInt8]` in
/// Swift): bare `ascii` or a bounded `ascii<magnitudo N>` cell.
fn is_byte_carrier(expr: &HirExpression, codegen: &SwiftCodegen<'_>) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            codegen.ty(super::peel_transparent_type(codegen, ty)),
            Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. }
        )
    })
}

/// Whether an expression's type is one of the text carriers `≅`/`≇` compares
/// by character sequence: `string`, `ascii`, `string<N>` and `ascii<N>`.
fn is_text_carrier(expr: &HirExpression, codegen: &SwiftCodegen<'_>) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            codegen.ty(super::peel_transparent_type(codegen, ty)),
            Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
        )
    })
}

/// Emit one `≅`/`≇` operand as the Swift `String` carrier. A byte carrier
/// (`ascii`, `ascii<N>`) decodes its character sequence; `string` and
/// `string<N>` are already `String`.
fn write_text_value_operand(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let bytes = is_byte_carrier(expr, codegen);
    if bytes {
        writer.write("String(decoding: ");
    }
    generate_expr(codegen, expr, writer)?;
    if bytes {
        writer.write(", as: UTF8.self)");
    }
    Ok(())
}

/// Emit `≅`/`≇` across text carriers by comparing each operand's character
/// sequence, not its Swift carrier.
fn generate_text_value_equality(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let token = match op {
        HirBinOp::ApproxEq => "==",
        HirBinOp::ApproxNotEq => "!=",
        _ => {
            return Err(CodegenError {
                message: "text value equality called for a non-equality operator".to_owned(),
                args: Vec::new(),
            });
        }
    };
    writer.write("(");
    write_text_value_operand(codegen, lhs, writer)?;
    writer.write(&format!(" {token} "));
    write_text_value_operand(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit `≺`/`≻`/`≼`/`≽` over two byte carriers: Swift's lexicographic
/// `lexicographicallyPrecedes` reads the bytes in text order, which is the
/// same order the runner compares them in.
fn generate_byte_carrier_order(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // `a ≺ b` is `a.lexicographicallyPrecedes(b)`; the other directions
    // derive from it (`a ≽ b` is `b ≼ a`).
    let (lhs, rhs, _) = match op {
        HirBinOp::Lt => (lhs, rhs, op),
        HirBinOp::Gt => (rhs, lhs, HirBinOp::Lt),
        HirBinOp::LtEq => (rhs, lhs, HirBinOp::Gt),
        _ => (lhs, rhs, HirBinOp::LtEq),
    };
    writer.write("((");
    generate_expr(codegen, lhs, writer)?;
    writer.write(").lexicographicallyPrecedes(");
    generate_expr(codegen, rhs, writer)?;
    writer.write("))");
    Ok(())
}

/// Whether an expression carries a `modulus<W>` (modular-word) type whose
/// arithmetic must wrap mod `2^W`.
fn is_modular_word(expr: &HirExpression, codegen: &SwiftCodegen<'_>) -> bool {
    expr.ty
        .is_some_and(|ty| matches!(codegen.ty(ty), Type::ModularWord(_)))
}

/// The Swift carrier and signedness selected by a checked word-operand division route.
pub(super) fn modular_word_division_shape(
    route: radix_hir::WordRouteFact,
) -> Option<(&'static str, bool)> {
    if route.policy != radix_hir::WordDivisionPolicy::Modular {
        return None;
    }
    Some(match route.width {
        NumericWidth::I8 => ("Int8", true),
        NumericWidth::I16 => ("Int16", true),
        NumericWidth::I32 => ("Int32", true),
        NumericWidth::I64 => ("Int64", true),
        NumericWidth::U8 => ("UInt8", false),
        NumericWidth::U16 => ("UInt16", false),
        NumericWidth::U32 => ("UInt32", false),
        NumericWidth::U64 => ("UInt64", false),
        _ => return None,
    })
}

/// The Swift spelling of a signed `modulus<iW>` operand's type, if `expr` is one.
fn signed_modular_word_type(
    expr: &HirExpression,
    codegen: &SwiftCodegen<'_>,
) -> Option<&'static str> {
    match expr.ty.map(|ty| codegen.ty(ty)) {
        Some(Type::ModularWord(NumericWidth::I8)) => Some("Int8"),
        Some(Type::ModularWord(NumericWidth::I16)) => Some("Int16"),
        Some(Type::ModularWord(NumericWidth::I32)) => Some("Int32"),
        Some(Type::ModularWord(NumericWidth::I64)) => Some("Int64"),
        _ => None,
    }
}

/// D11.8 / M3: `modulus<W>` `/` and `%` on either operand's word type. A zero
/// divisor is an ordinary failure with the word's own message; `faberFail`
/// keeps that text under `-O` (`precondition` drops it) and the guard keeps
/// Swift from constant-folding a zero divisor into a build error. Signed words
/// floor on the representatives; `dividedReportingOverflow` makes `MIN / -1`
/// wrap to `MIN` instead of trapping.
pub(super) fn generate_modular_word_division(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    ty: &str,
    signed: bool,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&format!("({{ () -> {ty} in let a: {ty} = "));
    generate_expr(codegen, lhs, writer)?;
    writer.write(&format!("; let b: {ty} = "));
    generate_expr(codegen, rhs, writer)?;
    writer.write("; if b == 0 { faberFail(\"modular division failed\", 70) }; ");
    let tail = match (signed, op) {
        (false, HirBinOp::Div) => "return a.dividedReportingOverflow(by: b).partialValue })()",
        (false, _) => "return a.remainderReportingOverflow(dividingBy: b).partialValue })()",
        (true, HirBinOp::Div) => {
            "var q = a.dividedReportingOverflow(by: b).partialValue; let r = a.remainderReportingOverflow(dividingBy: b).partialValue; if r != 0 && ((r < 0) != (b < 0)) { q = q &- 1 }; return q })()"
        }
        (true, _) => {
            "var r = a.remainderReportingOverflow(dividingBy: b).partialValue; if r != 0 && ((r < 0) != (b < 0)) { r = r &+ b }; return r })()"
        }
    };
    writer.write(tail);
    Ok(())
}

/// The Swift float type of a float `%` (`Float` when an operand is `f32` and
/// neither is `f64`, else `Double`), or `None` when neither operand is a float.
fn float_remainder_type(
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &SwiftCodegen<'_>,
) -> Option<&'static str> {
    let mut found = None;
    for expr in [lhs, rhs] {
        match expr.ty.map(|ty| codegen.ty(ty)) {
            Some(Type::SizedNumeric(Primitive::Float, NumericWidth::F32)) => {
                found = Some("Float");
            }
            Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)) => {
                return Some("Double");
            }
            _ => {}
        }
    }
    found
}

/// Float `%` (F9 ruling 29): `truncatingRemainder` (C `fmod`), then the divisor
/// once when the signs disagree (Python's definition); an exact multiple is a
/// zero carrying the divisor's sign. Swift's `%` does not exist on floats.
fn generate_float_floor_remainder(
    codegen: &SwiftCodegen<'_>,
    ty: &str,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // `__a`/`__b` cannot shadow an operand's own `a`/`b`.
    writer.write(&format!("({{ () -> {ty} in let __a: {ty} = "));
    generate_expr(codegen, lhs, writer)?;
    writer.write(&format!("; let __b: {ty} = "));
    generate_expr(codegen, rhs, writer)?;
    writer.write(";");
    write_float_floor_remainder_body(ty, writer);
    writer.write(" })()");
    Ok(())
}

/// Write the shared IEEE/Python-sign remainder logic after `__a` and `__b` are bound.
pub(super) fn write_float_floor_remainder_body(ty: &str, writer: &mut CodeWriter) {
    writer.write(&format!(
        " let __r = __a.truncatingRemainder(dividingBy: __b); if __r == 0 {{ return {ty}(signOf: __b, magnitudeOf: 0) }}; return (__r < 0) != (__b < 0) ? __r + __b : __r"
    ));
}

/// Map a Faber binary operator to its Swift token.
///
/// TARGET: Float `*`, `+` and `-` use Swift's separately rounded operators.
/// Normal `swiftc` floating-point mode (the corpus recipe uses no fast-math
/// flags) does not implicitly contract them; `addingProduct` would request a
/// different, fused result. Keep host arithmetic unfused, as exercised by
/// `corpus/reference/type/f64/no-fused-multiply-add.fab`.
///
/// `modular` selects the wrapping tokens for a modular-word operand: modular
/// words wrap mod `2^W` and Swift's fixed-width integers wrap natively with
/// the `&`-prefixed operators. Shift counts are never masked (ruling 10):
/// Swift's plain `<<`/`>>` are smart shifts, so an overshift yields 0 (or
/// sign fill for a signed `>>`).
#[allow(clippy::match_same_arms)]
fn binop_to_swift(op: HirBinOp, modular: bool) -> Result<&'static str, CodegenError> {
    #[allow(clippy::enum_glob_use)]
    use HirBinOp::*;
    match op {
        Add if modular => Ok("&+"),
        Sub if modular => Ok("&-"),
        Mul if modular => Ok("&*"),
        Add => Ok("+"),
        Sub => Ok("-"),
        Mul => Ok("*"),
        Div => Ok("/"),
        Mod => Ok("%"),
        Eq | StrictEq | ApproxEq | FuzzyEq | Is => Ok("=="),
        NotEq | StrictNotEq | ApproxNotEq | FuzzyNotEq | IsNot => Ok("!="),
        Lt => Ok("<"),
        Gt => Ok(">"),
        LtEq => Ok("<="),
        GtEq => Ok(">="),
        And => Ok("&&"),
        Or => Ok("||"),
        Coalesce => Ok("??"),
        BitAnd => Ok("&"),
        BitOr => Ok("|"),
        BitXor => Ok("^"),
        Shl => Ok("<<"),
        Shr => Ok(">>"),
        InRange => Ok("&&"),
        Between => Err(CodegenError {
            message: "membership `∈` has no Swift operator token".to_owned(),
            args: Vec::new(),
        }),
        // Negated membership is routed to the positive form's emitter by
        // `generate_binary_expr` before the token map.
        NotInRange | NotBetween => Err(CodegenError {
            message: "negated membership `∉` has no Swift operator token".to_owned(),
            args: Vec::new(),
        }),
        Contains | NotContains => Err(CodegenError {
            message: "reverse membership `∋` / `∌` has no Swift operator token".to_owned(),
            args: Vec::new(),
        }),
        // Interim 1A: glyph products fail closed on the Swift lane; Phase 3 parity.
        Dot | Cross | TensorProduct | Hadamard | HadamardDiv | TrueDiv => {
            Err(unsupported::glyph_binop(op, Target::HirSwift))
        }
    }
}

fn is_addita_family_expr(expr: &HirExpression, codegen: &SwiftCodegen<'_>) -> bool {
    let Some(mut ty) = expr.ty else {
        return false;
    };
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Tensor(_, _) | Type::Vector(_, _) | Type::Matrix(_, _) => return true,
            _ => return false,
        }
    }
}

fn tensor_element_type(expr: &HirExpression, codegen: &SwiftCodegen<'_>) -> Option<TypeId> {
    let mut ty = expr.ty?;
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Tensor(element, _) => return Some(*element),
            _ => return None,
        }
    }
}

/// Whole-tensor equality is structural and element-wise; the Swift class's
/// default equality would otherwise compare reference identity.
fn generate_tensor_equality(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let negated = matches!(op, HirBinOp::NotEq | HirBinOp::StrictNotEq);
    if negated {
        writer.write("!(");
    } else {
        writer.write("(");
    }
    writer.write("(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(").elementsEqual(");
    generate_expr(codegen, rhs, writer)?;
    let mut element = tensor_element_type(lhs, codegen);
    while let Some(ty) = element {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => element = Some(*inner),
            _ => break,
        }
    }
    if element.is_some_and(|ty| matches!(codegen.types.get(ty), Type::Array(_))) {
        writer.write(
            ", by: { _fableft, _fabright in _fableft.elementsEqual(_fabright, by: { $0 == $1 }) })",
        );
    } else {
        writer.write(", by: { _fableft, _fabright in _fableft == _fabright })");
    }
    writer.write(")");
    Ok(())
}

fn tensor_matmul_applies(
    codegen: &SwiftCodegen<'_>,
    result: &HirExpression,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    let is_rank_two = |expr: &HirExpression| {
        let Some(mut ty) = expr.ty else {
            return false;
        };
        loop {
            match codegen.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Tensor(_, shape) => {
                    return matches!(
                        codegen.types.get_index(*shape),
                        radix_types::IndexExpr::Tuple(dimensions) if dimensions.len() == 2
                    );
                }
                _ => return false,
            }
        }
    };
    let float_carrier = |expr: &HirExpression| {
        let element = tensor_element_type(expr, codegen)?;
        let swift_element = crate::types::type_to_swift(codegen, element).ok()?;
        matches!(swift_element.as_str(), "Float16" | "Float" | "Double").then_some(swift_element)
    };
    let Some(result_element) = float_carrier(result) else {
        return false;
    };
    let Some(left_element) = float_carrier(lhs) else {
        return false;
    };
    let Some(right_element) = float_carrier(rhs) else {
        return false;
    };
    is_rank_two(result)
        && is_rank_two(lhs)
        && is_rank_two(rhs)
        && left_element == result_element
        && right_element == result_element
}

/// Emit the rank-2 floating tensor product through the Swift tensor carrier.
fn generate_tensor_matmul(
    codegen: &SwiftCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(").matrixProduct(");
    generate_expr(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

fn has_tensor_operand(
    codegen: &SwiftCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    tensor_element_type(lhs, codegen).is_some() || tensor_element_type(rhs, codegen).is_some()
}

/// The `≈` formula's join width, mirroring the MIR runner's
/// `fuzzy_comparison_width`: F64 whenever an f64 float operand (or the
/// unsized `float`) participates, F32 when an f32 float participates
/// without f64, F64 for pure-integer operands (OQ3 — the formula applies in
/// the joined representation).
fn fuzzy_join_width(
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &SwiftCodegen<'_>,
) -> NumericWidth {
    let mut saw_f32 = false;
    for expr in [lhs, rhs] {
        let Some(ty) = expr.ty else { continue };
        match codegen.ty(ty) {
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => {
                return NumericWidth::F64;
            }
            Type::SizedNumeric(Primitive::Float, _) => saw_f32 = true,
            _ => {}
        }
    }
    if saw_f32 {
        NumericWidth::F32
    } else {
        NumericWidth::F64
    }
}

/// Write an operand joined at `join_width` for the `≈` formula.
///
/// Swift has no implicit numeric conversion, so the integer side is cast
/// explicitly; an f32 operand joining at F64 is written `Double(Float(x))`
/// so the f32-rounded value survives (a bare literal parses as f64 text).
fn write_fuzzy_join_operand(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    join_width: NumericWidth,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(ty) = expr.ty else {
        return generate_expr(codegen, expr, writer);
    };
    match codegen.ty(ty) {
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            if matches!(
                codegen.ty(ty),
                Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
            ) && matches!(join_width, NumericWidth::F64)
            {
                writer.write("Double(Float(");
                generate_expr(codegen, expr, writer)?;
                writer.write("))");
            } else {
                // Already the join carrier: f64 at F64, f32 at F32.
                generate_expr(codegen, expr, writer)?;
            }
        }
        _ => {
            // Ruling 22: a decimal operand is unscaled to its value first
            // (`carrier / 10^scale`, the runner's `fuzzy_operand`).
            let float_ty = if matches!(join_width, NumericWidth::F64) {
                "Double"
            } else {
                "Float"
            };
            writer.write(float_ty);
            writer.write("(");
            if decimal_expr_width(expr, codegen).is_some() {
                super::decimal::write_dec_f64(codegen, expr, writer)?;
            } else {
                generate_expr(codegen, expr, writer)?;
            }
            writer.write(")");
        }
    }
    Ok(())
}

fn generate_fuzzy_comparison(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let negated = matches!(op, HirBinOp::FuzzyNotEq);
    let join_width = fuzzy_join_width(lhs, rhs, codegen);
    if negated {
        writer.write("!(");
    } else {
        writer.write("(");
    }
    writer.write("abs(");
    write_fuzzy_join_operand(codegen, lhs, join_width, writer)?;
    writer.write(" - ");
    write_fuzzy_join_operand(codegen, rhs, join_width, writer)?;
    writer.write(") <= 1e-9 * max(abs(");
    write_fuzzy_join_operand(codegen, lhs, join_width, writer)?;
    writer.write("), abs(");
    write_fuzzy_join_operand(codegen, rhs, join_width, writer)?;
    writer.write("))");
    writer.write(")");
    Ok(())
}

/// Emit one operand's enum value as its declared discriminant.
fn write_ordo_order_operand(
    codegen: &SwiftCodegen<'_>,
    swift_type: &str,
    rows: &[(String, i64)],
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("({ (__ordo: ");
    writer.write(swift_type);
    writer.write(") -> Int in switch __ordo { ");
    for (index, (variant, discriminant)) in rows.iter().enumerate() {
        if index > 0 {
            writer.write("; ");
        }
        writer.write("case .");
        writer.write(variant);
        writer.write(": return ");
        writer.write(&discriminant.to_string());
    }
    writer.write(" } })(");
    generate_expr(codegen, operand, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit `ordo` ordering by declared discriminants rather than Swift's enum order.
fn generate_ordo_order_comparison(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    swift_type: &str,
    rows: &[(String, i64)],
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let token = binop_to_swift(op, false)?;
    writer.write("(");
    write_ordo_order_operand(codegen, swift_type, rows, lhs, writer)?;
    writer.write(" ");
    writer.write(token);
    writer.write(" ");
    write_ordo_order_operand(codegen, swift_type, rows, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit a binary operator expression as Swift.
pub(super) fn generate_binary_expr(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if super::tensor_lift::try_generate_binary(codegen, expr, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if super::glyph_product::try_generate_binary(codegen, expr, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if super::inf::try_generate_binary(codegen, expr, op, lhs, rhs, writer)? {
        return Ok(());
    }
    if has_tensor_operand(codegen, lhs, rhs) {
        if op == HirBinOp::Dot && tensor_matmul_applies(codegen, expr, lhs, rhs) {
            return generate_tensor_matmul(codegen, lhs, rhs, writer);
        }
        if matches!(
            op,
            HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::NotEq | HirBinOp::StrictNotEq
        ) && tensor_element_type(lhs, codegen).is_some()
            && tensor_element_type(rhs, codegen).is_some()
        {
            return generate_tensor_equality(codegen, op, lhs, rhs, writer);
        }
        return Err(super::tensor_lift::refuse("operator"));
    }
    if try_generate_ordo_order(codegen, op, lhs, rhs, writer)?
        || try_generate_fuzzy_or_membership(codegen, op, lhs, rhs, writer)?
        || try_generate_bits_shift(codegen, op, lhs, rhs, writer)?
        || try_generate_typed_binary(codegen, op, lhs, rhs, writer)?
    {
        return Ok(());
    }
    // Byte carriers (`ascii`, `ascii<magnitudo N>`) order by their text
    // content: a lexicographic byte compare, since `[UInt8]` has no `<`.
    if matches!(
        op,
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
    ) && is_byte_carrier(lhs, codegen)
        && is_byte_carrier(rhs, codegen)
    {
        return generate_byte_carrier_order(codegen, op, lhs, rhs, writer);
    }
    // decimal-widths D5: decimal arithmetic rescales through the carrier
    // integer; add/sub/mod stay in carrier units, mul/div rescale with
    // round-half-even via the Int64 intermediate.
    if decimal_binop_width(op, lhs, rhs, codegen).is_some() {
        return generate_decimal_binary_expr(codegen, op, lhs, rhs, writer);
    }

    if matches!(op, HirBinOp::And | HirBinOp::Or) {
        // The right operand is a rethrowing autoclosure: a throwing call in
        // either operand needs one `try` covering the whole operator.
        let mut operator = CodeWriter::new();
        write_modular_or_plain_binop(codegen, expr, op, lhs, rhs, &mut operator)?;
        let operator = operator.finish();
        if operator.contains("try ") {
            writer.write("try ");
        }
        writer.write(&operator);
        return Ok(());
    }
    write_modular_or_plain_binop(codegen, expr, op, lhs, rhs, writer)
}

/// Emit declared-discriminant ordering when this expression has enum order rows.
fn try_generate_ordo_order(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if matches!(
        op,
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
    ) && let Some(rows) = codegen.ordo_order_rows(lhs.id)
        && let Some(lhs_type) = lhs.ty
    {
        let (_, carrier_type) = codegen.types.peel_access_marker(lhs_type);
        if let Type::Enum(enum_def) = codegen.types.get(carrier_type)
            && let Some(enum_item) = codegen.enum_item(*enum_def)
            && let Some(rows) = rows
                .iter()
                .map(|(variant_def, discriminant)| {
                    let variant = enum_item
                        .variants
                        .iter()
                        .find(|variant| variant.def_id == *variant_def)?;
                    Some((
                        codegen.resolve_ident(variant.name).into_owned(),
                        *discriminant,
                    ))
                })
                .collect::<Option<Vec<_>>>()
            && !rows.is_empty()
        {
            let swift_type = crate::types::type_to_swift(codegen, lhs_type)?;
            generate_ordo_order_comparison(codegen, op, &swift_type, &rows, lhs, rhs, writer)?;
            return Ok(true);
        }
    }
    Ok(false)
}

/// Emit fuzzy comparisons and collection/range membership operators.
fn try_generate_fuzzy_or_membership(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
        generate_fuzzy_comparison(codegen, op, lhs, rhs, writer)?;
        return Ok(true);
    }
    if matches!(op, HirBinOp::Between | HirBinOp::NotBetween) {
        if let Some(rhs_ty) = rhs
            .ty
            .map(|ty| codegen.ty(super::peel_transparent_type(codegen, ty)))
        {
            match rhs_ty {
                Type::Space(_) => {
                    return Err(CodegenError {
                        message: "membership over spaces is not yet supported on Swift".to_owned(),
                        args: Vec::new(),
                    });
                }
                Type::Ledger(..) => {
                    return Err(CodegenError {
                        message: "membership over ledger is not yet supported on Swift".to_owned(),
                        args: Vec::new(),
                    });
                }
                _ => {}
            }
        }
    }
    if matches!(op, HirBinOp::Between | HirBinOp::NotBetween) && is_text_carrier(rhs, codegen) {
        let negated = matches!(op, HirBinOp::NotBetween);
        writer.write("{ let __lhs = ");
        write_text_value_operand(codegen, lhs, writer)?;
        writer.write("; let __rhs = ");
        write_text_value_operand(codegen, rhs, writer)?;
        writer.write(if negated {
            "; return !faberTextContains(__rhs, __lhs) }()"
        } else {
            "; return faberTextContains(__rhs, __lhs) }()"
        });
        return Ok(true);
    }
    if matches!(op, HirBinOp::Contains | HirBinOp::NotContains) {
        let negated = matches!(op, HirBinOp::NotContains);
        let lhs_ty = lhs
            .ty
            .map(|ty| codegen.ty(super::peel_transparent_type(codegen, ty)));
        match lhs_ty {
            Some(Type::Space(_)) => {
                return Err(CodegenError {
                    message: "reverse membership over spaces is not yet supported on Swift"
                        .to_owned(),
                    args: Vec::new(),
                });
            }
            Some(Type::Ledger(..)) => {
                return Err(CodegenError {
                    message: "reverse membership over ledger is not yet supported on Swift"
                        .to_owned(),
                    args: Vec::new(),
                });
            }
            _ if is_text_carrier(lhs, codegen) => {
                writer.write("{ let __lhs = ");
                write_text_value_operand(codegen, lhs, writer)?;
                writer.write("; let __rhs = ");
                write_text_value_operand(codegen, rhs, writer)?;
                writer.write(if negated {
                    "; return !faberTextContains(__lhs, __rhs) }()"
                } else {
                    "; return faberTextContains(__lhs, __rhs) }()"
                });
                return Ok(true);
            }
            Some(Type::Map(key_ty, _)) => {
                generate_reverse_collection_membership(
                    codegen, lhs, rhs, *key_ty, true, negated, writer,
                )?;
                return Ok(true);
            }
            Some(Type::Range(..)) => {
                if negated {
                    writer.write("(!");
                }
                generate_range_membership_expr(codegen, rhs, lhs, writer)?;
                if negated {
                    writer.write(")");
                }
                return Ok(true);
            }
            Some(
                Type::Array(elem_ty)
                | Type::BoundedArray {
                    element: elem_ty, ..
                }
                | Type::RangedArray {
                    element: elem_ty, ..
                }
                | Type::Set(elem_ty),
            ) => {
                generate_reverse_collection_membership(
                    codegen, lhs, rhs, *elem_ty, false, negated, writer,
                )?;
                return Ok(true);
            }
            _ => {
                return Err(CodegenError {
                    message:
                        "reverse membership requires a collection, range, or text left operand"
                            .to_owned(),
                    args: Vec::new(),
                });
            }
        }
    }
    if matches!(op, HirBinOp::Between | HirBinOp::NotBetween) && is_map_expr(codegen, rhs) {
        // `Dictionary.contains` takes a predicate or an element tuple, never
        // a key: key presence is the subscript's optional.
        generate_map_key_membership_expr(
            codegen,
            lhs,
            rhs,
            matches!(op, HirBinOp::NotBetween),
            writer,
        )?;
        return Ok(true);
    }
    if matches!(op, HirBinOp::InRange | HirBinOp::Between) {
        generate_range_membership_expr(codegen, lhs, rhs, writer)?;
        return Ok(true);
    }
    if matches!(op, HirBinOp::NotInRange | HirBinOp::NotBetween) {
        // `∉` negates the positive form's emission (`rhs.contains(x)`), a
        // postfix call, so wrap `(!...)` to prevent `!!` juxtaposition.
        writer.write("(!");
        generate_range_membership_expr(codegen, lhs, rhs, writer)?;
        writer.write(")");
        return Ok(true);
    }
    Ok(false)
}

/// Emit shifts whose raw-bits count must be checked at the operand width.
fn try_generate_bits_shift(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if matches!(op, HirBinOp::Shl | HirBinOp::Shr)
        && lhs
            .ty
            .is_some_and(|ty| crate::bits::bits_width(codegen, ty).is_some())
    {
        codegen.uses_bits_helper.set(true);
        writer.write(if op == HirBinOp::Shl {
            "faberBitsShl("
        } else {
            "faberBitsShr("
        });
        generate_expr(codegen, lhs, writer)?;
        writer.write(", Int(");
        generate_expr(codegen, rhs, writer)?;
        writer.write("))");
        return Ok(true);
    }
    Ok(false)
}

/// Handle typed binary forms before plain Swift operator emission.
fn try_generate_typed_binary(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if let (Some(left), Some(right)) = (lhs.ty, rhs.ty) {
        let digits = |mut ty| {
            while let Type::Alias(_, inner) = codegen.ty(ty) {
                ty = *inner;
            }
            match codegen.ty(ty) {
                Type::Primitive(Primitive::Instant) => Some(0),
                Type::SizedInstant(radix_types::InstansPrecision::Millis) => Some(3),
                Type::SizedInstant(radix_types::InstansPrecision::Micros) => Some(6),
                Type::SizedInstant(radix_types::InstansPrecision::Nanos) => Some(9),
                _ => None,
            }
        };
        if let (Some(left), Some(right)) = (digits(left), digits(right)) {
            let token = match op {
                HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => Some("=="),
                HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => Some("!="),
                HirBinOp::Lt => Some("<"),
                HirBinOp::Gt => Some(">"),
                HirBinOp::LtEq => Some("<="),
                HirBinOp::GtEq => Some(">="),
                _ => None,
            };
            if let Some(token) = token {
                let digits = left.min(right);
                writer.write("(faberInstansCompareValue(");
                generate_expr(codegen, lhs, writer)?;
                writer.write(&format!(", {digits}) {token} faberInstansCompareValue("));
                generate_expr(codegen, rhs, writer)?;
                writer.write(&format!(", {digits}))"));
                return Ok(true);
            }
        }
    }
    // Swift `+` on arrays is concatenation: a list operand never reaches a
    // bare arithmetic operator.
    if super::list_arithmetic::try_generate_lista_arithmetic(codegen, op, lhs, rhs, writer)? {
        return Ok(true);
    }
    if let Some((decimal_on_lhs, width)) = decimal_float_comparison(codegen, op, lhs, rhs) {
        generate_decimal_float_comparison(codegen, op, decimal_on_lhs, width, lhs, rhs, writer)?;
        return Ok(true);
    }
    // f3b + D11.7: a comparison with a decimal operand compares the exact
    // values at any scale, across integers, widths and unstored computations.
    if is_decimal_comparison(op)
        && (decimal_expr_width(lhs, codegen).is_some()
            || decimal_expr_width(rhs, codegen).is_some())
    {
        generate_decimal_ordering(codegen, op, lhs, rhs, writer)?;
        return Ok(true);
    }
    if matches!(op, HirBinOp::Add | HirBinOp::Sub)
        && (is_addita_family_expr(lhs, codegen) || is_addita_family_expr(rhs, codegen))
    {
        return Err(unsupported::addita_family(op, Target::HirSwift));
    }
    if matches!(
        op,
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
    ) && is_textus_expr(lhs, codegen)
        && is_textus_expr(rhs, codegen)
    {
        generate_textus_ordering(codegen, op, lhs, rhs, writer)?;
        return Ok(true);
    }
    if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq)
        && is_text_carrier(lhs, codegen)
        && is_text_carrier(rhs, codegen)
    {
        generate_text_value_equality(codegen, op, lhs, rhs, writer)?;
        return Ok(true);
    }
    Ok(false)
}

/// Whether an operator is one of the decimal-aware ordering/equality forms.
fn is_decimal_comparison(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
            | HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::ApproxEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxNotEq
    )
}

/// Select the Swift token and emit the modular/float/integer operator shape.
fn write_modular_or_plain_binop(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Modular words wrap mod `2^W` — use Swift's `&`-prefixed wrapping
    // operators. A plain `+` on `UInt8` traps on overflow in debug
    // builds, so this is not cosmetic.
    if matches!(op, HirBinOp::Div | HirBinOp::Mod)
        && let Some(route) = codegen.word_route(expr.id)
    {
        let Some((ty, signed)) = modular_word_division_shape(route) else {
            return Err(CodegenError::not_yet(
                "word-operand division route has no Swift word carrier".to_owned(),
                Vec::new(),
            ));
        };
        return generate_modular_word_division(codegen, op, ty, signed, lhs, rhs, writer);
    }
    if op == HirBinOp::Mod
        && let Some(ty) = float_remainder_type(lhs, rhs, codegen)
    {
        return generate_float_floor_remainder(codegen, ty, lhs, rhs, writer);
    }
    let is_modular = is_modular_word(lhs, codegen) || is_modular_word(rhs, codegen);
    let token = binop_to_swift(op, is_modular)?;

    // WHY: mixed int/float ordering has no implicit conversion in Swift —
    // join at Double by casting the integer side, mirroring the Rust ≅
    // join-cast contract (the gate owns the mixed-operand ruling).
    if matches!(
        op,
        HirBinOp::Lt | HirBinOp::Gt | HirBinOp::LtEq | HirBinOp::GtEq
    ) && ordering_needs_double_join(lhs, rhs, codegen)
    {
        writer.write("(");
        write_double_joined_operand(codegen, lhs, writer)?;
        writer.write(" ");
        writer.write(token);
        writer.write(" ");
        write_double_joined_operand(codegen, rhs, writer)?;
        writer.write(")");
        return Ok(());
    }

    // WHY: `≅`/`≇` promote mixed int/float operands to the joined f64 carrier
    // (the runner's `values_equal` Int/Float arm). Bare `==` stays for
    // integer pairs — Swift's heterogeneous BinaryInteger `==` is exact, so
    // the cross-width 2^53+1 pair already verdict-matches the runner.
    if matches!(op, HirBinOp::ApproxEq | HirBinOp::ApproxNotEq)
        && equality_needs_double_join(lhs, rhs, codegen)
    {
        writer.write("(");
        write_fuzzy_join_operand(codegen, lhs, NumericWidth::F64, writer)?;
        writer.write(" ");
        writer.write(token);
        writer.write(" ");
        write_fuzzy_join_operand(codegen, rhs, NumericWidth::F64, writer)?;
        writer.write(")");
        return Ok(());
    }

    // Integer comparison is by exact value across signedness and width. Swift's
    // heterogeneous `BinaryInteger` operators are exact, but a bare literal
    // takes the other operand's type and fails to compile when it does not fit
    // (`u8 > -1`), so a literal beside a typed integer becomes a plain `Int`.
    let is_integer = |expr: &HirExpression| {
        integer_literal_value(expr).is_some()
            || matches!(
                expr.ty.map(|ty| codegen.ty(ty)),
                Some(
                    Type::Primitive(Primitive::Int)
                        | Type::SizedNumeric(Primitive::Int, _)
                        | Type::ModularWord(_)
                        | Type::SaturatingWord(_)
                )
            )
    };
    let integer_pair = is_comparison(op) && is_integer(lhs) && is_integer(rhs);
    writer.write("(");
    // Coalescing reads the optional slot, not its narrowed payload.
    if op == HirBinOp::Coalesce
        && let HirExpressionKind::Path(def_id) = &lhs.kind
        && codegen.is_optional_binding(*def_id)
    {
        writer.write(&codegen.resolve_def(*def_id));
    } else {
        write_comparison_operand(codegen, lhs, rhs, integer_pair, writer)?;
    }
    writer.write(" ");
    writer.write(token);
    writer.write(" ");
    write_comparison_operand(codegen, rhs, lhs, integer_pair, writer)?;
    writer.write(")");
    Ok(())
}

fn is_comparison(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::ApproxEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
    )
}

/// The value of a (possibly negated) integer literal operand.
fn integer_literal_value(expr: &HirExpression) -> Option<i128> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(i128::from(*value)),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
            integer_literal_value(inner).map(|value| -value)
        }
        _ => None,
    }
}

/// Emit one operand of an integer comparison; a literal beside a non-literal
/// integer is written as `Int(..)` so it never narrows to the other side.
fn write_comparison_operand(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    other: &HirExpression,
    integer_pair: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if integer_pair && integer_literal_value(other).is_none() {
        // A value in 0..=127 fits every integer width in either signedness,
        // so it stays a bare literal.
        if let Some(value) = integer_literal_value(expr)
            && !(0..=127).contains(&value)
        {
            writer.write(&format!("Int({value})"));
            return Ok(());
        }
    }
    // `x ≡ null` against an optional is the absent value `nil`, not the unit
    // value `()` a bare `nihil` literal lowers to.
    if super::is_nil_literal_expr(expr)
        && other
            .ty
            .is_some_and(|ty| super::is_swift_optional_type(codegen, ty))
    {
        writer.write("nil");
        return Ok(());
    }
    generate_expr(codegen, expr, writer)
}

/// Whether a `≅`/`≇` pair needs the f64 join: integer vs float, or two
/// float of different widths. Same-width float pairs and integer pairs
/// compare exactly with bare `==`.
fn equality_needs_double_join(
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &SwiftCodegen<'_>,
) -> bool {
    if !is_numeric_expr(lhs, codegen) || !is_numeric_expr(rhs, codegen) {
        return false;
    }
    let lhs_fractus = is_fractus_expr(lhs, codegen);
    let rhs_fractus = is_fractus_expr(rhs, codegen);
    match (lhs_fractus, rhs_fractus) {
        (true, false) | (false, true) => true,
        (true, true) => {
            let lhs_width = lhs.ty.and_then(|ty| fractus_width(codegen, ty));
            let rhs_width = rhs.ty.and_then(|ty| fractus_width(codegen, ty));
            lhs_width.is_some_and(|lhs| rhs_width.is_some_and(|rhs| lhs != rhs))
        }
        (false, false) => false,
    }
}

/// The float carrier width of an operand, or `None` for integers.
fn fractus_width(codegen: &SwiftCodegen<'_>, ty: radix_types::TypeId) -> Option<NumericWidth> {
    match codegen.ty(ty) {
        Type::Primitive(Primitive::Float) => Some(NumericWidth::F64),
        Type::SizedNumeric(Primitive::Float, width) => Some(*width),
        _ => None,
    }
}

/// Whether an ordering comparison mixes integer and floating operands, or two
/// float widths, and so must join at `Double` (Swift has no implicit numeric
/// conversion: `Float < Double` does not type-check).
fn ordering_needs_double_join(
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &SwiftCodegen<'_>,
) -> bool {
    let lhs_fractus = is_fractus_expr(lhs, codegen);
    let rhs_fractus = is_fractus_expr(rhs, codegen);
    if !(lhs_fractus || rhs_fractus)
        || !is_numeric_expr(lhs, codegen)
        || !is_numeric_expr(rhs, codegen)
    {
        return false;
    }
    if lhs_fractus != rhs_fractus {
        return true;
    }
    let lhs_width = lhs.ty.and_then(|ty| fractus_width(codegen, ty));
    let rhs_width = rhs.ty.and_then(|ty| fractus_width(codegen, ty));
    lhs_width != rhs_width
}

fn is_numeric_expr(expr: &HirExpression, codegen: &SwiftCodegen<'_>) -> bool {
    matches!(
        expr.ty.map(|ty| codegen.ty(ty)),
        Some(
            Type::Primitive(Primitive::Int | Primitive::Float)
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        )
    )
}

fn is_textus_expr(expr: &HirExpression, codegen: &SwiftCodegen<'_>) -> bool {
    matches!(
        expr.ty.map(|ty| codegen.ty(ty)),
        Some(Type::Primitive(Primitive::String))
    )
}

/// Text order as Unicode code-point order.
///
/// WHY: D1.6 — Swift `String <` orders by canonical equivalence (normalized
/// forms compare equal), not by raw scalars; the scalar views compare exactly.
fn generate_textus_ordering(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (first, second, negate) = match op {
        HirBinOp::Lt => (lhs, rhs, false),
        HirBinOp::Gt => (rhs, lhs, false),
        HirBinOp::LtEq => (rhs, lhs, true),
        _ => (lhs, rhs, true),
    };
    writer.write(if negate { "(!(" } else { "((" });
    generate_expr(codegen, first, writer)?;
    writer.write(").unicodeScalars.lexicographicallyPrecedes((");
    generate_expr(codegen, second, writer)?;
    writer.write(").unicodeScalars))");
    Ok(())
}

fn is_fractus_expr(expr: &HirExpression, codegen: &SwiftCodegen<'_>) -> bool {
    matches!(
        expr.ty.map(|ty| codegen.ty(ty)),
        Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _))
    )
}

/// Write an ordering operand, casting an integer or a narrower float side to
/// `Double`.
fn write_double_joined_operand(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let narrow_float = expr
        .ty
        .and_then(|ty| fractus_width(codegen, ty))
        .is_some_and(|width| width != NumericWidth::F64);
    if (is_numeric_expr(expr, codegen) && !is_fractus_expr(expr, codegen)) || narrow_float {
        writer.write("Double(");
        generate_expr(codegen, expr, writer)?;
        writer.write(")");
        return Ok(());
    }
    generate_expr(codegen, expr, writer)
}

/// Whether `expr` is typed as a `tabula` (Swift `Dictionary`).
fn is_map_expr(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| {
        matches!(
            codegen.ty(super::peel_transparent_type(codegen, ty)),
            Type::Map(_, _)
        )
    })
}

/// Peel `Marked` wrappers to check whether `expr` is a plain binding path.
fn plain_path_def_id(expr: &HirExpression) -> Option<DefId> {
    let mut cur = expr;
    while let HirExpressionKind::Marked { expr: inner, .. } = &cur.kind {
        cur = inner;
    }
    match &cur.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        _ => None,
    }
}

/// Return the root `DefId` when `expr` is a compound place expression (`Field`,
/// `Index`, `OptionalChain`, `NonNull`) rooted at a binding; `None` for plain
/// paths and computed expressions (such as calls).
fn place_root_def_id(expr: &HirExpression) -> Option<DefId> {
    let mut cur = expr;
    while let HirExpressionKind::Marked { expr: inner, .. } = &cur.kind {
        cur = inner;
    }
    if matches!(cur.kind, HirExpressionKind::Path(_)) {
        return None;
    }
    loop {
        match &cur.kind {
            HirExpressionKind::Marked { expr: inner, .. }
            | HirExpressionKind::Field(inner, _)
            | HirExpressionKind::Index(inner, _)
            | HirExpressionKind::OptionalChain(inner, _)
            | HirExpressionKind::NonNull(inner, _) => cur = inner,
            HirExpressionKind::Path(def_id) => return Some(*def_id),
            _ => return None,
        }
    }
}

/// Whether `expr` is a place expression (plain or compound) rooted at `root`.
fn expr_shares_root(expr: &HirExpression, root: DefId) -> bool {
    let mut cur = expr;
    loop {
        match &cur.kind {
            HirExpressionKind::Marked { expr: inner, .. }
            | HirExpressionKind::Field(inner, _)
            | HirExpressionKind::Index(inner, _)
            | HirExpressionKind::OptionalChain(inner, _)
            | HirExpressionKind::NonNull(inner, _) => cur = inner,
            HirExpressionKind::Path(def_id) => return *def_id == root,
            _ => return false,
        }
    }
}

struct RootMutationProbe<'a, 'b> {
    codegen: &'a SwiftCodegen<'b>,
    target: DefId,
    mutated: bool,
    rebound: bool,
}

impl RootMutationProbe<'_, '_> {
    fn check_call_args(&mut self, callee: &HirExpression, args: &[radix_hir::HirCallArg]) {
        let callee_def = plain_path_def_id(callee);
        let param_tys = callee_def.and_then(|def| self.codegen.callable_param_tys(def));
        let param_modes: Option<Vec<SemanticParamMode>> = callee.ty.and_then(|ty| {
            if let Type::Func(sig) = self.codegen.ty(ty) {
                Some(sig.params.iter().map(|p| p.mode).collect())
            } else {
                None
            }
        });
        for (i, arg) in args.iter().enumerate() {
            let is_mut = arg.marker == Some(HirArgMarker::Mut)
                || param_modes
                    .as_deref()
                    .and_then(|modes| modes.get(i))
                    .is_some_and(|mode| *mode == SemanticParamMode::MutRef)
                || param_tys.and_then(|tys| tys.get(i)).is_some_and(|ty| {
                    self.codegen.types.peel_access_marker(*ty).0
                        == Some(radix_types::AccessMarker::Mut)
                });
            if is_mut && expr_shares_root(&arg.expr, self.target) {
                self.mutated = true;
                if plain_path_def_id(&arg.expr) == Some(self.target)
                    && let Some(def_id) = callee_def
                    && self.codegen.known_local_callees.contains(&def_id)
                    && self
                        .codegen
                        .reassigned_in_param_positions
                        .get(&def_id)
                        .is_some_and(|positions| positions.contains(&i))
                {
                    self.rebound = true;
                }
            }
        }
    }
}

impl HirVisitor for RootMutationProbe<'_, '_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if self.mutated && self.rebound {
            return;
        }
        match &expr.kind {
            HirExpressionKind::Assign(lhs, _)
            | HirExpressionKind::ConversionAssign { target: lhs, .. }
            | HirExpressionKind::CopyInto { target: lhs, .. } => {
                if expr_shares_root(lhs, self.target) {
                    self.mutated = true;
                    if plain_path_def_id(lhs) == Some(self.target) {
                        self.rebound = true;
                    }
                }
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                self.check_call_args(callee, args);
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                if expr_shares_root(receiver, self.target) {
                    let method_name = self.codegen.resolve_symbol(*method);
                    let pure_read = matches!(
                        radix_intrinsics::IntrinsicId::from_canonical_key(method_name),
                        Some(
                            radix_intrinsics::IntrinsicId::Length
                                | radix_intrinsics::IntrinsicId::IsEmpty
                                | radix_intrinsics::IntrinsicId::Contains
                                | radix_intrinsics::IntrinsicId::Has
                                | radix_intrinsics::IntrinsicId::At
                        )
                    );
                    if !pure_read {
                        self.mutated = true;
                    }
                }
                for arg in args {
                    if arg.marker == Some(HirArgMarker::Mut)
                        && expr_shares_root(&arg.expr, self.target)
                    {
                        self.mutated = true;
                    }
                }
            }
            _ => {}
        }
        walk_expr(self, expr);
    }
}

fn expr_mutates_or_passes_mut_root(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    target: DefId,
) -> bool {
    let mut probe = RootMutationProbe {
        codegen,
        target,
        mutated: false,
        rebound: false,
    };
    probe.visit_expr(expr);
    probe.mutated
}

fn expr_rebinds_plain_def(codegen: &SwiftCodegen<'_>, expr: &HirExpression, target: DefId) -> bool {
    let mut probe = RootMutationProbe {
        codegen,
        target,
        mutated: false,
        rebound: false,
    };
    probe.visit_expr(expr);
    probe.rebound
}

/// Whether `ty` is a non-decimal fixed-width integer or float scalar that
/// accepts Swift value-conversion initializer syntax `T(x)`.
fn scalar_init_swift_type(codegen: &SwiftCodegen<'_>, ty: TypeId) -> Option<String> {
    let peeled = super::peel_transparent_type(codegen, ty);
    let inner = super::optional_payload(codegen, peeled).unwrap_or(peeled);
    let is_scalar = match codegen.ty(inner) {
        Type::Primitive(Primitive::Int | Primitive::Float)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::PolicyFloat(_, _) => true,
        Type::SizedNumeric(Primitive::Int, width) => {
            !width.is_decimal() && *width != NumericWidth::Inf
        }
        Type::SizedNumeric(Primitive::Float, _) => true,
        _ => false,
    };
    if !is_scalar {
        return None;
    }
    crate::types::type_to_swift(codegen, inner).ok()
}

fn is_bare_numeric_literal(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(
            HirLiteral::Int(_)
            | HirLiteral::IntText { .. }
            | HirLiteral::Float(_)
            | HirLiteral::FloatText { .. },
        ) => true,
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => is_bare_numeric_literal(inner),
        _ => false,
    }
}

/// Emit a membership probe or interval bound preserving `slot_ty` context for
/// literals and coercing narrowed integer/float expressions to `slot_ty`.
pub(super) fn write_membership_probe_value(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    slot_ty: TypeId,
    has_swift_type_context: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(scalar_swift) = scalar_init_swift_type(codegen, slot_ty) {
        if is_bare_numeric_literal(expr) {
            if has_swift_type_context || scalar_swift == "Int" {
                return super::generate_expr_for_dest(codegen, expr, Some(slot_ty), writer);
            }
            writer.write("(");
            super::generate_expr_for_dest(codegen, expr, Some(slot_ty), writer)?;
            writer.write(" as ");
            writer.write(&scalar_swift);
            writer.write(")");
            return Ok(());
        }
        // A widened `Path(def_id)` carries the slot type on `expr.ty`, while
        // the Swift variable declaration keeps `binding_type(def_id)`.
        if let Some(def_id) = plain_path_def_id(expr)
            && let Some(binding_ty) = codegen.binding_type(def_id)
            && crate::types::type_to_swift(codegen, binding_ty)
                .ok()
                .as_deref()
                == Some(scalar_swift.as_str())
        {
            return super::generate_expr_for_dest(codegen, expr, Some(slot_ty), writer);
        }
        writer.write(&scalar_swift);
        writer.write("(");
        super::generate_expr_for_dest(codegen, expr, Some(slot_ty), writer)?;
        writer.write(")");
        return Ok(());
    }
    super::generate_expr_for_dest(codegen, expr, Some(slot_ty), writer)
}

/// Emit reverse collection/map membership `lhs ∋ rhs` / `lhs ∌ rhs`.
fn generate_reverse_collection_membership(
    codegen: &SwiftCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    slot_ty: TypeId,
    is_map: bool,
    negated: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(root_def) = place_root_def_id(lhs)
        && expr_mutates_or_passes_mut_root(codegen, rhs, root_def)
    {
        return Err(CodegenError::not_yet(
            "reverse membership over an aliased place expression mutated on the right-hand side is not supported on Swift"
                .to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "swift_reverse_membership_aliased_place",
            )],
        ));
    }
    let slot_swift = crate::types::type_to_swift(codegen, slot_ty)?;
    let defer_plain_lhs = plain_path_def_id(lhs).is_some_and(|def_id| {
        !codegen.is_optional_binding(def_id) && !expr_rebinds_plain_def(codegen, rhs, def_id)
    });
    let mut body = CodeWriter::new();
    codegen.within_throwing_closure(|| -> Result<(), CodegenError> {
        if !defer_plain_lhs {
            body.write("let __lhs = ");
            generate_expr(codegen, lhs, &mut body)?;
            body.write("; ");
        }
        body.write("let __rhs: ");
        body.write(&slot_swift);
        body.write(" = ");
        write_membership_probe_value(codegen, rhs, slot_ty, true, &mut body)?;
        body.write("; return ");
        if is_map {
            if defer_plain_lhs {
                generate_expr(codegen, lhs, &mut body)?;
            } else {
                body.write("__lhs");
            }
            body.write(if negated {
                "[__rhs] == nil"
            } else {
                "[__rhs] != nil"
            });
        } else {
            if negated {
                body.write("!");
            }
            if defer_plain_lhs {
                generate_expr(codegen, lhs, &mut body)?;
            } else {
                body.write("__lhs");
            }
            body.write(".contains(__rhs)");
        }
        Ok(())
    })?;
    let body_text = body.finish();
    let (has_try, has_await) = super::collection::swift_expr_escaping_effects(&body_text);
    if has_try {
        writer.write("try ");
    }
    if has_await {
        writer.write("await ");
    }
    writer.write("{ ");
    if has_try || has_await {
        writer.write("() ");
        if has_await {
            writer.write("async ");
        }
        if has_try {
            writer.write("throws ");
        }
        writer.write("-> Bool in ");
    }
    writer.write(&body_text);
    writer.write(" }()");
    Ok(())
}

/// Emit a map key test `key ∈ map` as `(map[key] != nil)`; `∉` is the
/// parenthesised `(map[key] == nil)`.
fn generate_map_key_membership_expr(
    codegen: &SwiftCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    negated: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(");
    generate_expr(codegen, rhs, writer)?;
    writer.write("[");
    generate_expr(codegen, lhs, writer)?;
    writer.write(if negated { "] == nil)" } else { "] != nil)" });
    Ok(())
}

/// Emit a membership test `expr ∈ range` as `range.contains(expr)`.
fn generate_range_membership_expr(
    codegen: &SwiftCodegen<'_>,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(interval_ty) = rhs
        .ty
        .filter(|ty| super::control::is_intervallum_type(codegen, *ty))
    {
        if super::intrinsic::write_intervallum_contains(codegen, interval_ty, rhs, lhs, writer)? {
            return Ok(());
        }
        if let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            descending,
            ..
        } = &rhs.kind
        {
            let target_swift = super::control::intervallum_element_swift(codegen, interval_ty);
            let elem_ty = match codegen.ty(super::peel_transparent_type(codegen, interval_ty)) {
                Type::Range(elem, _) => Some(*elem),
                _ => None,
            };
            writer.write("(");
            super::control::write_typed_swift_range(
                codegen,
                start,
                end,
                step.as_deref(),
                *kind,
                *descending,
                target_swift.as_deref(),
                writer,
            )?;
            writer.write(").contains(");
            if let Some(elem_ty) = elem_ty {
                write_membership_probe_value(codegen, lhs, elem_ty, true, writer)?;
            } else {
                generate_expr(codegen, lhs, writer)?;
            }
            writer.write(")");
            return Ok(());
        }
        return Err(CodegenError::not_yet(
            "Swift stored range membership is unsupported for this bound type".to_owned(),
            Vec::new(),
        ));
    }
    // A literal range (`0..<18`, `0...18`) is an infix expression: as a
    // method receiver it needs parentheses (`(0..<18).contains(x)`). A range
    // held in a variable is a plain path and needs none.
    let literal_range = matches!(rhs.kind, HirExpressionKind::Range { .. });
    if literal_range {
        writer.write("(");
    }
    generate_expr(codegen, rhs, writer)?;
    if literal_range {
        writer.write(")");
    }
    writer.write(".contains(");
    generate_expr(codegen, lhs, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit a unary operator expression as Swift.
pub(super) fn generate_unary_expr(
    codegen: &SwiftCodegen<'_>,
    op: HirUnOp,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match op {
        HirUnOp::Neg if super::decimal::is_decimal(codegen, operand) => {
            // D11.7: negation is exact; the store rounds.
            writer.write("faberDecStore(faberDecNeg(");
            super::decimal::write_dec(codegen, operand, writer)?;
            writer.write("), \"\", \"\")");
        }
        HirUnOp::Neg => {
            // Swift forbids unary minus on unsigned fixed-width integers —
            // a modular word's negation wraps mod `2^W`, so emit the
            // wrapping two's-complement form `(0 &- x)`.
            if signed_modular_word_type(operand, codegen).is_some()
                && let HirExpressionKind::Literal(HirLiteral::Int(magnitude)) = &operand.kind
            {
                // A signed word's negated literal is one negative literal: the
                // positive `128` does not fit `Int8`.
                writer.write(&format!("(-{magnitude})"));
            } else if is_modular_word(operand, codegen) {
                writer.write("(0 &- ");
                generate_expr(codegen, operand, writer)?;
                writer.write(")");
            } else {
                writer.write("-");
                generate_expr(codegen, operand, writer)?;
            }
        }
        HirUnOp::Not => {
            writer.write("!");
            generate_expr(codegen, operand, writer)?;
        }
        HirUnOp::BitNot if super::inf::is_inf_expr(codegen, operand) => {
            // `Magnus` has no `~`; its complement is infinite two's complement.
            generate_expr(codegen, operand, writer)?;
            writer.write(".bitwiseNot()");
        }
        HirUnOp::BitNot => {
            writer.write("~");
            generate_expr(codegen, operand, writer)?;
        }
    }
    Ok(())
}

/// Ruling 22: a comparison between a decimal and a float compares exact
/// values. Returns whether the decimal is the left operand and its width.
fn decimal_float_comparison(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Option<(bool, NumericWidth)> {
    if !matches!(
        op,
        HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::ApproxEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::Lt
            | HirBinOp::Gt
            | HirBinOp::LtEq
            | HirBinOp::GtEq
    ) {
        return None;
    }
    match (
        decimal_expr_width(lhs, codegen),
        decimal_expr_width(rhs, codegen),
    ) {
        (Some(width), None) if is_fractus_expr(rhs, codegen) => Some((true, width)),
        (None, Some(width)) if is_fractus_expr(lhs, codegen) => Some((false, width)),
        _ => None,
    }
}

fn generate_decimal_float_comparison(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    decimal_on_lhs: bool,
    _width: NumericWidth,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (decimal, float) = if decimal_on_lhs {
        (lhs, rhs)
    } else {
        (rhs, lhs)
    };
    // `c` is the decimal's order against the float (-1/0/1, or 2 for NaN);
    // a decimal on the right mirrors the ordering operators.
    let test = match (op, decimal_on_lhs) {
        (HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq, _) => "c == 0",
        (HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq, _) => "c != 0",
        (HirBinOp::Lt, true) | (HirBinOp::Gt, false) => "c == -1",
        (HirBinOp::Gt, true) | (HirBinOp::Lt, false) => "c == 1",
        (HirBinOp::LtEq, true) | (HirBinOp::GtEq, false) => "c == -1 || c == 0",
        _ => "c == 1 || c == 0",
    };
    writer.write(&format!(
        "({{ (c: Int) -> Bool in {test} }})(faberDecFloatCmp("
    ));
    super::decimal::write_dec(codegen, decimal, writer)?;
    writer.write(", Double(");
    generate_expr(codegen, float, writer)?;
    writer.write(")))");
    Ok(())
}

fn generate_decimal_ordering(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("(faberDecCmp(");
    super::decimal::write_dec(codegen, lhs, writer)?;
    writer.write(", ");
    super::decimal::write_dec(codegen, rhs, writer)?;
    writer.write(") ");
    writer.write(match op {
        HirBinOp::Lt => "<",
        HirBinOp::Gt => ">",
        HirBinOp::LtEq => "<=",
        HirBinOp::GtEq => ">=",
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "==",
        _ => "!=",
    });
    writer.write(" 0)");
    Ok(())
}

/// The decimal width of a same-width arithmetic binop, if any (decimal-widths
/// D5).
fn decimal_binop_width(
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &SwiftCodegen<'_>,
) -> Option<NumericWidth> {
    radix_codegen_shared::decimal::decimal_binop_width(op, lhs, rhs, codegen.types)
}

fn decimal_expr_width(expr: &HirExpression, codegen: &SwiftCodegen<'_>) -> Option<NumericWidth> {
    radix_codegen_shared::decimal::decimal_expr_width(expr, codegen.types)
}

/// Emit decimal arithmetic (D11.7): the operation evaluates exactly through the
/// `faberDec*` helpers and, read without an explicit store node, rounds
/// half-even to scale 8 where it is consumed as a stored carrier. Consumers
/// that keep the exact value (display, comparison, conversion sources,
/// operands of further arithmetic) call `decimal::write_dec` instead.
fn generate_decimal_binary_expr(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("faberDecStore(");
    super::decimal::write_dec_binary(codegen, op, lhs, rhs, writer)?;
    writer.write(", \"\", \"\")");
    Ok(())
}

#[cfg(test)]
#[path = "ops_test.rs"]
mod tests;
