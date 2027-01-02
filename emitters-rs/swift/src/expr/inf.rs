//! Swift admission and lowering facts for unbounded integers.
//!
//! TARGET: `inf` is carried by `FaberRuntime.Magnus`; this gate is deliberately
//! narrower than the target's type mapping so an unimplemented HIR form fails closed.

use crate::SwiftCodegen;
use radix_codegen_shared::CodegenError;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    HirBinOp, HirExpression, HirExpressionKind, HirLiteral, HirModule, HirStatement,
    HirStatementKind, HirUnOp,
};
use radix_intrinsics::IntrinsicId;
use radix_types::{Primitive, Type, TypeId};

/// Whether a type is the unbounded integer, peeling aliases and access wrappers.
pub(crate) fn is_inf_type(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::Inf)
            | Type::ModularWord(radix_types::NumericWidth::Inf)
            | Type::SaturatingWord(radix_types::NumericWidth::Inf) => return true,
            _ => return false,
        }
    }
}

/// Whether an expression is typed as `inf`.
pub(crate) fn is_inf_expr(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| is_inf_type(codegen, ty))
}

/// Whether a type is or transitively contains `inf`.
pub(crate) fn mentions_inf(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    fn visit(codegen: &SwiftCodegen<'_>, ty: TypeId, seen: &mut Vec<TypeId>) -> bool {
        if seen.contains(&ty) {
            return false;
        }
        seen.push(ty);
        match codegen.types.get(ty) {
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::Inf)
            | Type::ModularWord(radix_types::NumericWidth::Inf)
            | Type::SaturatingWord(radix_types::NumericWidth::Inf) => true,
            Type::Alias(_, inner)
            | Type::Ref(_, inner)
            | Type::Option(inner)
            | Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
            | Type::Set(inner)
            | Type::Promise(inner)
            | Type::Cursor(inner)
            | Type::Tensor(inner, _)
            | Type::Vector(inner, _)
            | Type::Matrix(inner, _)
            | Type::Sparse(inner, _)
            | Type::Atomic(inner)
            | Type::Range(inner, _) => visit(codegen, *inner, seen),
            Type::PromiseFailable(ok, err) | Type::AsyncCursor(ok, err) => {
                visit(codegen, *ok, seen) || visit(codegen, *err, seen)
            }
            Type::Union(parts) | Type::Intersection(parts) => {
                parts.iter().any(|part| visit(codegen, *part, seen))
            }
            Type::Applied(base, args) => {
                visit(codegen, *base, seen)
                    || args.iter().any(|arg| match arg {
                        radix_types::AppliedArg::Type(arg) => visit(codegen, *arg, seen),
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => {
                            false
                        }
                    })
            }
            Type::Func(sig) => {
                visit(codegen, sig.ret, seen)
                    || sig.err.is_some_and(|err| visit(codegen, err, seen))
                    || sig
                        .params
                        .iter()
                        .any(|param| visit(codegen, param.ty, seen))
            }
            Type::Map(key, value) | Type::Ledger(key, value) => {
                visit(codegen, *key, seen) || visit(codegen, *value, seen)
            }
            Type::Record(fields) => fields.values().any(|field| visit(codegen, *field, seen)),
            Type::Tuple(parts) => parts.iter().any(|part| visit(codegen, *part, seen)),
            Type::Struct(def) => codegen.struct_instance_fields(*def).is_some_and(|fields| {
                fields
                    .iter()
                    .any(|(_, field_ty, _)| visit(codegen, *field_ty, seen))
            }),
            _ => false,
        }
    }
    visit(codegen, ty, &mut Vec::new())
}

/// Named refusal for an `inf` construct not admitted by this lowering.
pub(crate) fn unsupported(construct: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("{construct} is not supported on the swift target for `inf`"),
        vec![
            radix_diagnostics::DiagnosticArg::new("issue", "inf_target_unsupported"),
            radix_diagnostics::DiagnosticArg::new("type", "inf"),
            radix_diagnostics::DiagnosticArg::new("target", "swift"),
            radix_diagnostics::DiagnosticArg::new("construct", construct),
        ],
    )
}

fn inf_related(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| mentions_inf(codegen, ty))
        || match &expr.kind {
            HirExpressionKind::Binary(_, lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
                is_inf_expr(codegen, lhs) || is_inf_expr(codegen, rhs)
            }
            HirExpressionKind::Conversion { source, .. } => is_inf_expr(codegen, source),
            HirExpressionKind::ConversionAssign { target, source, .. } => {
                is_inf_expr(codegen, target) || is_inf_expr(codegen, source)
            }
            HirExpressionKind::Unary(_, operand) | HirExpressionKind::Widen { operand, .. } => {
                is_inf_expr(codegen, operand)
            }
            HirExpressionKind::Format { value, .. } => is_inf_expr(codegen, value),
            HirExpressionKind::Range {
                start, end, step, ..
            } => {
                is_inf_expr(codegen, start)
                    || is_inf_expr(codegen, end)
                    || step
                        .as_deref()
                        .is_some_and(|step| is_inf_expr(codegen, step))
            }
            HirExpressionKind::Ascribe { source, .. } => is_inf_expr(codegen, source),
            HirExpressionKind::Call(_, _, args, _)
            | HirExpressionKind::MethodCall(_, _, _, args, _) => {
                args.iter().any(|arg| is_inf_expr(codegen, &arg.expr))
            }
            HirExpressionKind::FormatCall(_, args) => {
                args.iter().any(|arg| is_inf_expr(codegen, arg))
            }
            _ => false,
        }
}

fn binary_allowed(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> bool {
    let involves_inf =
        is_inf_expr(codegen, expr) || is_inf_expr(codegen, lhs) || is_inf_expr(codegen, rhs);
    if !involves_inf {
        return true;
    }
    let integer_operands = integer_expr(codegen, lhs) && integer_expr(codegen, rhs);
    let comparison = matches!(
        op,
        HirBinOp::Lt
            | HirBinOp::LtEq
            | HirBinOp::Gt
            | HirBinOp::GtEq
            | HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::ApproxEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxNotEq
    );
    let fuzzy = matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq);
    if comparison || fuzzy {
        if integer_operands {
            return true;
        }
        return (is_inf_expr(codegen, lhs) && float_or_decimal(codegen, rhs))
            || (is_inf_expr(codegen, rhs) && float_or_decimal(codegen, lhs));
    }
    match op {
        HirBinOp::Add
        | HirBinOp::Sub
        | HirBinOp::Mul
        | HirBinOp::Div
        | HirBinOp::TrueDiv
        | HirBinOp::Mod
        | HirBinOp::Shl
        | HirBinOp::Shr
        | HirBinOp::BitAnd
        | HirBinOp::BitOr
        | HirBinOp::BitXor => integer_operands,
        _ => false,
    }
}

fn integer_expr(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    if is_inf_expr(codegen, expr) {
        return true;
    }
    if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::Int(_))) {
        return true;
    }
    expr.ty.is_some_and(|ty| {
        let mut ty = ty;
        loop {
            match codegen.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Primitive(Primitive::Int) => return true,
                Type::SizedNumeric(Primitive::Int, width)
                | Type::ModularWord(width)
                | Type::SaturatingWord(width) => {
                    return !width.is_decimal() && width.integer_range().is_some();
                }
                _ => return false,
            }
        }
    })
}

/// Whether an operand is a scalar float or a decimal width. `inf` is compared
/// with one exactly, never joined down to the other family's carrier.
fn float_or_decimal(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    super::exact::is_float_operand(codegen, expr) || super::decimal::is_decimal(codegen, expr)
}

pub(super) fn signed_integer(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    let Some(ty) = expr.ty else {
        return true;
    };
    signed_integer_ty(codegen, ty)
}

/// Whether an integer type is signed, peeling aliases and access wrappers;
/// a non-integer type defaults to the signed carrier.
pub(super) fn signed_integer_ty(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    let mut ty = ty;
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::SizedNumeric(Primitive::Int, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width) => {
                return width.integer_range().is_none_or(|(lo, _)| lo < 0);
            }
            _ => return true,
        }
    }
}

fn write_operand(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<(), CodegenError> {
    if is_inf_expr(codegen, expr) {
        super::generate_expr(codegen, expr, writer)?;
    } else if let HirExpressionKind::Literal(HirLiteral::Int(value)) = &expr.kind {
        if let Ok(value) = i64::try_from(*value) {
            writer.write(&format!("Magnus(Int64({value}))"));
        } else {
            writer.write(&format!("Magnus(UInt64({value}))"));
        }
    } else {
        writer.write(if signed_integer(codegen, expr) {
            "Magnus(Int64("
        } else {
            "Magnus(UInt64("
        });
        super::generate_expr(codegen, expr, writer)?;
        writer.write("))");
    }
    Ok(())
}

/// Write an operand in the `Magnus` carrier at a call site.
pub(super) fn write_inf_operand(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<(), CodegenError> {
    write_operand(codegen, expr, writer)
}

pub(crate) fn write_inf_destination(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<(), CodegenError> {
    // A range entry is not a bounded integer store. Preserve an exact
    // intermediate before transferring its signed 128-bit words to Magnus.
    if super::exact::is_magnus_exact_operand(codegen, expr) {
        return super::exact::generate_magnus_exact_operand(codegen, expr, writer);
    }
    if super::exact::is_exact_node(codegen, expr) {
        writer.write("({ (value: Int128) in Magnus(signedHigh: Int64(truncatingIfNeeded: value >> 64), low: UInt64(truncatingIfNeeded: value)) })(");
        super::exact::generate_exact_operand(codegen, expr, writer)?;
        writer.write(")");
        Ok(())
    } else {
        write_operand(codegen, expr, writer)
    }
}

/// Emit `+ - *` and integer ordering/equality on the Magnus carrier.
pub(super) fn try_generate_binary(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<bool, CodegenError> {
    let involves_inf =
        is_inf_expr(codegen, expr) || is_inf_expr(codegen, lhs) || is_inf_expr(codegen, rhs);
    if !involves_inf {
        return Ok(false);
    }
    let integer_operands = integer_expr(codegen, lhs) && integer_expr(codegen, rhs);
    let comparison = matches!(
        op,
        HirBinOp::Lt
            | HirBinOp::LtEq
            | HirBinOp::Gt
            | HirBinOp::GtEq
            | HirBinOp::Eq
            | HirBinOp::StrictEq
            | HirBinOp::ApproxEq
            | HirBinOp::NotEq
            | HirBinOp::StrictNotEq
            | HirBinOp::ApproxNotEq
    );
    if comparison && !integer_operands {
        return try_compare_against_float(codegen, op, lhs, rhs, writer);
    }
    if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
        if integer_operands {
            if op == HirBinOp::FuzzyNotEq {
                writer.write("!");
            }
            writer.write("faberMApprox(");
            write_operand(codegen, lhs, writer)?;
            writer.write(", ");
            write_operand(codegen, rhs, writer)?;
            writer.write(")");
            return Ok(true);
        }
        if !((is_inf_expr(codegen, lhs) && float_or_decimal(codegen, rhs))
            || (is_inf_expr(codegen, rhs) && float_or_decimal(codegen, lhs)))
        {
            return Err(unsupported("≈ comparison"));
        }
        return generate_fuzzy_against_float(codegen, op, lhs, rhs, writer);
    }
    match op {
        HirBinOp::Add | HirBinOp::Sub if integer_operands => {
            writer.write("(");
            write_operand(codegen, lhs, writer)?;
            writer.write(if op == HirBinOp::Add { " + " } else { " - " });
            write_operand(codegen, rhs, writer)?;
            writer.write(")");
            Ok(true)
        }
        // `÷` on integer operands is true division in `Double`, trapping a
        // zero divisor in the division class.
        HirBinOp::TrueDiv if integer_operands => {
            writer.write("faberMTrueDiv(");
            write_operand(codegen, lhs, writer)?;
            writer.write(", ");
            write_operand(codegen, rhs, writer)?;
            writer.write(")");
            Ok(true)
        }
        HirBinOp::Mul | HirBinOp::Div | HirBinOp::Mod | HirBinOp::Shl | HirBinOp::Shr
            if integer_operands =>
        {
            writer.write(match op {
                HirBinOp::Mul => "faberMMul(",
                HirBinOp::Div => "faberMDiv(",
                HirBinOp::Mod => "faberMRem(",
                HirBinOp::Shl => "faberMShl(",
                _ => "faberMShr(",
            });
            write_operand(codegen, lhs, writer)?;
            writer.write(", ");
            write_operand(codegen, rhs, writer)?;
            writer.write(")");
            Ok(true)
        }
        HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor if integer_operands => {
            writer.write("(");
            write_operand(codegen, lhs, writer)?;
            writer.write(match op {
                HirBinOp::BitAnd => ".bitwiseAnd(",
                HirBinOp::BitOr => ".bitwiseOr(",
                _ => ".bitwiseXor(",
            });
            write_operand(codegen, rhs, writer)?;
            writer.write("))");
            Ok(true)
        }
        HirBinOp::Lt | HirBinOp::LtEq | HirBinOp::Gt | HirBinOp::GtEq if integer_operands => {
            writer.write("(");
            write_operand(codegen, lhs, writer)?;
            writer.write(match op {
                HirBinOp::Lt => " < ",
                HirBinOp::LtEq => " <= ",
                HirBinOp::Gt => " > ",
                _ => " >= ",
            });
            write_operand(codegen, rhs, writer)?;
            writer.write(")");
            Ok(true)
        }
        HirBinOp::Eq
        | HirBinOp::StrictEq
        | HirBinOp::ApproxEq
        | HirBinOp::NotEq
        | HirBinOp::StrictNotEq
        | HirBinOp::ApproxNotEq
            if integer_operands =>
        {
            writer.write("(");
            write_operand(codegen, lhs, writer)?;
            writer.write(
                if matches!(op, HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq) {
                    " == "
                } else {
                    " != "
                },
            );
            write_operand(codegen, rhs, writer)?;
            writer.write(")");
            Ok(true)
        }
        _ => Err(unsupported(match op {
            HirBinOp::TrueDiv | HirBinOp::Div => "/",
            HirBinOp::Mod => "%",
            HirBinOp::Shl | HirBinOp::Shr => "shift",
            HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => "bitwise operation",
            HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq => "≈ comparison",
            _ => "binary operation",
        })),
    }
}

/// Emit one operand joined at `Double` for a comparison against `inf`.
fn write_double_operand(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<(), CodegenError> {
    if is_inf_expr(codegen, expr) {
        writer.write("(");
        super::generate_expr(codegen, expr, writer)?;
        writer.write(").toDouble()");
    } else if super::decimal::is_decimal(codegen, expr) {
        writer.write("faberDecF64(");
        super::decimal::write_dec(codegen, expr, writer)?;
        writer.write(")");
    } else {
        writer.write("Double(");
        super::generate_expr(codegen, expr, writer)?;
        writer.write(")");
    }
    Ok(())
}

/// Compare `inf` against a float or decimal exactly: `faberMCmpF` compares the
/// integer with the float's own integer part, so `2^64 + 1 ≻ 2^64` holds.
fn try_compare_against_float(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<bool, CodegenError> {
    let int_left = !float_or_decimal(codegen, lhs);
    let (int, float) = if int_left { (lhs, rhs) } else { (rhs, lhs) };
    if !integer_expr(codegen, int) || !float_or_decimal(codegen, float) {
        return Err(unsupported("binary operation"));
    }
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
    if super::decimal::is_decimal(codegen, float) {
        // A decimal is an exact scaled carrier; compare the integer with that
        // rational, never with its `Double` rounding. Bind the decimal once so
        // an effectful expression is not evaluated for both fields.
        let comparison = match effective {
            HirBinOp::Lt => " < 0",
            HirBinOp::Gt => " > 0",
            HirBinOp::LtEq => " <= 0",
            HirBinOp::GtEq => " >= 0",
            HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => " != 0",
            HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => " == 0",
            _ => return Err(unsupported("binary operation")),
        };
        writer.write("({ let _fabdec = ");
        super::decimal::write_dec(codegen, float, writer)?;
        writer.write("; return faberMCmpDec(");
        write_operand(codegen, int, writer)?;
        writer.write(", _fabdec.c, _fabdec.s)");
        writer.write(comparison);
        writer.write(" })()");
        return Ok(true);
    }
    let (negate, name) = match effective {
        HirBinOp::Lt => (false, "faberMLtF"),
        HirBinOp::Gt => (false, "faberMGtF"),
        HirBinOp::LtEq => (false, "faberMLeF"),
        HirBinOp::GtEq => (false, "faberMGeF"),
        HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => (true, "faberMEqF"),
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => (false, "faberMEqF"),
        _ => return Err(unsupported("binary operation")),
    };
    if negate {
        writer.write("!");
    }
    writer.write(name);
    writer.write("(");
    write_operand(codegen, int, writer)?;
    writer.write(", ");
    write_double_operand(codegen, float, writer)?;
    writer.write(")");
    Ok(true)
}

/// `≈` against a float joins both sides at `Double` and applies the float
/// tolerance formula, matching the runner's `fuzzy_operand` for an `inf` side.
fn generate_fuzzy_against_float(
    codegen: &SwiftCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<bool, CodegenError> {
    if op == HirBinOp::FuzzyNotEq {
        writer.write("!(");
    } else {
        writer.write("(");
    }
    writer.write("{ (x: Double, y: Double) -> Bool in abs(x - y) <= 1e-9 * max(abs(x), abs(y)) }(");
    write_double_operand(codegen, lhs, writer)?;
    writer.write(", ");
    write_double_operand(codegen, rhs, writer)?;
    writer.write("))");
    Ok(true)
}

pub(super) fn inf_method_allowed(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
    args: &[radix_hir::HirCallArg],
) -> bool {
    let name = IntrinsicId::from_canonical_key(codegen.resolve_symbol(method));
    if is_inf_expr(codegen, receiver) {
        return match name {
            Some(IntrinsicId::Maximum) | Some(IntrinsicId::Minimum) => {
                args.len() == 1 && integer_expr(codegen, &args[0].expr)
            }
            Some(IntrinsicId::Abs) | Some(IntrinsicId::Sign) => args.is_empty(),
            _ => false,
        };
    }
    if let Some(Type::Map(key, value)) = receiver.ty.map(|ty| codegen.ty(ty)) {
        return is_inf_type(codegen, *key)
            && match name {
                Some(IntrinsicId::Put) => {
                    args.len() == 2
                        && integer_expr(codegen, &args[0].expr)
                        && !mentions_inf(codegen, *value)
                        && !is_inf_expr(codegen, &args[1].expr)
                }
                Some(IntrinsicId::Has) | Some(IntrinsicId::Delete) => {
                    args.len() == 1 && integer_expr(codegen, &args[0].expr)
                }
                _ => false,
            };
    }
    receiver.ty.is_some_and(|ty| match codegen.ty(ty) {
        Type::Set(element) => is_inf_type(codegen, *element),
        _ => false,
    }) && matches!(name, Some(IntrinsicId::Add) | Some(IntrinsicId::Has))
        && args.len() == 1
        && integer_expr(codegen, &args[0].expr)
}

/// Whether a collection's `.summa()` is the admitted list-of-inf reduction.
pub(super) fn is_list_sum(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
        return false;
    };
    if IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method)) != Some(IntrinsicId::Sum)
        || !args.is_empty()
        || !is_inf_expr(codegen, expr)
    {
        return false;
    }
    let Some(mut ty) = receiver.ty else {
        return false;
    };
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => return is_inf_type(codegen, *element),
            _ => return false,
        }
    }
}

pub(super) fn generate_list_sum(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::MethodCall(receiver, ..) = &expr.kind else {
        return Err(unsupported("list sum"));
    };
    writer.write("(");
    super::generate_expr(codegen, receiver, writer)?;
    writer.write(").reduce(Magnus()) { $0 + $1 }");
    Ok(())
}

/// Whether `receiver.power(n)` (or direct superscript `x²` / `x⁻¹`) is the exact power on an `inf` receiver.
pub(super) fn is_inf_potentia(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    method: radix_lexer::Symbol,
    args: &[radix_hir::HirCallArg],
) -> bool {
    let raw = codegen.resolve_symbol(method);
    let canonical = if raw == "__faber_glyph_power:direct" {
        "power"
    } else {
        raw
    };
    IntrinsicId::from_canonical_key(canonical) == Some(IntrinsicId::Power)
        && args.len() == 1
        && is_inf_expr(codegen, receiver)
        && integer_expr(codegen, &args[0].expr)
}

/// `place ↑` / `place ↓` on `inf`: the place plus or minus one in the carrier.
pub(crate) fn generate_inc_dec(
    codegen: &SwiftCodegen<'_>,
    target: &HirExpression,
    increment: bool,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<(), CodegenError> {
    // An indexed place with an effectful index or receiver (`xs[idx()] ↑`)
    // binds those components once (the `_fabidx`/`_fabrecv` convention), so the
    // read and the store below share one evaluation.
    let mut bound_place = None;
    if let HirExpressionKind::Index(object, index) = &target.kind
        && !matches!(index.kind, HirExpressionKind::Range { .. })
        && (super::is_effectful(index) || super::is_effectful(object))
    {
        writer.write("do { ");
        let mut receiver = radix_codegen_shared::CodeWriter::new();
        if super::is_effectful(object) {
            writer.write(&format!(
                "let {} = ",
                super::collection::NIL_SAFE_RECEIVER_TEMP
            ));
            super::generate_expr(codegen, object, writer)?;
            writer.write("; ");
            receiver.write(super::collection::NIL_SAFE_RECEIVER_TEMP);
        } else {
            super::generate_expr(codegen, object, &mut receiver)?;
        }
        let mut subscript = radix_codegen_shared::CodeWriter::new();
        if super::is_effectful(index) {
            writer.write(&format!(
                "let {} = ",
                super::collection::NIL_SAFE_INDEX_TEMP
            ));
            super::exact::generate_index_operand(codegen, object, index, writer)?;
            writer.write("; ");
            subscript.write(super::collection::NIL_SAFE_INDEX_TEMP);
        } else {
            super::exact::generate_index_operand(codegen, object, index, &mut subscript)?;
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
    if let Some(place) = &bound_place {
        writer.write(place);
    } else {
        super::generate_place_expr(codegen, target, writer)?;
    }
    writer.write(if increment {
        " + Magnus(1 as Int64)"
    } else {
        " - Magnus(1 as Int64)"
    });
    if bound_place.is_some() {
        writer.write(" }");
    }
    Ok(())
}

fn aggregate_type_mentions_inf(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Set(_)
            | Type::Map(..)
            | Type::Struct(_)
            | Type::Record(_) => return mentions_inf(codegen, ty),
            _ => return false,
        }
    }
}

fn bounded_integer_type(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Int) => return true,
            Type::SizedNumeric(Primitive::Int, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width) => {
                return !width.is_decimal() && width.integer_range().is_some();
            }
            _ => return false,
        }
    }
}

fn widen_allowed(
    codegen: &SwiftCodegen<'_>,
    operand: &HirExpression,
    from: TypeId,
    to: TypeId,
) -> bool {
    is_inf_type(codegen, to)
        && !is_inf_type(codegen, from)
        && integer_expr(codegen, operand)
        && bounded_integer_type(codegen, from)
}

fn call_allowed(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    callee: &HirExpression,
    args: &[radix_hir::HirCallArg],
) -> bool {
    let has_inf_result = expr.ty.is_some_and(|ty| mentions_inf(codegen, ty));
    let has_inf_argument = args
        .iter()
        .any(|arg| arg.expr.ty.is_some_and(|ty| mentions_inf(codegen, ty)));
    if has_inf_result && !has_inf_argument && args.is_empty() {
        return true;
    }
    let param_types = match &callee.kind {
        HirExpressionKind::Path(def_id) => codegen.callable_param_tys(*def_id).map(<[_]>::to_vec),
        _ => callee.ty.and_then(|ty| match codegen.types.get(ty) {
            Type::Func(signature) => Some(signature.params.iter().map(|param| param.ty).collect()),
            _ => None,
        }),
    };
    let Some(param_types) = param_types else {
        return false;
    };
    param_types.len() == args.len()
        && args.iter().zip(&param_types).all(|(arg, param_ty)| {
            let arg_mentions_inf = arg.expr.ty.is_some_and(|ty| mentions_inf(codegen, ty));
            if is_inf_type(codegen, *param_ty) {
                integer_expr(codegen, &arg.expr)
            } else if mentions_inf(codegen, *param_ty) {
                arg_mentions_inf
            } else {
                !arg_mentions_inf && !is_inf_expr(codegen, &arg.expr)
            }
        })
}

fn index_allowed(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    object: &HirExpression,
    index: &HirExpression,
) -> bool {
    let Some(mut object_ty) = object.ty else {
        return false;
    };
    loop {
        match codegen.types.get(object_ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => object_ty = *inner,
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => {
                return is_inf_expr(codegen, expr) && is_inf_type(codegen, *element);
            }
            Type::Map(key, value) => {
                return (is_inf_expr(codegen, index) && is_inf_type(codegen, *key))
                    || (is_inf_expr(codegen, expr) && is_inf_type(codegen, *value));
            }
            _ => return false,
        }
    }
}

/// The rounding rule named by a `via floor|ceil|half_even|trunc`, with the
/// decimal helper suffix and the Swift float rounding spelling.
fn rounding_rule(
    codegen: &SwiftCodegen<'_>,
    params: &[radix_lexer::Symbol],
) -> (&'static str, &'static str) {
    for param in params {
        match codegen.resolve_symbol(*param) {
            "floor" => return ("floor", "Floor"),
            "ceil" => return ("ceil", "Ceil"),
            "trunc" => return ("trunc", "Trunc"),
            "half_even" => return ("half_even", ""),
            _ => {}
        }
    }
    ("trunc", "Trunc")
}

fn decimal_rounding_suffix(
    codegen: &SwiftCodegen<'_>,
    params: &[radix_lexer::Symbol],
) -> &'static str {
    for param in params {
        match codegen.resolve_symbol(*param) {
            "floor" => return "Floor",
            "ceil" => return "Ceil",
            "trunc" => return "Trunc",
            "half_even" => return "",
            _ => {}
        }
    }
    ""
}

fn radix_hint(codegen: &SwiftCodegen<'_>, params: &[radix_lexer::Symbol]) -> u32 {
    for param in params {
        match codegen.resolve_symbol(*param) {
            "hex" => return 16,
            "bin" => return 2,
            "oct" => return 8,
            "dec" => return 10,
            _ => {}
        }
    }
    10
}

fn endian_hint(
    codegen: &SwiftCodegen<'_>,
    params: &[radix_lexer::Symbol],
) -> Option<radix_codegen_shared::hints::EndianHint> {
    radix_codegen_shared::hints::endian_hint(params, |param| {
        radix_codegen_shared::hints::classify(codegen.resolve_symbol(*param))
    })
}

fn byte_element(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    let peeled = codegen.types.peel_access_marker(ty).1;
    matches!(
        codegen.types.get(peeled),
        Type::Bits(radix_types::BitsWidth::B8)
            | Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::U8)
    )
}

fn float_source(codegen: &SwiftCodegen<'_>, source: &HirExpression) -> bool {
    source.ty.is_some_and(|ty| {
        matches!(
            codegen.ty(ty),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(
                    Primitive::Float,
                    radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64
                )
        )
    })
}

fn decimal_source(codegen: &SwiftCodegen<'_>, source: &HirExpression) -> bool {
    source.ty.is_some_and(|ty| {
        matches!(
            codegen.ty(ty),
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal()
        )
    })
}

fn bytes_source(codegen: &SwiftCodegen<'_>, source: &HirExpression) -> bool {
    source.ty.is_some_and(|ty| {
        if matches!(codegen.ty(ty), Type::Primitive(Primitive::Bytes)) {
            return true;
        }
        let mut ty = ty;
        loop {
            match codegen.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Array(element)
                | Type::BoundedArray { element, .. }
                | Type::RangedArray { element, .. } => return byte_element(codegen, *element),
                _ => return false,
            }
        }
    })
}

fn text_source(codegen: &SwiftCodegen<'_>, source: &HirExpression) -> bool {
    source.ty.is_some_and(|ty| {
        matches!(
            codegen.ty(ty),
            Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
        )
    })
}

/// Whether an inf conversion pair has a lowering here. Called by the admission
/// walk before emission so an unimplemented pair still fails closed by name.
pub(crate) fn conversio_allowed(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    params: &[radix_lexer::Symbol],
) -> bool {
    if is_inf_type(codegen, target) {
        if is_inf_expr(codegen, source) || integer_expr(codegen, source) {
            return true;
        }
        if float_source(codegen, source) || decimal_source(codegen, source) {
            return true;
        }
        if text_source(codegen, source)
            || source
                .ty
                .is_some_and(|ty| matches!(codegen.ty(ty), Type::Primitive(Primitive::Bool)))
        {
            return true;
        }
        if bytes_source(codegen, source) {
            return endian_hint(codegen, params).is_some();
        }
        // A `valor` source is unboxed by the ordinary conversion route.
        return source
            .ty
            .is_some_and(|ty| matches!(codegen.ty(ty), Type::Primitive(Primitive::Value)));
    }
    if is_inf_expr(codegen, source) {
        if super::exact::inf_target_applies(codegen, target) {
            return true;
        }
        match codegen.ty(target) {
            Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::Inf)
            | Type::ModularWord(radix_types::NumericWidth::Inf)
            | Type::SaturatingWord(radix_types::NumericWidth::Inf) => return true,
            Type::Primitive(
                Primitive::String | Primitive::Ascii | Primitive::Value | Primitive::Bool,
            )
            | Type::BoundedString { .. } => return true,
            Type::BoundedAscii { .. } => return true,
            Type::Primitive(Primitive::Bytes) => return endian_hint(codegen, params).is_some(),
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. } => {
                return byte_element(codegen, *element) && endian_hint(codegen, params).is_some();
            }
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(
                Primitive::Float,
                radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64,
            ) => return true,
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => return true,
            Type::ModularWord(_) | Type::SaturatingWord(_) => return true,
            _ => return false,
        }
    }
    false
}

/// Emit an `inf` conversion pair this module lowers. Returns `false` for every
/// other pair, which then reaches the ordinary route or the admission gate.
pub(super) fn try_generate_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<bool, CodegenError> {
    let mut target = target;
    while let Type::Alias(_, inner) = codegen.ty(target) {
        target = *inner;
    }
    if is_inf_expr(codegen, source) && is_inf_type(codegen, target) {
        super::generate_expr(codegen, source, writer)?;
        return Ok(true);
    }
    if is_inf_expr(codegen, source) {
        return generate_from_inf(codegen, source, target, params, recovery, writer);
    }
    if is_inf_type(codegen, target) {
        return generate_into_inf(codegen, source, params, recovery, writer);
    }
    Ok(false)
}

fn generate_from_inf(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<bool, CodegenError> {
    match codegen.ty(target) {
        Type::Primitive(Primitive::String) => {
            writer.write("(");
            super::generate_expr(codegen, source, writer)?;
            writer.write(&format!(
                ").toString(base: {})",
                radix_hint(codegen, params)
            ));
        }
        Type::BoundedString { capacity } => {
            let radix_types::IndexExpr::Literal(capacity) = codegen.types.get_index(*capacity)
            else {
                return Err(CodegenError::not_yet(
                    "a bounded text conversion with a symbolic capacity is not supported in the Swift backend".to_owned(),
                    vec![radix_diagnostics::DiagnosticArg::new("issue", "swift_bounded_textus_symbolic_capacity_unsupported")],
                ));
            };
            writer.write("({ let _fabmText = (");
            super::generate_expr(codegen, source, writer)?;
            writer.write(&format!(
                ").toString(base: {}); if _fabmText.unicodeScalars.count > {capacity} {{ ",
                radix_hint(codegen, params)
            ));
            if let Some(rec) = recovery {
                writer.write("return ");
                super::generate_expr_for_dest(codegen, rec, Some(target), writer)?;
            } else {
                codegen.uses_trap_helpers.set(true);
                writer.write(&format!(
                    // The runner's shared bounded-text conversion failure (class 65).
                    "faberFail(\"text to bounded text conversion failed\", 65)"
                ));
            }
            writer.write(" }; return FaberBoundedString(_fabmText) })()");
        }
        Type::Primitive(Primitive::Ascii) => {
            writer.write("Array((");
            super::generate_expr(codegen, source, writer)?;
            writer.write(&format!(
                ").toString(base: {}).utf8)",
                radix_hint(codegen, params)
            ));
        }
        Type::BoundedAscii { capacity } => {
            let radix_types::IndexExpr::Literal(width) = codegen.types.get_index(*capacity) else {
                return Err(unsupported("an ascii pack with a non-literal capacity"));
            };
            let base = radix_hint(codegen, params);
            writer.write("({ let _fabm = ");
            super::generate_expr(codegen, source, writer)?;
            writer.write("; if _fabm.isNegative { ");
            write_conversio_failure(
                codegen,
                recovery,
                "ascii packing cannot use a negative source",
                writer,
            )?;
            writer.write(&format!(
                " }}; guard let _fabp = faberMPack(_fabm, {base}, {width}) else {{ "
            ));
            write_conversio_failure(
                codegen,
                recovery,
                "ascii packing exceeds the available width",
                writer,
            )?;
            writer.write(" }; return Array(_fabp.utf8) })()");
        }
        Type::Primitive(Primitive::Bytes) => {
            let Some(endian) = endian_hint(codegen, params) else {
                return Err(unsupported("a list<b8> conversion without a Be or Le hint"));
            };
            writer.write("Data(faberMToBytes(");
            super::generate_expr(codegen, source, writer)?;
            writer.write(&format!(
                ", {}))",
                matches!(endian, radix_codegen_shared::hints::EndianHint::Be)
            ));
        }
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
            if byte_element(codegen, *element) =>
        {
            let Some(endian) = endian_hint(codegen, params) else {
                return Err(unsupported("a list<b8> conversion without a Be or Le hint"));
            };
            writer.write("faberMToBytes(");
            super::generate_expr(codegen, source, writer)?;
            writer.write(&format!(
                ", {})",
                matches!(endian, radix_codegen_shared::hints::EndianHint::Be)
            ));
        }
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F64) => {
            writer.write("(");
            super::generate_expr(codegen, source, writer)?;
            writer.write(").toDouble()");
        }
        Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32) => {
            writer.write("Float((");
            super::generate_expr(codegen, source, writer)?;
            writer.write(").toDouble())");
        }
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
            writer.write("(faberMToDec(");
            super::generate_expr(codegen, source, writer)?;
            writer.write(") ?? ");
            if let Some(rec) = recovery {
                super::generate_expr(codegen, rec, writer)?;
            } else {
                codegen.uses_trap_helpers.set(true);
                writer.write("faberFailOr(\"text to integer conversion out of range\", 65)");
            }
            writer.write(")");
        }
        Type::Primitive(Primitive::Bool) => {
            writer.write("!(");
            super::generate_expr(codegen, source, writer)?;
            writer.write(").isZero");
        }
        Type::ModularWord(_) => {
            let swift_ty = crate::types::type_to_swift(codegen, target)?;
            writer.write("faberMWrap(");
            super::generate_expr(codegen, source, writer)?;
            writer.write(&format!(", {swift_ty}.self)"));
        }
        Type::SaturatingWord(_) => {
            let swift_ty = crate::types::type_to_swift(codegen, target)?;
            writer.write("faberMClamp(");
            super::generate_expr(codegen, source, writer)?;
            writer.write(&format!(", {swift_ty}.self)"));
        }
        Type::Primitive(Primitive::Value) => return Ok(false),
        _ => return Ok(false),
    }
    Ok(true)
}

fn generate_into_inf(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<bool, CodegenError> {
    if float_source(codegen, source) {
        let (rule, _) = rounding_rule(codegen, params);
        // A `ConversioFault` channel (with no `⊥` recovery) throws the typed
        // out-of-range member from a guard-let IIFE instead of trapping
        // through `faberFailOr`; the `inf` target's fault name is `integer`,
        // as in the trap message below. Off that channel the trap is kept.
        if recovery.is_none()
            && codegen.can_throw()
            && let Some(fault_target) =
                super::conversio_fault::enclosing_conversio_fault_target(codegen)
        {
            writer.write("try ({ guard let _fabconv = faberMFromDouble(Double(");
            super::generate_expr(codegen, source, writer)?;
            writer.write(&format!("), \"{rule}\") else {{ "));
            super::conversio_fault::write_throw(
                writer,
                &fault_target,
                super::conversio_fault::FaultVariant::OutOfRange,
                "float",
                "integer",
            );
            writer.write(" }; return _fabconv })()");
            return Ok(true);
        }
        writer.write("(faberMFromDouble(Double(");
        super::generate_expr(codegen, source, writer)?;
        writer.write(&format!("), \"{rule}\") ?? "));
        if let Some(rec) = recovery {
            super::generate_expr(codegen, rec, writer)?;
        } else {
            codegen.uses_trap_helpers.set(true);
            writer.write("faberFailOr(\"float to integer conversion out of range\", 65)");
        }
        writer.write(")");
        return Ok(true);
    }
    if decimal_source(codegen, source) {
        let suffix = decimal_rounding_suffix(codegen, params);
        writer.write(&format!("Magnus(faberDecToInt{suffix}(FaberDec(c: Int128("));
        super::generate_expr(codegen, source, writer)?;
        writer.write("), s: 8)))");
        return Ok(true);
    }
    if text_source(codegen, source) {
        let base = radix_hint(codegen, params);
        let source_is_ascii = source.ty.is_some_and(|ty| {
            matches!(
                codegen.ty(ty),
                Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. }
            )
        });
        // `faberMParse` returns `nil` for a malformed token and for one over
        // its size ceiling alike, so a `ConversioFault` channel (with no `⊥`
        // recovery) throws `Failed` for every nil — the helper itself is not
        // refactored to tell the two apart. Off that channel the trap below
        // is kept.
        if recovery.is_none()
            && codegen.can_throw()
            && let Some(fault_target) =
                super::conversio_fault::enclosing_conversio_fault_target(codegen)
        {
            writer.write("try ({ guard let _fabconv = faberMParse(");
            if source_is_ascii {
                writer.write("String(decoding: ");
                super::generate_expr(codegen, source, writer)?;
                writer.write(", as: UTF8.self)");
            } else {
                super::generate_expr(codegen, source, writer)?;
            }
            writer.write(&format!(", {base}) else {{ "));
            super::conversio_fault::write_throw(
                writer,
                &fault_target,
                super::conversio_fault::FaultVariant::Failed,
                "text",
                "integer",
            );
            writer.write(" }; return _fabconv })()");
            return Ok(true);
        }
        writer.write("(faberMParse(");
        if source_is_ascii {
            writer.write("String(decoding: ");
            super::generate_expr(codegen, source, writer)?;
            writer.write(", as: UTF8.self)");
        } else {
            super::generate_expr(codegen, source, writer)?;
        }
        writer.write(&format!(", {base}) ?? "));
        if let Some(rec) = recovery {
            super::generate_expr(codegen, rec, writer)?;
        } else {
            codegen.uses_trap_helpers.set(true);
            writer.write("faberFailOr(\"text to integer conversion failed\", 65)");
        }
        writer.write(")");
        return Ok(true);
    }
    if bytes_source(codegen, source) {
        let Some(endian) = endian_hint(codegen, params) else {
            return Err(unsupported("a list<b8> conversion without a Be or Le hint"));
        };
        writer.write("faberMFromBytes(Array(");
        super::generate_expr(codegen, source, writer)?;
        writer.write(&format!(
            "), {})",
            matches!(endian, radix_codegen_shared::hints::EndianHint::Be)
        ));
        return Ok(true);
    }
    if source
        .ty
        .is_some_and(|ty| matches!(codegen.ty(ty), Type::Primitive(Primitive::Bool)))
    {
        writer.write("(");
        super::generate_expr(codegen, source, writer)?;
        writer.write(" ? Magnus.one() : Magnus.zero())");
        return Ok(true);
    }
    if integer_expr(codegen, source) {
        write_inf_operand(codegen, source, writer)?;
        return Ok(true);
    }
    // A `valor` source is unboxed by the ordinary conversion route.
    Ok(false)
}

fn write_conversio_failure(
    codegen: &SwiftCodegen<'_>,
    recovery: Option<&HirExpression>,
    message: &str,
    writer: &mut radix_codegen_shared::CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(rec) = recovery {
        writer.write("return ");
        super::generate_expr(codegen, rec, writer)
    } else {
        codegen.uses_trap_helpers.set(true);
        writer.write(&format!("faberFail({message:?}, 65)"));
        Ok(())
    }
}

/// Reject every encountered `inf` expression outside the currently implemented
/// explicit allow-list. Traversal uses the canonical HIR visitor so nested operands
/// and branches cannot bypass the top-level check.
pub(crate) fn reject_unlowered_inf(
    codegen: &SwiftCodegen<'_>,
    hir: &HirModule,
) -> Result<(), CodegenError> {
    struct Gate<'a, 'b> {
        codegen: &'a SwiftCodegen<'b>,
        error: Option<CodegenError>,
        /// `Intervallum` nodes walked by the loop or reduction lowering using
        /// `Magnus`. A range kept as a value stays refused.
        walked_ranges: Vec<radix_hir::HirId>,
    }
    impl HirVisitor for Gate<'_, '_> {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if let HirStatementKind::Expr(expr) = &stmt.kind
                && let HirExpressionKind::For { iter, .. } = &expr.kind
                && matches!(iter.kind, HirExpressionKind::Range { .. })
            {
                self.walked_ranges.push(iter.id);
            }
            if let HirStatementKind::Expr(expr) = &stmt.kind
                && let HirExpressionKind::For { iter, .. } = &expr.kind
                && matches!(iter.kind, HirExpressionKind::Range { .. })
            {
                self.walked_ranges.push(iter.id);
            }
            radix_hir::visit::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.error.is_some() {
                return;
            }
            // An `itera` header range is walked by the `inf` loop lowering.
            if let HirExpressionKind::For { iter, .. } = &expr.kind
                && matches!(iter.kind, HirExpressionKind::Range { .. })
            {
                self.walked_ranges.push(iter.id);
            }
            if let HirExpressionKind::ForLockstep { sources, .. } = &expr.kind {
                for source in sources {
                    if matches!(source.kind, HirExpressionKind::Range { .. }) {
                        self.walked_ranges.push(source.id);
                    }
                }
            }
            if let HirExpressionKind::Reduction {
                source, lockstep, ..
            } = &expr.kind
            {
                if matches!(source.kind, HirExpressionKind::Range { .. }) {
                    self.walked_ranges.push(source.id);
                }
                for joined in lockstep {
                    if matches!(joined.source.kind, HirExpressionKind::Range { .. }) {
                        self.walked_ranges.push(joined.source.id);
                    }
                }
            }
            let related = inf_related(self.codegen, expr)
                || matches!(&expr.kind, HirExpressionKind::Binary(_, lhs, rhs)
                    if is_inf_expr(self.codegen, lhs) || is_inf_expr(self.codegen, rhs));
            if related {
                let construct = match &expr.kind {
                    HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_))
                    | HirExpressionKind::Path(_)
                    | HirExpressionKind::Field(_, _) => None,
                    HirExpressionKind::Empty
                        if expr.ty.is_some_and(|ty| {
                            matches!(self.codegen.ty(ty), Type::Set(_) | Type::Map(_, _))
                        }) =>
                    {
                        None
                    }
                    HirExpressionKind::Binary(op, lhs, rhs)
                        if binary_allowed(self.codegen, expr, *op, lhs, rhs) =>
                    {
                        None
                    }
                    HirExpressionKind::Binary(op, _, _) => Some(match op {
                        HirBinOp::TrueDiv | HirBinOp::Div => "/",
                        HirBinOp::Mod => "%",
                        HirBinOp::Shl | HirBinOp::Shr => "shift",
                        HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => {
                            "bitwise operation"
                        }
                        HirBinOp::ApproxEq
                        | HirBinOp::ApproxNotEq
                        | HirBinOp::FuzzyEq
                        | HirBinOp::FuzzyNotEq => "≈ comparison",
                        _ => "binary operation",
                    }),
                    HirExpressionKind::Unary(HirUnOp::Neg | HirUnOp::BitNot, operand)
                        if is_inf_expr(self.codegen, operand) =>
                    {
                        None
                    }
                    HirExpressionKind::Unary(_, _) => Some("unary operation"),
                    HirExpressionKind::Widen { operand, from, to }
                        if widen_allowed(self.codegen, operand, *from, *to) =>
                    {
                        None
                    }
                    HirExpressionKind::Widen { .. } => Some("integer widening"),
                    HirExpressionKind::Assign(lhs, rhs)
                        if is_inf_expr(self.codegen, lhs) && integer_expr(self.codegen, rhs) =>
                    {
                        None
                    }
                    HirExpressionKind::Conversion {
                        source,
                        target: radix_hir::HirConversionTarget::Type(target),
                        params,
                        ..
                    } if conversio_allowed(self.codegen, source, *target, params) => None,
                    HirExpressionKind::ConversionAssign {
                        source,
                        target,
                        params,
                        ..
                    } if target
                        .ty
                        .is_some_and(|ty| conversio_allowed(self.codegen, source, ty, params)) =>
                    {
                        None
                    }
                    HirExpressionKind::Conversion { .. }
                    | HirExpressionKind::ConversionAssign { .. } => Some("conversion"),
                    HirExpressionKind::Format { .. } => None,
                    HirExpressionKind::FormatCall(..) => None,
                    HirExpressionKind::Reduction { source, .. }
                        if self.walked_ranges.contains(&source.id) =>
                    {
                        None
                    }
                    HirExpressionKind::Range { .. } if self.walked_ranges.contains(&expr.id) => {
                        None
                    }
                    HirExpressionKind::Range { .. } => Some("range"),
                    HirExpressionKind::Ascribe { source, target, .. }
                        if is_inf_type(self.codegen, *target)
                            && integer_expr(self.codegen, source) =>
                    {
                        None
                    }
                    HirExpressionKind::Ascribe { target, .. }
                        if aggregate_type_mentions_inf(self.codegen, *target) =>
                    {
                        None
                    }
                    HirExpressionKind::Ascribe { source, .. }
                        if is_inf_expr(self.codegen, source) =>
                    {
                        Some("narrowing store")
                    }
                    HirExpressionKind::Array(..)
                    | HirExpressionKind::Struct(..)
                    | HirExpressionKind::Marked { .. } => None,
                    HirExpressionKind::Call(callee, _, args, _)
                        if call_allowed(self.codegen, expr, callee, args) =>
                    {
                        None
                    }
                    HirExpressionKind::Call(..) => Some("function call"),
                    HirExpressionKind::Index(object, index)
                        if index_allowed(self.codegen, expr, object, index) =>
                    {
                        None
                    }
                    HirExpressionKind::Index(..) => Some("collection index"),
                    HirExpressionKind::Tuple(..) => Some("tuple construction"),
                    HirExpressionKind::MethodCall(_, _, _, _, _)
                        if is_list_sum(self.codegen, expr) =>
                    {
                        None
                    }
                    HirExpressionKind::MethodCall(receiver, method, _, args, _)
                        if is_inf_potentia(self.codegen, receiver, *method, args) =>
                    {
                        None
                    }
                    HirExpressionKind::MethodCall(receiver, method, _, args, _)
                        if inf_method_allowed(self.codegen, receiver, *method, args) =>
                    {
                        None
                    }
                    HirExpressionKind::MethodCall(_, _, _, _, _) => Some("method call"),
                    HirExpressionKind::If { .. }
                    | HirExpressionKind::Block(_)
                    | HirExpressionKind::Match { .. }
                    | HirExpressionKind::Sort { .. } => None,
                    _ => Some("expression"),
                };
                if let Some(name) = construct {
                    self.error = Some(unsupported(name));
                    return;
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut gate = Gate {
        codegen,
        error: None,
        walked_ranges: Vec::new(),
    };
    gate.visit_program(hir);
    gate.error.map_or(Ok(()), Err)
}
