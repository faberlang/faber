//! Unbounded integer (`inf`) emission for the Go backend (F9 rulings 32-46;
//! unit U6g).
//!
//! An `inf` is a `*big.Int` (`math/big`), treated as immutable: every
//! operation calls an `rt.Inf*` helper (the flat runtime package, spelled from
//! the canonical table) that builds a fresh value. An operator whose result
//! type is `inf` lifts each operand into `*big.Int` (an `inf` operand as it is,
//! a bounded integer through `InfI`/`InfU`) and never traps on size.
//! Comparisons against any integer, float or decimal are exact; a store into an
//! `inf` slot is total, and a store or `↦` out of one into a bounded slot is a
//! checked narrowing (`InfStoreI`/`InfStoreU`), a `wrapping` reduce or a
//! `saturating` clamp.

use super::convert::RangeExit;
use super::exact::{self, Policy};
#[allow(clippy::wildcard_imports)]
use super::*;
use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::hints::EndianHint;
use radix_codegen_shared::runtime_api::{
    DEC_CMP, DEC_INT, INF_ABS, INF_ADD, INF_AND, INF_APPROX, INF_CHECK_WIDTH, INF_CLAMP_I,
    INF_CLAMP_U, INF_CMP, INF_DIV, INF_EQ_F, INF_F32, INF_F64, INF_FITS_I, INF_FITS_U,
    INF_FROM_BYTES, INF_FROM_F, INF_FROM_VALOR, INF_GE_F, INF_GT_F, INF_I, INF_LE_F, INF_LIST_EQ,
    INF_LT_F, INF_MAX, INF_MIN, INF_MOD, INF_MUL, INF_NEG, INF_NOT, INF_OR, INF_PACK, INF_PARSE,
    INF_POW, INF_S, INF_SHL, INF_SHR, INF_SIGN, INF_SIGNUM, INF_STORE_I, INF_STORE_U, INF_STR,
    INF_SUB, INF_SUM, INF_TO_BYTES, INF_TO_DEC, INF_U, INF_WRAP, INF_XOR, INF_Z, ORDER_FLOAT_LESS,
    RuntimeItem,
};
use radix_hir::{HirBinOp, HirStoreSite, HirUnOp};
use radix_types::NumericWidth;

/// Whether `ty` is the unbounded integer.
pub(super) fn is_inf_type(codegen: &GoCodegen<'_>, ty: radix_types::TypeId) -> bool {
    matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::SizedNumeric(Primitive::Int, width) if width.is_unbounded()
    )
}

/// Whether `expr` uses the unbounded carrier, including proven wide products.
pub(crate) fn is_inf_expr(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.is_some_and(|ty| is_inf_type(codegen, ty))
        || super::reduction::wide_product_tree(codegen, expr)
}

/// Whether the Go value uses `*big.Int`, independently of its width policy.
pub(super) fn uses_big_int(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    expr.ty.and_then(|ty| big_int_width(codegen, ty)).is_some()
}

pub(super) fn big_int_width(
    codegen: &GoCodegen<'_>,
    ty: radix_types::TypeId,
) -> Option<NumericWidth> {
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::SizedNumeric(Primitive::Int, width)
            if width.is_unbounded() || width.is_wide_int() =>
        {
            Some(*width)
        }
        _ => None,
    }
}

pub(super) fn wide_width(codegen: &GoCodegen<'_>, ty: radix_types::TypeId) -> Option<NumericWidth> {
    big_int_width(codegen, ty).filter(|width| width.is_wide_int())
}

fn is_big_literal(expr: &HirExpression) -> bool {
    matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::BigInt(_)))
}

/// The named fail-closed error for an `inf` construct the Go backend has no
/// valid emission for (the inf-U6fc standard: a stable `inf_target_unsupported`
/// identity naming the construct, never an invalid or silently wrong program).
pub(crate) fn unsupported(construct: &str) -> CodegenError {
    CodegenError {
        message: format!(
            "{construct} is not supported on the go target for the unbounded integer `inf`"
        ),
        args: vec![
            radix_diagnostics::DiagnosticArg::new("issue", "inf_target_unsupported"),
            radix_diagnostics::DiagnosticArg::new("type", "inf"),
            radix_diagnostics::DiagnosticArg::new("target", "go"),
            radix_diagnostics::DiagnosticArg::new("construct", construct),
        ],
    }
}

/// A valid feature this crate has not implemented yet.
pub(crate) fn not_yet(construct: &str) -> CodegenError {
    CodegenError::not_yet(
        format!("{construct} is not supported on the go target for the unbounded integer `inf`"),
        vec![
            radix_diagnostics::DiagnosticArg::new("issue", "inf_target_unsupported"),
            radix_diagnostics::DiagnosticArg::new("type", "inf"),
            radix_diagnostics::DiagnosticArg::new("target", "go"),
            radix_diagnostics::DiagnosticArg::new("construct", construct),
        ],
    )
}

/// Whether `ty` is, or transitively contains, the unbounded integer (a list,
/// set, map, option or tuple of it, or a genus with an `inf` field).
pub(crate) fn mentions_inf(codegen: &GoCodegen<'_>, ty: radix_types::TypeId) -> bool {
    fn walk(
        codegen: &GoCodegen<'_>,
        ty: radix_types::TypeId,
        seen: &mut Vec<radix_types::TypeId>,
    ) -> bool {
        if seen.contains(&ty) {
            return false;
        }
        seen.push(ty);
        match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
            Type::SizedNumeric(Primitive::Int, width) => width.is_unbounded(),
            Type::Option(inner)
            | Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::Set(inner) => walk(codegen, *inner, seen),
            Type::Map(key, value) => walk(codegen, *key, seen) || walk(codegen, *value, seen),
            Type::Tuple(parts) => parts.iter().any(|part| walk(codegen, *part, seen)),
            Type::Struct(def) => codegen.struct_fields(*def).is_some_and(|fields| {
                fields.iter().any(|field| {
                    codegen
                        .struct_field_type(*def, *field)
                        .is_some_and(|field_ty| walk(codegen, field_ty, seen))
                })
            }),
            _ => false,
        }
    }
    walk(codegen, ty, &mut Vec::new())
}

/// `lhs < rhs` over Go values of type `ty`: an `inf` is a `*big.Int`, which
/// Go's `<` does not order, so it compares through `rt.InfCmp`.
pub(crate) fn less_than(
    codegen: &GoCodegen<'_>,
    ty: Option<radix_types::TypeId>,
    lhs: &str,
    rhs: &str,
) -> Result<String, CodegenError> {
    if ty.is_some_and(|ty| is_inf_type(codegen, ty)) {
        Ok(format!(
            "{}({lhs}, {rhs}) < 0",
            codegen.rt_helper(&INF_CMP)?
        ))
    } else if ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64)
        )
    }) {
        // The total order of floats (NaN last, `-0` before `+0`), as the
        // runner sorts: a plain `<` leaves NaN unordered.
        Ok(format!(
            "{}(float64({lhs}), float64({rhs}))",
            codegen.rt_helper(&ORDER_FLOAT_LESS)?
        ))
    } else if ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Primitive(Primitive::Bool)
        )
    }) {
        // Go has no ordering on bool; `falsum` sorts before `verum`.
        Ok(format!("(!{lhs} && {rhs})"))
    } else {
        Ok(format!("{lhs} < {rhs}"))
    }
}

/// The result type of a sort-key function expression.
pub(crate) fn key_result_type(
    codegen: &GoCodegen<'_>,
    key: &HirExpression,
) -> Option<radix_types::TypeId> {
    match normalize_receiver_type(codegen.types.get(key.ty?), codegen.types) {
        Type::Func(sig) => Some(sig.ret),
        _ => None,
    }
}

/// An operand that lifts into `*big.Int`: an `inf`, a bounded integer, or an
/// integer literal.
pub(super) fn is_liftable(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    uses_big_int(codegen, expr) || is_big_literal(expr) || exact::is_int_operand(codegen, expr)
}

fn write_int_literal(
    codegen: &GoCodegen<'_>,
    value: u64,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let lift = if i64::try_from(value).is_ok() {
        &INF_I
    } else {
        &INF_U
    };
    writer.write(&format!("{}({value})", codegen.rt_helper(lift)?));
    Ok(())
}

/// Emit `expr` as a `*big.Int`.
pub(crate) fn write_operand(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some((temp, kind)) = codegen.hoisted_snapshot(expr) {
        return match kind {
            crate::failable_hoist::SnapshotKind::WideInt => {
                writer.write(&temp);
                Ok(())
            }
            crate::failable_hoist::SnapshotKind::ExactInt => {
                writer.write(&format!(
                    "{}({}({temp}))",
                    codegen.rt_helper(&INF_S)?,
                    codegen.rt_helper(&radix_codegen_shared::runtime_api::EXACT_STR)?
                ));
                Ok(())
            }
            _ => write_inf_leaf(codegen, expr, writer),
        };
    }
    // A strict `+ - ×` tree over wrapping words, or a tree with an inferred
    // wide integer node, keeps its exact value past the 64-bit exact carrier
    // (ruling 17a's runner exception): it builds in the unbounded `inf`
    // arithmetic. Wide nodes still check their inferred width; the consumer
    // checks the destination width.
    if !uses_big_int(codegen, expr)
        && (exact::wide_origin_tree(codegen, expr)
            || super::reduction::wide_product_tree(codegen, expr))
    {
        return write_wide_tree(codegen, expr, writer);
    }
    write_inf_leaf(codegen, expr, writer)
}

/// One bounded-integer leaf lifted into `*big.Int`.
fn write_inf_leaf(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => {
            write_int_literal(codegen, *value, writer)?;
        }
        HirExpressionKind::Literal(HirLiteral::BigInt(text)) => {
            writer.write(&format!(
                "{}({:?})",
                codegen.rt_helper(&INF_S)?,
                text.as_ref()
            ));
        }
        _ if uses_big_int(codegen, expr) || is_inf_expr(codegen, expr) => {
            generate_narrowed_use_expr(codegen, expr, writer)?;
        }
        _ => {
            let signed = exact::int_shape(codegen, expr).is_none_or(exact::IntShape::signed);
            let (lift, cast) = if signed {
                (&INF_I, "int64(")
            } else {
                (&INF_U, "uint64(")
            };
            writer.write(&format!("{}({cast}", codegen.rt_helper(lift)?));
            generate_narrowed_use_expr(codegen, expr, writer)?;
            writer.write("))");
        }
    }
    Ok(())
}

/// A literal in an `inf` position: a big literal always, an integer literal
/// when the checker typed it `inf`. Returns whether it emitted.
pub(super) fn try_generate_literal(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Literal(HirLiteral::Int(_) | HirLiteral::BigInt(_)) = &expr.kind else {
        return Ok(false);
    };
    if is_big_literal(expr) || uses_big_int(codegen, expr) {
        write_operand(codegen, expr, writer)?;
        return Ok(true);
    }
    Ok(false)
}

fn binary_fn(op: HirBinOp) -> Option<&'static RuntimeItem> {
    Some(match op {
        HirBinOp::Add => &INF_ADD,
        HirBinOp::Sub => &INF_SUB,
        HirBinOp::Mul => &INF_MUL,
        HirBinOp::Div => &INF_DIV,
        HirBinOp::Mod => &INF_MOD,
        HirBinOp::Shl => &INF_SHL,
        HirBinOp::Shr => &INF_SHR,
        HirBinOp::BitAnd => &INF_AND,
        HirBinOp::BitOr => &INF_OR,
        HirBinOp::BitXor => &INF_XOR,
        _ => return None,
    })
}

/// Integer arithmetic in the big carrier, including a bounded result such as
/// the remainder of a wide numerator by a small divisor.
pub(super) fn try_generate_binary(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(item) = binary_fn(op) else {
        return Ok(false);
    };
    let big_result = uses_big_int(codegen, expr);
    if !(big_result || uses_big_int(codegen, lhs) || uses_big_int(codegen, rhs))
        || !(is_liftable(codegen, lhs) && is_liftable(codegen, rhs))
    {
        return Ok(false);
    }
    let value = |writer: &mut CodeWriter| {
        writer.write(&codegen.rt_helper(item)?);
        writer.write("(");
        write_operand(codegen, lhs, writer)?;
        writer.write(", ");
        write_operand(codegen, rhs, writer)?;
        writer.write(")");
        Ok(())
    };
    if big_result {
        write_arithmetic_result(codegen, expr, writer, value)?;
    } else if let Some(shape) =
        exact::int_shape(codegen, expr).filter(|s| s.policy == Policy::Trapping)
    {
        writer.write(&format!("{}(", shape.go_type()));
        write_checked_width(codegen, shape.width, writer, value)?;
        writer.write(if shape.signed() {
            ".Int64())"
        } else {
            ".Uint64())"
        });
    } else {
        return Ok(false);
    }
    Ok(true)
}

/// `-x` / `∼x` with a big-integer result.
pub(super) fn try_generate_unary(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    op: HirUnOp,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let item = match op {
        HirUnOp::Neg => &INF_NEG,
        HirUnOp::BitNot => &INF_NOT,
        HirUnOp::Not => return Ok(false),
    };
    if !(uses_big_int(codegen, expr) && is_liftable(codegen, operand)) {
        return Ok(false);
    }
    write_arithmetic_result(codegen, expr, writer, |writer| {
        writer.write(&codegen.rt_helper(item)?);
        writer.write("(");
        write_operand(codegen, operand, writer)?;
        writer.write(")");
        Ok(())
    })?;
    Ok(true)
}

fn write_arithmetic_result(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
    value: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    if let Some(width) = expr.ty.and_then(|ty| wide_width(codegen, ty)) {
        write_checked_width(codegen, width, writer, value)
    } else {
        value(writer)
    }
}

/// The `inf` method twins: `absolutum`, `potentia`, `signum`, `maximus`,
/// `minimus` and a list `sum`.
fn method_fn(codegen: &GoCodegen<'_>, expr: &HirExpression) -> Option<&'static RuntimeItem> {
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
        return None;
    };
    if !is_inf_expr(codegen, expr) {
        return None;
    }
    let method_name = codegen.resolve_symbol(*method);
    let method_id = radix_intrinsics::IntrinsicId::from_canonical_key(
        if method_name == "__faber_glyph_power:direct" {
            "power"
        } else {
            method_name
        },
    );
    match (method_id, args.len()) {
        (Some(radix_intrinsics::IntrinsicId::Abs), 0) if is_liftable(codegen, receiver) => {
            Some(&INF_ABS)
        }
        (Some(radix_intrinsics::IntrinsicId::Power), 1)
            if is_liftable(codegen, receiver) && is_liftable(codegen, &args[0].expr) =>
        {
            Some(&INF_POW)
        }
        (Some(radix_intrinsics::IntrinsicId::Sum), 0) if list_of_inf(codegen, receiver) => {
            Some(&INF_SUM)
        }
        (Some(radix_intrinsics::IntrinsicId::Sign), 0) if is_liftable(codegen, receiver) => {
            Some(&INF_SIGNUM)
        }
        (
            Some(radix_intrinsics::IntrinsicId::Maximum | radix_intrinsics::IntrinsicId::Minimum),
            1,
        ) if is_liftable(codegen, receiver) && is_liftable(codegen, &args[0].expr) => Some(
            if method_id == Some(radix_intrinsics::IntrinsicId::Maximum) {
                &INF_MAX
            } else {
                &INF_MIN
            },
        ),
        _ => None,
    }
}

fn list_of_inf(codegen: &GoCodegen<'_>, receiver: &HirExpression) -> bool {
    let Some(ty) = receiver.ty else {
        return false;
    };
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Array(elem) | Type::BoundedArray { element: elem, .. } => is_inf_type(codegen, *elem),
        _ => false,
    }
}

/// Whether `expr` is an `inf` method call this module emits.
pub(super) fn is_method(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    method_fn(codegen, expr).is_some()
}

/// `x.abs()`, `x.potentia(n)` and `items.sum()` over `inf`.
pub(super) fn generate_method(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (Some(item), HirExpressionKind::MethodCall(receiver, _, _, args, _)) =
        (method_fn(codegen, expr), &expr.kind)
    else {
        return Err(CodegenError {
            message: "inf method lost its shape".to_owned(),
            args: Vec::new(),
        });
    };
    writer.write(&codegen.rt_helper(item)?);
    writer.write("(");
    if item == &INF_SUM {
        generate_narrowed_use_expr(codegen, receiver, writer)?;
    } else {
        write_operand(codegen, receiver, writer)?;
        for arg in args {
            writer.write(", ");
            write_operand(codegen, &arg.expr, writer)?;
        }
    }
    writer.write(")");
    Ok(())
}

fn comparison_glyph(op: HirBinOp) -> Option<&'static str> {
    Some(match op {
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => "==",
        HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => "!=",
        HirBinOp::Lt => "<",
        HirBinOp::Gt => ">",
        HirBinOp::LtEq => "<=",
        HirBinOp::GtEq => ">=",
        _ => return None,
    })
}

fn mirrored(op: HirBinOp) -> HirBinOp {
    match op {
        HirBinOp::Lt => HirBinOp::Gt,
        HirBinOp::Gt => HirBinOp::Lt,
        HirBinOp::LtEq => HirBinOp::GtEq,
        HirBinOp::GtEq => HirBinOp::LtEq,
        other => other,
    }
}

/// Comparisons with an `inf` operand (ruling 37): exact against every integer,
/// float (NaN is false under every ordering and `≅`) and decimal; `≈`/`≉`
/// between integers is the exact relative-1e-9 rule. A float or decimal `≈`
/// stays the ordinary float tolerance compare (the `inf` converts by ruling
/// 40), emitted by the caller.
pub(super) fn try_generate_compare(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let (lhs_inf, rhs_inf) = (uses_big_int(codegen, lhs), uses_big_int(codegen, rhs));
    if !(lhs_inf || rhs_inf) {
        return Ok(false);
    }
    let both_integer = is_liftable(codegen, lhs) && is_liftable(codegen, rhs);
    if matches!(op, HirBinOp::FuzzyEq | HirBinOp::FuzzyNotEq) {
        if !both_integer {
            return Ok(false);
        }
        if op == HirBinOp::FuzzyNotEq {
            writer.write("!");
        }
        writer.write(&codegen.rt_helper(&INF_APPROX)?);
        writer.write("(");
        write_operand(codegen, lhs, writer)?;
        writer.write(", ");
        write_operand(codegen, rhs, writer)?;
        writer.write(")");
        return Ok(true);
    }
    let Some(glyph) = comparison_glyph(op) else {
        return Ok(false);
    };
    if both_integer {
        writer.write(&format!("({}(", codegen.rt_helper(&INF_CMP)?));
        write_operand(codegen, lhs, writer)?;
        writer.write(", ");
        write_operand(codegen, rhs, writer)?;
        writer.write(&format!(") {glyph} 0)"));
        return Ok(true);
    }
    let (inf, other, effective) = if lhs_inf {
        (lhs, rhs, op)
    } else {
        (rhs, lhs, mirrored(op))
    };
    if exact::is_float_operand(codegen, other) {
        let (negate, item) = match effective {
            HirBinOp::Lt => (false, &INF_LT_F),
            HirBinOp::Gt => (false, &INF_GT_F),
            HirBinOp::LtEq => (false, &INF_LE_F),
            HirBinOp::GtEq => (false, &INF_GE_F),
            HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => (true, &INF_EQ_F),
            _ => (false, &INF_EQ_F),
        };
        if negate {
            writer.write("!");
        }
        writer.write(&codegen.rt_helper(item)?);
        writer.write("(");
        write_operand(codegen, inf, writer)?;
        writer.write(", float64(");
        generate_expr(codegen, other, writer)?;
        writer.write("))");
        return Ok(true);
    }
    if super::decimal::is_decimal(codegen, other) {
        // `DecCmp(DecInt(inf), dec)` orders the `inf` first: the `inf` joins
        // the decimal arithmetic at scale 0, and the comparison is exact.
        let Some(glyph) = comparison_glyph(effective) else {
            return Ok(false);
        };
        writer.write(&format!(
            "({}({}({}(",
            codegen.rt_helper(&DEC_CMP)?,
            codegen.rt_helper(&DEC_INT)?,
            codegen.rt_helper(&INF_Z)?
        ));
        write_operand(codegen, inf, writer)?;
        writer.write(")), ");
        super::decimal::write_dec(codegen, other, writer)?;
        writer.write(&format!(") {glyph} 0)"));
        return Ok(true);
    }
    Ok(false)
}

/// `==` / `!=` over a composite value that holds an `inf`. A `*big.Int` is a
/// pointer, so Go's own `==` answers by identity (or does not compile for a
/// slice); the runner compares structurally. A list of `inf` compares through
/// `rt.InfListEq`; every other composite fails closed by name. A comparison
/// against `nihil` is a nil test and keeps the ordinary route.
pub(super) fn try_generate_composite_equality(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let negate = match op {
        HirBinOp::Eq | HirBinOp::StrictEq | HirBinOp::ApproxEq => false,
        HirBinOp::NotEq | HirBinOp::StrictNotEq | HirBinOp::ApproxNotEq => true,
        _ => return Ok(false),
    };
    let is_nihil = |expr: &HirExpression| {
        expr.ty.is_some_and(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen.types),
                Type::Primitive(Primitive::None)
            )
        })
    };
    let Some(ty) = lhs.ty else {
        return Ok(false);
    };
    if is_nihil(lhs) || is_nihil(rhs) {
        return Ok(false);
    }
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Array(elem) | Type::BoundedArray { element: elem, .. }
            if is_inf_type(codegen, *elem) =>
        {
            if negate {
                writer.write("!");
            }
            writer.write(&codegen.rt_helper(&INF_LIST_EQ)?);
            writer.write("(");
            generate_expr(codegen, lhs, writer)?;
            writer.write(", ");
            generate_expr(codegen, rhs, writer)?;
            writer.write(")");
            Ok(true)
        }
        Type::Array(_)
        | Type::BoundedArray { .. }
        | Type::Struct(_)
        | Type::Tuple(_)
        | Type::Map(_, _)
        | Type::Set(_)
        | Type::Option(_)
            if mentions_inf(codegen, ty) =>
        {
            Err(not_yet("equality of a composite value"))
        }
        _ => Ok(false),
    }
}

/// `÷` with an `inf` operand (ruling 36): each operand converts to the float
/// type the checker chose (ruling 40), then IEEE divides; an integer zero
/// divisor traps.
pub(super) fn try_generate_true_division(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let involves_inf = is_inf_expr(codegen, lhs)
        || is_inf_expr(codegen, rhs)
        || exact::wide_origin_tree(codegen, lhs)
        || exact::wide_origin_tree(codegen, rhs);
    if !(involves_inf && is_liftable(codegen, lhs) && is_liftable(codegen, rhs)) {
        return Ok(false);
    }
    let float_ty = match expr.ty {
        Some(ty) => types::type_to_go(codegen, ty)?,
        None => "float64".to_owned(),
    };
    let to_float = codegen.rt_helper(if float_ty == "float32" {
        &INF_F32
    } else {
        &INF_F64
    })?;
    let sign = codegen.rt_helper(&INF_SIGN)?;
    writer.write(&format!("func() {float_ty} {{ left := "));
    write_operand(codegen, lhs, writer)?;
    writer.write("; right := ");
    write_operand(codegen, rhs, writer)?;
    let trap = crate::trap_form::fail(codegen, "integer division failed");
    writer.write(&format!(
        "; if {sign}(right) == 0 {{ {trap} }}; return {to_float}(left) / {to_float}(right) }}()"
    ));
    Ok(true)
}

/// The float `≈` operand for an `inf`: converts by ruling 40 to the width.
pub(super) fn write_fuzzy_operand(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    f32_width: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if f32_width {
        writer.write(&format!("float64({}(", codegen.rt_helper(&INF_F32)?));
    } else {
        writer.write(&format!("{}(", codegen.rt_helper(&INF_F64)?));
    }
    write_operand(codegen, expr, writer)?;
    writer.write(if f32_width { "))" } else { ")" });
    Ok(())
}

/// A value landing in a `*big.Int` slot. `inf` accepts it as-is; an inferred
/// wide slot applies its own fixed-width bound.
pub(super) fn try_generate_big_int_slot(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if let Some(width) = wide_width(codegen, target)
        && is_liftable(codegen, source)
    {
        write_checked_width(codegen, width, writer, |writer| {
            write_operand(codegen, source, writer)
        })?;
        return Ok(true);
    }
    if !(is_inf_type(codegen, target) && is_inf_expr(codegen, source)) {
        return Ok(false);
    }
    generate_expr(codegen, source, writer)?;
    Ok(true)
}

/// Keep a big-integer result in its fixed-width carrier without a machine cast.
pub(super) fn write_checked_width(
    codegen: &GoCodegen<'_>,
    width: NumericWidth,
    writer: &mut CodeWriter,
    value: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    let Some(bits) = width.int_bit_width() else {
        return Err(not_yet("a non-fixed width at a wide integer boundary"));
    };
    writer.write(&format!("{}(", codegen.rt_helper(&INF_CHECK_WIDTH)?));
    value(writer)?;
    writer.write(&format!(", {bits}, {})", width.is_signed_int()));
    Ok(())
}

/// Whether `place ↑` / `place ↓` is on an `inf` place.
pub(crate) fn inc_dec_applies(codegen: &GoCodegen<'_>, target: &HirExpression) -> bool {
    is_inf_expr(codegen, target)
}

/// `place = rt.InfAdd(place, rt.InfI(1))` for an `inf` place.
pub(crate) fn generate_inc_dec(
    codegen: &GoCodegen<'_>,
    target: &HirExpression,
    increment: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let step = format!(
        "{}(",
        codegen.rt_helper(if increment { &INF_ADD } else { &INF_SUB })?
    );
    let one = format!("{}(1)", codegen.rt_helper(&INF_I)?);
    // An indexed place binds its object and index once (the bounded twin's
    // shape), so a side-effecting index (`a[f()]↑`) is evaluated a single time
    // and the store target is an addressable `obj[idx]`, not a read IIFE.
    if let HirExpressionKind::Index(object, index) = &target.kind
        && matches!(
            object
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types)),
            Some(Type::Map(_, _) | Type::Array(_) | Type::BoundedArray { .. })
        )
    {
        let obj = codegen.temp_name('t', target.id.0);
        let idx = codegen.temp_name('z', target.id.0);
        writer.write(&format!("{{ {obj} := "));
        generate_expr(codegen, object, writer)?;
        writer.write(&format!("; {idx} := "));
        super::ops::write_assign_index(codegen, object, index, writer)?;
        writer.write(&format!("; {obj}[{idx}] = {step}{obj}[{idx}], {one}) }}"));
        return Ok(());
    }
    generate_expr(codegen, target, writer)?;
    writer.write(" = ");
    writer.write(&step);
    generate_expr(codegen, target, writer)?;
    writer.write(&format!(", {one})"));
    Ok(())
}

/// Leave `*big.Int` into a bounded integer slot under the slot's policy:
/// trapping checks the range (the runner's `implicit_store_out_of_range`
/// text), `wrapping<W>` reduces, `saturating<W>` clamps.
pub(super) fn generate_store_from_inf(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    shape: exact::IntShape,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let position_extra = (shape.policy == Policy::Trapping)
        .then(|| exact::store_text(codegen, site, shape.width.rust_type()));
    write_narrow(codegen, source, shape, position_extra, site, writer)
}

/// The unbounded `inf` arithmetic of one strict wide wrapping-origin tree:
/// every node uses an `rt.Inf*` helper. Inferred wide nodes check their own
/// width before a parent can mask an overflow.
pub(crate) fn write_wide_tree(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some((temp, kind)) = codegen.hoisted_snapshot(expr) {
        return match kind {
            crate::failable_hoist::SnapshotKind::WideInt => {
                writer.write(&temp);
                Ok(())
            }
            crate::failable_hoist::SnapshotKind::ExactInt => {
                writer.write(&format!(
                    "{}({}({temp}))",
                    codegen.rt_helper(&INF_S)?,
                    codegen.rt_helper(&radix_codegen_shared::runtime_api::EXACT_STR)?
                ));
                Ok(())
            }
            _ => write_inf_leaf(codegen, expr, writer),
        };
    }
    match &expr.kind {
        HirExpressionKind::Binary(op, lhs, rhs)
            if matches!(
                *op,
                HirBinOp::Add
                    | HirBinOp::Sub
                    | HirBinOp::Mul
                    | HirBinOp::Div
                    | HirBinOp::Mod
                    | HirBinOp::Shl
                    | HirBinOp::Shr
                    | HirBinOp::BitAnd
                    | HirBinOp::BitOr
                    | HirBinOp::BitXor
            ) =>
        {
            let item = match *op {
                HirBinOp::Add => &INF_ADD,
                HirBinOp::Sub => &INF_SUB,
                HirBinOp::Mul => &INF_MUL,
                HirBinOp::Div => &INF_DIV,
                HirBinOp::Mod => &INF_MOD,
                HirBinOp::Shl => &INF_SHL,
                HirBinOp::Shr => &INF_SHR,
                HirBinOp::BitAnd => &INF_AND,
                HirBinOp::BitOr => &INF_OR,
                _ => &INF_XOR,
            };
            write_arithmetic_result(codegen, expr, writer, |writer| {
                writer.write(&format!("{}(", codegen.rt_helper(item)?));
                write_wide_tree(codegen, lhs, writer)?;
                writer.write(", ");
                write_wide_tree(codegen, rhs, writer)?;
                writer.write(")");
                Ok(())
            })
        }
        HirExpressionKind::Unary(op @ (HirUnOp::Neg | HirUnOp::BitNot), operand) => {
            let item = if *op == HirUnOp::Neg {
                &INF_NEG
            } else {
                &INF_NOT
            };
            write_arithmetic_result(codegen, expr, writer, |writer| {
                writer.write(&format!("{}(", codegen.rt_helper(item)?));
                write_wide_tree(codegen, operand, writer)?;
                writer.write(")");
                Ok(())
            })
        }
        _ => write_inf_leaf(codegen, expr, writer),
    }
}

/// `T(rt.InfStore*(x, bounds, ...))` / wrap / clamp for one bounded shape. The
/// store-family helpers are spelled at `site`, the witness that the value
/// leaves the carrier into a bounded cell.
fn write_narrow(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    shape: exact::IntShape,
    trap_text: Option<(String, String)>,
    site: &HirStoreSite,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(shape.go_type());
    match shape.policy {
        Policy::Wrapping => {
            writer.write(&format!("({}(", codegen.rt_store_helper(&INF_WRAP, site)?));
            write_operand(codegen, source, writer)?;
            writer.write("))");
        }
        Policy::Saturating if shape.signed() => {
            let (lo, hi) = shape.signed_bounds();
            writer.write(&format!(
                "({}(",
                codegen.rt_store_helper(&INF_CLAMP_I, site)?
            ));
            write_operand(codegen, source, writer)?;
            writer.write(&format!(", {lo}, {hi}))"));
        }
        Policy::Saturating => {
            writer.write(&format!(
                "({}(",
                codegen.rt_store_helper(&INF_CLAMP_U, site)?
            ));
            write_operand(codegen, source, writer)?;
            writer.write(&format!(", {}))", shape.unsigned_max()));
        }
        Policy::Trapping => {
            let (position, extra) = trap_text.unwrap_or_default();
            let ty = format!("{:?}", shape.width.rust_type());
            if shape.signed() {
                let (lo, hi) = shape.signed_bounds();
                writer.write(&format!(
                    "({}(",
                    codegen.rt_store_helper(&INF_STORE_I, site)?
                ));
                write_operand(codegen, source, writer)?;
                writer.write(&format!(", {lo}, {hi}, {ty}, {position:?}, {extra:?}))"));
            } else {
                writer.write(&format!(
                    "({}(",
                    codegen.rt_store_helper(&INF_STORE_U, site)?
                ));
                write_operand(codegen, source, writer)?;
                writer.write(&format!(
                    ", {}, {ty}, {position:?}, {extra:?}))",
                    shape.unsigned_max()
                ));
            }
        }
    }
    Ok(())
}

/// Explicit `↦` with an `inf` on either side (ruling 40). Returns whether it
/// emitted; any row this does not own falls through to the ordinary routes.
pub(super) fn try_generate_conversio(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if is_inf_type(codegen, target) {
        return generate_into_inf(codegen, source, params, recovery, writer);
    }
    if uses_big_int(codegen, source) {
        return generate_from_inf(codegen, source, target, params, recovery, writer);
    }
    Ok(false)
}

fn source_type<'a>(codegen: &'a GoCodegen<'_>, source: &HirExpression) -> Option<&'a Type> {
    source
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
}

/// `recovery` as a `*big.Int` return, or the panic with `message`.
fn write_failure(
    codegen: &GoCodegen<'_>,
    recovery: Option<&HirExpression>,
    message: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(recovery) = recovery {
        writer.write("return ");
        write_operand(codegen, recovery, writer)
    } else {
        writer.write(&crate::trap_form::conversion_fail(codegen, message));
        Ok(())
    }
}

fn generate_into_inf(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // Bounded integer (any family) or `inf`: widening, never fails.
    if is_liftable(codegen, source) {
        write_operand(codegen, source, writer)?;
        return Ok(true);
    }
    // A decimal rounds half-even to an integer first (the `d64 ↦ i64` rule).
    if super::decimal::is_decimal(codegen, source) {
        writer.write(&format!("{}(", codegen.rt_helper(&INF_I)?));
        writer.write(&super::convert::dec_to_int_helper(
            codegen,
            super::convert::rounding_hint(codegen, params),
        )?);
        writer.write("(");
        super::decimal::write_dec(codegen, source, writer)?;
        writer.write("))");
        return Ok(true);
    }
    match source_type(codegen, source) {
        // A float truncates toward zero; only NaN and ±∞ fail.
        Some(
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64),
        ) => {
            write_into_inf_float(codegen, source, params, recovery, writer)?;
            Ok(true)
        }
        // A dynamic value that holds any integer carrier, `inf` included.
        Some(Type::Primitive(Primitive::Value | Primitive::Json | Primitive::Unknown)) => {
            writer.write(&format!(
                "func() *big.Int {{ v, ok := {}(",
                codegen.rt_helper(&INF_FROM_VALOR)?
            ));
            generate_expr(codegen, source, writer)?;
            writer.write("); if !ok { ");
            write_failure(
                codegen,
                recovery,
                "value to integer conversion failed",
                writer,
            )?;
            writer.write(" }; return v }()");
            Ok(true)
        }
        // Minimal two's-complement bytes of any length.
        Some(Type::Primitive(Primitive::Bytes)) => {
            let Some(endian) = super::convert::endian_hint(codegen, params) else {
                return Err(unsupported("a list<b8> conversion without a Be or Le hint"));
            };
            writer.write(&format!("{}(", codegen.rt_helper(&INF_FROM_BYTES)?));
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(", {})", endian == EndianHint::Be));
            Ok(true)
        }
        // Text of any length, at an optional radix.
        Some(Type::Primitive(Primitive::String | Primitive::Ascii)) => {
            let base = super::convert::radix_parse_base(codegen, params).unwrap_or("10");
            writer.write(&format!(
                "func() *big.Int {{ v, ok := {}(",
                codegen.rt_helper(&INF_PARSE)?
            ));
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(", {base}); if !ok {{ "));
            write_failure(
                codegen,
                recovery,
                "text to integer conversion failed",
                writer,
            )?;
            writer.write(" }; return v }()");
            Ok(true)
        }
        // `verum` is 1 and `falsum` is 0.
        Some(Type::Primitive(Primitive::Bool)) => {
            let lift = codegen.rt_helper(&INF_I)?;
            writer.write("func() *big.Int { if ");
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(" {{ return {lift}(1) }}; return {lift}(0) }}()"));
            Ok(true)
        }
        // A single-scalar text value reads as its decimal digit; anything else fails.
        Some(src) if super::is_single_scalar_text_type(src, codegen.types) => {
            writer.write("func() *big.Int { v := []rune(");
            generate_expr(codegen, source, writer)?;
            writer.write("); if len(v) != 1 || v[0] < '0' || v[0] > '9' { ");
            write_failure(
                codegen,
                recovery,
                "character to integer conversion failed",
                writer,
            )?;
            writer.write(&format!(
                " }}; return {}(int64(v[0] - '0')) }}()",
                codegen.rt_helper(&INF_I)?
            ));
            Ok(true)
        }
        // No other source (a `sermo`, an instant, a regex, ...) has a ruling-40
        // row into `inf`; Go has no ordinary route that yields a `*big.Int`.
        _ => Err(not_yet("a conversion into `inf` from this source type")),
    }
}

/// `x ↦ inf` from a float: truncates toward zero, applies an optional rounding
/// hint, and fails only on NaN and ±∞.
fn write_into_inf_float(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let rounding = super::convert::rounding_hint(codegen, params);
    let (open, close) = rounding.map_or((String::new(), ""), |rounding| {
        (format!("{}(", rounding.go_fn()), ")")
    });
    writer.write(&format!(
        "func() *big.Int {{ v, ok := {}({open}float64(",
        codegen.rt_helper(&INF_FROM_F)?
    ));
    generate_expr(codegen, source, writer)?;
    writer.write(&format!("){close}); if !ok {{ "));
    write_failure(
        codegen,
        recovery,
        "float to integer conversion out of range",
        writer,
    )?;
    writer.write(" }; return v }()");
    Ok(())
}

fn generate_from_inf(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let target_ty = normalize_receiver_type(codegen.types.get(target), codegen.types);
    match target_ty {
        Type::Primitive(Primitive::String | Primitive::Ascii) => {
            writer.write(&format!("{}(", codegen.rt_helper(&INF_STR)?));
            write_operand(codegen, source, writer)?;
            writer.write(")");
        }
        Type::BoundedAscii { capacity } => {
            return generate_ascii_pack(codegen, source, *capacity, params, recovery, writer);
        }
        Type::Primitive(Primitive::Bytes) => {
            let Some(endian) = super::convert::endian_hint(codegen, params) else {
                return Err(unsupported("a list<b8> conversion without a Be or Le hint"));
            };
            writer.write(&format!("{}(", codegen.rt_helper(&INF_TO_BYTES)?));
            write_operand(codegen, source, writer)?;
            writer.write(&format!(", {})", endian == EndianHint::Be));
        }
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64) => {
            let go_ty = types::type_to_go(codegen, target)?;
            let to_float = codegen.rt_helper(if go_ty == "float32" {
                &INF_F32
            } else {
                &INF_F64
            })?;
            writer.write(&format!("{go_ty}({to_float}("));
            write_operand(codegen, source, writer)?;
            writer.write("))");
        }
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
            write_from_inf_decimal(codegen, source, target, recovery, writer)?;
        }
        // `x ↦ bivalens`: nonzero is `verum`.
        Type::Primitive(Primitive::Bool) => {
            writer.write(&format!("({}(", codegen.rt_helper(&INF_SIGN)?));
            write_operand(codegen, source, writer)?;
            writer.write(") != 0)");
        }
        // A digit `0`..`9` reads as its single-scalar text; the `Code` hint is not a row.
        target_ty if super::is_single_scalar_text_type(target_ty, codegen.types) => {
            if super::convert::endian_hint(codegen, params).is_some()
                || params
                    .iter()
                    .any(|param| radix_types::is_code_point_hint(codegen.resolve_symbol(*param)))
            {
                return Err(not_yet("a littera conversion with a convert hint"));
            }
            writer.write(&format!(
                "func() string {{ v := {}(",
                codegen.rt_helper(&INF_Z)?
            ));
            write_operand(codegen, source, writer)?;
            writer.write("); if v.Sign() < 0 || v.Cmp(big.NewInt(9)) > 0 { ");
            if let Some(recovery) = recovery {
                writer.write("return ");
                generate_expr_for_go_type(codegen, recovery, target, writer)?;
            } else {
                writer.write(&crate::trap_form::conversion_fail(
                    codegen,
                    "integer to character conversion failed",
                ));
            }
            writer.write(" }; return string(rune('0' + v.Int64())) }()");
        }
        // A dynamic carrier takes the `*big.Int` as it is (the ordinary route).
        Type::Primitive(Primitive::Value | Primitive::Json) => {
            return Ok(false);
        }
        _ => {
            let Some(shape) = exact::shape_of_type_id(codegen, target) else {
                return Err(not_yet("a conversion out of `inf` to this target type"));
            };
            if shape.policy != Policy::Trapping {
                write_narrow(
                    codegen,
                    source,
                    shape,
                    None,
                    &exact::carrier_exit_site(),
                    writer,
                )?;
                return Ok(true);
            }
            generate_checked_narrowing(
                codegen,
                source,
                target,
                shape,
                RangeExit::Trap(recovery),
                writer,
            )?;
        }
    }
    Ok(true)
}

/// `x ↦ int<W>` decimal from an `inf`: the runtime range check, then the `⊥`
/// recovery or the conversion panic.
fn write_from_inf_decimal(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&format!(
        "func() int64 {{ v, ok := {}(",
        codegen.rt_helper(&INF_TO_DEC)?
    ));
    write_operand(codegen, source, writer)?;
    writer.write("); if !ok { ");
    if let Some(recovery) = recovery {
        writer.write("return ");
        generate_expr_for_go_type(codegen, recovery, target, writer)?;
    } else {
        writer.write(&crate::trap_form::conversion_fail(
            codegen,
            "text to integer conversion out of range",
        ));
    }
    writer.write(" }; return v }()");
    Ok(())
}

/// `x ↦ int<W>` from an `inf`: a magnitude-checked narrowing; a value that
/// does not fit leaves through `exit`.
pub(super) fn generate_checked_narrowing(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    target: radix_types::TypeId,
    shape: exact::IntShape,
    exit: RangeExit<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let go_ty = shape.go_type();
    let fits = if shape.signed() {
        let (lo, hi) = shape.signed_bounds();
        format!("{}(x, {lo}, {hi})", codegen.rt_helper(&INF_FITS_I)?)
    } else {
        format!(
            "{}(x, {})",
            codegen.rt_helper(&INF_FITS_U)?,
            shape.unsigned_max()
        )
    };
    exit.write_open(go_ty, writer);
    writer.write(" x := ");
    write_operand(codegen, source, writer)?;
    writer.write(&format!("; if !{fits} {{ "));
    exit.write_failure(
        codegen,
        target,
        &format!(
            "integer conversion value is outside {} range",
            shape.width.rust_type()
        ),
        writer,
    )?;
    let read = if shape.signed() { "Int64" } else { "Uint64" };
    writer.write(&format!(
        " }}; return {go_ty}({}(x).{read}())",
        codegen.rt_helper(&INF_Z)?
    ));
    exit.write_close(writer);
    Ok(())
}

/// `x ↦ ascii<N> via hex|bin|oct`: zero-padded digits; a negative value or one
/// wider than N digits fails (`⊥` recovers). An unrecovered failure panics with
/// the runtime's reason (`ascii_pack_negative_source` or `ascii_pack_width_overflow`).
fn generate_ascii_pack(
    codegen: &GoCodegen<'_>,
    source: &HirExpression,
    capacity: radix_types::IndexId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(base) = super::convert::radix_parse_base(codegen, params) else {
        return Err(unsupported("an ascii pack without a Hex, Bin or Oct hint"));
    };
    let radix_types::IndexExpr::Literal(width) = codegen.types.get_index(capacity) else {
        return Err(not_yet("an ascii pack with a non-literal capacity"));
    };
    writer.write(&format!(
        "func() string {{ v, ok := {}(",
        codegen.rt_helper(&INF_PACK)?
    ));
    write_operand(codegen, source, writer)?;
    writer.write(&format!(", {base}, {width}); if !ok {{ "));
    if let Some(recovery) = recovery {
        writer.write("return ");
        generate_expr(codegen, recovery, writer)?;
    } else {
        writer.write(&crate::trap_form::conversion_fail_raw(codegen, "v"));
    }
    writer.write(" }; return v }()");
    Ok(true)
}
