//! Exact decimal emission for the Go tier (D11.7, delivery rulings 19-20).
//!
//! An unstored decimal computation is emitted as an exact `rt.DecCarrier`
//! (`math/big` carrier and scale) through the `rt.Dec*` helpers; only a store
//! rounds half-even to scale 8 and traps outside `int64`. Consumers that read
//! a value without storing it (display, comparison, conversion sources,
//! operands of further arithmetic) take the exact value.

use super::{
    CodegenError, GoCodegen, HirExpression, HirExpressionKind, HirLiteral, generate_expr,
    normalize_receiver_type,
};
use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::decimal::{
    ExactDecimal, decimal_expr_width, decimal_leaf_scale, exact_decimal, is_decimal_computation,
    yields_exact_decimal_tail,
};
use radix_codegen_shared::runtime_api::{
    DEC_ADD, DEC_CARRIER, DEC_CMP, DEC_DIV, DEC_FMT, DEC_INT, DEC_MUL, DEC_NEG, DEC_OF, DEC_REM,
    DEC_SQRT, DEC_STORE, DEC_SUB, DEC_TO_INT,
};
use radix_hir::HirBinOp;
use radix_types::{Primitive, Type};

/// Whether `expr` is a decimal-typed expression (stored or computed).
pub(crate) fn is_decimal(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    decimal_expr_width(expr, codegen.types).is_some()
}

/// Whether `expr` is unstored decimal arithmetic, a decimal `sign`/`abs`
/// method call over an unstored receiver (the store goes on the result, never
/// on the receiver — keep the exact value before the method), or a branching
/// construct whose tails are (n5c): a store rounds the whole once.
pub(crate) fn is_computation(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    matches!(&expr.kind, HirExpressionKind::MethodCall(receiver, method, _, args, _)
        if is_decimal(codegen, receiver) && args.is_empty()
            && matches!(codegen.resolve_symbol(*method), "abs" | "sign" | "sqrt"))
        || is_decimal_computation(expr, codegen.types, codegen.interner())
        || exact_branching(codegen, expr)
}

/// Whether `expr` is a block, conditional or `discerne` whose branch tails
/// carry unstored decimal arithmetic and that `write_dec_branching` can emit.
/// A `si` with a `capta` handler or without an `else` keeps the stored form.
fn exact_branching(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    let shape = matches!(
        &expr.kind,
        HirExpressionKind::Block(_)
            | HirExpressionKind::Match { .. }
            | HirExpressionKind::If {
                then_catch: None,
                else_block: Some(_),
                ..
            }
    );
    shape && yields_exact_decimal_tail(expr, codegen.types, codegen.interner())
}

/// Emit a block, conditional or `discerne` as an exact `rt.DecCarrier`. Go has no
/// conditional expression, so each is a function literal whose branch tails
/// return through `write_dec`: nothing rounds inside a branch.
fn write_dec_branching(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Block(block) => {
            write_dec_func_open(codegen, writer)?;
            crate::stmt::write_exact_decimal_block(codegen, block, writer)?;
            writer.write("()");
        }
        HirExpressionKind::If {
            cond,
            then_block,
            else_block: Some(else_block),
            ..
        } => {
            if then_block.expr.is_some()
                || radix_codegen_shared::terminates::block_always_terminates(then_block)
            {
                return write_returning_then_dec_if(codegen, cond, then_block, else_block, writer);
            }
            write_dec_func_open(codegen, writer)?;
            writer.write("{ if ");
            generate_expr(codegen, cond, writer)?;
            writer.write(" ");
            crate::stmt::write_exact_decimal_block(codegen, then_block, writer)?;
            writer.write(" else ");
            crate::stmt::write_exact_decimal_block(codegen, else_block, writer)?;
            writer.write(" }()");
        }
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => crate::stmt::write_exact_discerne(codegen, scrutinees, arms, writer)?,
        _ => {
            return Err(CodegenError {
                message: "exact decimal branching called for a non-branching expression".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// The opener of an immediately-invoked function literal returning an exact
/// decimal: `func() rt.DecCarrier `, followed by the block the caller writes.
fn write_dec_func_open(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&format!("func() {} ", codegen.rt_helper(&DEC_CARRIER)?));
    Ok(())
}

/// Emit a decimal value `si` whose then arm returns, with no `else` nesting:
/// `if c { return a }` followed by the else arm's statements.
///
/// WHY: the else statements run exactly when the condition is false, and the
/// function literal holds nothing else, so an else-local declaration cannot
/// leak into any enclosing scope.
fn write_returning_then_dec_if(
    codegen: &GoCodegen<'_>,
    cond: &HirExpression,
    then_block: &radix_hir::HirBlock,
    else_block: &radix_hir::HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_dec_func_open(codegen, writer)?;
    writer.writeln("{");
    let mut result = Ok(());
    writer.indented(|writer| {
        writer.write("if ");
        result = generate_expr(codegen, cond, writer);
        if result.is_err() {
            return;
        }
        writer.write(" ");
        result = crate::stmt::write_exact_decimal_block(codegen, then_block, writer);
        if result.is_err() {
            return;
        }
        writer.newline();
        result = crate::stmt::write_exact_decimal_body(codegen, else_block, writer);
    });
    result?;
    writer.write("}()");
    Ok(())
}

/// Emit `expr` as an exact `rt.DecCarrier`.
pub(crate) fn write_dec(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some((temp, kind)) = codegen.hoisted_snapshot(expr) {
        if kind == crate::failable_hoist::SnapshotKind::ExactDec {
            writer.write(&temp);
            return Ok(());
        }
        if exact_int_literal(codegen, expr).is_some()
            || decimal_leaf_scale(expr, codegen.types) == 0
        {
            return write_integer_leaf(codegen, expr, writer);
        }
        writer.write(&codegen.rt_helper(&DEC_OF)?);
        writer.write("(int64(");
        generate_expr(codegen, expr, writer)?;
        writer.write("))");
        return Ok(());
    }
    if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind {
        if is_decimal(codegen, receiver) && args.is_empty() {
            let cmp = codegen.rt_helper(&DEC_CMP)?;
            let neg = codegen.rt_helper(&DEC_NEG)?;
            let of = codegen.rt_helper(&DEC_OF)?;
            let zero = format!("{of}(0)");
            match codegen.resolve_symbol(*method) {
                "abs" => {
                    writer.write(&format!(
                        "func() {} {{ v := ",
                        codegen.rt_helper(&DEC_CARRIER)?
                    ));
                    write_dec(codegen, receiver, writer)?;
                    writer.write(&format!(
                        "; if {cmp}(v, {zero}) < 0 {{ return {neg}(v) }}; return v }}()"
                    ));
                    return Ok(());
                }
                "sqrt" => {
                    writer.write(&format!("{}(", codegen.rt_helper(&DEC_SQRT)?));
                    write_dec(codegen, receiver, writer)?;
                    writer.write(")");
                    return Ok(());
                }
                "sign" => {
                    writer.write(&format!(
                        "func() {} {{ v := ",
                        codegen.rt_helper(&DEC_CARRIER)?
                    ));
                    write_dec(codegen, receiver, writer)?;
                    writer.write(&format!(
                        "; if {cmp}(v, {zero}) > 0 {{ return {of}(100000000) }}; \
                         if {cmp}(v, {zero}) < 0 {{ return {of}(-100000000) }}; return {of}(0) }}()"
                    ));
                    return Ok(());
                }
                _ => {}
            }
        }
    }
    if exact_branching(codegen, expr) {
        return write_dec_branching(codegen, expr, writer);
    }
    match exact_decimal(expr, codegen.types) {
        ExactDecimal::Binary(op, lhs, rhs) => write_dec_binary(codegen, op, lhs, rhs, writer),
        ExactDecimal::Neg(operand) => {
            writer.write(&codegen.rt_helper(&DEC_NEG)?);
            writer.write("(");
            write_dec(codegen, operand, writer)?;
            writer.write(")");
            Ok(())
        }
        ExactDecimal::Leaf(leaf) => {
            if exact_int_literal(codegen, leaf).is_some()
                || decimal_leaf_scale(leaf, codegen.types) == 0
            {
                write_integer_leaf(codegen, leaf, writer)
            } else {
                writer.write(&codegen.rt_helper(&DEC_OF)?);
                writer.write("(int64(");
                generate_expr(codegen, leaf, writer)?;
                writer.write("))");
                Ok(())
            }
        }
    }
}

/// The exact value of a written constant that joins decimal arithmetic at
/// scale 0, looking through an implicit store node: an integer literal, or a
/// decimal literal whose digit text has no fractional part (`1`, not `2.0`).
/// `a + 1` is `5.2` and `let d64 e <- 5` is `5`, so the constant keeps its own
/// value instead of taking the width's scale.
fn exact_int_literal(codegen: &GoCodegen<'_>, expr: &HirExpression) -> Option<u64> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(*value),
        HirExpressionKind::Literal(HirLiteral::FloatText { text, .. }) => {
            let text = codegen.resolve_symbol(*text);
            if text.contains(['.', 'e', 'E']) {
                return None;
            }
            text.strip_prefix('+').unwrap_or(text).parse().ok()
        }
        HirExpressionKind::Conversion {
            source,
            params,
            route: None,
            ..
        } if params.is_empty() => exact_int_literal(codegen, source),
        _ => None,
    }
}

/// An integer operand joins decimal arithmetic at scale 0.
fn write_integer_leaf(
    codegen: &GoCodegen<'_>,
    leaf: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let unsigned_wide = leaf.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::SizedNumeric(Primitive::Int, width) if *width == radix_types::NumericWidth::U64
        )
    });
    writer.write(&codegen.rt_helper(&DEC_INT)?);
    writer.write("(new(big.Int).");
    writer.write(if unsigned_wide {
        "SetUint64(uint64("
    } else {
        "SetInt64(int64("
    });
    // A written constant joins at its own integer value: the decimal slot
    // scaling belongs to a stored literal, not to a scale-0 operand.
    if let Some(value) = exact_int_literal(codegen, leaf) {
        writer.write(&value.to_string());
    } else {
        generate_expr(codegen, leaf, writer)?;
    }
    writer.write(")))");
    Ok(())
}

/// Emit `lhs op rhs` as an exact decimal.
pub(super) fn write_dec_binary(
    codegen: &GoCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let helper = match op {
        HirBinOp::Add => &DEC_ADD,
        HirBinOp::Sub => &DEC_SUB,
        HirBinOp::Mul => &DEC_MUL,
        // `÷` over decimals is `/` (d11-6 ruling 15).
        HirBinOp::Div | HirBinOp::TrueDiv => &DEC_DIV,
        HirBinOp::Mod => &DEC_REM,
        _ => {
            return Err(CodegenError {
                message: "decimal binary called for non-arithmetic operator".to_owned(),
                args: Vec::new(),
            });
        }
    };
    writer.write(&codegen.rt_helper(helper)?);
    writer.write("(");
    write_dec(codegen, lhs, writer)?;
    writer.write(", ");
    write_dec(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit `expr` as a stored `int64` carrier: a leaf is already stored, a
/// computation rounds half-even at the store with the trap text of `at`.
pub(super) fn write_stored(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    at: &str,
    inferred: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if !is_computation(codegen, expr) {
        return generate_expr(codegen, expr, writer);
    }
    writer.write(&codegen.rt_helper(&DEC_STORE)?);
    writer.write("(");
    write_dec(codegen, expr, writer)?;
    writer.write(&format!(", {at:?}, {inferred:?})"));
    Ok(())
}

/// Emit the exact decimal's shortest text (D2.6).
pub(super) fn write_display(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&codegen.rt_helper(&DEC_FMT)?);
    writer.write("(");
    write_dec(codegen, expr, writer)?;
    writer.write(")");
    Ok(())
}

/// The numeric methods `absolutum`, `signum` and `potentia` on a stored `d64`
/// receiver, which is a scale-8 `int64` carrier and has no Go methods.
///
/// `absolutum` and `signum` work at the carrier (the sign is the decimal
/// `-1`/`0`/`1`, not the raw scaled integer). `potentia` multiplies exactly in
/// the `rt.DecCarrier` domain and rounds half-even once, at the store.
pub(super) fn try_generate_decimal_method(
    codegen: &GoCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[radix_hir::HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let store = codegen.rt_helper(&DEC_STORE)?;
    let of = codegen.rt_helper(&DEC_OF)?;
    let cmp = codegen.rt_helper(&DEC_CMP)?;
    let neg = codegen.rt_helper(&DEC_NEG)?;
    match method_name {
        "abs" if args.is_empty() => {
            // The receiver stays exact; only the result is stored, so a
            // half-way value like -0.000000005 keeps its scale before `abs`.
            writer.write("func() int64 { v := ");
            write_dec(codegen, receiver, writer)?;
            writer.write(&format!(
                "; if {cmp}(v, {of}(0)) < 0 {{ return {store}({neg}(v), \"expression result\", \"\") }}; return {store}(v, \"expression result\", \"\") }}()"
            ));
        }
        "sign" if args.is_empty() => {
            writer.write("func() int64 { v := ");
            write_dec(codegen, receiver, writer)?;
            writer.write(&format!(
                "; if {cmp}(v, {of}(0)) > 0 {{ return 100000000 }}; if {cmp}(v, {of}(0)) < 0 {{ return -100000000 }}; return 0 }}()"
            ));
        }
        "power" | "__faber_glyph_power:direct" if args.len() == 1 => {
            let mul = codegen.rt_helper(&DEC_MUL)?;
            writer.write(&format!("func() int64 {{ base := {of}("));
            write_stored(codegen, receiver, "expression result", "", writer)?;
            // The exponent is a plain integer. A literal that took the
            // receiver's decimal type arrives as a scale-8 carrier.
            if is_decimal(codegen, &args[0].expr) {
                writer.write(&format!(
                    "); n := {}({of}(",
                    codegen.rt_helper(&DEC_TO_INT)?
                ));
                write_stored(codegen, &args[0].expr, "expression result", "", writer)?;
                writer.write(")");
            } else {
                writer.write("); n := int64(");
                generate_expr(codegen, &args[0].expr, writer)?;
            }
            let trap = crate::trap_form::fail(
                codegen,
                radix_runtime_contract::trap::text::NEGATIVE_EXPONENT,
            );
            writer.write(&format!(
                "); if n < 0 {{ {trap} }}; acc := {of}(100000000); \
                 for n > 0 {{ if n&1 == 1 {{ acc = {mul}(acc, base) }}; if n > 1 {{ base = {mul}(base, base) }}; n >>= 1 }}; \
                 return {store}(acc, \"expression result\", \"\") }}()"
            ));
        }
        "sqrt" if args.is_empty() => {
            writer.write(&format!(
                "{store}({sqrt}(",
                sqrt = codegen.rt_helper(&DEC_SQRT)?
            ));
            write_dec(codegen, receiver, writer)?;
            writer.write("), \"expression result\", \"\")");
        }
        _ => return Ok(false),
    }
    Ok(true)
}
