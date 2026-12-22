// TypeScript expression ops helpers.

/// Whether a binop must wrap and, if so, on which word width.
///
/// A modular-word operand fixes the carrier for the whole binop (same rule as
/// the MIR/LLVM emitter): add/sub/mul and the bitwise/shift ops wrap mod 2^W;
/// division and modulo floor and trap on a zero divisor with the word's own
/// `modular division failed` text. Comparisons and boolean ops are plain.
fn modular_binop_width(
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &TsCodegen<'_>,
) -> Option<NumericWidth> {
    #[allow(clippy::enum_glob_use)]
    use HirBinOp::*;
    if !matches!(
        op,
        Add | Sub | Mul | Div | Mod | BitAnd | BitOr | BitXor | Shl | Shr
    ) {
        return None;
    }
    modular_expr_width(lhs, codegen).or_else(|| modular_expr_width(rhs, codegen))
}

/// Decimal width for a same-width arithmetic binop, if both operands are
/// decimal widths (decimal-widths D5).
fn decimal_binop_width(
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    codegen: &TsCodegen<'_>,
) -> Option<NumericWidth> {
    radix_codegen_shared::decimal::decimal_binop_width(op, lhs, rhs, codegen.types)
}

/// The decimal width of an expression, if any.
fn decimal_expr_width(expr: &HirExpression, codegen: &TsCodegen<'_>) -> Option<NumericWidth> {
    radix_codegen_shared::decimal::decimal_expr_width(expr, codegen.types)
}

/// Emit `expr` as an exact `[bigint, number]` decimal (D11.7).
/// The decimal operand of a `¶` format as an unstored `[carrier, scale]` pair.
pub(crate) fn write_decimal_operand(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_dec(codegen, expr, writer)
}

fn write_dec(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    use radix_codegen_shared::decimal::{
        ExactDecimal, decimal_extremum_operands, decimal_leaf_scale, exact_decimal,
    };
    if let Some((receiver, arg, is_minimum)) =
        decimal_extremum_operands(expr, codegen.types, codegen.interner())
    {
        writer.write("((__a: [bigint, number], __b: [bigint, number]): [bigint, number] => ");
        writer.write(&format!("{}(", codegen.runtime_helper(&DEC_CMP)));
        writer.write("__a, __b) ");
        writer.write(if is_minimum { "<" } else { ">" });
        writer.write(" 0 ? __a : __b)(");
        write_dec(codegen, receiver, writer)?;
        writer.write(", ");
        write_dec(codegen, arg, writer)?;
        writer.write(")");
        return Ok(());
    }
    if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind {
        if decimal_expr_width(receiver, codegen).is_some() && args.is_empty() {
            match radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
            {
                Some(radix_intrinsics::IntrinsicId::Abs) => {
                    writer.write("((v: [bigint, number]): [bigint, number] => v[0] < 0n ? ");
                    writer.write(&format!("{}(v) : v)(", codegen.runtime_helper(&DEC_NEG)));
                    write_dec(codegen, receiver, writer)?;
                    writer.write(")");
                    return Ok(());
                }
                Some(radix_intrinsics::IntrinsicId::Sqrt) => {
                    writer.write(&format!("{}(", codegen.runtime_helper(&DEC_SQRT)));
                    write_dec(codegen, receiver, writer)?;
                    writer.write(")");
                    return Ok(());
                }
                Some(radix_intrinsics::IntrinsicId::Sign) => {
                    writer.write("((v: [bigint, number]): [bigint, number] => [v[0] > 0n ? 100000000n : (v[0] < 0n ? -100000000n : 0n), 8])(");
                    write_dec(codegen, receiver, writer)?;
                    writer.write(")");
                    return Ok(());
                }
                _ => {}
            }
        }
    }
    if exact_branching(expr, codegen) {
        return write_dec_branching(codegen, expr, writer);
    }
    match exact_decimal(expr, codegen.types) {
        ExactDecimal::Binary(op, lhs, rhs) => write_dec_binary(codegen, op, lhs, rhs, writer),
        ExactDecimal::Neg(operand) => {
            writer.write(&format!("{}(", codegen.runtime_helper(&DEC_NEG)));
            write_dec(codegen, operand, writer)?;
            writer.write(")");
            Ok(())
        }
        ExactDecimal::Leaf(leaf) => {
            if decimal_leaf_scale(leaf, codegen.types) == 0 {
                writer.write(&format!("{}(BigInt(", codegen.runtime_helper(&DEC_INT)));
            } else {
                writer.write(&format!("{}((", codegen.runtime_helper(&DEC_OF)));
            }
            generate_expr(codegen, leaf, writer)?;
            writer.write("))");
            Ok(())
        }
    }
}

/// Whether `expr` is a block, conditional or `discerne` whose branch tails carry unstored
/// decimal arithmetic and that `write_dec_branching` can emit. A `si` with a
/// `capta` handler or without an `else` keeps the stored form.
fn exact_branching(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    let shape = matches!(
        &expr.kind,
        HirExpressionKind::Block(_)
            | HirExpressionKind::If {
                then_catch: None,
                else_block: Some(_),
                ..
            }
            | HirExpressionKind::Match { .. }
    );
    shape
        && decimal_expr_width(expr, codegen).is_some()
        && radix_hir::tails::branch_tails(expr)
            .into_iter()
            .any(|tail| is_decimal_computation(tail, codegen))
}

/// Emit a block, conditional or `discerne` as an exact `[bigint, number]` decimal: each
/// branch tail is itself written through `write_dec`, so nothing rounds
/// inside a branch.
fn write_dec_branching(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Block(block) => {
            if stmt::block_escapes_value_wrapper(block) {
                return Err(stmt::block_value_control_flow_refusal());
            }
            writer.write("(() => ");
            codegen
                .transfers
                .in_iife(|| write_dec_inline_block(codegen, block, writer))?;
            writer.write(")()");
        }
        HirExpressionKind::If {
            cond,
            then_block,
            else_block: Some(else_block),
            ..
        } => {
            if stmt::block_escapes_value_wrapper(then_block)
                || stmt::block_escapes_value_wrapper(else_block)
            {
                return Err(stmt::block_value_control_flow_refusal());
            }
            writer.write("(");
            generate_condition_expr(codegen, cond, writer)?;
            writer.write(" ? (() => ");
            codegen
                .transfers
                .in_iife(|| write_dec_inline_block(codegen, then_block, writer))?;
            writer.write(")() : (() => ");
            codegen
                .transfers
                .in_iife(|| write_dec_inline_block(codegen, else_block, writer))?;
            writer.write(")())");
        }
        HirExpressionKind::Match {
            scrutinees,
            arms,
            exhaustive,
        } => write_discerne_value(
            codegen,
            DiscerneBlock {
                scope: expr.id.0,
                scrutinees,
                arms,
                exhaustive: *exhaustive,
                mode: DiscerneBodyMode::ExactDecimal,
            },
            writer,
        )?,
        _ => {
            return Err(CodegenError {
                message: "exact decimal branching called for a non-branching expression".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// A block body whose tail returns the exact pair.
fn write_dec_inline_block(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("{ ");
    for stmt in &block.statements {
        stmt::generate_stmt(codegen, stmt, writer)?;
        writer.write(" ");
    }
    if let Some(tail) = &block.expr {
        writer.write("return ");
        write_dec(codegen, tail, writer)?;
        writer.write("; ");
    }
    writer.write("}");
    Ok(())
}

/// Emit `lhs op rhs` as an exact decimal.
fn write_dec_binary(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let row = match op {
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
    writer.write(&format!("{}(", codegen.runtime_helper(row)));
    write_dec(codegen, lhs, writer)?;
    writer.write(", ");
    write_dec(codegen, rhs, writer)?;
    writer.write(")");
    Ok(())
}

/// Whether `expr` is unstored decimal arithmetic.
fn is_decimal_computation(expr: &HirExpression, codegen: &TsCodegen<'_>) -> bool {
    matches!(&expr.kind, HirExpressionKind::MethodCall(receiver, method, _, args, _)
        if decimal_expr_width(receiver, codegen).is_some() && args.is_empty()
            && matches!(radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method)), Some(radix_intrinsics::IntrinsicId::Abs | radix_intrinsics::IntrinsicId::Sign | radix_intrinsics::IntrinsicId::Sqrt)))
        || radix_codegen_shared::decimal::is_decimal_computation(
            expr,
            codegen.types,
            codegen.interner(),
        )
        || exact_branching(expr, codegen)
}

/// Emit a decimal `power` as the stored scale-8 carrier: square-and-multiply in
/// the exact `[carrier, scale]` domain and round half-even once, at the store.
/// The exponent is a plain integer; a decimal-typed exponent is rounded
/// half-even to a whole integer first, and a negative one traps like the runner.
fn write_decimal_power(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    exponent: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("((): bigint => { let __base: [bigint, number] = ");
    write_dec(codegen, receiver, writer)?;
    writer.write("; let __n = BigInt(");
    if decimal_expr_width(exponent, codegen).is_some() {
        writer.write(&format!("{}(", codegen.runtime_helper(&DEC_TO_INT)));
        write_dec(codegen, exponent, writer)?;
        writer.write(")");
    } else {
        generate_expr(codegen, exponent, writer)?;
    }
    writer.write("); if (__n < 0n) { throw __faberRaise(\"integer power failed: negative exponent\",70,false); } ");
    writer.write("let __acc: [bigint, number] = [100000000n, 8]; ");
    writer.write("while (__n > 0n) { if (__n & 1n) { __acc = ");
    writer.write(&format!(
        "{}(__acc, __base); }} ",
        codegen.runtime_helper(&DEC_MUL)
    ));
    writer.write("if (__n > 1n) { __base = ");
    writer.write(&format!(
        "{}(__base, __base); }} ",
        codegen.runtime_helper(&DEC_MUL)
    ));
    writer.write("__n >>= 1n; } return ");
    writer.write(&format!(
        "{}(__acc, \"expression result\", \"\"); }})()",
        codegen.runtime_helper(&DEC_STORE)
    ));
    Ok(())
}

/// Emit `expr` as a stored `bigint` carrier: a leaf is already stored, a
/// computation rounds half-even at the store with the trap text of `at`.
fn write_decimal_stored(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    at: &str,
    inferred: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if !is_decimal_computation(expr, codegen) {
        return generate_expr(codegen, expr, writer);
    }
    writer.write(&format!("{}(", codegen.runtime_helper(&DEC_STORE)));
    write_dec(codegen, expr, writer)?;
    writer.write(&format!(", {at:?}, {inferred:?})"));
    Ok(())
}

fn write_decimal_ordering(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&format!("({}(", codegen.runtime_helper(&DEC_CMP)));
    write_dec(codegen, lhs, writer)?;
    writer.write(", ");
    write_dec(codegen, rhs, writer)?;
    writer.write(") ");
    writer.write(binop_to_ts(op)?);
    writer.write(" 0)");
    Ok(())
}

/// Decimal against float comparison (ruling 22): compare the exact true
/// values, never a rounded float image of the decimal. `NaN` orders and
/// equals nothing; `≇` holds.
fn try_write_decimal_float_comparison(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let is_float = |expr: &HirExpression| match expr.ty {
        Some(ty) => matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64)
        ),
        None => matches!(
            expr.kind,
            HirExpressionKind::Literal(
                HirLiteral::Infinity | HirLiteral::NaN | HirLiteral::Float(_)
            )
        ),
    };
    let flipped = match op {
        HirBinOp::Lt => "> 0",
        HirBinOp::Gt => "< 0",
        HirBinOp::LtEq => ">= 0",
        HirBinOp::GtEq => "<= 0",
        HirBinOp::ApproxEq => "=== 0",
        HirBinOp::ApproxNotEq => "!== 0",
        _ => return Ok(false),
    };
    let straight = match op {
        HirBinOp::Lt => "< 0",
        HirBinOp::Gt => "> 0",
        HirBinOp::LtEq => "<= 0",
        HirBinOp::GtEq => ">= 0",
        _ => flipped,
    };
    let (decimal, float, tail) = match (
        decimal_expr_width(lhs, codegen),
        decimal_expr_width(rhs, codegen),
    ) {
        (Some(width), None) if is_float(rhs) => ((lhs, width), rhs, straight),
        (None, Some(width)) if is_float(lhs) => ((rhs, width), lhs, flipped),
        _ => return Ok(false),
    };
    writer.write(&format!("({}(", codegen.runtime_helper(&DEC_FLOAT_CMP)));
    write_dec(codegen, decimal.0, writer)?;
    writer.write(", ");
    generate_expr(codegen, float, writer)?;
    writer.write(&format!(") {tail})"));
    Ok(true)
}

/// Emit decimal arithmetic (D11.7): the operation evaluates exactly through the
/// `dec` namespace and, read without an explicit store node, rounds
/// half-even to scale 8 where it is consumed as a stored carrier. Consumers
/// that keep the exact value (display, comparison, conversion sources,
/// operands of further arithmetic) call `write_dec` instead.
fn write_decimal_binary(
    codegen: &TsCodegen<'_>,
    op: HirBinOp,
    _width: NumericWidth,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(&format!("{}(", codegen.runtime_helper(&DEC_STORE)));
    write_dec_binary(codegen, op, lhs, rhs, writer)?;
    writer.write(", \"\", \"\")");
    Ok(())
}

fn write_modular_binary(
    codegen: &TsCodegen<'_>,
    result: &HirExpression,
    op: HirBinOp,
    width: NumericWidth,
    lhs: &HirExpression,
    rhs: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let name = modular_wrap_name(op).ok_or_else(|| CodegenError {
        message: "internal: modular binop width did not gate a wrapping op".to_owned(),
        args: Vec::new(),
    })?;
    let suffix = modular_width_suffix(width).ok_or_else(|| {
        CodegenError::not_yet(
            "modulus word of unsupported width cannot be emitted".to_owned(),
            Vec::new(),
        )
    })?;
    let narrow_bigint_result = crate::types::is_bigint_word(width)
        && result.ty.is_some_and(|ty| {
            let resolved = codegen.types.get(ty);
            !crate::types::type_rides_bigint(resolved)
                && !crate::types::is_dynamic_integer_type(resolved)
        });
    // Only convert the result when both operands are provably narrow; a
    // split carrier or a growing expression can produce a wide quotient.
    let number_division = matches!(op, HirBinOp::Div | HirBinOp::Mod)
        && !crate::types::is_bigint_word(width)
        && !exact::is_wide_integer(lhs, codegen.types)
        && !exact::is_wide_integer(rhs, codegen.types)
        && !exact::is_wide_exact_expr(codegen, lhs)
        && !exact::is_wide_exact_expr(codegen, rhs)
        && !exact::grows_past_safe(codegen.types, lhs)
        && !exact::grows_past_safe(codegen.types, rhs)
        && !lhs
            .ty
            .is_some_and(|ty| crate::types::type_rides_bigint(codegen.types.get(ty)))
        && !rhs
            .ty
            .is_some_and(|ty| crate::types::type_rides_bigint(codegen.types.get(ty)));
    if number_division {
        writer.write("Number(");
    }
    if narrow_bigint_result {
        writer.write(&format!(
            "{}(Number(",
            codegen.runtime_helper(&radix_codegen_shared::runtime_api::EXACT_CHK)
        ));
    }
    // A wrapping operand selects the zero-divisor diagnostic. The 64-bit
    // ring helpers would also reduce a signed quotient or truncate a mixed
    // unsigned division toward zero. Only a destination store may wrap it.
    let division = matches!(op, HirBinOp::Div | HirBinOp::Mod);
    let exact_division = match (width, op) {
        (NumericWidth::I64 | NumericWidth::U64, HirBinOp::Div) => Some(&EXACT_DIV),
        (NumericWidth::I64 | NumericWidth::U64, HirBinOp::Mod) => Some(&EXACT_MOD),
        _ => None,
    };
    if let Some(helper) = exact_division {
        writer.write(&codegen.runtime_helper(helper));
    } else {
        write_modular_helper(codegen, name, suffix, writer)?;
    }
    writer.write("(");
    if division {
        generate_expr(codegen, lhs, writer)?;
        writer.write(", ");
        generate_expr(codegen, rhs, writer)?;
        if exact_division.is_some() {
            let message = radix_runtime_contract::trap::text::MODULUS_DIVISION_FAILED;
            writer.write(&format!(", {message:?}"));
        }
    } else {
        write_modular_operand(codegen, lhs, width, writer)?;
        writer.write(", ");
        write_modular_operand(codegen, rhs, width, writer)?;
    }
    writer.write(")");
    if narrow_bigint_result {
        writer.write("))");
    }
    if number_division {
        writer.write(")");
    }
    Ok(())
}

fn write_modular_unary(
    codegen: &TsCodegen<'_>,
    op: HirUnOp,
    operand: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let width = modular_expr_width(operand, codegen).ok_or_else(|| CodegenError {
        message: "internal: modular unary emission requires a modular operand".to_owned(),
        args: Vec::new(),
    })?;
    let name = match op {
        HirUnOp::Neg => "neg",
        HirUnOp::BitNot => "bit_not",
        HirUnOp::Not => {
            return Err(CodegenError {
                message: "internal: modular unary emission gates on Neg/BitNot".to_owned(),
                args: Vec::new(),
            });
        }
    };
    let suffix = modular_width_suffix(width).ok_or_else(|| {
        CodegenError::not_yet(
            "modulus word of unsupported width cannot be emitted".to_owned(),
            Vec::new(),
        )
    })?;
    write_modular_helper(codegen, name, suffix, writer)?;
    writer.write("(");
    write_modular_operand(codegen, operand, width, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit an operand of a wrapping op other than narrow division/remainder.
/// Narrow ring helpers take `number` parameters; 64-bit helpers accept the
/// split carrier directly. Division/remainder preserve their operands above.
fn write_modular_operand(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    width: NumericWidth,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if !crate::types::is_bigint_word(width) {
        return write_array_index(codegen, expr, writer);
    }
    generate_expr(codegen, expr, writer)
}

/// Construct a modular-word value in its destination carrier. The literal
/// emitter already chooses number or bigint from the safe-integer boundary.
fn write_modular_carrier(
    codegen: &TsCodegen<'_>,
    source: &HirExpression,
    width: NumericWidth,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if crate::types::is_bigint_word(width) {
        generate_expr(codegen, source, writer)?;
    } else {
        writer.write("Number(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
    }
    Ok(())
}

/// Dispatch the `modulus<W>` method surface (the `is_modular_word_method`
/// allowlist) to per-width wrapping helpers or plain operators.
fn try_generate_modular_method_call(
    codegen: &TsCodegen<'_>,
    receiver: &HirExpression,
    method_name: &str,
    args: &[HirCallArg],
    width: NumericWidth,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let suffix = modular_width_suffix(width).ok_or_else(|| {
        CodegenError::not_yet(
            "modulus word of unsupported width cannot be emitted".to_owned(),
            Vec::new(),
        )
    })?;
    if let [arg] = args {
        if let Some(name) = modular_wrap_name_from_method(method_name) {
            write_modular_helper(codegen, name, suffix, writer)?;
            writer.write("(");
            write_modular_operand(codegen, receiver, width, writer)?;
            writer.write(", ");
            write_modular_operand(codegen, &arg.expr, width, writer)?;
            writer.write(")");
            return Ok(true);
        }
        if let Some(op) = modular_comparison_operator(method_name) {
            if crate::types::is_bigint_word(width) {
                writer.write(&format!("({}(", codegen.runtime_helper(&EXACT_CMP)));
                write_modular_operand(codegen, receiver, width, writer)?;
                writer.write(", ");
                write_modular_operand(codegen, &arg.expr, width, writer)?;
                writer.write(")");
                writer.write(op);
                writer.write("0)");
                return Ok(true);
            }
            writer.write("(");
            write_modular_operand(codegen, receiver, width, writer)?;
            writer.write(op);
            write_modular_operand(codegen, &arg.expr, width, writer)?;
            writer.write(")");
            return Ok(true);
        }
        if let Some(name) = modular_wrap_name_from_assignment_method(method_name) {
            generate_expr(codegen, receiver, writer)?;
            writer.write(" = ");
            write_modular_helper(codegen, name, suffix, writer)?;
            writer.write("(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(", ");
            write_modular_operand(codegen, &arg.expr, width, writer)?;
            writer.write(")");
            return Ok(true);
        }
    } else if args.is_empty() {
        if let Some(name) = modular_unary_value_name(method_name) {
            write_modular_helper(codegen, name, suffix, writer)?;
            writer.write("(");
            write_modular_operand(codegen, receiver, width, writer)?;
            writer.write(")");
            return Ok(true);
        }
        if let Some(name) = modular_unary_assignment_name(method_name) {
            generate_expr(codegen, receiver, writer)?;
            writer.write(" = ");
            write_modular_helper(codegen, name, suffix, writer)?;
            writer.write("(");
            generate_expr(codegen, receiver, writer)?;
            writer.write(")");
            return Ok(true);
        }
    }
    Ok(false)
}

/// Spell the width-specific ring function through the canonical table. The
/// namespace is recorded only for a real operation, not a carrier-only type.
pub(super) fn write_modular_helper(
    codegen: &TsCodegen<'_>,
    operation: &str,
    suffix: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let name = format!("{operation}_{}", suffix.to_ascii_lowercase());
    let item = radix_codegen_shared::runtime_api::TABLE
        .iter()
        .find(|item| {
            item.ns == radix_codegen_shared::runtime_api::Namespace::Modulus && item.name == name
        })
        .ok_or_else(|| CodegenError {
            message: format!("internal: missing modular runtime helper `{name}`"),
            args: Vec::new(),
        })?;
    writer.write(&codegen.runtime_helper(item));
    Ok(())
}

fn modular_wrap_name(op: HirBinOp) -> Option<&'static str> {
    #[allow(clippy::enum_glob_use)]
    use HirBinOp::*;
    match op {
        Add => Some("add"),
        Sub => Some("sub"),
        Mul => Some("mul"),
        Div => Some("div"),
        Mod => Some("mod"),
        BitAnd => Some("and"),
        BitOr => Some("or"),
        BitXor => Some("xor"),
        Shl => Some("shl"),
        Shr => Some("shr"),
        _ => None,
    }
}

fn modular_wrap_name_from_method(method_name: &str) -> Option<&'static str> {
    match radix_intrinsics::IntrinsicId::from_canonical_key(method_name) {
        Some(radix_intrinsics::IntrinsicId::Added) => Some("add"),
        Some(radix_intrinsics::IntrinsicId::Subtracted) => Some("sub"),
        Some(radix_intrinsics::IntrinsicId::Multiplied) => Some("mul"),
        Some(radix_intrinsics::IntrinsicId::Divided) => Some("div"),
        Some(radix_intrinsics::IntrinsicId::Modulo) => Some("mod"),
        Some(radix_intrinsics::IntrinsicId::BitAnd) => Some("and"),
        Some(radix_intrinsics::IntrinsicId::BitOr) => Some("or"),
        Some(radix_intrinsics::IntrinsicId::Flipped) => Some("xor"),
        Some(radix_intrinsics::IntrinsicId::ShiftedLeft) => Some("shl"),
        Some(radix_intrinsics::IntrinsicId::ShiftedRight) => Some("shr"),
        _ => None,
    }
}

fn modular_wrap_name_from_assignment_method(method_name: &str) -> Option<&'static str> {
    match radix_intrinsics::IntrinsicId::from_canonical_key(method_name) {
        Some(radix_intrinsics::IntrinsicId::Add) => Some("add"),
        Some(radix_intrinsics::IntrinsicId::Subtract) => Some("sub"),
        Some(radix_intrinsics::IntrinsicId::Multiply) => Some("mul"),
        Some(radix_intrinsics::IntrinsicId::BitAndAssign) => Some("and"),
        Some(radix_intrinsics::IntrinsicId::BitOrAssign) => Some("or"),
        Some(radix_intrinsics::IntrinsicId::Flip) => Some("xor"),
        Some(radix_intrinsics::IntrinsicId::ShiftLeft) => Some("shl"),
        Some(radix_intrinsics::IntrinsicId::ShiftRight) => Some("shr"),
        _ => None,
    }
}

fn modular_unary_value_name(method_name: &str) -> Option<&'static str> {
    match radix_intrinsics::IntrinsicId::from_canonical_key(method_name) {
        Some(radix_intrinsics::IntrinsicId::Negated) => Some("neg"),
        Some(radix_intrinsics::IntrinsicId::Complemented) => Some("bit_not"),
        _ => None,
    }
}

fn modular_unary_assignment_name(method_name: &str) -> Option<&'static str> {
    match radix_intrinsics::IntrinsicId::from_canonical_key(method_name) {
        Some(radix_intrinsics::IntrinsicId::Negate) => Some("neg"),
        Some(radix_intrinsics::IntrinsicId::Complement) => Some("bit_not"),
        _ => None,
    }
}

fn modular_comparison_operator(method_name: &str) -> Option<&'static str> {
    match radix_intrinsics::IntrinsicId::from_canonical_key(method_name) {
        Some(radix_intrinsics::IntrinsicId::Less) => Some(" < "),
        Some(radix_intrinsics::IntrinsicId::Greater) => Some(" > "),
        Some(radix_intrinsics::IntrinsicId::AtMost) => Some(" <= "),
        Some(radix_intrinsics::IntrinsicId::AtLeast) => Some(" >= "),
        _ => None,
    }
}

/// Helper-name suffix for a signed or unsigned word width. Any other marker (defensive, e.g. a hand-built interface
/// snapshot) reports an emission error instead of emitting a broken name.
fn modular_width_suffix(width: NumericWidth) -> Option<&'static str> {
    match width {
        NumericWidth::U8 => Some("U8"),
        NumericWidth::U16 => Some("U16"),
        NumericWidth::U32 => Some("U32"),
        NumericWidth::U64 => Some("U64"),
        NumericWidth::I8 => Some("I8"),
        NumericWidth::I16 => Some("I16"),
        NumericWidth::I32 => Some("I32"),
        NumericWidth::I64 => Some("I64"),
        _ => None,
    }
}

pub(crate) fn normalize_receiver_type<'a>(mut ty: &'a Type, codegen: &TsCodegen<'a>) -> &'a Type {
    loop {
        match ty {
            Type::Ref(_, inner) | Type::Alias(_, inner) => {
                ty = codegen.types.get(*inner);
            }
            // N7e: a float cell (ranged or unranged) is the bare float of its width in every
            // type-driven lookup; only the store/conversion node tells them apart.
            Type::PolicyFloat(_, width) | Type::RangedFloat { width, .. } => {
                return bare_float_type(*width);
            }
            // `lista<b8>` is the byte list the retired `octeti` word named
            // (need 6a13d711): same `Array<number>` carrier, same byte rows.
            Type::Array(element)
                if matches!(
                    codegen.types.get(*element),
                    Type::Bits(radix_types::BitsWidth::B8)
                ) =>
            {
                return &OCTETI_LIST;
            }
            // A fixed-capacity buffer reads as its unbounded counterpart in
            // every type-driven lookup: same carrier, same methods. The
            // capacity is checked only where a value is stored into the cell.
            Type::BoundedString { .. } => return &TEXTUS_VIEW,
            Type::BoundedAscii { .. } => return &ASCII_VIEW,
            Type::BoundedBytes { .. } => return &OCTETI_LIST,
            _ => return ty,
        }
    }
}

/// The byte-list view of `lista<b8>` in type-driven lookups.
static OCTETI_LIST: Type = Type::Primitive(Primitive::Bytes);

/// The text view of `textus<N>` in type-driven lookups.
static TEXTUS_VIEW: Type = Type::Primitive(Primitive::String);

/// The ASCII view of `ascii<N>` in type-driven lookups.
static ASCII_VIEW: Type = Type::Primitive(Primitive::Ascii);

/// The bare float type of `width`, which a float cell reads as.
pub(crate) fn bare_float_type(width: NumericWidth) -> &'static Type {
    static F16: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::F16);
    static BF16: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::BF16);
    static F32: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::F32);
    static F64: Type = Type::SizedNumeric(Primitive::Float, NumericWidth::F64);
    match width {
        NumericWidth::F16 => &F16,
        NumericWidth::BF16 => &BF16,
        NumericWidth::F32 => &F32,
        _ => &F64,
    }
}
