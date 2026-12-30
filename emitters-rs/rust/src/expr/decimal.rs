//! Exact decimal emission (D11.7, delivery rulings 19-20).
//!
//! An unstored decimal computation is emitted as an exact `(i128, u32)`
//! carrier/scale pair through the `faber::dec` runtime helpers; only a
//! store rounds half-even to scale 8 and traps outside the `i64` carrier.
//! Consumers that read a value without storing it (display, comparison,
//! conversion sources, operands of further arithmetic) take the exact pair.

use super::ExprEmitter;
use super::exact_int::helper;
use super::ops::write_narrowed_binary_operand;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::decimal::{
    ExactDecimal, decimal_expr_width, decimal_leaf_scale, exact_decimal, is_decimal_computation,
    yields_exact_decimal_tail,
};
use radix_codegen_shared::runtime_api::{
    DEC_ADD, DEC_CMP, DEC_DIV, DEC_INT, DEC_MUL, DEC_NEG, DEC_OF, DEC_REM, DEC_STORE, DEC_SUB,
};
use radix_hir::{HirBinOp, HirBlock, HirExpression, HirExpressionKind};

/// Whether `expr` is a decimal-typed expression (stored or computed).
pub(super) fn is_decimal(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    decimal_expr_width(expr, emitter.types).is_some()
}

fn exact_abs_receiver<'a>(
    emitter: &ExprEmitter<'_, '_>,
    expr: &'a HirExpression,
) -> Option<&'a HirExpression> {
    if let HirExpressionKind::MethodCall(receiver, name, _, args, _) = &expr.kind
        && args.is_empty()
        && is_decimal(emitter, expr)
        && is_decimal(emitter, receiver)
        && matches!(
            radix_intrinsics::IntrinsicId::from_canonical_key(
                emitter.codegen.interner().resolve(*name)
            ),
            Some(radix_intrinsics::IntrinsicId::Abs)
        )
    {
        Some(receiver)
    } else {
        None
    }
}

/// Whether `expr` is unstored decimal arithmetic. The shared detector owns
/// `abs`/`sqrt` and branch tails, so a branch whose tail is an unstored
/// product's abs counts here too.
pub(super) fn is_computation(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
    is_decimal_computation(expr, emitter.types, emitter.codegen.interner())
        || exact_branching(emitter, expr)
}

/// Whether `expr` is a block, conditional or `discerne` whose branch tails carry unstored
/// decimal arithmetic and that `write_dec_branching` can emit. A `si` with a
/// `cape` handler or without an `else` keeps the stored form.
fn exact_branching(emitter: &ExprEmitter<'_, '_>, expr: &HirExpression) -> bool {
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
    shape && yields_exact_decimal_tail(expr, emitter.types, emitter.codegen.interner())
}

/// Emit a block, conditional or `discerne` as an exact `(i128, u32)` decimal: each branch
/// tail is itself written through `write_dec`, so nothing rounds inside a
/// branch.
fn write_dec_branching(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Block(block) => write_dec_block(emitter, block),
        HirExpressionKind::If {
            cond,
            then_block,
            else_block: Some(else_block),
            ..
        } => {
            emitter.writer.write("if ");
            emitter.expr_unwrapped(cond)?;
            emitter.writer.write(" ");
            write_dec_block(emitter, then_block)?;
            emitter.writer.write(" else ");
            write_dec_block(emitter, else_block)
        }
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => super::control::generate_exact_decimal_match_expr_with_emitter(
            emitter, scrutinees, arms, expr.ty,
        ),
        _ => Err(CodegenError {
            message: "exact decimal branching called for a non-branching expression".to_owned(),
            args: Vec::new(),
        }),
    }
}

/// A block whose tail is the exact pair. Mirrors `generate_block_with_emitter`
/// (breakable scope, per-block hygiene) with the tail written through `write_dec`.
fn write_dec_block(
    emitter: &mut ExprEmitter<'_, '_>,
    block: &HirBlock,
) -> Result<(), CodegenError> {
    let breakable = radix_codegen_shared::breakable::is_breakable(block);
    let mut block_result = Ok(());
    let codegen = emitter.codegen;
    let types = emitter.types;
    let hygiene =
        crate::stmt::LocalUseFacts::collect(&block.statements, block.expr.as_deref(), types);
    let policy = emitter.policy;
    let label = codegen
        .perge_routes()
        .wrapper(block)
        .map(|route| codegen.temp_name('k', route));
    radix_codegen_shared::breakable::write_labeled_breakable_scope(
        block,
        emitter.writer,
        radix_codegen_shared::breakable::BreakableLoopStyle::Rust,
        label.as_deref(),
        |writer| {
            let entered_breakable = breakable && codegen.enter_breakable_scope();
            let mut inner = ExprEmitter::new(codegen, types, writer, policy);
            for stmt in &block.statements {
                block_result = crate::stmt::generate_stmt_with_policy_and_hygiene(
                    inner.codegen,
                    stmt,
                    inner.types,
                    inner.writer,
                    policy,
                    &hygiene,
                );
                if block_result.is_err() {
                    break;
                }
            }
            if block_result.is_ok()
                && let Some(tail) = block.expr.as_deref()
            {
                if breakable {
                    inner.writer.write("break ");
                }
                block_result = write_dec(&mut inner, tail);
                if breakable {
                    inner.writer.newline();
                }
            }
            codegen.leave_breakable_scope(entered_breakable);
        },
    );
    block_result
}

/// Emit `expr` as an exact `(i128, u32)` decimal.
pub(super) fn write_dec(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    if exact_branching(emitter, expr) {
        return write_dec_branching(emitter, expr);
    }
    if let Some(receiver) = exact_abs_receiver(emitter, expr) {
        let temp = emitter.codegen.temp_name('d', expr.id.0);
        emitter.writer.write(&format!("{{ let {temp} = "));
        write_dec(emitter, receiver)?;
        emitter.writer.write(&format!(
            "; if {temp}.0 < 0 {{ {}({temp}) }} else {{ {temp} }} }}",
            helper(&DEC_NEG)?
        ));
        return Ok(());
    }
    match exact_decimal(expr, emitter.types) {
        ExactDecimal::Binary(op, lhs, rhs) => write_dec_binary(emitter, op, lhs, rhs),
        ExactDecimal::Neg(operand) => {
            emitter.writer.write(&format!("{}(", helper(&DEC_NEG)?));
            write_dec(emitter, operand)?;
            emitter.writer.write(")");
            Ok(())
        }
        ExactDecimal::Leaf(leaf) => {
            if decimal_leaf_scale(leaf, emitter.types) == 0 {
                emitter.writer.write(&format!("{}((", helper(&DEC_INT)?));
                write_narrowed_binary_operand(emitter, leaf)?;
                emitter.writer.write(") as i128)");
            } else {
                emitter.writer.write(&format!("{}(", helper(&DEC_OF)?));
                write_narrowed_binary_operand(emitter, leaf)?;
                emitter.writer.write(")");
            }
            Ok(())
        }
    }
}

/// Emit `lhs op rhs` as an exact decimal pair.
pub(super) fn write_dec_binary(
    emitter: &mut ExprEmitter<'_, '_>,
    op: HirBinOp,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    let item = match op {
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
    emitter.writer.write(&format!("{}(", helper(item)?));
    write_dec(emitter, lhs)?;
    emitter.writer.write(", ");
    write_dec(emitter, rhs)?;
    emitter.writer.write(")");
    Ok(())
}

/// Emit `expr` as a stored `i64` carrier: a leaf is already stored, a
/// computation rounds half-even at the store with the trap text of `at`.
pub(super) fn write_stored(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    at: &str,
    inferred: &str,
) -> Result<(), CodegenError> {
    if !is_computation(emitter, expr) {
        return emitter.expr(expr);
    }
    emitter.writer.write(&format!("{}(", helper(&DEC_STORE)?));
    write_dec(emitter, expr)?;
    emitter.writer.write(&format!(", {at:?}, {inferred:?})"));
    Ok(())
}

/// Emit `lhs <cmp> rhs` over exact decimals (`faber::dec::cmp(..) <op> 0`).
pub(super) fn write_comparison(
    emitter: &mut ExprEmitter<'_, '_>,
    operator: &str,
    lhs: &HirExpression,
    rhs: &HirExpression,
) -> Result<(), CodegenError> {
    emitter.writer.write(&format!("({}(", helper(&DEC_CMP)?));
    write_dec(emitter, lhs)?;
    emitter.writer.write(", ");
    write_dec(emitter, rhs)?;
    emitter.writer.write(&format!(") {operator} 0)"));
    Ok(())
}
