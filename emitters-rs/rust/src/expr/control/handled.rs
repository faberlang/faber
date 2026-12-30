//! Handled `fac`/`cape` catch-arm emission.
//!
//! A terminal throw or panic in a catch body is the arm's value (`!`).
//! Emitting a leftover `()` after that divergence makes the arm `()` and
//! conflicts with the success arm (`Ok(ok)` / `return ok`).
//!
//! A non-divergent unit fall-through is different: when the success arm is
//! `Ok(ok)` (`Result<(), E>`), the cape tail must be `Ok(())`, not `()`. When
//! the success arm is a `return`, the cape arm ends with its statements and no
//! tail.

use super::super::{CodegenError, ExprEmitPolicy, ExprEmitter, generate_expr_with_policy};
use crate::RustCodegen;
use crate::stmt::generate_handled_stmt;
use radix_hir::{
    DefId, HirCatch, HirExpression, HirExpressionKind, HirStatement, HirStatementKind,
};
use radix_types::{Primitive, Type, TypeId};

/// Catch `redde` is a function return, not the enclosing handled block's
/// `break 'fac_result Ok(...)`. Nested handled bodies force a result label so
/// local throws stay inside `fac`; keeping that label on the catch would move a
/// non-failable fallback into the parent `Result` and then use it again.
fn catch_arm_policy(outer: ExprEmitPolicy) -> ExprEmitPolicy {
    // `new` seeds `enclosing_fn_failable` from its first argument, so passing
    // `outer.enclosing_fn_failable` already preserves the field; no extra
    // `with_enclosing_fn_failable` call is needed.
    ExprEmitPolicy::new(
        outer.enclosing_fn_failable,
        outer.inside_entrypoint,
        outer.propagation_suppressed,
    )
    .with_async_materialization(outer.async_materialization)
}

/// A handled body that cannot fail leaves typecheck with `ignotum` on the
/// catch binding; the emitted `Err` slot still holds the resolved local error
/// type, so the catch body must be emitted against that concrete type.
fn catch_binding_is_unknown(emitter: &ExprEmitter<'_, '_>, catch: &HirCatch) -> bool {
    catch
        .binding_ty
        .is_none_or(|ty| matches!(emitter.types.get(ty), Type::Primitive(Primitive::Unknown)))
}

pub(in crate::expr) fn write_handled_catch_block(
    emitter: &mut ExprEmitter<'_, '_>,
    catch: &HirCatch,
    exits_loop: bool,
    success_returns: bool,
    fn_tail_value: bool,
    actual_err_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let override_ty = actual_err_ty.filter(|_| catch_binding_is_unknown(emitter, catch));
    let previous = override_ty.map(|ty| {
        emitter
            .codegen
            .replace_binding_type(catch.binding_def_id, ty)
    });
    let result =
        write_handled_catch_block_inner(emitter, catch, exits_loop, success_returns, fn_tail_value);
    if let Some(previous) = previous {
        emitter
            .codegen
            .restore_binding_type(catch.binding_def_id, previous);
    }
    result
}

fn write_handled_catch_block_inner(
    emitter: &mut ExprEmitter<'_, '_>,
    catch: &HirCatch,
    exits_loop: bool,
    success_returns: bool,
    fn_tail_value: bool,
) -> Result<(), CodegenError> {
    let policy = catch_arm_policy(emitter.policy);
    // Function-tail handler whose success arm already returns: a catch body
    // that is only `redde value` is the arm's value, with no braces.
    if fn_tail_value
        && !exits_loop
        && catch_binding_needs_no_rebind(emitter.codegen, catch)
        && let Some(value) = sole_catch_redde_value(catch)
    {
        return crate::stmt::generate_return_value_expr(
            emitter.codegen,
            value,
            emitter.types,
            emitter.writer,
            policy,
        );
    }
    emitter.writer.writeln("{");
    let codegen = emitter.codegen;
    let mut result = Ok(());
    emitter.writer.indented(|writer| {
        // SCR-09P-04 rebind collapse: the match pattern already binds
        // `Err(err)`; re-declaring `let err = err;` is a `redundant_locals`
        // finding. Only a hygiene-renamed binding (resolved name differs from
        // the pattern name) still needs the rebind to map source name →
        // emitted name. A catch body that never reads the binding keeps the
        // pattern binding unused — underscore shaping is SCR-09P-14's.
        if !catch_binding_needs_no_rebind(codegen, catch) {
            writer.write("let ");
            writer.write(
                &emitter
                    .codegen
                    .rust_binding_ident(catch.binding_def_id, catch.binding_name),
            );
            writer.writeln(&format!(" = {};", radix_codegen_shared::hygiene::FAC_ERR));
        }
        let (stmts, tail) =
            catch_arm_stmts_and_tail(&catch.body.statements, catch.body.expr.as_deref());
        for stmt in stmts {
            if result.is_err() {
                return;
            }
            result = generate_handled_stmt(emitter.codegen, stmt, emitter.types, writer, policy);
        }
        if result.is_err() {
            return;
        }
        let divergent = catch_body_is_divergent(&catch.body.statements, catch.body.expr.as_deref());
        if let Some(expr) = tail {
            result =
                generate_expr_with_policy(emitter.codegen, expr, emitter.types, writer, policy);
            if result.is_ok() && exits_loop && !divergent {
                writer.writeln(";");
                write_loop_exit_break(writer, emitter.policy.loop_break_label);
            }
        } else if !divergent {
            if exits_loop {
                // Whole-loop handler: it runs once, then the loop is over. When
                // the body sits inside a labeled lane block or handled loop,
                // target the enclosing loop label so `break` never hits E0695.
                write_loop_exit_break(writer, emitter.policy.loop_break_label);
            } else if emitter.policy.enclosing_fn_failable
                && !emitter.policy.inside_entrypoint
                && !success_returns
            {
                // Success arm is `Ok(ok)` in a failable fn. Bare `()` is E0308.
                // A returning success arm (`return Ok(..)`) diverges, so the
                // handler falls through as `()` and `Ok(())` would leave the
                // match's error type unconstrained (E0282).
                writer.write("Ok(())");
            }
            // Otherwise the arm is the block of statements already written:
            // it is `()` without a trailing `()`.
        }
    });
    result?;
    emitter.writer.write("}");
    Ok(())
}

fn write_loop_exit_break(
    writer: &mut radix_codegen_shared::CodeWriter,
    loop_break_label: Option<&str>,
) {
    if let Some(label) = loop_break_label {
        writer.write("break '");
        writer.write(label);
    } else {
        writer.write("break");
    }
}

/// The pattern already binds `Err(err)`; no `let` rebind is needed when the
/// emitted binding spelling is that fixed hygiene name, or when the catch body
/// never mentions the binding — then the pattern binding is authoritative for
/// the emitted name and re-declaring it would be a `redundant_locals` finding.
fn catch_binding_needs_no_rebind(codegen: &RustCodegen<'_>, catch: &HirCatch) -> bool {
    codegen.rust_binding_ident(catch.binding_def_id, catch.binding_name)
        == radix_codegen_shared::hygiene::FAC_ERR
        || !catch_body_mentions_binding(catch)
}

/// Whether the catch body references the caught binding at all.
fn catch_body_mentions_binding(catch: &HirCatch) -> bool {
    struct BindingUse {
        def_id: DefId,
        found: bool,
    }
    impl radix_hir::visit::HirVisitor for BindingUse {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(&expr.kind, HirExpressionKind::Path(def_id) if *def_id == self.def_id) {
                self.found = true;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut usage = BindingUse {
        def_id: catch.binding_def_id,
        found: false,
    };
    for stmt in &catch.body.statements {
        radix_hir::visit::HirVisitor::visit_stmt(&mut usage, stmt);
        if usage.found {
            return true;
        }
    }
    if let Some(expr) = catch.body.expr.as_deref() {
        radix_hir::visit::HirVisitor::visit_expr(&mut usage, expr);
    }
    usage.found
}

/// The value of a catch body that is exactly `redde value`.
fn sole_catch_redde_value(catch: &HirCatch) -> Option<&HirExpression> {
    if catch.body.expr.is_some() {
        return None;
    }
    match catch.body.statements.as_slice() {
        [stmt] => match &stmt.kind {
            HirStatementKind::Return(Some(value)) => Some(value),
            _ => None,
        },
        _ => None,
    }
}

/// Whether a plain (non-breakable) handled body ends in a statement-level
/// throw, so its labeled block never reaches a success value.
pub(in crate::expr) fn handled_body_ends_in_throw(body: &radix_hir::HirBlock) -> bool {
    !radix_codegen_shared::breakable::is_breakable(body)
        && body.expr.is_none()
        && body.statements.last().is_some_and(|stmt| {
            matches!(
                &stmt.kind,
                HirStatementKind::Expr(expr)
                    if matches!(
                        expr.kind,
                        HirExpressionKind::Throw(_) | HirExpressionKind::Panic(_)
                    )
            )
        })
}

/// Whether a guarded handled body never completes normally because every path
/// ends in a throw or panic. Conservative: a nested catch (`then_catch`) can
/// resolve the throw locally and resume, so it is never counted, and `redde`
/// is not a throw (the Ok arm of a `redde` body can still be reached in
/// loop-exit shapes).
pub(in crate::expr) fn handled_body_always_throws(body: &radix_hir::HirBlock) -> bool {
    block_always_throws(&body.statements, body.expr.as_deref())
}

fn block_always_throws(statements: &[HirStatement], expr: Option<&HirExpression>) -> bool {
    statements.iter().any(|stmt| match &stmt.kind {
        HirStatementKind::Expr(expr) => expr_always_throws(expr),
        _ => false,
    }) || expr.is_some_and(expr_always_throws)
}

fn expr_always_throws(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Throw(_) | HirExpressionKind::Panic(_) => true,
        HirExpressionKind::Block(block) => {
            block_always_throws(&block.statements, block.expr.as_deref())
        }
        HirExpressionKind::If {
            then_block,
            then_catch: None,
            else_block: Some(else_block),
            ..
        } => {
            block_always_throws(&then_block.statements, then_block.expr.as_deref())
                && block_always_throws(&else_block.statements, else_block.expr.as_deref())
        }
        _ => false,
    }
}

fn catch_arm_stmts_and_tail<'a>(
    statements: &'a [HirStatement],
    expr: Option<&'a HirExpression>,
) -> (&'a [HirStatement], Option<&'a HirExpression>) {
    if let Some(expr) = expr {
        return (statements, Some(expr));
    }
    match statements.split_last() {
        Some((last, rest)) => match &last.kind {
            HirStatementKind::Expr(expr) if expr_is_divergent(expr) => (rest, Some(expr)),
            _ => (statements, None),
        },
        None => (statements, None),
    }
}

fn catch_body_is_divergent(statements: &[HirStatement], expr: Option<&HirExpression>) -> bool {
    statements.iter().any(stmt_is_divergent) || expr.is_some_and(expr_is_divergent)
}

fn stmt_is_divergent(stmt: &HirStatement) -> bool {
    match &stmt.kind {
        HirStatementKind::Return(_) => true,
        HirStatementKind::Expr(expr) => expr_is_divergent(expr),
        _ => false,
    }
}

fn expr_is_divergent(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Throw(_) | HirExpressionKind::Panic(_) => true,
        HirExpressionKind::Block(block) => {
            catch_body_is_divergent(&block.statements, block.expr.as_deref())
        }
        HirExpressionKind::If {
            then_block,
            else_block: Some(else_block),
            ..
        } => {
            catch_body_is_divergent(&then_block.statements, then_block.expr.as_deref())
                && catch_body_is_divergent(&else_block.statements, else_block.expr.as_deref())
        }
        HirExpressionKind::Match { arms, .. } if !arms.is_empty() => {
            arms.iter().all(|arm| expr_is_divergent(&arm.body))
        }
        _ => false,
    }
}
