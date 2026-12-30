//! Block expression emission.
//!
//! Blocks are the common container used by control flow, loops, closures, and
//! `tempta` fragments. This file deliberately keeps block lowering mechanical:
//! statements are emitted in order, then the optional trailing expression is
//! emitted without forcing a semicolon so Rust can preserve expression-valued
//! blocks when the surrounding construct expects one.

use super::{CodegenError, ExprEmitter, HirBlock, HirExpression, TypeId};
use radix_codegen_shared::for_guards::{ForGuardView, SYNTHETIC_GUARD_IF_ID};
use radix_hir::{HirLoopGuard, HirLoopGuardPolarity, HirStatement, HirStatementKind, HirUnOp};

pub(super) fn generate_block_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    block: &HirBlock,
) -> Result<(), CodegenError> {
    generate_block_with_emitter_as_type(emitter, block, None)
}

pub(super) fn generate_block_with_emitter_as_type(
    emitter: &mut ExprEmitter<'_, '_>,
    block: &HirBlock,
    tail_target_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let breakable = radix_codegen_shared::breakable::is_breakable(block);
    let mut block_result = Ok(());
    let codegen = emitter.codegen;
    // SCR-09P-04 wiring (deviation note in the unit receipt): a block
    // expression is its own binding scope, so whole-block hygiene facts feed
    // the statement loop below.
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
            let carried = codegen.enter_carried_body(block.span);
            if let Some(next_label) = &carried.next_label {
                writer.writeln(&format!("'{next_label}: {{"));
                writer.indent();
            }
            let mut inner_emitter = ExprEmitter::new(codegen, types, writer, policy);
            for (index, stmt) in block.statements.iter().enumerate() {
                if block_result.is_err() {
                    break;
                }
                block_result = super::super::stmt::generate_stmt_sequence_item(
                    inner_emitter.codegen,
                    stmt,
                    &block.statements[..index],
                    block.statements.get(index + 1),
                    inner_emitter.types,
                    inner_emitter.writer,
                    policy,
                    false,
                    Some(&hygiene),
                );
            }
            if block_result.is_ok()
                && let Some(expr) = block.expr.as_deref()
            {
                if breakable {
                    inner_emitter.writer.write("break ");
                }
                block_result = write_block_tail_expr(&mut inner_emitter, expr, tail_target_ty);
                if breakable {
                    inner_emitter.writer.newline();
                }
            }
            if carried.next_label.is_some() {
                writer.ensure_line_start();
                writer.dedent();
                writer.writeln("}");
            }
            codegen.leave_carried_body(carried);
        },
    );
    block_result
}

fn write_block_tail_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    tail_target_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if let Some(target_ty) = tail_target_ty {
        let should_clone = matches!(expr.kind, super::HirExpressionKind::Path(_))
            && !matches!(
                super::type_from_id(target_ty, emitter.types),
                super::Type::Primitive(super::Primitive::None)
            )
            && !super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, expr)
            && super::use_site_ownership(emitter, expr) != super::UseSiteOwnership::BorrowedText
            && match super::planned_clone_at(emitter.codegen, expr.id)? {
                Some(planned) => planned,
                None => super::path_value_clones_on_transfer(emitter.codegen, expr, emitter.types),
            };
        emitter.expr_as_type(expr, target_ty)?;
        if should_clone {
            emitter.writer.write(super::owned_clone_suffix(
                emitter.codegen,
                expr,
                emitter.types,
            ));
        }
        Ok(())
    } else {
        emitter.expr(expr)
    }
}

/// Emit a borrowed [`ForGuardView`] as a braced Rust block without cloning
/// prelude statements, guard/filter expressions, or nested loop tails.
pub(super) fn generate_for_guard_view_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    view: ForGuardView<'_>,
) -> Result<(), CodegenError> {
    if let Some(block) = view.as_unguarded_block() {
        return generate_block_with_emitter(emitter, block);
    }
    let codegen = emitter.codegen;
    let types = emitter.types;
    let hygiene = crate::stmt::LocalUseFacts::collect_for_guard_view(view, types);
    let policy = emitter.policy;
    let mut block_result = Ok(());
    emitter.writer.writeln("{");
    emitter.writer.indented(|writer| {
        let carried = codegen.enter_carried_body(view.body.span);
        if let Some(next_label) = &carried.next_label {
            writer.writeln(&format!("'{next_label}: {{"));
            writer.indent();
        }
        let mut inner_emitter = ExprEmitter::new(codegen, types, writer, policy);
        block_result = generate_for_guard_view_inner(&mut inner_emitter, view, Some(&hygiene));
        if carried.next_label.is_some() {
            writer.ensure_line_start();
            writer.dedent();
            writer.writeln("}");
        }
        codegen.leave_carried_body(carried);
    });
    emitter.writer.write("}");
    block_result
}

/// Emit a [`ForGuardView`]'s statements without an enclosing block.
pub(super) fn generate_for_guard_view_statements(
    emitter: &mut ExprEmitter<'_, '_>,
    view: ForGuardView<'_>,
) -> Result<(), CodegenError> {
    let policy = emitter.policy.with_loop_break_label(None);
    let saved = emitter.policy;
    emitter.policy = policy;
    let hygiene = crate::stmt::LocalUseFacts::collect_for_guard_view(view, emitter.types);
    let result = generate_for_guard_view_inner(emitter, view, Some(&hygiene));
    emitter.policy = saved;
    result
}

/// Emit a [`ForGuardView`]'s prelude, guard, and filter/tail statements in
/// evaluation order using the provided hygiene facts (or `None` in handled
/// loop bodies, matching `generate_handled_stmt`).
pub(super) fn generate_for_guard_view_inner(
    emitter: &mut ExprEmitter<'_, '_>,
    view: ForGuardView<'_>,
    hygiene: Option<&crate::stmt::LocalUseFacts>,
) -> Result<(), CodegenError> {
    for (index, stmt) in view.prelude.iter().enumerate() {
        super::super::stmt::generate_stmt_sequence_item(
            emitter.codegen,
            stmt,
            &view.prelude[..index],
            view.prelude.get(index + 1),
            emitter.types,
            emitter.writer,
            emitter.policy,
            false,
            hygiene,
        )?;
    }

    if let Some(guard) = view.guard {
        let break_block = view.guard_break_block().expect("guard present");
        generate_guard_if_stmt(emitter, guard, &break_block, view.loop_ty, hygiene)?;
        emitter.writer.ensure_line_start();
    }

    if let Some(filter) = view.filter {
        generate_filter_if_stmt(emitter, filter, view)?;
        emitter.writer.ensure_line_start();
        return Ok(());
    }

    for (index, stmt) in view.tail_statements.iter().enumerate() {
        let preceding: &[HirStatement] = if view.guard.is_some() {
            &view.tail_statements[..index]
        } else {
            &view.body.statements[..view.prelude.len() + index]
        };
        super::super::stmt::generate_stmt_sequence_item(
            emitter.codegen,
            stmt,
            preceding,
            view.tail_statements.get(index + 1),
            emitter.types,
            emitter.writer,
            emitter.policy,
            false,
            hygiene,
        )?;
    }
    if let Some(expr) = view.tail_expr {
        emitter.expr(expr)?;
    }
    Ok(())
}

/// Emit the synthetic `if !<cond> { break }` (`while`) or `if <cond> { break }`
/// (`until`) guard statement without cloning `guard.cond`.
pub(super) fn generate_guard_if_stmt(
    emitter: &mut ExprEmitter<'_, '_>,
    guard: &HirLoopGuard,
    break_block: &HirBlock,
    loop_ty: Option<TypeId>,
    hygiene: Option<&crate::stmt::LocalUseFacts>,
) -> Result<(), CodegenError> {
    if guard.polarity == HirLoopGuardPolarity::Until
        && let Some(uses) = hygiene.and_then(|h| h.guard_uses(SYNTHETIC_GUARD_IF_ID))
        && super::narrow_shadow::try_generate_nil_guard_rebinding(
            emitter.codegen,
            emitter.types,
            emitter.writer,
            emitter.policy,
            &guard.cond,
            break_block,
            uses,
        )?
    {
        return Ok(());
    }
    match guard.polarity {
        HirLoopGuardPolarity::While => {
            emitter.writer.write("if ");
            super::ops::generate_unary_expr_with_emitter(
                emitter,
                HirUnOp::Not,
                &guard.cond,
                guard.cond.ty,
                false,
            )?;
            emitter.writer.write(" ");
            generate_block_with_emitter_as_type(emitter, break_block, loop_ty)
        }
        HirLoopGuardPolarity::Until => super::control::generate_if_expr_with_emitter(
            emitter,
            &guard.cond,
            break_block,
            None,
            None,
            loop_ty,
        ),
    }
}

/// Emit the synthetic `if <filter> { <tail> }` wrapper directly from
/// borrowed slices without cloning the tail statements or expression.
pub(super) fn generate_filter_if_stmt(
    emitter: &mut ExprEmitter<'_, '_>,
    filter: &HirExpression,
    view: ForGuardView<'_>,
) -> Result<(), CodegenError> {
    let option_shaped = view.loop_ty.is_some_and(|ty| {
        matches!(
            super::type_from_id(ty, emitter.types),
            super::Type::Option(_)
        )
    });
    if let Some(def_id) =
        super::narrow_shadow::null_check_target(emitter.codegen, emitter.types, filter, true)
    {
        let name = emitter.codegen.resolve_def(def_id).to_owned();
        let rebound = super::narrow_shadow::with_narrow_shadow(emitter, def_id, |emitter| {
            emitter.writer.write("if let Some(");
            emitter.writer.write(&name);
            emitter.writer.write(") = &");
            emitter.writer.write(&name);
            emitter.writer.write(" ");
            generate_filter_then_block(emitter, view, option_shaped)
        })?;
        if rebound {
            return Ok(());
        }
    }
    emitter.writer.write("if ");
    emitter.expr_unwrapped(filter)?;
    emitter.writer.write(" ");
    generate_filter_then_block(emitter, view, option_shaped)
}

fn generate_filter_then_block(
    emitter: &mut ExprEmitter<'_, '_>,
    view: ForGuardView<'_>,
    option_shaped: bool,
) -> Result<(), CodegenError> {
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy;
    if option_shaped {
        let mut result = Ok(());
        emitter.writer.writeln("{");
        emitter.writer.indented(|writer| {
            let mut inner = ExprEmitter::new(codegen, types, writer, policy);
            for stmt in view.tail_statements {
                if let Err(err) = super::super::stmt::generate_handled_stmt(
                    inner.codegen,
                    stmt,
                    inner.types,
                    inner.writer,
                    inner.policy,
                ) {
                    result = Err(err);
                    return;
                }
            }
            if let Some(expr) = view.tail_expr {
                let already_option = super::control::option_branch_expr_produces_option(
                    inner.codegen,
                    expr,
                    inner.types,
                );
                if already_option {
                    result = inner.expr(expr);
                } else {
                    inner.writer.write("Some(");
                    result = inner.expr(expr);
                    if result.is_ok() {
                        inner.writer.write(")");
                    }
                }
                if result.is_ok() {
                    inner.writer.newline();
                }
            } else {
                inner.writer.writeln("None");
            }
        });
        emitter.writer.write("}");
        return result;
    }

    let breakable = view.body.breakable.is_some();
    let may_exit_early = breakable
        && (slice_contains_rumpe(view.tail_statements, view.tail_expr)
            || !radix_codegen_shared::breakable::perge_sites(view.tail_statements, view.tail_expr)
                .is_empty());
    let mut block_result = Ok(());
    let hygiene = crate::stmt::LocalUseFacts::collect(view.tail_statements, view.tail_expr, types);
    if breakable && may_exit_early {
        emitter.writer.writeln("loop {");
    } else {
        emitter.writer.writeln("{");
    }
    emitter.writer.indented(|writer| {
        let carried = codegen.enter_carried_body(view.body.span);
        if let Some(next_label) = &carried.next_label {
            writer.writeln(&format!("'{next_label}: {{"));
            writer.indent();
        }
        let mut inner = ExprEmitter::new(codegen, types, writer, policy);
        for (index, stmt) in view.tail_statements.iter().enumerate() {
            if block_result.is_err() {
                break;
            }
            block_result = super::super::stmt::generate_stmt_sequence_item(
                inner.codegen,
                stmt,
                &view.tail_statements[..index],
                view.tail_statements.get(index + 1),
                inner.types,
                inner.writer,
                policy,
                false,
                Some(&hygiene),
            );
        }
        if block_result.is_ok()
            && let Some(expr) = view.tail_expr
        {
            if breakable {
                inner.writer.write("break ");
            }
            block_result = write_block_tail_expr(&mut inner, expr, view.loop_ty);
            if breakable {
                inner.writer.newline();
            }
        }
        if carried.next_label.is_some() {
            writer.ensure_line_start();
            writer.dedent();
            writer.writeln("}");
        }
        codegen.leave_carried_body(carried);
        if block_result.is_ok()
            && breakable
            && may_exit_early
            && slice_needs_fallthrough_break(view.tail_statements, view.tail_expr)
        {
            writer.ensure_line_start();
            writer.writeln("break;");
        }
    });
    emitter.writer.write("}");
    block_result
}

fn slice_contains_rumpe(statements: &[HirStatement], tail: Option<&HirExpression>) -> bool {
    struct Found(bool);
    impl radix_hir::visit::HirVisitor for Found {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if self.0 {
                return;
            }
            if matches!(stmt.kind, HirStatementKind::Break(None)) {
                self.0 = true;
                return;
            }
            radix_hir::visit::walk_stmt(self, stmt);
        }
    }
    let mut found = Found(false);
    for stmt in statements {
        radix_hir::visit::HirVisitor::visit_stmt(&mut found, stmt);
    }
    if let Some(expr) = tail {
        radix_hir::visit::HirVisitor::visit_expr(&mut found, expr);
    }
    found.0
}

fn slice_needs_fallthrough_break(
    statements: &[HirStatement],
    tail: Option<&HirExpression>,
) -> bool {
    let immediate_rumpe = statements.len() == 1
        && matches!(statements[0].kind, HirStatementKind::Break(None))
        && tail.is_none();
    if immediate_rumpe {
        return false;
    }
    if !radix_codegen_shared::breakable::perge_sites(statements, tail).is_empty() {
        return true;
    }
    !matches!(
        statements.last().map(|stmt| &stmt.kind),
        Some(HirStatementKind::Return(Some(_)))
    )
}
