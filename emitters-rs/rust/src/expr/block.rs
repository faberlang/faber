//! Block expression emission.
//!
//! Blocks are the common container used by control flow, loops, closures, and
//! `tempta` fragments. This file deliberately keeps block lowering mechanical:
//! statements are emitted in order, then the optional trailing expression is
//! emitted without forcing a semicolon so Rust can preserve expression-valued
//! blocks when the surrounding construct expects one.

use super::{CodegenError, ExprEmitter, HirBlock, HirExpression, TypeId};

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
