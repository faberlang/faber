//! Branch and option-shaped `si` expression lowering.
//!
//! Owns `if` expression codegen including option-shaped branch detection and
//! `Some`/`None` wrapping. Enters a condition and then/else blocks; emits
//! Rust `if`/`else` source.

use super::super::narrow_shadow::{null_check_target, with_narrow_shadow};
use super::{
    CodegenError, ExprEmitter, HirBlock, HirExpression, HirExpressionKind, HirLiteral, Primitive,
    RustCodegen, Type, TypeId, TypeTable, generate_block_with_emitter_as_type, type_from_id,
};
use crate::stmt::generate_handled_stmt;
use radix_hir::HirCatch;

pub(in crate::expr) fn generate_if_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    cond: &HirExpression,
    then: &HirBlock,
    then_catch: Option<&HirCatch>,
    else_: Option<&HirBlock>,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let option_shaped = if_result_is_option(result_ty, emitter.types);
    if let radix_hir::HirExpressionKind::PolicyTest {
        param,
        member,
        negated,
        ..
    } = &cond.kind
    {
        let actual = emitter.codegen.policy_binding(*param).ok_or_else(|| {
            CodegenError::not_yet("compile-time policy test has no Rust binding", vec![])
        })?;
        let selected = if (actual == *member) != *negated {
            Some(then)
        } else {
            else_
        };
        if let Some(block) = selected {
            return generate_if_branch_block_with_emitter(
                emitter,
                block,
                then_catch.filter(|_| (actual == *member) != *negated),
                option_shaped,
                result_ty,
            );
        }
        emitter.writer.write("()");
        return Ok(());
    }

    // A plain `x != nihil` test is emitted as the pattern `if let Some(x) = &x`
    // so the narrowed reads in the then-branch need no `.unwrap()`.
    if then_catch.is_none()
        && let Some(def_id) = null_check_target(emitter.codegen, emitter.types, cond, true)
    {
        let name = emitter.codegen.resolve_def(def_id).to_owned();
        let rebound = with_narrow_shadow(emitter, def_id, |emitter| {
            emitter.writer.write("if let Some(");
            emitter.writer.write(&name);
            emitter.writer.write(") = &");
            emitter.writer.write(&name);
            emitter.writer.write(" ");
            generate_if_branch_block_with_emitter(emitter, then, None, option_shaped, result_ty)
        })?;
        if rebound {
            if let Some(else_block) = else_ {
                emitter.writer.write(" else ");
                generate_if_branch_block_with_emitter(
                    emitter,
                    else_block,
                    None,
                    option_shaped,
                    result_ty,
                )?;
            }
            return Ok(());
        }
    }

    emitter.writer.write("if ");
    emitter.expr_unwrapped(cond)?;
    emitter.writer.write(" ");
    generate_if_branch_block_with_emitter(emitter, then, then_catch, option_shaped, result_ty)?;
    if let Some(else_block) = else_ {
        emitter.writer.write(" else ");
        generate_if_branch_block_with_emitter(emitter, else_block, None, option_shaped, result_ty)?;
    }
    Ok(())
}

fn if_result_is_option(result_ty: Option<TypeId>, types: &TypeTable) -> bool {
    result_ty.is_some_and(|ty| matches!(type_from_id(ty, types), Type::Option(_)))
}

fn generate_if_branch_block_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    block: &HirBlock,
    catch: Option<&HirCatch>,
    option_shaped: bool,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if let Some(catch) = catch {
        return generate_handled_branch_block_with_emitter(emitter, block, catch, option_shaped);
    }

    if option_shaped {
        return generate_option_branch_block_with_emitter(emitter, block);
    }

    generate_block_with_emitter_as_type(emitter, block, result_ty)
}

pub(in crate::expr) fn generate_handled_branch_block_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    block: &HirBlock,
    catch: &HirCatch,
    option_shaped: bool,
) -> Result<(), CodegenError> {
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy;
    let mut result = Ok(());

    let wrap_option = option_shaped
        && !block.expr.as_ref().is_some_and(|expr| {
            option_branch_expr_produces_option(emitter.codegen, expr, emitter.types)
        });

    emitter.writer.writeln("{");
    emitter.writer.indented(|writer| {
        let mut inner_emitter = ExprEmitter::new(codegen, types, writer, policy);
        if wrap_option {
            inner_emitter.writer.write("Some(");
        }
        result = super::super::generate_handled_expr_with_emitter(
            &mut inner_emitter,
            None,
            block,
            catch,
        );
        if result.is_ok() && wrap_option {
            inner_emitter.writer.write(")");
        }
        if result.is_ok() {
            inner_emitter.writer.newline();
        }
    });
    result?;
    emitter.writer.write("}");
    Ok(())
}

fn generate_option_branch_block_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    block: &HirBlock,
) -> Result<(), CodegenError> {
    emitter.writer.writeln("{");
    let mut result = Ok(());
    let codegen = emitter.codegen;
    let types = emitter.types;
    let policy = emitter.policy;
    emitter.writer.indented(|writer| {
        let mut inner_emitter = ExprEmitter::new(codegen, types, writer, policy);
        for stmt in &block.statements {
            if let Err(err) = generate_handled_stmt(
                inner_emitter.codegen,
                stmt,
                inner_emitter.types,
                inner_emitter.writer,
                policy,
            ) {
                result = Err(err);
                return;
            }
        }
        if let Some(expr) = &block.expr {
            if let Err(err) = generate_option_branch_expr_with_emitter(&mut inner_emitter, expr) {
                result = Err(err);
                return;
            }
            inner_emitter.writer.newline();
        }
    });
    result?;
    emitter.writer.write("}");
    Ok(())
}

pub(in crate::expr) fn generate_option_branch_expr_with_emitter(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    if option_branch_expr_produces_option(emitter.codegen, expr, emitter.types) {
        emitter.expr(expr)?;
        if matches!(expr.kind, HirExpressionKind::Path(_)) {
            emitter.writer.write(".clone()");
        }
        return Ok(());
    }

    emitter.writer.write("Some(");
    if super::super::expr_requires_narrowed_option_unwrap(emitter.codegen, emitter.types, expr) {
        emitter.generate_narrowed_owned(expr)?;
    } else {
        emitter.expr_unwrapped(expr)?;
        if matches!(expr.kind, HirExpressionKind::Literal(HirLiteral::String(_))) {
            super::super::literal::write_owned_text_suffix(emitter.writer);
        } else if matches!(
            expr.kind,
            HirExpressionKind::Path(_)
                | HirExpressionKind::Field(..)
                | HirExpressionKind::Index(..)
        ) && !expr.ty.is_some_and(|ty| {
            super::super::collection::type_is_trivially_copy_for_move(ty, emitter.types)
        }) {
            emitter.writer.write(super::super::owned_clone_suffix(
                emitter.codegen,
                expr,
                emitter.types,
            ));
        }
    }
    emitter.writer.write(")");
    Ok(())
}

pub(in crate::expr) fn option_branch_expr_produces_option(
    codegen: &RustCodegen<'_>,
    expr: &HirExpression,
    types: &TypeTable,
) -> bool {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Nil)
        | HirExpressionKind::OptionalChain(_, _)
        | HirExpressionKind::If { .. } => true,
        HirExpressionKind::Path(def_id) => {
            codegen.binding_type(*def_id).or(expr.ty).is_some_and(|ty| {
                matches!(
                    type_from_id(ty, types),
                    Type::Option(_) | Type::Primitive(Primitive::None)
                )
            })
        }
        HirExpressionKind::Call(..)
        | HirExpressionKind::MethodCall(..)
        | HirExpressionKind::Field(_, _)
        | HirExpressionKind::Index(_, _) => {
            super::super::expr_may_already_produce_option(codegen, expr, types)
        }
        HirExpressionKind::Reduction { .. } => {
            super::super::expr_may_already_produce_option(codegen, expr, types)
        }
        _ => false,
    }
}
