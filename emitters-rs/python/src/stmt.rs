//! Statement and block emission for the Python HIR floor.

use crate::PythonCodegen;
use crate::error::not_yet;
use crate::expr::{generate_control_stmt, generate_expr, is_statement_form};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{HirBlock, HirExpressionKind, HirStatement, HirStatementKind};
use radix_intrinsics::IntrinsicId;

/// Whether a block is only a tail expression (legal in Python value position).
#[must_use]
pub(crate) fn block_is_expr_only(block: &HirBlock) -> bool {
    block.statements.is_empty()
}

/// Whether an expression is a two-armed conditional whose arms are only tail
/// values (`c ✓ a ✗ b`): Python writes it as `a if c else b` even in return
/// position.
#[must_use]
fn is_value_conditional(expr: &radix_hir::HirExpression) -> bool {
    matches!(
        &expr.kind,
        radix_hir::HirExpressionKind::If {
            then_block,
            then_catch: None,
            else_block: Some(else_block),
            ..
        } if block_is_expr_only(then_block) && block_is_expr_only(else_block)
    )
}

/// Emit a Python suite from an HIR block.
///
/// # Errors
///
/// Returns [`CodegenError`] when any statement is outside the frozen floor.
pub fn generate_block(
    codegen: &PythonCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let carried = codegen.enter_carried_body(block.span)?;
    if let Some((helper, stop_flag, carry_def, acc, suspends)) = carried.step_helper.clone() {
        writer.writeln(&format!("{stop_flag} = False"));
        if suspends {
            writer.writeln(&format!("async def {helper}():"));
        } else {
            writer.writeln(&format!("def {helper}():"));
        }
        writer.indent();
        writer.writeln(&format!("nonlocal {acc}, {stop_flag}"));
        let result =
            crate::closure::write_captured_block_write_decls(codegen, block, &[carry_def], writer)
                .and_then(|()| generate_block_inner(codegen, block, writer));
        writer.dedent();
        codegen.leave_carried_body(carried);
        result?;
        if suspends {
            writer.writeln(&format!("await {helper}()"));
        } else {
            writer.writeln(&format!("{helper}()"));
        }
        writer.writeln(&format!("if {stop_flag}:"));
        writer.indent();
        writer.writeln(&format!("return {acc}"));
        writer.dedent();
        return Ok(());
    }
    let result = generate_block_inner(codegen, block, writer);
    codegen.leave_carried_body(carried);
    result
}

fn generate_block_inner(
    codegen: &PythonCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if block.statements.is_empty() && block.expr.is_none() {
        writer.writeln("pass");
        return Ok(());
    }
    for stmt in &block.statements {
        generate_stmt(codegen, stmt, writer)?;
    }
    if let Some(tail) = block.expr.as_deref() {
        crate::closure::hoist(codegen, Some(tail), writer)?;
        if is_statement_form(tail) {
            generate_control_stmt(codegen, tail, writer)?;
        } else {
            writer.write("return ");
            generate_expr(codegen, tail, writer)?;
            writer.newline();
        }
    }
    Ok(())
}

fn generate_stmt(
    codegen: &PythonCodegen<'_>,
    stmt: &HirStatement,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &stmt.kind {
        HirStatementKind::Local(local) => {
            crate::closure::hoist(codegen, local.init.as_ref(), writer)?;
            if local.runtime_provided {
                // The entry's argument list is the process argv without the program.
                let is_args = local.ty.is_some_and(|ty| {
                    matches!(
                        codegen.types.get(crate::arith::peel(codegen, ty)),
                        radix_types::Type::Array(element)
                            if matches!(
                                codegen.types.get(crate::arith::peel(codegen, *element)),
                                radix_types::Type::Primitive(radix_types::Primitive::String)
                            )
                    )
                });
                if !is_args {
                    // A function modifier (`errata`, `optiones`) binds a value the
                    // runtime does not carry: the reference leaves it
                    // uninitialized too, so a declaration-only module still
                    // emits. Emitting nothing keeps the body as written; a
                    // reference to it fails loudly at run time.
                    return Ok(());
                }
                writer.write(codegen.resolve_def(local.def_id)?);
                writer.writeln(" = __import__(\"sys\").argv[1:]");
                return Ok(());
            }
            let name = codegen.resolve_def(local.def_id)?.to_owned();
            let narrowed_await = local.await_store_init(codegen.types);
            let is_vector = local.ty.is_some_and(|ty| {
                matches!(
                    crate::arith::peel_type(codegen, ty),
                    radix_types::Type::Vector(..)
                )
            });
            let is_matrix = local.ty.is_some_and(|ty| {
                matches!(
                    crate::arith::peel_type(codegen, ty),
                    radix_types::Type::Matrix(..)
                )
            });
            // A `mut` argument in the initializer carries its caller writeback
            // as a follow-up statement; the box setup must precede the
            // binding, so this row owns the whole statement.
            if let Some(init) = local.init.as_ref()
                && narrowed_await.is_none()
                && !local.is_await
                && !local.ty.is_some_and(|ty| codegen.types.is_copy_view(ty))
                && let Some(call) = mut_arg_call(init)
            {
                write_mut_arg_call(
                    codegen,
                    init.id,
                    &call,
                    Some((&name, is_vector, is_matrix)),
                    writer,
                )?;
                return Ok(());
            }
            if let Some(init) = local.init.as_ref()
                && matches!(init.kind, HirExpressionKind::ConversionAssign { .. })
            {
                generate_expr(codegen, init, writer)?;
                writer.newline();
                return Ok(());
            }
            writer.write(&name);
            writer.write(" = ");
            if let Some(init) = narrowed_await.as_ref().or(local.init.as_ref()) {
                if local.ty.is_some_and(|ty| codegen.types.is_copy_view(ty)) {
                    // `copy` bind (D-6): deep duplicate at initialization.
                    writer.write(crate::decl::DEEP_COPY);
                    writer.write("(");
                    generate_expr(codegen, init, writer)?;
                    writer.write(")");
                } else {
                    if is_matrix {
                        writer.write("_faber_matrix_copy(");
                    } else if is_vector {
                        // Vectors are value types: copying on bind prevents aliasing.
                        writer.write("list(");
                    }
                    // A narrowing await-binding's init carries its own `await`.
                    if local.is_await && narrowed_await.is_none() {
                        crate::expr::write_await(codegen, init, writer)?;
                    } else {
                        generate_expr(codegen, init, writer)?;
                    }
                    if is_vector || is_matrix {
                        writer.write(")");
                    }
                }
            } else {
                writer.write("None");
            }
            writer.newline();
        }
        HirStatementKind::Expr(expr) => {
            crate::closure::hoist(codegen, Some(expr), writer)?;
            if let HirExpressionKind::Yield(inner) = &expr.kind {
                writer.write("yield ");
                generate_expr(codegen, inner, writer)?;
                writer.newline();
            } else if let Some(call) = mut_arg_call(expr) {
                write_mut_arg_call(codegen, expr.id, &call, None, writer)?;
            } else if let HirExpressionKind::MethodCall(recv, name, _, args, None) = &expr.kind
                && crate::expr::is_tensor_receiver(codegen, recv)
                && crate::intrinsic::canonical_id(codegen.resolve_symbol(*name))
                    == Some(IntrinsicId::Fill)
                && args.len() == 1
            {
                generate_expr(codegen, recv, writer)?;
                writer.write(".reple(");
                generate_expr(codegen, &args[0].expr, writer)?;
                writer.writeln(")");
            } else if is_statement_form(expr) {
                generate_control_stmt(codegen, expr, writer)?;
            } else {
                generate_expr(codegen, expr, writer)?;
                writer.newline();
            }
        }
        HirStatementKind::ReturnThread(_) => {
            return Err(crate::error::return_thread_lowering_pending());
        }
        HirStatementKind::ReduceNext(value) => {
            let Some(context) = codegen.carried_step_snapshot().filter(|ctx| ctx.in_body) else {
                return Err(
                    radix_codegen_shared::carried_reduce_target_unsupported_named("python"),
                );
            };
            let self_assign =
                matches!(value.kind, HirExpressionKind::Path(def) if def == context.carry);
            if !self_assign {
                crate::closure::hoist(codegen, Some(value), writer)?;
                let target = codegen.resolve_def(context.carry)?;
                crate::reduction::write_carried_state_store(
                    codegen, target, context.ty, value, writer,
                )?;
            }
            if context.step_stop_flag.is_some() {
                writer.writeln("return");
            } else {
                writer.writeln("continue");
            }
        }
        HirStatementKind::ReduceStop => {
            let Some(context) = codegen.carried_step_snapshot().filter(|ctx| ctx.in_body) else {
                return Err(
                    radix_codegen_shared::carried_reduce_target_unsupported_named("python"),
                );
            };
            if let Some(stop_flag) = context.step_stop_flag.as_deref() {
                writer.writeln(&format!("{stop_flag} = True"));
                writer.writeln("return");
            } else {
                writer.writeln(&format!("return {}", codegen.resolve_def(context.carry)?));
            }
        }
        HirStatementKind::UnsupportedReduceStop => {
            return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("python"));
        }
        HirStatementKind::Return(value) => {
            crate::closure::hoist(codegen, value.as_ref(), writer)?;
            if let Some(value) = value {
                if is_statement_form(value) && !is_value_conditional(value) {
                    return Err(not_yet(
                        "return_control",
                        "control-flow expression in return position",
                    ));
                }
                writer.write("return ");
                generate_expr(codegen, value, writer)?;
                writer.newline();
            } else {
                writer.writeln("return");
            }
        }
        HirStatementKind::Break(None) => writer.writeln("break"),
        HirStatementKind::Break(Some(_)) | HirStatementKind::Continue(Some(_)) => {
            return Err(radix_codegen_shared::targeted_control_target_unsupported_named("python"));
        }
        HirStatementKind::Continue(None) => writer.writeln("continue"),
        HirStatementKind::Pass => writer.writeln("pass"),
        HirStatementKind::IncDec(inc_dec) => {
            crate::store::generate_inc_dec(codegen, stmt, inc_dec, writer)?;
        }
        HirStatementKind::Guard(custodi) => {
            // Each clause is an early exit: the clauses run in source order.
            for clause in &custodi.clauses {
                crate::closure::hoist(codegen, Some(&clause.cond), writer)?;
                writer.write("if ");
                generate_expr(codegen, &clause.cond, writer)?;
                writer.writeln(":");
                crate::expr::write_indented_block(codegen, &clause.body, writer)?;
            }
        }
    }
    Ok(())
}

/// The pieces of a call with `mut` arguments: the callee (a function path or
/// a receiver/method pair) and its arguments.
pub(crate) enum MutArgCall<'e> {
    Function {
        expr: &'e radix_hir::HirExpression,
        callee: &'e radix_hir::HirExpression,
        args: &'e [radix_hir::HirCallArg],
    },
    Method {
        recv: &'e radix_hir::HirExpression,
        name: radix_lexer::Symbol,
        args: &'e [radix_hir::HirCallArg],
    },
}

/// A statement-position call carrying `mut` arguments, when `expr` is one.
fn mut_arg_call(expr: &radix_hir::HirExpression) -> Option<MutArgCall<'_>> {
    match &expr.kind {
        // Optional method calls must keep boxing and writeback inside the
        // receiver guard emitted by the expression path.
        HirExpressionKind::Call(callee, _, _, None)
            if matches!(
                callee.kind,
                HirExpressionKind::OptionalChain(_, radix_hir::HirOptionalChainKind::Member(_))
            ) =>
        {
            None
        }
        HirExpressionKind::Call(callee, _, args, None) if has_mut_arg(args) => {
            Some(MutArgCall::Function { expr, callee, args })
        }
        HirExpressionKind::MethodCall(recv, name, _, args, None) if has_mut_arg(args) => {
            Some(MutArgCall::Method {
                recv,
                name: *name,
                args,
            })
        }
        _ => None,
    }
}

/// Whether any argument carries the `mut` access marker.
fn has_mut_arg(args: &[radix_hir::HirCallArg]) -> bool {
    args.iter()
        .any(|arg| arg.marker == Some(radix_hir::HirArgMarker::Mut))
}

/// A statement call with `mut` arguments: each one passes in a one-element
/// box the callee syncs its rebinds into, and the statement copies the box
/// back into the caller's place. Only a plain name is a writeback place;
/// an effectful or computed argument refuses by name.
fn write_mut_arg_call(
    codegen: &PythonCodegen<'_>,
    id: radix_hir::HirId,
    call: &MutArgCall<'_>,
    assign_to: Option<(&str, bool, bool)>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let args = match call {
        MutArgCall::Function { args, .. } | MutArgCall::Method { args, .. } => args,
    };
    for arg in *args {
        if arg.marker == Some(radix_hir::HirArgMarker::Mut)
            && !matches!(
                arg.expr.kind,
                HirExpressionKind::Path(_) | HirExpressionKind::Field(..)
            )
        {
            return Err(crate::error::not_yet(
                "mut_argument",
                "mut argument that is not a plain name",
            ));
        }
    }
    let mut boxes: Vec<Option<String>> = Vec::with_capacity(args.len());
    let node = id.0;
    for (idx, arg) in args.iter().enumerate() {
        if arg.marker == Some(radix_hir::HirArgMarker::Mut) {
            let box_name = format!("__faber_mb{node}_{idx}");
            writer.write(&format!("{box_name} = ["));
            crate::expr::generate_expr(codegen, &arg.expr, writer)?;
            writer.writeln("]");
            boxes.push(Some(box_name));
        } else {
            boxes.push(None);
        }
    }
    let mut close_vector_copy = false;
    if let Some((name, copy_vector, copy_matrix)) = assign_to {
        writer.write(name);
        writer.write(" = ");
        if copy_matrix {
            writer.write("_faber_matrix_copy(");
            close_vector_copy = true;
        } else if copy_vector {
            writer.write("list(");
            close_vector_copy = true;
        }
    }
    let size_fallbacks = match call {
        MutArgCall::Function { expr, callee, args } => {
            let callee_def = match &callee.kind {
                HirExpressionKind::Path(def_id) => Some(*def_id),
                _ => None,
            };
            crate::size_binding::call_size_fallback_keywords(
                codegen, expr, callee, callee_def, args,
            )?
        }
        MutArgCall::Method { .. } => Vec::new(),
    };
    match call {
        MutArgCall::Function { callee, .. } => crate::expr::generate_expr(codegen, callee, writer)?,
        MutArgCall::Method { recv, name, .. } => {
            crate::expr::generate_expr(codegen, recv, writer)?;
            writer.write(".");
            writer.write(&codegen.resolve_ident(*name));
        }
    }
    writer.write("(");
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            writer.write(", ");
        }
        if let Some(box_name) = &boxes[idx] {
            writer.write(box_name);
        } else {
            if arg.spread {
                writer.write("*");
            }
            if let Some(name) = arg.name {
                writer.write(&codegen.resolve_ident(name));
                writer.write("=");
            }
            if arg.marker == Some(radix_hir::HirArgMarker::Copy) {
                writer.write(crate::decl::DEEP_COPY);
                writer.write("(");
            }
            crate::expr::generate_expr(codegen, &arg.expr, writer)?;
            if arg.marker == Some(radix_hir::HirArgMarker::Copy) {
                writer.write(")");
            }
        }
    }
    for (idx, (keyword, value)) in size_fallbacks.iter().enumerate() {
        if !args.is_empty() || idx > 0 {
            writer.write(", ");
        }
        writer.write(keyword);
        writer.write("=");
        writer.write(value);
    }
    writer.write(")");
    if close_vector_copy {
        writer.write(")");
    }
    writer.newline();
    for (arg, box_name) in args.iter().zip(&boxes) {
        if let Some(box_name) = box_name {
            crate::expr::generate_expr(codegen, &arg.expr, writer)?;
            writer.writeln(&format!(" = {box_name}[0]"));
        }
    }
    Ok(())
}
