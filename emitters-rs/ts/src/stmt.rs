//! Statement and block emission for the TypeScript backend.
//!
//! Owns the layout contract for HIR statements after analysis has established
//! control-flow validity and expression types. Expression policy lives in
//! `expr`. This file decides how statement lists become TypeScript blocks,
//! when block expressions return their tail value, and which statement forms
//! remain unsupported.
//!
//! Normal blocks use newlines and indentation for declarations, functions,
//! and entry code. A statement-position bare block is a plain JavaScript block,
//! so its `redde`, `rumpe`, and `perge` act on the enclosing function or loop.
//! Inline blocks are compact IIFE bodies so branches, loops, try/catch, and
//! block expressions can still produce values. Nonlocal jumps from supported
//! value blocks are relayed to their enclosing destination. Both forms emit
//! the HIR tail as an explicit `return` rather than relying on JavaScript
//! statement completion.
//!
//! Unsupported surfaces return [`CodegenError`] immediately. The caller stops
//! the current block on the first error so partial text is discarded with the
//! failed backend result.

use crate::block_transfer::{Destination, Jump, ReturnChannel};
use crate::expr;
use crate::expr::{generate_condition_expr, generate_expr, generate_expr_bare};
use crate::module::TsCodegen;
use crate::types::{register_class_store_copies, type_to_ts};
use radix_codegen_shared::breakable;
use radix_codegen_shared::runtime_api::DUP_DUPLICATE;
use radix_codegen_shared::terminates::block_always_terminates;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::HirVisitor as _;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirForMode, HirIncDecOp, HirLiteral, HirLocal,
    HirRangeKind, HirStatement, HirStatementKind, HirUnOp,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type};

/// Emits a statement block using the backend's normal multiline layout.
///
/// A block tail expression is emitted as `return <expr>;` because HIR block
/// expressions carry values explicitly. This keeps branch and entry behavior
/// consistent even though TypeScript blocks themselves are statement-only.
///
/// # Errors
///
/// Returns [`CodegenError`] when any statement or tail expression cannot be
/// represented in TypeScript.
pub fn generate_block(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_block_with(codegen, block, TailMode::Return, writer)
}

pub(crate) fn generate_function_block(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen
        .transfers
        .region(codegen, Destination::Function, writer, |writer| {
            generate_block(codegen, block, writer)
        })
}

pub(crate) fn generate_loop_block(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    inline: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen
        .transfers
        .region(codegen, Destination::Loop, writer, |writer| {
            if inline {
                generate_inline_block(codegen, block, writer)
            } else {
                generate_block(codegen, block, writer)
            }
        })
}

/// Emit the interior of a `do` scope after its JS break target is in place.
pub(crate) fn emit_breakable_body(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
    emit: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    if breakable::is_breakable(block) {
        let route = codegen.perge_routes().wrapper(block);
        codegen
            .transfers
            .region(codegen, Destination::Breakable(route), writer, emit)
    } else {
        emit(writer)
    }
}

/// What a block's tail expression becomes.
#[derive(Clone, Copy)]
enum TailMode {
    /// The block yields a value: the tail is `return <expr>;`.
    Return,
    /// The block is a statement-position arm whose value is discarded (the
    /// `sin` arm of an `if` chain is an else block whose tail is the nested
    /// `si`): the tail is an ordinary statement, never a `return` that would
    /// leave the enclosing function.
    Statement,
}

/// Emits an arm block of a statement-position `si` (the `secus` or `sin`
/// arm): its tail is a statement of the arm, not a returned value.
fn generate_arm_block(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_block_with(codegen, block, TailMode::Statement, writer)
}

fn write_block_tail(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    tail: TailMode,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match tail {
        TailMode::Return
            if expr.ty.is_some_and(|ty| {
                matches!(codegen.types.get(ty), Type::Primitive(Primitive::Void))
            }) && si_chain_contains_continue(expr) =>
        {
            // A value-position conditional would put each arm in a ternary
            // IIFE. A `perge` in those arms cannot cross that function
            // boundary. Since the conditional's value is void, preserve it as
            // statements instead of returning a value from the loop body.
            write_expr_stmt(codegen, expr, writer)
        }
        TailMode::Return => write_return_expr(codegen, Some(expr), writer),
        TailMode::Statement => write_expr_stmt(codegen, expr, writer),
    }
}

/// Whether this if/elif chain contains a `perge` that targets the enclosing
/// loop. A nested loop's own `perge` is excluded by the shared analysis.
fn si_chain_contains_continue(expr: &HirExpression) -> bool {
    let HirExpressionKind::If {
        then_block,
        then_catch: None,
        else_block,
        ..
    } = &expr.kind
    else {
        return false;
    };

    !breakable::passthrough_perge_sites(then_block).is_empty()
        || else_block
            .as_ref()
            .is_some_and(|block| !breakable::passthrough_perge_sites(block).is_empty())
}

fn generate_block_with(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    tail: TailMode,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_block_in_braces(codegen, block, tail, writer)
}

fn generate_block_in_braces(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    tail: TailMode,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let depth = codegen.enter_block();
    let breakable_flag = breakable::is_breakable(block);
    let mut result = Ok(());
    let label = codegen
        .perge_routes()
        .wrapper(block)
        .map(|route| codegen.temp_name('k', route));
    let loop_wrapped = breakable::write_labeled_breakable_scope(
        block,
        writer,
        breakable::BreakableLoopStyle::TypeScript,
        label.as_deref(),
        |writer| {
            result = emit_breakable_body(codegen, block, writer, |writer| {
                let carried = codegen.enter_carried_body(block.span);
                if let Some(next_label) = &carried.next_label {
                    writer.writeln(&format!("{next_label}: {{"));
                    writer.indent();
                }
                let mut inner_result = Ok(());
                for stmt in &block.statements {
                    if let Err(err) = generate_stmt(codegen, stmt, writer) {
                        inner_result = Err(err);
                        break;
                    }
                }
                if inner_result.is_ok() && !breakable_flag {
                    if let Some(expr) = block.expr.as_deref() {
                        inner_result = write_block_tail(codegen, expr, tail, writer);
                    } else if depth == 1 {
                        // A statement-only non-void function body (e.g. a
                        // statement-mode `discerne`) needs an explicit tail return.
                        inner_result = write_implicit_block_return(codegen, block, writer);
                    }
                }
                if carried.next_label.is_some() {
                    writer.ensure_line_start();
                    writer.dedent();
                    writer.writeln("}");
                }
                codegen.leave_carried_body(carried);
                inner_result
            });
        },
    );
    if result.is_ok() && loop_wrapped {
        if let Some(expr) = block.expr.as_deref() {
            result = write_block_tail(codegen, expr, tail, writer);
        } else if depth == 1 {
            result = write_implicit_block_return(codegen, block, writer);
        }
    }
    codegen.leave_block();
    result
}

/// Writes the implicit tail `return` for a statement-only function body whose
/// declared return type has a natural zero.
///
/// Faber blocks without a tail expression evaluate to the type's zero; a
/// failable function wraps that zero in the success arm. Types without a
/// natural zero (unions, structures, …) are left un-returned so the backend
/// reports the TypeScript error rather than inventing a value.
///
/// A body that already ends in an unconditional exit
/// ([`block_always_terminates`]) gets no dead trailing return, and a plain
/// `void` function gets no final `return undefined;`.
///
/// Generator bodies without an error channel are skipped: their TypeScript
/// signature is `Generator<yield, void, unknown>` (the Faber return type lives
/// in the yield slot), so an implicit `return <natural zero>` would violate
/// the `void` `TReturn` slot (TS2322). Failable generators declare
/// `TReturn` as `result.Result<void, E>`, so they need an explicit
/// `return { ok: true as const, value: undefined };` when falling off the end
/// (TS2366).
///
/// # Errors
///
/// Returns [`CodegenError`] when the natural-zero literal cannot be rendered.
fn write_implicit_block_return(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if block_always_terminates(block) {
        return Ok(());
    }
    if codegen.current_generator_yield_ty().is_some() {
        if codegen.current_err_ty().is_some() {
            writer.writeln("return { ok: true as const, value: undefined };");
        }
        return Ok(());
    }
    let Some(ret_ty) = codegen.current_ret_ty() else {
        return Ok(());
    };
    if !expr::type_has_natural_zero(ret_ty, codegen) {
        return Ok(());
    }
    // A plain `void` function falls off its end; only a failable one still
    // needs the `{ ok: true, value: undefined }` arm.
    if codegen.current_err_ty().is_none()
        && matches!(codegen.types.get(ret_ty), Type::Primitive(Primitive::Void))
    {
        return Ok(());
    }
    writer.write("return ");
    if codegen.current_err_ty().is_some() {
        writer.write("{ ok: true as const, value: ");
        expr::write_type_natural_zero(codegen, ret_ty, writer)?;
        writer.write(" }");
    } else {
        expr::write_type_natural_zero(codegen, ret_ty, writer)?;
    }
    writer.writeln(";");
    Ok(())
}

/// Emit `fac { body } dum cond` whose body has its own `perge` (ruling R3)
/// Emits a compact block for expression-position IIFEs.
///
/// Inline blocks share the same tail-return policy as [`generate_block`] but
/// avoid multiline formatting because they are embedded inside generated
/// expressions for branches, loops, and assertions.
///
/// # Errors
///
/// Returns [`CodegenError`] when any statement or tail expression cannot be
/// represented in TypeScript.
pub fn generate_inline_block(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("{ ");
    for stmt in &block.statements {
        generate_stmt(codegen, stmt, writer)?;
        writer.write(" ");
    }
    if let Some(expr) = &block.expr {
        write_inline_return_expr(codegen, Some(expr), writer)?;
    }
    writer.write("}");
    Ok(())
}

/// An expression block's normal tail supplies the IIFE value; only explicit
/// HIR transfers can leave it. A `do` block owns its break inside the IIFE.
pub(crate) fn write_value_block(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    closure_body: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if expr::expr_suspends_in_block(block, codegen) {
        return Err(block_value_control_flow_refusal());
    }
    writer.write("(() => ");
    codegen.transfers.in_iife(|| {
        if closure_body {
            codegen
                .transfers
                .region(codegen, Destination::Function, writer, |writer| {
                    write_value_block_body(codegen, block, writer)
                })
        } else {
            write_value_block_body(codegen, block, writer)
        }
    })?;
    writer.write(")()");
    Ok(())
}

fn write_value_block_body(
    codegen: &TsCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("{ ");
    let statements = |writer: &mut CodeWriter| {
        for stmt in &block.statements {
            generate_stmt(codegen, stmt, writer)?;
            writer.write(" ");
        }
        Ok(())
    };
    if breakable::is_breakable(block) {
        let mut result = Ok(());
        breakable::write_breakable_scope(
            block,
            writer,
            breakable::BreakableLoopStyle::TypeScript,
            |writer| {
                result = emit_breakable_body(codegen, block, writer, statements);
            },
        );
        result?;
    } else {
        statements(writer)?;
    }
    if let Some(tail) = &block.expr
        && !write_throw_return_if_failable(codegen, tail, writer)?
    {
        writer.write("return ");
        write_returned_value(codegen, tail, writer)?;
        writer.write("; ");
    }
    writer.write("}");
    Ok(())
}

/// Emit a `fac` statement whose body a `perge` passes through (ruling R3):
/// a flag, the statement with its wrapper loop labeled, then the re-issued
/// `perge` in the enclosing context.
fn generate_perge_routed_fac(
    codegen: &TsCodegen<'_>,
    stmt: &HirStatement,
    writer: &mut CodeWriter,
    route: u32,
) -> Result<(), CodegenError> {
    let flag = codegen.temp_name('k', route);
    writer.writeln(&format!("let {flag} = false;"));
    let result = generate_stmt(codegen, stmt, writer);
    codegen.perge_routes().close(route);
    result?;
    writer.ensure_line_start();
    writer.writeln(&format!("if ({flag}) {{"));
    let mut reissue = Ok(());
    writer.indented(|writer| {
        reissue = write_perge(codegen, writer, codegen.perge_routes().route(stmt.id));
    });
    writer.writeln("}");
    reissue
}

/// `perge`: a plain `continue`, or — when it exits a routed `fac` wrapper —
/// set that route's flag and break the labeled wrapper.
fn write_perge(
    codegen: &TsCodegen<'_>,
    writer: &mut CodeWriter,
    route: Option<u32>,
) -> Result<(), CodegenError> {
    if let Some(route) = route.filter(|&route| codegen.transfers.local_route(route)) {
        let name = codegen.temp_name('k', route);
        writer.writeln(&format!("{name} = true;"));
        writer.writeln(&format!("break {name};"));
    } else if !write_jump(codegen, Jump::Continue, writer)? {
        writer.writeln("continue;");
    }
    Ok(())
}

fn write_jump(
    codegen: &TsCodegen<'_>,
    jump: Jump,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    codegen
        .transfers
        .write_jump(codegen, jump, writer, |_, _| Ok(()))
}

/// Emits one HIR statement in TypeScript statement position.
///
/// # Errors
///
/// Returns [`CodegenError`] when the statement uses a surface this backend
/// does not yet support.
pub fn generate_stmt(
    codegen: &TsCodegen<'_>,
    stmt: &HirStatement,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(route) = codegen.perge_routes().open(stmt) {
        return generate_perge_routed_fac(codegen, stmt, writer, route);
    }
    match &stmt.kind {
        HirStatementKind::Local(local) => return write_local_stmt(codegen, local, writer),
        HirStatementKind::Expr(expr) => {
            write_expr_stmt(codegen, expr, writer)?;
        }
        HirStatementKind::ReturnThread(_) => {
            return Err(CodegenError::not_yet(
                "return thread lowering is pending".to_owned(),
                vec![radix_diagnostics::DiagnosticArg::new(
                    "issue",
                    "return_thread_lowering_pending",
                )],
            ));
        }
        HirStatementKind::ReduceNext(value) => {
            let Some(context) = codegen.carried_step_snapshot() else {
                return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("ts"));
            };
            let Some(next_label) = context.next_label.as_deref() else {
                return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("ts"));
            };
            let self_assign =
                matches!(value.kind, HirExpressionKind::Path(def) if def == context.carry);
            if !self_assign {
                writer.write(codegen.resolve_def(context.carry));
                writer.write(" = ");
                if !expr::inf::write_stored_inf(codegen, context.state_ty, value, writer)? {
                    generate_expr(codegen, value, writer)?;
                }
                writer.writeln(";");
            }
            writer.writeln(&format!("break {next_label};"));
        }
        HirStatementKind::ReduceStop => {
            let Some(context) = codegen.carried_step_snapshot().filter(|ctx| ctx.in_body) else {
                return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("ts"));
            };
            writer.write("return ");
            writer.write(codegen.resolve_def(context.carry));
            writer.writeln(";");
        }
        HirStatementKind::UnsupportedReduceStop => {
            return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("ts"));
        }
        HirStatementKind::Return(expr) => {
            if !codegen
                .transfers
                .write_jump(codegen, Jump::Return, writer, |channel, writer| {
                    write_transfer_return_value(codegen, expr.as_ref(), channel, writer)
                })?
            {
                write_return_expr(codegen, expr.as_ref(), writer)?;
            }
        }
        HirStatementKind::Break(None) => {
            if !write_jump(codegen, Jump::Break, writer)? {
                writer.writeln("break;");
            }
        }
        HirStatementKind::Break(Some(_)) | HirStatementKind::Continue(Some(_)) => {
            return Err(radix_codegen_shared::targeted_control_target_unsupported_named("ts"));
        }
        HirStatementKind::Continue(None) => {
            write_perge(codegen, writer, codegen.perge_routes().route(stmt.id))?;
        }
        HirStatementKind::Pass => writer.writeln("{ /* tacet: explicit noop */ }"),
        HirStatementKind::IncDec(inc_dec) => {
            write_inc_dec_stmt(codegen, inc_dec, writer)?;
        }
        HirStatementKind::Guard(custodi) => {
            for clause in &custodi.clauses {
                writer.write("if (");
                generate_condition_expr(codegen, &clause.cond, writer)?;
                writer.write(") ");
                generate_block(codegen, &clause.body, writer)?;
                writer.newline();
            }
        }
    }
    Ok(())
}

/// The entry's raw `args` binding: the arguments after the runtime and
/// script path, read through `globalThis` so the file needs no Node typings.
fn write_entry_args_local(
    codegen: &TsCodegen<'_>,
    local: &HirLocal,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("const ");
    writer.write(&codegen.binding_ident(local.def_id, local.name));
    if let Some(ty) = local.ty {
        writer.write(": ");
        writer.write(&type_to_ts(codegen, ty)?);
    }
    writer.writeln(" = ((globalThis as any).process?.argv ?? []).slice(2);");
    Ok(())
}

fn write_local_stmt(
    codegen: &TsCodegen<'_>,
    local: &HirLocal,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(init) = &local.init
        && write_failable_local(codegen, local, init, writer)?
    {
        return Ok(());
    }
    if codegen.is_entry_args_local(local) {
        return write_entry_args_local(codegen, local, writer);
    }
    writer.write(if local.mutable || local.init.is_none() {
        "let "
    } else {
        "const "
    });
    writer.write(&codegen.binding_ident(local.def_id, local.name));
    // Radix checks definite assignment before emission; TypeScript cannot follow
    // assignments made through the closures used to lower protected blocks.
    if local.init.is_none() && local.ty.is_some() {
        writer.write("!");
    }
    if let Some(ty) = local.ty {
        writer.write(": ");
        writer.write(&type_to_ts(codegen, ty)?);
    }
    let await_store_init = local.await_store_init(codegen.types);
    if let Some(init) = await_store_init.as_ref().or(local.init.as_ref()) {
        writer.write(" = ");
        let failable_await = local.is_await
            && await_store_init.is_none()
            && init
                .ty
                .is_some_and(|ty| matches!(codegen.types.get(ty), Type::PromiseFailable(_, _)));
        let unwrap_await =
            failable_await && codegen.unhandled_call_throws() && !codegen.is_result_call(init);
        if unwrap_await {
            codegen.note_result_namespace();
            writer.write(expr::UNWRAP_UNHANDLED_CALL);
            writer.write("(");
        }
        // A marked await-binding's init carries its own `await`
        // (`ReturnAwait`) inside the checked narrowing.
        if local.is_await && await_store_init.is_none() {
            writer.write("await ");
        }
        if let Some(target_ty) = local.ty
            && let HirExpressionKind::ConversionAssign {
                target,
                source,
                recovery,
                ..
            } = &init.kind
            && matches!(
                &target.kind,
                HirExpressionKind::Path(def) if *def == local.def_id
            )
        {
            // `sit T x ↤ value`: the binding's store is the
            // declaration itself, so the initializer value is
            // `source ↦ T ⊥ recovery` (the conversion result) —
            // not a self-referential assignment
            // (`const x: T = x = …` is a TS error: the
            // variable is used before its declaration, and a
            // const cannot be reassigned).
            expr::write_conversion_assign_conversion(
                codegen,
                source,
                target_ty,
                recovery.as_deref(),
                init,
                writer,
            )?;
            writer.writeln(";");
            return Ok(());
        }
        if local.ty.is_some_and(|ty| codegen.types.is_copy_view(ty))
            || register_class_store_copies(codegen, init)
        {
            // `copy` bind (D-6), and any store into a register-class
            // `vector`/`matrix` cell (operator ruling 7b25889f R1: a silent
            // value copies on `b ← a`): duplicate at initialization.
            writer.write(&codegen.runtime_helper(&DUP_DUPLICATE));
            writer.write("(");
            generate_expr_bare(codegen, init, writer)?;
            writer.write(")");
        } else if let Some(target_ty) = local.ty
            && expr::inf::write_stored_inf(codegen, target_ty, init, writer)?
        {
        } else {
            generate_expr_bare(codegen, init, writer)?;
        }
        if unwrap_await {
            writer.write(")");
        }
    }
    writer.writeln(";");
    Ok(())
}

fn write_inc_dec_stmt(
    codegen: &TsCodegen<'_>,
    inc_dec: &radix_hir::HirIncDec,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if expr::inc_dec_applies(codegen, &inc_dec.target) {
        // `↑`/`↓` is a checked store, never a silent `++`.
        expr::generate_inc_dec(
            codegen,
            &inc_dec.target,
            inc_dec.op == HirIncDecOp::Inc,
            writer,
        )?;
    } else if let Some(width) = expr::modular_expr_width(&inc_dec.target, codegen) {
        // `↑`/`↓` on a `modulus<W>` word wraps mod 2^W. Plain JS
        // `++`/`--` neither wraps nor exists for `bigint`, so the
        // per-width modulus runtime function is used instead.
        let name = match inc_dec.op {
            HirIncDecOp::Inc => "add",
            HirIncDecOp::Dec => "sub",
        };
        let suffix = match width {
            NumericWidth::U64 => "U64",
            NumericWidth::U8 => "U8",
            NumericWidth::U16 => "U16",
            NumericWidth::U32 => "U32",
            NumericWidth::I8 => "I8",
            NumericWidth::I16 => "I16",
            NumericWidth::I32 => "I32",
            NumericWidth::I64 => "I64",
            _ => {
                return Err(CodegenError::not_yet(
                    "modulus word of unsupported width cannot be emitted".to_owned(),
                    Vec::new(),
                ));
            }
        };
        let one = if crate::types::is_bigint_word(width) {
            "1n"
        } else {
            "1"
        };
        let value = |read: &str, writer: &mut CodeWriter| {
            expr::write_modular_helper(codegen, name, suffix, writer)?;
            writer.write("(");
            if read.is_empty() {
                generate_expr(codegen, &inc_dec.target, writer)?;
            } else {
                writer.write(read);
            }
            writer.write(", ");
            writer.write(one);
            writer.write(")");
            Ok(())
        };
        if !expr::write_bound_element_update(codegen, &inc_dec.target, &value, writer)? {
            crate::expr::emit_narrow_store_target(codegen, &inc_dec.target, writer)?;
            writer.write(" = ");
            value("", writer)?;
        }
        writer.writeln(";");
    } else {
        crate::expr::emit_narrow_store_target(codegen, &inc_dec.target, writer)?;
        writer.writeln(match inc_dec.op {
            HirIncDecOp::Inc => "++;",
            HirIncDecOp::Dec => "--;",
        });
    }
    write_mut_box_store(codegen, &inc_dec.target, writer, ";\n")?;
    Ok(())
}

pub(crate) fn write_expr_stmt(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if write_handled_stmt(codegen, expr, writer)? {
        return Ok(());
    }
    if write_catching_si_stmt(codegen, expr, writer)? {
        return Ok(());
    }
    if write_control_flow_stmt(codegen, expr, writer)? {
        return Ok(());
    }
    if write_throw_return_if_failable(codegen, expr, writer)? {
        return Ok(());
    }
    if expr::write_adfirma_stmt(codegen, expr, writer)? {
        return Ok(());
    }
    if write_bounded_queue_stack_append_stmt(codegen, expr, writer)? {
        return Ok(());
    }
    if write_bounded_list_append_stmt(codegen, expr, writer)? {
        return Ok(());
    }
    // A statement-position tensor fill (`reple`) mutates its receiver
    // in place — the TS runtime `reple` returns `void`, so the
    // expression path must never see the dropped-value form (it would
    // emit the value-position filled-copy IIFE and silently drop the
    // mutation).
    if let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind
        && radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
            == Some(radix_intrinsics::IntrinsicId::Fill)
        && args.len() == 1
        && receiver.ty.is_some_and(|ty| {
            matches!(
                expr::normalize_receiver_type(codegen.types.get(ty), codegen),
                Type::Tensor(..)
            )
        })
    {
        generate_expr(codegen, receiver, writer)?;
        writer.write(".reple(");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.write(")");
        writer.writeln(";");
        return Ok(());
    }
    generate_expr(codegen, expr, writer)?;
    writer.writeln(";");
    write_mut_param_sync(codegen, expr, writer)?;
    Ok(())
}

/// A call with a `mut` argument. A TypeScript parameter is a binding, so the
/// call is wrapped in an IIFE that boxes each plain-name argument, passes the
/// box, then copies the callee's rebind back into the caller's name. The
/// wrapper works in statement and expression position alike (a nested call
/// such as `nota safe(in a)` needs it), and `__faber_mr` carries the call's
/// value out. The box names are registered on the codegen so the argument
/// writer substitutes them for the raw values.
pub(crate) fn write_mut_arg_call_expr(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !codegen.begin_mut_arg_call(expr.id) {
        return Ok(false);
    }
    let args = match &expr.kind {
        HirExpressionKind::Call(_, _, args, None)
        | HirExpressionKind::MethodCall(_, _, _, args, None) => args.as_slice(),
        _ => {
            codegen.end_mut_arg_call(expr.id);
            return Ok(false);
        }
    };
    let mut boxes: Vec<(radix_hir::HirId, String, &HirExpression)> = Vec::new();
    for (idx, arg) in args.iter().enumerate() {
        if arg.marker == Some(radix_hir::HirArgMarker::Mut) {
            let name = format!("__faber_mb{}_{idx}", expr.id.0);
            boxes.push((arg.expr.id, name, &arg.expr));
        }
    }
    if boxes.is_empty() {
        codegen.end_mut_arg_call(expr.id);
        return Ok(false);
    }
    // Capture the actual callable before evaluating any arguments. Member
    // calls retain their receiver, including when an argument replaces the field.
    writer.write("(() => { ");
    let callable = format!("__faber_c{}", expr.id.0);
    match &expr.kind {
        HirExpressionKind::Call(callee, _, _, None) => {
            if let HirExpressionKind::Field(receiver, field) = &callee.kind {
                writer.write("const __faber_receiver = ");
                generate_expr(codegen, receiver, writer)?;
                writer.write("; const ");
                writer.write(&callable);
                writer.write(" = __faber_receiver.");
                writer.write(codegen.resolve_symbol(*field));
                writer.write(".bind(__faber_receiver); ");
            } else {
                writer.write("const ");
                writer.write(&callable);
                writer.write(" = ");
                generate_expr(codegen, callee, writer)?;
                writer.write("; ");
            }
        }
        HirExpressionKind::MethodCall(receiver, method, _, _, None) => {
            writer.write("const __faber_receiver = ");
            generate_expr(codegen, receiver, writer)?;
            writer.write("; const ");
            writer.write(&callable);
            writer.write(" = __faber_receiver.");
            writer.write(&codegen.receiver_method_name(receiver.ty, *method));
            if codegen.is_failable_tensor_method_call(receiver.ty, *method) {
                writer.write("Checked");
            }
            writer.write(".bind(__faber_receiver); ");
        }
        _ => {
            codegen.end_mut_arg_call(expr.id);
            return Ok(false);
        }
    }
    let foreign = match &expr.kind {
        HirExpressionKind::Call(callee, _, _, _) => {
            matches!(callee.kind, HirExpressionKind::Path(def) if codegen.is_target_import_binding(def))
        }
        HirExpressionKind::MethodCall(receiver, _, _, _, _) => {
            matches!(receiver.kind, HirExpressionKind::Path(def) if codegen.is_target_import_binding(def))
        }
        _ => false,
    };
    let values = write_ordered_call_args(codegen, expr.id, args, foreign, writer)?;
    let previous = codegen.replace_mut_arg_boxes(values);
    let previous_callables =
        codegen.replace_captured_callables([(expr.id, callable)].into_iter().collect());
    writer.write("const __faber_mr = ");
    let call = generate_expr(codegen, expr, writer);
    writer.write("; ");
    let writeback = (|| -> Result<(), CodegenError> {
        for (_, name, arg) in &boxes {
            // Store through the carrier's own write form so a projected place
            // (`b.count`, a map key, a tensor cell) writes the same way an
            // ordinary assignment does.
            let box_read = format!("{name}[0]");
            crate::expr::write_place_store_text(codegen, arg, &box_read, writer)?;
            writer.write("; ");
            // Forwarding a boxed `mut` parameter to another `mut` parameter
            // must push the new value back out to the outer caller too.
            write_mut_box_store(codegen, arg, writer, "; ")?;
        }
        Ok(())
    })();
    codegen.replace_mut_arg_boxes(previous);
    codegen.replace_captured_callables(previous_callables);
    codegen.end_mut_arg_call(expr.id);
    call?;
    writeback?;
    writer.write("return __faber_mr; })()");
    Ok(true)
}

/// Evaluate each argument at its own position, including copies and mut boxes.
fn write_ordered_call_args(
    codegen: &TsCodegen<'_>,
    id: radix_hir::HirId,
    args: &[radix_hir::HirCallArg],
    foreign: bool,
    writer: &mut CodeWriter,
) -> Result<handroll::FxHashMap<radix_hir::HirId, String>, CodegenError> {
    let mut values = handroll::FxHashMap::default();
    for (idx, arg) in args.iter().enumerate() {
        let is_mut = arg.marker == Some(radix_hir::HirArgMarker::Mut);
        let name = if is_mut {
            format!("__faber_mb{}_{idx}", id.0)
        } else {
            format!("__faber_arg{}_{idx}", id.0)
        };
        writer.write("const ");
        writer.write(&name);
        writer.write(" = ");
        if is_mut {
            writer.write("[");
            generate_expr(codegen, &arg.expr, writer)?;
            writer.write("]");
        } else if arg.spread {
            // Snapshot the iterable at the argument's turn.
            if foreign {
                crate::expr::write_foreign_spread(codegen, &arg.expr, writer)?;
            } else {
                writer.write("Array.from(");
                generate_expr(codegen, &arg.expr, writer)?;
                writer.write(")");
            }
        } else {
            crate::expr::write_call_arg(codegen, arg, foreign, writer)?;
        }
        writer.write("; ");
        values.insert(arg.expr.id, name);
    }
    Ok(values)
}

/// An optional member call must guard the receiver before capturing the member.
pub(crate) fn write_mut_arg_optional_member_call(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    object: &HirExpression,
    field: radix_lexer::Symbol,
    args: &[radix_hir::HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !args
        .iter()
        .any(|arg| arg.marker == Some(radix_hir::HirArgMarker::Mut))
    {
        return Ok(false);
    }
    writer.write("((__faberOptional: any) => __faberOptional == null ? null : (() => { const __faberCallable = __faberOptional.");
    writer.write(codegen.resolve_symbol(field));
    writer.write(".bind(__faberOptional); ");
    write_optional_mut_call_body(codegen, expr, args, "__faberCallable", writer)?;
    writer.write("})())(");
    generate_expr(codegen, object, writer)?;
    writer.write(")");
    Ok(true)
}

fn write_optional_mut_call_body(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    args: &[radix_hir::HirCallArg],
    callable: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let values = write_ordered_call_args(codegen, expr.id, args, false, writer)?;
    let previous = codegen.replace_mut_arg_boxes(values);
    let result = (|| -> Result<(), CodegenError> {
        writer.write("const __faber_mr = ");
        writer.write(callable);
        writer.write("(");
        crate::expr::write_expr_args(codegen, args, writer)?;
        writer.write("); ");
        for (idx, arg) in args.iter().enumerate() {
            if arg.marker == Some(radix_hir::HirArgMarker::Mut) {
                let box_read = format!("__faber_mb{}_{idx}[0]", expr.id.0);
                crate::expr::write_place_store_text(codegen, &arg.expr, &box_read, writer)?;
                writer.write("; ");
                write_mut_box_store(codegen, &arg.expr, writer, "; ")?;
            }
        }
        writer.write("return __faber_mr; ");
        Ok(())
    })();
    codegen.replace_mut_arg_boxes(previous);
    result
}

/// A mut argument to an optional call must be boxed only after the callee is
/// present. This keeps argument evaluation and the caller writeback behind the
/// optional-chain short circuit.
pub(crate) fn write_mut_arg_optional_chain_expr(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    object: &HirExpression,
    args: &[radix_hir::HirCallArg],
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if !args
        .iter()
        .any(|arg| arg.marker == Some(radix_hir::HirArgMarker::Mut))
        || !codegen.begin_mut_arg_call(expr.id)
    {
        return Ok(false);
    }
    writer.write("((__faberOptional: any) => __faberOptional == null ? null : (() => { ");
    let result = write_optional_mut_call_body(codegen, expr, args, "__faberOptional", writer);
    codegen.end_mut_arg_call(expr.id);
    result?;
    writer.write("})())(");
    generate_expr(codegen, object, writer)?;
    writer.write(")");
    Ok(true)
}

/// A `mut` parameter is a local shadow of a caller-shared box; after a
/// statement rebinds it, copy the new value back into the box so the caller
/// observes it (`duplica(mut x)` writes `x` through the box).
fn write_mut_param_sync(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Assign(target, _) => write_mut_box_store(codegen, target, writer, ";\n"),
        HirExpressionKind::ConversionAssign { target, .. } => {
            write_mut_box_store(codegen, target, writer, ";\n")
        }
        _ => Ok(()),
    }
}

/// Copy `target`'s new value into its box when the target is a boxed `mut`
/// parameter. An index or field target stores through the carrier itself and
/// needs no box sync.
fn write_mut_box_store(
    codegen: &TsCodegen<'_>,
    target: &HirExpression,
    writer: &mut CodeWriter,
    terminator: &str,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Path(def_id) = &target.kind else {
        return Ok(());
    };
    let Some(box_name) = codegen.mut_box(*def_id) else {
        return Ok(());
    };
    writer.write(&box_name);
    writer.write("[0] = ");
    generate_expr(codegen, target, writer)?;
    writer.write(terminator);
    Ok(())
}

fn write_bounded_queue_stack_append_stmt(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
        return Ok(false);
    };
    if radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
        != Some(radix_intrinsics::IntrinsicId::Append)
        || args.len() != 1
    {
        return Ok(false);
    }
    let Some(receiver_ty) = receiver
        .ty
        .map(|ty| expr::normalize_receiver_type(codegen.types.get(ty), codegen))
    else {
        return Ok(false);
    };
    let capacity = match receiver_ty {
        Type::BoundedQueue { capacity, .. } | Type::BoundedStack { capacity, .. } => {
            match codegen.types.get_index(*capacity) {
                IndexExpr::Literal(value) => *value,
                _ => {
                    return Err(CodegenError::not_yet(
                        "TypeScript bounded queue/stack append requires a literal capacity"
                            .to_owned(),
                        vec![radix_diagnostics::DiagnosticArg::new(
                            "issue",
                            "ts_queue_stack_capacity_unsupported",
                        )],
                    ));
                }
            }
        }
        _ => return Ok(false),
    };
    if codegen.current_err_ty().is_none() {
        return Err(CodegenError {
            message: "bounded queue/stack append requires a failable TypeScript context".to_owned(),
            args: vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "ts_queue_stack_failable_context_required",
            )],
        });
    }
    writer.write("if (");
    generate_expr(codegen, receiver, writer)?;
    writer.write(".length >= ");
    writer.write(&capacity.to_string());
    writer.writeln(") {");
    let mut failed = Ok(());
    writer.indented(|writer| {
        failed = write_failure_return(codegen, writer, |writer| {
            writer.write("{ ok: false as const, error: \"queue/stack append overflow\" }");
            Ok(())
        });
    });
    failed?;
    writer.writeln("}");
    generate_expr(codegen, receiver, writer)?;
    writer.write(".push(");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.writeln(");");
    Ok(true)
}

/// A statement-position bounded list `appende` / `immerge`.
///
/// The native array carrier cannot enforce the capacity, so the statement
/// emitter owns the guard, exactly as it does for the bounded queue/stack
/// append: over a literal capacity the write checks the length first and
/// reports the overflow on the enclosing `⇥` channel, and a non-failable
/// context is refused because the analysis never admits one.
fn write_bounded_list_append_stmt(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::MethodCall(receiver, method, _, args, _) = &expr.kind else {
        return Ok(false);
    };
    if (radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
        != Some(radix_intrinsics::IntrinsicId::Append)
        && radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
            != Some(radix_intrinsics::IntrinsicId::Sink))
        || args.len() != 1
    {
        return Ok(false);
    }
    // The raw carrier, not the receiver view: normalize maps a bounded
    // bytes buffer to the byte-list view, which would hide its capacity.
    let mut receiver_ty = receiver.ty.map(|ty| codegen.types.get(ty));
    while let Some(ty) = receiver_ty {
        match ty {
            Type::Ref(_, inner) | Type::Alias(_, inner) => {
                receiver_ty = Some(codegen.types.get(*inner));
            }
            other => {
                receiver_ty = Some(other);
                break;
            }
        }
    }
    let capacity = match receiver_ty {
        Some(Type::BoundedArray { capacity, .. } | Type::BoundedBytes { capacity, .. }) => {
            Some(capacity)
        }
        _ => None,
    };
    let Some(capacity) = capacity else {
        return Ok(false);
    };
    let IndexExpr::Literal(capacity) = codegen.types.get_index(*capacity) else {
        return Err(CodegenError::not_yet(
            "TypeScript bounded list append requires a literal capacity".to_owned(),
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "ts_bounded_capacity_unsupported",
            )],
        ));
    };
    if codegen.current_err_ty().is_none() {
        // The operator and method forms alike die at the trap seam outside a
        // failable context, with the runner's bounded-collection text.
        writer.write("if (");
        generate_expr(codegen, receiver, writer)?;
        writer.write(".length >= ");
        writer.write(&capacity.to_string());
        writer.writeln(") {");
        writer.indented(|writer| {
            writer.writeln("throw __faberRaise(\"bounded collection push at capacity\",70,false);");
        });
        writer.writeln("}");
        generate_expr(codegen, receiver, writer)?;
        writer.write(".push(");
        generate_expr(codegen, &args[0].expr, writer)?;
        writer.writeln(");");
        return Ok(true);
    }
    writer.write("if (");
    generate_expr(codegen, receiver, writer)?;
    writer.write(".length >= ");
    writer.write(&capacity.to_string());
    writer.writeln(") {");
    let mut failed = Ok(());
    writer.indented(|writer| {
        failed = write_failure_return(codegen, writer, |writer| {
            writer.write("{ ok: false as const, error: \"list append overflow\" }");
            Ok(())
        });
    });
    failed?;
    writer.writeln("}");
    generate_expr(codegen, receiver, writer)?;
    writer.write(".push(");
    generate_expr(codegen, &args[0].expr, writer)?;
    writer.writeln(");");
    Ok(true)
}

fn write_failable_local(
    codegen: &TsCodegen<'_>,
    local: &HirLocal,
    init: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let failable_await = local.is_await
        && init
            .ty
            .is_some_and(|ty| matches!(codegen.types.get(ty), Type::PromiseFailable(_, _)));
    let direct_failable_call = codegen.is_direct_failable_call(init) || failable_await;
    // `sit T x ↤ value` (no `⊥` default): the declaration stores the
    // conversion `value ↦ T`, so it takes the same protected region as an
    // unrecovered `↦` initializer.
    let conversion_assign = match &init.kind {
        HirExpressionKind::ConversionAssign {
            target,
            source,
            recovery: None,
            ..
        } if !local.is_await
            && matches!(&target.kind, HirExpressionKind::Path(def) if *def == local.def_id) =>
        {
            local.ty.map(|ty| (source.as_ref(), ty))
        }
        _ => None,
    };
    let unrecovered_conversion =
        expr::is_fail_capable_conversion(init) || conversion_assign.is_some();
    if codegen.current_err_ty().is_none() || (!direct_failable_call && !unrecovered_conversion) {
        return Ok(false);
    }

    let result = codegen.temp_name('t', init.id.0);
    writer.write("const ");
    writer.write(&result);
    writer.write(" = ");
    if direct_failable_call {
        codegen.mark_result_call(init);
        if local.is_await {
            writer.write("await ");
        }
        generate_expr(codegen, init, writer)?;
    } else if let Some((source, target_ty)) = conversion_assign {
        expr::write_failable_conversion_assign_value(codegen, source, target_ty, init, writer)?;
    } else {
        expr::write_failable_conversion_value(codegen, init, writer)?;
    }
    writer.writeln(";");
    writer.write("if (!");
    writer.write(&result);
    writer.writeln(".ok) {");
    let mut failed = Ok(());
    writer.indented(|writer| {
        failed = write_failure_return(codegen, writer, |writer| {
            writer.write("{ ok: false as const, error: ");
            crate::failable::write_result_error_of(codegen, &result, writer);
            writer.write(" }");
            Ok(())
        });
    });
    failed?;
    writer.writeln("}");
    writer.write(if local.mutable { "let " } else { "const " });
    writer.write(&codegen.binding_ident(local.def_id, local.name));
    if let Some(ty) = local.ty {
        writer.write(": ");
        writer.write(&type_to_ts(codegen, ty)?);
    }
    writer.write(" = ");
    writer.write(&result);
    writer.writeln(".value;");
    Ok(true)
}

/// Writes a statement-position `si` whose then-arm carries a `cape` clause as
/// a plain `if` statement. The then-arm still runs in a failable closure so a
/// `iace` becomes the error result, but the catch body and the else arm are
/// ordinary statements of the enclosing function: a `redde` there leaves the
/// function (an expression IIFE would discard it). When the then-arm itself
/// returns, the success result is returned from the enclosing function.
fn write_catching_si_stmt(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::If {
        cond,
        then_block,
        then_catch: Some(catch),
        else_block,
    } = &expr.kind
    else {
        return Ok(false);
    };

    let result = codegen.temp_name('t', expr.id.0);
    writer.write("if (");
    generate_condition_expr(codegen, cond, writer)?;
    writer.writeln(") {");
    let mut arm_result = Ok(());
    writer.indented(|writer| {
        arm_result = write_catching_si_then_arm(codegen, then_block, catch, &result, writer);
    });
    arm_result?;
    writer.write("}");
    if let Some(else_block) = else_block {
        writer.write(" else ");
        generate_arm_block(codegen, else_block, writer)?;
    }
    writer.newline();
    Ok(true)
}

fn write_catching_si_then_arm(
    codegen: &TsCodegen<'_>,
    then_block: &HirBlock,
    catch: &radix_hir::HirCatch,
    result: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Returns are propagated below; jumps must be owned or routed inside the IIFE.
    if failable_wrapper_has_unroutable_jump(codegen, then_block) {
        return Err(block_value_control_flow_refusal());
    }
    // A then-block that holds a `redde` may still complete normally. The block
    // falls through with a unique sentinel so the success path returns only when
    // the then-block really returned (never `undefined` out of the function).
    let returns = block_contains_return_outside_closure(then_block);
    let fell = (returns && !block_always_returns(then_block)).then(|| format!("{result}_fell"));
    if let Some(fell) = &fell {
        writer.write("const ");
        writer.write(fell);
        writer.writeln(" = Symbol();");
    }
    writer.write("const ");
    writer.write(result);
    writer.write(" = (() => ");
    codegen.transfers.in_iife(|| {
        expr::generate_relaying_inline_block(
            codegen,
            then_block,
            catch.binding_ty,
            fell.as_deref().unwrap_or("undefined"),
            writer,
        )
    })?;
    writer.write(")() as ");
    writer.write(&crate::failable::faber_result_any_type(
        codegen,
        catch.binding_ty,
    )?);
    writer.writeln(";");
    writer.write("if (!");
    writer.write(result);
    writer.writeln(".ok) {");
    let mut catch_result = Ok(());
    writer.indented(|writer| {
        writer.write("const ");
        writer.write(codegen.resolve_def(catch.binding_def_id));
        writer.write(" = ");
        crate::failable::write_result_error_of(codegen, result, writer);
        writer.writeln(";");
        catch_result = generate_block(codegen, &catch.body, writer);
        writer.newline();
    });
    catch_result?;
    writer.write("}");
    write_returned_result(codegen, result, returns, fell.as_deref(), writer)
}

/// Closes a catch check. A guarded block that holds a `redde` but can complete
/// normally (`fell` is its fall-through sentinel) returns its value only when
/// that value is not the sentinel. A block that always returns (`returns` with
/// no sentinel) takes a plain `else` return, so TypeScript sees no fall-through
/// path out of the enclosing function.
fn write_returned_result(
    codegen: &TsCodegen<'_>,
    result: &str,
    returns: bool,
    fell: Option<&str>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if !returns {
        writer.newline();
        return Ok(());
    }
    if let Some(fell) = fell {
        writer.write(" else if (");
        writer.write(result);
        writer.write(".value !== ");
        writer.write(fell);
        writer.writeln(") {");
    } else {
        writer.writeln(" else {");
    }
    let mut emitted = Ok(());
    writer.indented(|writer| {
        let emit_value = |err_ty: Option<radix_types::TypeId>, writer: &mut CodeWriter| {
            if err_ty.is_some() {
                writer.writef(format_args!(
                    "{{ ok: true as const, value: {result}.value }}"
                ));
            } else {
                writer.writef(format_args!("{result}.value"));
            }
            Ok(())
        };
        emitted = (|| {
            if !codegen
                .transfers
                .write_jump(codegen, Jump::Return, writer, |channel, writer| {
                    emit_value(channel.err_ty, writer)
                })?
            {
                writer.write("return ");
                emit_value(codegen.current_err_ty(), writer)?;
                writer.writeln(";");
            }
            Ok(())
        })();
    });
    writer.writeln("}");
    emitted
}

fn write_handled_stmt(
    codegen: &TsCodegen<'_>,
    handled_expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Handled { body, catch } = &handled_expr.kind else {
        return Ok(false);
    };
    expr::refuse_caught_kernel_lane_loop(codegen, body)?;

    let result = codegen.temp_name('t', handled_expr.id.0);
    let effective_body = expr::handled_effective_body(body);
    if failable_wrapper_has_unroutable_jump(codegen, effective_body) {
        return Err(block_value_control_flow_refusal());
    }
    // See `write_catching_si_then_arm`: a body that holds a `redde` falls
    // through with a sentinel so only a real return leaves the function.
    let returns = block_contains_return_outside_closure(effective_body);
    let fell = (returns && !block_always_returns(effective_body)).then(|| format!("{result}_fell"));
    if let Some(fell) = &fell {
        writer.write("const ");
        writer.write(fell);
        writer.writeln(" = Symbol();");
    }
    // Assert the inline-block result as the failable result type so the const
    // does not narrow to the concrete `ok: true` shape. Without the assertion
    // the `!ok` arm is `never`.
    writer.write("const ");
    writer.write(&result);
    // A body that awaits runs in an async closure the statement awaits.
    let suspends = expr::block_contains_await(effective_body, codegen);
    writer.write(if suspends {
        " = await (async () => "
    } else {
        " = (() => "
    });
    codegen.transfers.in_iife(|| {
        expr::generate_relaying_inline_block(
            codegen,
            effective_body,
            catch.binding_ty,
            fell.as_deref().unwrap_or("undefined"),
            writer,
        )
    })?;
    writer.write(")() as ");
    writer.write(&crate::failable::faber_result_any_type(
        codegen,
        catch.binding_ty,
    )?);
    writer.writeln(";");
    writer.write("if (!");
    writer.write(&result);
    writer.writeln(".ok) {");
    let mut catch_result = Ok(());
    writer.indented(|writer| {
        writer.write("const ");
        writer.write(codegen.resolve_def(catch.binding_def_id));
        writer.write(" = ");
        crate::failable::write_result_error_of(codegen, &result, writer);
        writer.writeln(";");
        catch_result = generate_block(codegen, &catch.body, writer);
    });
    catch_result?;
    writer.write("}");
    write_returned_result(codegen, &result, returns, fell.as_deref(), writer)?;
    Ok(true)
}

/// Writes a loop-shaped expression (`Loop`, `Dum`, `Itera`) in statement
/// position; `false` when `expr` is anything else.
pub(crate) fn write_loop_stmt(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    write_control_flow_stmt(codegen, expr, writer)
}

fn write_control_flow_stmt(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match &expr.kind {
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block,
        } => {
            write_if_stmt(codegen, cond, then_block, else_block.as_ref(), writer)?;
        }
        // A statement-position block is a plain JavaScript block (bare blocks
        // keep their braces for scoping). For a breakable `fac { }` block,
        // `rumpe` leaves the labeled wrapper and a pass-through `perge`
        // (ruling R3) breaks it. An expression IIFE would reject both (`break`
        // / `continue` cannot cross a function boundary), and a `redde` in it
        // would leave the closure instead of the enclosing function.
        HirExpressionKind::Block(block) if block.expr.is_none() => {
            generate_block(codegen, block, writer)?;
            writer.newline();
        }
        HirExpressionKind::Match {
            scrutinees,
            arms,
            exhaustive,
        } => {
            expr::generate_discerne_stmt(
                codegen,
                expr.id.0,
                scrutinees,
                arms,
                *exhaustive,
                writer,
            )?;
            writer.newline();
        }
        HirExpressionKind::For { .. } => {
            let prev_carried = codegen.enter_carried_loop(expr.id);
            let result = write_itera_stmt(codegen, expr, writer);
            codegen.leave_carried_loop(prev_carried);
            result?;
        }
        HirExpressionKind::ForFields { .. } => {
            let prev_carried = codegen.enter_carried_loop(expr.id);
            let result = expr::write_itera_campi_stmt(codegen, expr, writer);
            codegen.leave_carried_loop(prev_carried);
            result?;
        }
        HirExpressionKind::ForLockstep { .. } => {
            let prev_carried = codegen.enter_carried_loop(expr.id);
            let result = expr::write_lockstep_walk(codegen, expr, false, writer);
            codegen.leave_carried_loop(prev_carried);
            result?;
            writer.newline();
        }
        HirExpressionKind::ForRange { .. } => {
            let prev_carried = codegen.enter_carried_loop(expr.id);
            let result = expr::write_range_product_walk(codegen, expr, false, writer);
            codegen.leave_carried_loop(prev_carried);
            result?;
            writer.newline();
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn write_itera_stmt(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::For {
        mode,
        coordinates,
        filum,
        binding: def_id,
        iter,
        guard_prelude_len,
        guard,
        filter,
        body: block,
        mutable,
        ..
    } = &expr.kind
    else {
        return Ok(false);
    };
    let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
        block,
        *guard_prelude_len,
        guard.as_ref(),
        filter.as_deref(),
        expr.ty,
    );
    let block = materialized.as_ref();
    if filum.is_some()
        && expr::try_emit_kernel_lane_loop(codegen, coordinates, *def_id, iter, block, writer)?
    {
        writer.newline();
        return Ok(true);
    }
    if expr::write_apud_for_head(codegen, coordinates, *def_id, *mutable, iter, block, writer)? {
        generate_loop_block(codegen, block, false, writer)?;
        writer.newline();
        return Ok(true);
    }
    if !coordinates.is_empty() && matches!(mode, HirForMode::From) {
        let mut coordinate_head = CodeWriter::new();
        if expr::write_coordinate_iteration_head(
            codegen,
            coordinates,
            *def_id,
            *mutable,
            iter,
            &mut coordinate_head,
        )? {
            writer.write("{ ");
            writer.write(coordinate_head.as_str());
            generate_loop_block(codegen, block, false, writer)?;
            expr::write_coordinate_iteration_tail(coordinates, writer);
            writer.writeln(" }");
            return Ok(true);
        }
    }
    // A literal range statement walks on a fast path that keeps the bounds,
    // the stride and the termination exact: a range whose operands outgrow
    // the exactly representable `number` integers, or whose binder is the
    // unbounded `inf` integer, counts on the `bigint` carrier (the i64-edge
    // corpus walk counts eight values past 2^53), while a plain bounded
    // range counts on the target's `number` carrier again.
    if coordinates.is_empty()
        && matches!(mode, HirForMode::Range)
        && matches!(iter.kind, HirExpressionKind::Range { .. })
    {
        return write_literal_range_walk(codegen, *def_id, *mutable, iter, block, writer);
    }
    let is_async_cursor = iter
        .ty
        .is_some_and(|ty| matches!(codegen.types.get(ty), Type::AsyncCursor(_, _)));
    writer.write(match (is_async_cursor, *mutable) {
        (true, true) => "for await (let ",
        (true, false) => "for await (const ",
        (false, true) => "for (let ",
        (false, false) => "for (const ",
    });
    writer.write(codegen.resolve_def(*def_id));
    expr::write_itera_source(codegen, *mode, iter, block, writer)?;
    writer.write(") ");
    generate_loop_block(codegen, block, false, writer)?;
    writer.newline();
    Ok(true)
}

/// The carrier a literal range statement counts on.
///
/// A range whose bounds or stride outgrow the integers a JS `number` holds
/// exactly, or whose binder is the unbounded `inf` integer, walks on the
/// exact `bigint` carrier; every plain bounded range counts on the target's
/// `number` carrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RangeCarrier {
    /// `bigint`: exact at any magnitude; the observed binder narrows to
    /// `number` unless it is `inf` itself.
    Exact,
    /// `number`: every operand is a literal the carrier holds exactly, so
    /// the counter, the admission and the binder all stay `number`.
    Number,
}

/// The largest integer a JS `number` holds exactly: 2^53 − 1.
pub(crate) const SAFE_NUMBER_INTEGER: u64 = 9_007_199_254_740_991;

/// The magnitude of an integer-literal operand (`7`, or `7` under any
/// number of negations), when the operand is one.
pub(crate) fn literal_magnitude(expr: &HirExpression) -> Option<u64> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(*value),
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => literal_magnitude(operand),
        _ => None,
    }
}

/// Select one carrier for all operands of a range walk. A lockstep walk can
/// pass operands from every source so its counts never mix numbers and bigints.
pub(crate) fn range_carrier<'a>(
    binder_inf: bool,
    operands: impl IntoIterator<Item = &'a HirExpression>,
) -> RangeCarrier {
    if binder_inf
        || operands.into_iter().any(|operand| {
            literal_magnitude(operand).is_none_or(|value| value > SAFE_NUMBER_INTEGER)
        })
    {
        RangeCarrier::Exact
    } else {
        RangeCarrier::Number
    }
}

/// One range operand: an integer literal of any magnitude rides the walk's
/// carrier as a literal, a negated literal a negated literal, any other
/// negated operand parenthesizes (a nested negation must never emit the
/// invalid `--1n`), and any other operand converts the emitted expression
/// once.
pub(crate) fn write_range_operand(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    carrier: RangeCarrier,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let suffix = match carrier {
        RangeCarrier::Exact => "n",
        RangeCarrier::Number => "",
    };
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => {
            writer.write(&format!("{value}{suffix}"));
        }
        HirExpressionKind::Literal(HirLiteral::BigInt(digits)) => {
            writer.write(&format!("{digits}n"));
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => {
            if let HirExpressionKind::Literal(HirLiteral::Int(value)) = &operand.kind {
                writer.write(&format!("-{value}{suffix}"));
            } else {
                writer.write("-(");
                write_range_operand(codegen, operand, carrier, writer)?;
                writer.write(")");
            }
        }
        _ => {
            writer.write("BigInt(");
            generate_expr(codegen, expr, writer)?;
            writer.write(")");
        }
    }
    Ok(())
}

/// A literal `for range <start>…<end> [step <step>]` walk.
///
/// Reverse walks start at the highest member of the written interval. An unbounded `∞` / `-∞`
/// end walks until the body exits. The written stride stays
/// positive (every carrier traps a nonpositive value at loop entry with the same
/// text the runtime `Intervallum` walk traps). The counter advances and
/// terminates on the counter's carrier — exact `bigint`
/// at any `i64` edge for [`RangeCarrier::Exact`], plain `number` for
/// [`RangeCarrier::Number`].
fn write_literal_range_walk(
    codegen: &TsCodegen<'_>,
    binding: radix_hir::DefId,
    mutable: bool,
    iter: &HirExpression,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let binder_dynamic_integer = range_binder_dynamic_integer(codegen, iter);
    let emitted = write_counted_range_loop(codegen, iter, writer, |codegen, value, writer| {
        write_range_walk_pass(
            codegen,
            binding,
            mutable,
            binder_dynamic_integer,
            block,
            false,
            value,
            writer,
        )
    })?;
    if !emitted {
        return Ok(false);
    }
    writer.newline();
    Ok(true)
}

/// Emit one pass of a range walk: the binder declaration and the authored body.
///
/// A mutable `int` binder is reassigned through the exact store, which yields
/// the split `number | bigint` carrier; the walk's counter alone would infer the
/// narrower `number`, so the declaration spells the carrier out. The binder and
/// the authored body keep distinct lexical scopes: a legal local declaration
/// may shadow the binder name.
pub(crate) fn write_range_walk_pass(
    codegen: &TsCodegen<'_>,
    binding: radix_hir::DefId,
    mutable: bool,
    binder_dynamic_integer: bool,
    block: &HirBlock,
    inline: bool,
    value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(if mutable { "let " } else { "const " });
    writer.write(codegen.resolve_def(binding));
    if mutable && binder_dynamic_integer {
        writer.write(": number | bigint");
    }
    writer.writeln(&format!(" = {value};"));
    generate_loop_block(codegen, block, inline, writer)
}

/// Emit a value-position `for` over a literal range whose end is `∞` / `-∞`.
///
/// Value position wraps the walk in the caller's IIFE, so the counted loop must
/// own the counter instead of materializing the runtime `Intervallum`: an
/// unbounded interval's eager array never finishes, so its body would never
/// run.
pub(crate) fn write_unbounded_range_value_walk(
    codegen: &TsCodegen<'_>,
    binding: radix_hir::DefId,
    mutable: bool,
    iter: &HirExpression,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let binder_dynamic_integer = range_binder_dynamic_integer(codegen, iter);
    write_counted_range_loop(codegen, iter, writer, |codegen, value, writer| {
        write_range_walk_pass(
            codegen,
            binding,
            mutable,
            binder_dynamic_integer,
            block,
            true,
            value,
            writer,
        )
    })
}

/// Whether the walk's binder is the split `number | bigint` integer carrier.
pub(crate) fn range_binder_dynamic_integer(codegen: &TsCodegen<'_>, iter: &HirExpression) -> bool {
    iter.ty.is_some_and(|ty| match codegen.types.get(ty) {
        Type::Range(element, _) => crate::types::is_dynamic_integer_type(
            expr::normalize_receiver_type(codegen.types.get(*element), codegen),
        ),
        _ => false,
    })
}

/// Reverse heads retain source-order bounds. The exclusive seed is one
/// below the upper bound, even when the stride exceeds one.
pub(crate) fn range_seed(
    start: &str,
    end: &str,
    kind: HirRangeKind,
    descending: bool,
    carrier: RangeCarrier,
) -> String {
    if !descending {
        return start.to_owned();
    }
    if matches!(kind, HirRangeKind::Inclusive) {
        return end.to_owned();
    }
    let one = match carrier {
        RangeCarrier::Exact => "1n",
        RangeCarrier::Number => "1",
    };
    format!("{end} - {one}")
}

pub(crate) fn range_condition(
    cursor: &str,
    start: &str,
    end: &str,
    kind: HirRangeKind,
    descending: bool,
) -> String {
    if descending {
        return format!("{cursor} >= {start}");
    }
    let op = match kind {
        HirRangeKind::Inclusive => "<=",
        HirRangeKind::Exclusive => "<",
    };
    format!("{cursor} {op} {end}")
}

/// The counting loop shared by every range statement walk: the carrier-selected
/// bounds, the positive-stride entry trap, the explicit direction and the
/// admission test, with each admitted value handed to `emit_pass`.
///
/// An unbounded `∞` / `-∞` end walks until the body exits; its counter rides the
/// exact `bigint` carrier because the walk itself has no bound to prove the
/// counter stays inside the exactly representable `number` integers.
///
/// The loop opens its own brace scope and leaves the closing ` }` to the caller
/// so a materializing caller can push into an array declared before it. Each
/// pass receives the value a statement binder would observe, preserving large
/// dynamic integers on the exact carrier.
pub(crate) fn write_counted_range_loop(
    codegen: &TsCodegen<'_>,
    iter: &HirExpression,
    writer: &mut CodeWriter,
    emit_pass: impl FnOnce(&TsCodegen<'_>, &str, &mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<bool, CodegenError> {
    let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        descending,
        ..
    } = &iter.kind
    else {
        return Ok(false);
    };
    let (start, end, step, kind, descending) = (start, end, step.as_deref(), *kind, *descending);
    // `inf` uses bigint; dynamic integers retain bigint outside the safe
    // number range, while narrower integer binders use number.
    let binder_inf = iter.ty.is_some_and(|ty| match codegen.types.get(ty) {
        Type::Range(element, _) => expr::is_inf_type(codegen.types, *element),
        _ => false,
    });
    if let Some(direction) = radix_hir::unbounded_range_direction(end) {
        return write_unbounded_counted_loop(
            codegen,
            start,
            step,
            direction,
            binder_inf,
            range_binder_dynamic_integer(codegen, iter),
            start.id.0,
            writer,
            emit_pass,
        );
    }
    let carrier = range_carrier(
        binder_inf,
        [Some(&**start), Some(&**end), step].into_iter().flatten(),
    );
    let scope = start.id.0;
    let from = codegen.temp_name('s', scope);
    let bound = codegen.temp_name('e', scope);
    let stride = codegen.temp_name('d', scope);
    let counter = codegen.temp_name('n', scope);

    writer.write("{ ");
    writer.write(&format!("const {from} = "));
    write_range_operand(codegen, start, carrier, writer)?;
    writer.write(&format!("; const {bound} = "));
    write_range_operand(codegen, end, carrier, writer)?;
    writer.write(&format!("; const {stride} = "));
    if let Some(step) = step {
        write_range_operand(codegen, step, carrier, writer)?;
        writer.write(&format!(
            "; if (!({stride} > {})) throw __faberRaise(\"range step must be positive\",70,false)",
            match carrier {
                RangeCarrier::Exact => "0n",
                RangeCarrier::Number => "0",
            }
        ));
    } else {
        writer.write(match carrier {
            RangeCarrier::Exact => "1n",
            RangeCarrier::Number => "1",
        });
    }
    let seed = range_seed(&from, &bound, kind, descending, carrier);
    let condition = range_condition(&counter, &from, &bound, kind, descending);
    let advance = if descending { "-=" } else { "+=" };
    writer.write(&format!(
        "; for (let {counter} = {seed}; {condition}; {counter} {advance} {stride}) "
    ));
    writer.writeln("{");
    let value = match (carrier, binder_inf) {
        (RangeCarrier::Exact, false) if range_binder_dynamic_integer(codegen, iter) => format!(
            "({counter} >= -9007199254740991n && {counter} <= 9007199254740991n ? Number({counter}) : {counter})"
        ),
        (RangeCarrier::Exact, false) => format!("Number({counter})"),
        (RangeCarrier::Exact, true) | (RangeCarrier::Number, _) => counter.clone(),
    };
    let mut pass = Ok(());
    writer.indented(|writer| {
        pass = emit_pass(codegen, &value, writer);
    });
    pass?;
    writer.writeln("}");
    writer.write(" }");
    Ok(true)
}

/// An unbounded `for ∞` / `for range start ‥ ±∞` walk.
///
/// The counter is a private `bigint` so a `varia` binder's own writes cannot
/// steer the walk, and it advances in the loop's update clause so `perge`
/// still advances. A written step keeps the counted walk's positivity trap at
/// entry; the direction comes from the `∞` / `-∞` end alone.
#[allow(clippy::too_many_arguments)]
fn write_unbounded_counted_loop(
    codegen: &TsCodegen<'_>,
    start: &HirExpression,
    step: Option<&HirExpression>,
    direction: radix_hir::HirUnboundedRangeDirection,
    binder_inf: bool,
    binder_dynamic_integer: bool,
    scope: u32,
    writer: &mut CodeWriter,
    emit_pass: impl FnOnce(&TsCodegen<'_>, &str, &mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<bool, CodegenError> {
    let from = codegen.temp_name('s', scope);
    let stride = codegen.temp_name('d', scope);
    let counter = codegen.temp_name('n', scope);
    writer.write("{ ");
    writer.write(&format!("const {from} = "));
    write_range_operand(codegen, start, RangeCarrier::Exact, writer)?;
    writer.write(&format!("; const {stride} = "));
    if let Some(step) = step {
        write_range_operand(codegen, step, RangeCarrier::Exact, writer)?;
        writer.write(&format!(
            "; if (!({stride} > 0n)) throw __faberRaise(\"range step must be positive\",70,false)"
        ));
    } else {
        writer.write("1n");
    }
    let advance = match direction {
        radix_hir::HirUnboundedRangeDirection::Ascending => "+=",
        radix_hir::HirUnboundedRangeDirection::Descending => "-=",
    };
    writer.write(&format!(
        "; for (let {counter} = {from};; {counter} {advance} {stride}) "
    ));
    writer.writeln("{");
    let value = if binder_inf {
        counter.clone()
    } else if binder_dynamic_integer {
        format!(
            "({counter} > 9007199254740991n || {counter} < -9007199254740991n ? {counter} : Number({counter}))"
        )
    } else {
        format!("Number({counter})")
    };
    let mut pass = Ok(());
    writer.indented(|writer| {
        pass = emit_pass(codegen, &value, writer);
    });
    pass?;
    writer.writeln("}");
    writer.write(" }");
    Ok(true)
}

fn write_if_stmt(
    codegen: &TsCodegen<'_>,
    cond: &HirExpression,
    then_block: &HirBlock,
    else_block: Option<&HirBlock>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("if (");
    generate_condition_expr(codegen, cond, writer)?;
    writer.write(") ");
    generate_block(codegen, then_block, writer)?;
    if let Some(else_block) = else_block {
        writer.write(" else ");
        generate_arm_block(codegen, else_block, writer)?;
    }
    writer.newline();
    Ok(())
}

fn write_return_expr(
    codegen: &TsCodegen<'_>,
    expr: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("return ");
    write_return_value(codegen, expr, writer)?;
    writer.writeln(";");
    Ok(())
}

fn block_contains_return(block: &HirBlock) -> bool {
    block.statements.iter().any(stmt_contains_return)
        || block.expr.as_deref().is_some_and(expr_contains_return)
}

/// Conservative refusal check for wrappers not using completion routing.
/// The wrapper does not implement a breakable scope for `block` itself.
pub(crate) fn block_escapes_value_wrapper(block: &HirBlock) -> bool {
    block_contains_return_outside_closure(block)
        || block_contains_escaping_break(block)
        || !breakable::passthrough_perge_sites(block).is_empty()
}

// Failable statement bodies emit their own breakable loop inside the IIFE.
// A pass-through continue is safe only if its route also labels that loop;
// a label in an outer closure is not a legal JavaScript jump target.
fn failable_wrapper_has_unroutable_jump(codegen: &TsCodegen<'_>, block: &HirBlock) -> bool {
    if !breakable::is_breakable(block) && block_contains_escaping_break(block) {
        return true;
    }
    let wrapper = codegen.perge_routes().wrapper(block);
    breakable::passthrough_perge_sites(block)
        .into_iter()
        .any(|site| wrapper.is_none() || codegen.perge_routes().route(site) != wrapper)
}

/// The named refusal for escaping control flow in a value-position block.
pub(crate) fn block_value_control_flow_refusal() -> CodegenError {
    CodegenError::not_yet(
        "this control transfer across a TypeScript value wrapper is not supported",
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "ts_block_value_control_flow_unsupported",
        )],
    )
}

/// Whether the block contains a `redde` that belongs to an enclosing function,
/// not to a closure literal or reduction term nested inside the block.
pub(crate) fn block_contains_return_outside_closure(block: &HirBlock) -> bool {
    struct ReturnFinder {
        found: bool,
    }

    impl radix_hir::visit::HirVisitor for ReturnFinder {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if self.found {
                return;
            }
            if matches!(stmt.kind, HirStatementKind::Return(_)) {
                self.found = true;
                return;
            }
            radix_hir::visit::walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if matches!(expr.kind, HirExpressionKind::Closure(..)) {
                return;
            }
            // A reduction term is its own function: its returns yield terms,
            // not values from the enclosing function. Other reduction inputs
            // still execute in the enclosing context and must be visited.
            if let HirExpressionKind::Reduction {
                source,
                lockstep,
                group,
                filter,
                identity,
                prelude,
                ..
            } = &expr.kind
            {
                for stmt in prelude {
                    self.visit_stmt(stmt);
                }
                self.visit_expr(source);
                for extra in lockstep {
                    self.visit_expr(&extra.source);
                }
                if let Some(group) = group {
                    self.visit_expr(group);
                }
                if let Some(filter) = filter {
                    self.visit_expr(filter);
                }
                if let Some(identity) = identity {
                    self.visit_expr(identity);
                }
                return;
            }
            match &expr.kind {
                HirExpressionKind::Scan { source, group, .. } => {
                    self.visit_expr(source);
                    if let Some(group) = group {
                        self.visit_expr(group);
                    }
                }
                HirExpressionKind::Sort { source, .. } => self.visit_expr(source),
                _ => radix_hir::visit::walk_expr(self, expr),
            }
        }
    }

    let mut finder = ReturnFinder { found: false };
    finder.visit_block(block);
    finder.found
}

/// Whether the block contains a `rumpe` that escapes the wrapper because it
/// targets neither a nested loop nor a nested breakable scope.
fn block_contains_escaping_break(block: &HirBlock) -> bool {
    struct BreakFinder {
        found: bool,
    }

    impl radix_hir::visit::HirVisitor for BreakFinder {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if self.found {
                return;
            }
            if matches!(stmt.kind, HirStatementKind::Break(_)) {
                self.found = true;
                return;
            }
            radix_hir::visit::walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            match &expr.kind {
                HirExpressionKind::For { .. }
                | HirExpressionKind::ForLockstep { .. }
                | HirExpressionKind::ForFields { .. }
                | HirExpressionKind::ForRange { .. }
                | HirExpressionKind::Reduction { .. }
                | HirExpressionKind::CarriedReduce { .. }
                | HirExpressionKind::Scan { .. }
                | HirExpressionKind::Route { .. }
                | HirExpressionKind::Closure(..) => return,
                HirExpressionKind::Block(inner) if breakable::is_breakable(inner) => return,
                _ => {}
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let mut finder = BreakFinder { found: false };
    finder.visit_block(block);
    finder.found
}

/// Whether the block leaves the function on every path: an unconditional
/// top-level `redde` statement (never one nested under a branch or loop).
fn block_always_returns(block: &HirBlock) -> bool {
    !breakable::block_may_exit_early(block)
        && block
            .statements
            .iter()
            .any(|stmt| matches!(stmt.kind, HirStatementKind::Return(_)))
}

fn stmt_contains_return(stmt: &HirStatement) -> bool {
    match &stmt.kind {
        HirStatementKind::Return(_) => true,
        HirStatementKind::Expr(expr) => expr_contains_return(expr),
        HirStatementKind::Guard(custodi) => custodi
            .clauses
            .iter()
            .any(|clause| block_contains_return(&clause.body)),
        _ => false,
    }
}

/// Whether evaluating `expr` can leave the enclosing block by `redde` or `iace`
/// (a throw as the tail of an arm counts). Such an expression is control flow
/// that has to be emitted as statements: spelled as a value it would sit in its
/// own function and wrap the arms' already-shaped results a second time.
pub(crate) fn expr_exits_block(expr: &HirExpression) -> bool {
    let block_exits = |block: &HirBlock| {
        block_contains_return(block) || block.expr.as_deref().is_some_and(expr_exits_block)
    };
    match &expr.kind {
        HirExpressionKind::Throw(_) => true,
        HirExpressionKind::Block(block) => block_exits(block),
        HirExpressionKind::If {
            then_block,
            else_block,
            ..
        } => block_exits(then_block) || else_block.as_ref().is_some_and(block_exits),
        HirExpressionKind::Match { arms, .. } => arms.iter().any(|arm| expr_exits_block(&arm.body)),
        _ => expr_contains_return(expr),
    }
}

fn expr_contains_return(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Block(block)
        | HirExpressionKind::ForLockstep { body: block, .. }
        | HirExpressionKind::ForRange { body: block, .. }
        | HirExpressionKind::For { body: block, .. } => block_contains_return(block),
        HirExpressionKind::If {
            then_block,
            then_catch,
            else_block,
            ..
        } => {
            block_contains_return(then_block)
                || then_catch
                    .as_deref()
                    .is_some_and(|catch| block_contains_return(&catch.body))
                || else_block.as_ref().is_some_and(block_contains_return)
        }
        HirExpressionKind::Handled { body, catch } => {
            block_contains_return(body) || block_contains_return(&catch.body)
        }
        HirExpressionKind::Match { arms, .. } => {
            arms.iter().any(|arm| expr_contains_return(&arm.body))
        }
        _ => false,
    }
}

fn write_inline_return_expr(
    codegen: &TsCodegen<'_>,
    expr: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("return ");
    write_return_value(codegen, expr, writer)?;
    writer.write("; ");
    Ok(())
}

fn write_return_value(
    codegen: &TsCodegen<'_>,
    expr: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if codegen.current_err_ty().is_some() {
        if let Some(expr) = expr {
            if let HirExpressionKind::Throw(value) = &expr.kind {
                write_failable_error_value(codegen, value, writer)?;
                return Ok(());
            }
            if codegen.is_direct_failable_call(expr) {
                codegen.mark_result_call(expr);
                generate_expr(codegen, expr, writer)?;
                return Ok(());
            }
            // A bare `↦` conversion (no `⊥` default) propagates its runtime
            // failure as the error channel instead of letting the throw crash
            // the program.
            if expr::write_failable_conversion_value(codegen, expr, writer)? {
                return Ok(());
            }
        }
        writer.write("{ ok: true as const, value: ");
        if let Some(expr) = expr {
            write_returned_value(codegen, expr, writer)?;
        } else {
            writer.write("undefined");
        }
        writer.write(" }");
        return Ok(());
    }

    if let Some(expr) = expr {
        write_returned_value(codegen, expr, writer)?;
    }
    Ok(())
}

/// An enclosing function may have a different error channel from the
/// protected block we are leaving. Evaluate the payload in its original
/// context, but form the success carrier for the destination.
fn write_transfer_return_value(
    codegen: &TsCodegen<'_>,
    expr: Option<&HirExpression>,
    channel: ReturnChannel,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ReturnChannel {
        err_ty,
        crosses_handler,
    } = channel;
    if !crosses_handler && expr.is_some() {
        return write_return_value(codegen, expr, writer);
    }
    if expr.is_some_and(|expr| {
        matches!(expr.kind, HirExpressionKind::Throw(_))
            || (codegen.current_err_ty().is_some()
                && (codegen.is_direct_failable_call(expr)
                    || expr::is_fail_capable_conversion(expr)))
    }) {
        return Err(block_value_control_flow_refusal());
    }
    if err_ty.is_some() {
        writer.write("{ ok: true as const, value: ");
    }
    if let Some(expr) = expr {
        write_returned_value(codegen, expr, writer)?;
    } else {
        writer.write("undefined");
    }
    if err_ty.is_some() {
        writer.write(" }");
    }
    Ok(())
}

/// A returned value. A register-class `vector`/`matrix` read from a place is
/// duplicated, because the caller receives a value of its own (operator ruling
/// 7b25889f R1: `b ← a` copies).
fn write_returned_value(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if codegen.wide_int_value() {
        return crate::expr::inf::write_wide(codegen, expr, writer);
    }
    if !register_class_store_copies(codegen, expr) {
        return generate_expr_bare(codegen, expr, writer);
    }
    writer.write(&codegen.runtime_helper(&DUP_DUPLICATE));
    writer.write("(");
    generate_expr_bare(codegen, expr, writer)?;
    writer.write(")");
    Ok(())
}

fn write_throw_return_if_failable(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if codegen.current_err_ty().is_none() {
        return Ok(false);
    }
    let HirExpressionKind::Throw(value) = &expr.kind else {
        return Ok(false);
    };

    write_failure_return(codegen, writer, |writer| {
        write_failable_error_value(codegen, value, writer)
    })?;
    Ok(true)
}

fn write_failure_return(
    codegen: &TsCodegen<'_>,
    writer: &mut CodeWriter,
    value: impl Fn(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    if !codegen
        .transfers
        .write_jump(codegen, Jump::Failure, writer, |_, writer| value(writer))?
    {
        writer.write("return ");
        value(writer)?;
        writer.writeln(";");
    }
    Ok(())
}

fn write_failable_error_value(
    codegen: &TsCodegen<'_>,
    value: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("{ ok: false as const, error: ");
    generate_expr_bare(codegen, value, writer)?;
    writer.write(" }");
    Ok(())
}
