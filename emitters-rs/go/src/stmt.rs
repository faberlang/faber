//! Statement and block emission for the Go backend.
//!
//! Statement codegen owns Go control-flow shape: blocks, local declarations,
//! explicit returns, loops, and statement-position `discerne`.
//! Expression codegen still renders expression values; this file decides when a
//! Faber expression must become a Go statement, a block tail return, or a
//! fail-closed codegen error because the statement form has no Go
//! representation.
//!
//! CONTRACTS
//! =========
//! - Tail expressions become `return` only in value/function block helpers that
//!   receive an expected result type.
//! - Entry-point blocks are emitted without braces because `lib.rs` owns the
//!   surrounding `func main()`.
//! - Local `nil` initialization uses `var` with the best available type because
//!   Go cannot infer a type from `nil`.
//! - Unsupported structured `cape` handlers, mixed pattern shapes, and missing
//!   variant metadata return [`CodegenError`] instead of emitting guessed Go.

use crate::ErrorReturn;
use crate::GoCodegen;
use crate::decl::capitalize;
use crate::expr::generate_conversio_expr;
use crate::expr::generate_expr;
use crate::expr::normalize_receiver_type;
use crate::expr::{
    CountedRangeLoop, MethodCall, bare_parse_conversio_target,
    generate_bare_parse_conversio_assignment, generate_counted_range_loop,
    generate_expr_for_go_type, generate_short_decl_initializer, is_statement_form_mutator,
    write_method_receiver,
};
use crate::failable_hoist::hoist_nested_failable_calls;
use crate::types::{type_to_go, zero_value_to_go};
use radix_codegen_shared::conversio_arm::conversio_arm_begin;
use radix_codegen_shared::hygiene;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirLocal, HirLocalSize,
    HirStatement, HirStatementKind,
};
use radix_types::{IndexExpr, Primitive, Type, TypeId};

#[allow(clippy::match_same_arms)]
fn nil_init_type(expr: &radix_hir::HirExpression) -> Option<TypeId> {
    // `nil` cannot stand alone in Go short declarations. Conversions around
    // nil carry the target type needed to write a typed `var x T = nil`.
    match &expr.kind {
        HirExpressionKind::Literal(radix_hir::HirLiteral::Nil) => expr.ty,
        HirExpressionKind::Ascribe { source, target, .. }
            if matches!(
                source.kind,
                HirExpressionKind::Literal(radix_hir::HirLiteral::Nil)
            ) =>
        {
            Some(*target)
        }
        HirExpressionKind::Conversion { source, target, .. }
            if matches!(
                source.kind,
                HirExpressionKind::Literal(radix_hir::HirLiteral::Nil)
            ) =>
        {
            let HirConversionTarget::Type(ty) = target;
            Some(*ty)
        }
        _ => None,
    }
}

pub(super) fn write_prefixed_block<P>(
    codegen: &GoCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
    result_ty: Option<TypeId>,
    prelude: P,
) -> Result<(), CodegenError>
where
    P: FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
{
    let witnesses = codegen.size_witness_locals.borrow().clone();
    writer.writeln("{");
    let mut result = Ok(());
    let mut prelude = Some(prelude);
    writer.indented(|writer| {
        if let Some(prelude) = prelude.take() {
            result = prelude(writer);
        }
        if result.is_ok() {
            result = write_block_body(codegen, block, writer, result_ty);
        }
    });
    codegen.replace_size_witness_locals(witnesses);
    result?;
    writer.write("}");
    Ok(())
}

/// Emit a block's statements and its synthesized tail `return`, without braces.
///
/// A tail expression becomes `return <expr>`, typed to `result_ty` or to the
/// enclosing function's return type.
pub(super) fn write_block_body(
    codegen: &GoCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
    result_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    for stmt in &block.statements {
        generate_stmt(
            codegen,
            stmt,
            writer,
            result_ty.or_else(|| codegen.current_return_ty()),
        )?;
    }
    if let Some(expr) = &block.expr {
        writer.write("return ");
        if let Some(result_ty) = result_ty.or_else(|| codegen.current_return_ty()) {
            generate_expr_for_go_type(codegen, expr, result_ty, writer)?;
        } else {
            generate_expr(codegen, expr, writer)?;
        }
        writer.newline();
    }
    Ok(())
}

/// Generate a block as a Go statement group.
///
/// # Errors
///
/// Returns `CodegenError` when a contained statement cannot be emitted.
pub fn generate_block<F>(
    codegen: &GoCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
    prelude: F,
) -> Result<(), CodegenError>
where
    F: FnOnce(&mut CodeWriter),
{
    write_prefixed_block(codegen, block, writer, None, |writer| {
        prelude(writer);
        Ok(())
    })
}

pub(super) fn write_value_block(
    codegen: &GoCodegen<'_>,
    block: &HirBlock,
    result_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_prefixed_block(codegen, block, writer, Some(result_ty), |_| Ok(()))
}

pub(super) fn block_can_fall_through(body: &HirBlock) -> bool {
    if body.expr.is_some() {
        return false;
    }

    let Some(last) = body.statements.last() else {
        return true;
    };

    if let HirStatementKind::Expr(expr) = &last.kind
        && dispatch_always_leaves(expr)
    {
        return false;
    }
    !matches!(
        &last.kind,
        HirStatementKind::Return(_)
            | HirStatementKind::Expr(radix_hir::HirExpression {
                kind: HirExpressionKind::Throw(_),
                ..
            })
    )
}

/// Emit only the statements inside a block (no braces).
///
/// WHY: Used for the entry-point `main()` body where the braces are
/// already emitted by the caller.
///
/// # Errors
///
/// Returns `CodegenError` when a contained statement cannot be emitted.
pub fn generate_block_stmts(
    codegen: &GoCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for stmt in &block.statements {
        generate_stmt(codegen, stmt, writer, None)?;
    }
    if let Some(expr) = &block.expr {
        // `main exit <expr>` ends the process with its value only after a POSIX
        // range check. The IIFE binds it once so calls and side effects are not repeated.
        let ends_process =
            radix_codegen_shared::entry_exit::entry_exit_expr(block, codegen.types).is_some();
        if ends_process {
            let status = codegen.temp_name('e', expr.id.0);
            writer.write(&format!(
                "func({status} int) {{ if {status} < 0 || {status} > 255 {{ "
            ));
            writer.write(&crate::trap_form::fail(
                codegen,
                "main exit code outside 0..255",
            ));
            writer.write(&format!(" }}; os.Exit(int({status})) }}("));
        }
        generate_expr(codegen, expr, writer)?;
        if ends_process {
            writer.write(")");
        }
        writer.newline();
    }
    Ok(())
}

/// Emit an `if` statement without its trailing newline, except that an
/// outdented `else` (see [`can_outdent_else`]) leaves the writer at a line
/// start. An `else` block that holds exactly one chainable `if` is emitted as
/// `else if`.
///
/// `outdent_else` is false for an `if` that is itself the `else` of a chain:
/// its trailing statements would belong to the chain's enclosing `else`.
fn write_if_chain(
    codegen: &GoCodegen<'_>,
    cond: &HirExpression,
    then_block: &HirBlock,
    else_block: Option<&HirBlock>,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
    outdent_else: bool,
) -> Result<(), CodegenError> {
    hoist_nested_failable_calls(codegen, cond, false, writer, current_return_ty)?;
    writer.write("if ");
    // A null-check-narrowed optional bool is `*bool` storage: the condition
    // reads the value.
    crate::expr::generate_narrowed_use_expr(codegen, cond, writer)?;
    writer.write(" ");
    write_stmt_block(codegen, then_block, writer, current_return_ty)?;
    if let Some(else_block) = else_block {
        if outdent_else && can_outdent_else(codegen, then_block, else_block) {
            writer.newline();
            return write_outdented_else(codegen, else_block, writer, current_return_ty);
        }
        writer.write(" else ");
        if let Some((nested_cond, nested_then, nested_else)) =
            chainable_else_if(codegen, else_block).filter(|(cond, _, _)| {
                !codegen.in_failable_context()
                    || (!crate::failable_hoist::expression_has_failable_conversion(codegen, cond)
                        && !crate::failable_hoist::expression_has_failable_call(codegen, cond))
            })
        {
            write_if_chain(
                codegen,
                nested_cond,
                nested_then,
                nested_else,
                writer,
                current_return_ty,
                false,
            )?;
        } else {
            write_stmt_block(codegen, else_block, writer, current_return_ty)?;
        }
    }
    Ok(())
}

/// Whether the `else` block can follow its `if` as plain statements.
///
/// WHY: when the `then` arm never falls through, the `else` statements run
/// exactly when the condition is false, so the `else { }` nesting is
/// redundant. Scope must not change: a top-level declaration in the `else`
/// block would leak into the enclosing scope, and a breakable or
/// perge-routed block keeps its own scope. A chainable `else if` stays a
/// chain.
fn can_outdent_else(codegen: &GoCodegen<'_>, then_block: &HirBlock, else_block: &HirBlock) -> bool {
    let scoped = |block: &HirBlock| {
        radix_codegen_shared::breakable::is_breakable(block)
            || codegen.perge_routes().wrapper(block).is_some()
    };
    radix_codegen_shared::terminates::block_always_terminates(then_block)
        && !scoped(then_block)
        && !scoped(else_block)
        && chainable_else_if(codegen, else_block).is_none()
        && else_block
            .statements
            .iter()
            .all(|stmt| !matches!(stmt.kind, HirStatementKind::Local(_)))
}

/// Emit the statements of an `else` block at the enclosing indentation.
fn write_outdented_else(
    codegen: &GoCodegen<'_>,
    else_block: &HirBlock,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    for stmt in &else_block.statements {
        generate_stmt(codegen, stmt, writer, current_return_ty)?;
    }
    if let Some(expr) = else_block.expr.as_deref() {
        write_expr_stmt(codegen, expr, writer, current_return_ty)?;
    }
    Ok(())
}

type IfParts<'a> = (&'a HirExpression, &'a HirBlock, Option<&'a HirBlock>);

/// The `if` an `else` block consists of, when it can be emitted as `else if`.
///
/// WHY: Go has no statement prelude between `else` and `if`, so the nested
/// condition must need no hoisted failable calls; a block that is breakable or
/// perge-routed keeps its own scope.
fn chainable_else_if<'a>(codegen: &GoCodegen<'_>, block: &'a HirBlock) -> Option<IfParts<'a>> {
    if radix_codegen_shared::breakable::is_breakable(block)
        || codegen.perge_routes().wrapper(block).is_some()
    {
        return None;
    }
    let nested = match (block.statements.as_slice(), block.expr.as_deref()) {
        ([stmt], None) => {
            if codegen.perge_routes().open(stmt).is_some() {
                return None;
            }
            match &stmt.kind {
                HirStatementKind::Expr(expr) => expr,
                _ => return None,
            }
        }
        ([], Some(expr)) => expr,
        _ => return None,
    };
    let HirExpressionKind::If {
        cond,
        then_block,
        then_catch: None,
        else_block,
    } = &nested.kind
    else {
        return None;
    };
    if condition_may_hoist(codegen, cond) {
        return None;
    }
    Some((cond, then_block, else_block.as_ref()))
}

/// Whether emitting `cond` as an `if` condition could write hoisted failable
/// calls ahead of the statement. Conservative: any call or conversion counts.
fn condition_may_hoist(codegen: &GoCodegen<'_>, cond: &HirExpression) -> bool {
    struct CallFinder(bool);

    impl radix_hir::visit::HirVisitor for CallFinder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                expr.kind,
                HirExpressionKind::Call(..)
                    | HirExpressionKind::MethodCall(..)
                    | HirExpressionKind::Conversion { .. }
            ) {
                self.0 = true;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    if !codegen.in_failable_context() || codegen.unhandled_call_panics() {
        return false;
    }
    let mut finder = CallFinder(false);
    radix_hir::visit::HirVisitor::visit_expr(&mut finder, cond);
    finder.0
}

fn write_stmt_block(
    codegen: &GoCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    write_stmt_block_guarded(codegen, block, writer, current_return_ty, None)
}

/// [`write_stmt_block`] with a map-loop size guard whose step-head comparison
/// opens the block (need b5ecd2a4).
fn write_stmt_block_guarded(
    codegen: &GoCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
    size_guard: Option<&crate::expr::MapSizeGuard<'_>>,
) -> Result<(), CodegenError> {
    write_stmt_block_opened(codegen, block, writer, current_return_ty, |writer| {
        if let Some(guard) = size_guard {
            guard.head_check(codegen, writer)?;
            writer.newline();
        }
        Ok(())
    })
}

/// [`write_stmt_block`] with a binder prelude that opens the block before
/// its statements: the lockstep walk's per-iteration element bindings.
fn write_stmt_block_with_prelude(
    codegen: &GoCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
    prelude: &str,
) -> Result<(), CodegenError> {
    write_stmt_block_opened(codegen, block, writer, current_return_ty, |writer| {
        if !prelude.is_empty() {
            writer.writeln(prelude);
        }
        Ok(())
    })
}

/// [`write_stmt_block`] whose block opens with `open`: the size guard's
/// step-head comparison or the loop binders' element declarations, then the
/// statements (and an unwrapped tail expression statement).
fn write_stmt_block_opened<F>(
    codegen: &GoCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
    open: F,
) -> Result<(), CodegenError>
where
    F: FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
{
    // Statement-position blocks keep tail expressions as expression statements.
    // Function/method blocks use declaration helpers when tails must return.
    let breakable = radix_codegen_shared::breakable::is_breakable(block);
    // Go drops the one-shot wrapper when the block cannot leave early, so a
    // depth bump belongs only to the `for` that `break` can target.
    let emits_for = breakable && radix_codegen_shared::breakable::block_may_exit_early(block);
    let mut result = Ok(());
    let label = codegen
        .perge_routes()
        .wrapper(block)
        .map(|route| codegen.temp_name('k', route));
    let loop_wrapped = radix_codegen_shared::breakable::write_labeled_breakable_scope(
        block,
        writer,
        radix_codegen_shared::breakable::BreakableLoopStyle::Go,
        label.as_deref(),
        |writer| {
            let _ordinary = emits_for.then(|| enter_ordinary_loop(codegen));
            result = open(writer);
            let next = {
                let mut context = codegen.carried_step.borrow_mut();
                context.as_mut().and_then(|context| {
                    if context.next.is_none()
                        && context
                            .active_loop
                            .is_some_and(|id| context.bodies.contains(&(id, block.span)))
                    {
                        let label = format!("__carry_next_{}", codegen.next_site_key());
                        context.next = Some(label.clone());
                        Some(label)
                    } else {
                        None
                    }
                })
            };
            if let Some(label) = &next {
                // Next leaves all body-local scopes, including nested ordinary
                // loops, and resumes after this innermost reduction step.
                writer.writeln(&format!("if false {{ goto {label} }}"));
                writer.writeln("{");
            }
            for stmt in &block.statements {
                if result.is_err() {
                    return;
                }
                result = generate_stmt(codegen, stmt, writer, current_return_ty);
            }
            if !breakable
                && result.is_ok()
                && let Some(expr) = block.expr.as_deref()
            {
                result = write_expr_stmt(codegen, expr, writer, current_return_ty);
            }
            if let Some(label) = next {
                writer.writeln("}");
                writer.writeln(&format!("{label}: ;"));
                if let Some(context) = codegen.carried_step.borrow_mut().as_mut() {
                    context.next = None;
                }
            }
        },
    );
    if result.is_ok()
        && loop_wrapped
        && let Some(expr) = block.expr.as_deref()
    {
        result = write_expr_stmt(codegen, expr, writer, current_return_ty);
    }
    result
}

/// Emit a `fac` statement whose body a `perge` passes through (ruling R3):
/// a flag, the statement with its wrapper loop labeled, then the re-issued
/// `perge` in the enclosing context.
fn generate_perge_routed_fac(
    codegen: &GoCodegen<'_>,
    stmt: &HirStatement,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
    route: u32,
) -> Result<(), CodegenError> {
    let flag = codegen.temp_name('k', route);
    writer.writeln(&format!("{flag} := false"));
    let result = generate_stmt(codegen, stmt, writer, current_return_ty);
    codegen.perge_routes().close(route);
    result?;
    writer.ensure_line_start();
    writer.writeln(&format!("if {flag} {{"));
    writer.indented(|writer| write_perge(codegen, writer, codegen.perge_routes().route(stmt.id)));
    writer.writeln("}");
    Ok(())
}

/// `perge`: a plain `continue`, or — when it exits a routed `fac` wrapper —
/// set that route's flag and break the labeled wrapper. At the
/// failable-generator consumer boundary there is no Go loop to continue, so
/// the callback accepts the element and leaves the failure slot clear.
fn write_perge(codegen: &GoCodegen<'_>, writer: &mut CodeWriter, route: Option<u32>) {
    match route {
        None if codegen.at_yield_consumer_boundary() => writer.writeln("return true"),
        None => writer.writeln("continue"),
        Some(route) => {
            let name = codegen.temp_name('k', route);
            writer.writeln(&format!("{name} = true"));
            writer.writeln(&format!("break {name}"));
        }
    }
}

/// One ordinary Go loop entered while a consumer callback may be open.
struct OrdinaryLoopGuard<'a> {
    codegen: &'a GoCodegen<'a>,
    previous: Option<u32>,
}

impl Drop for OrdinaryLoopGuard<'_> {
    fn drop(&mut self) {
        self.codegen.pop_ordinary_loop(self.previous);
    }
}

fn enter_ordinary_loop<'a>(codegen: &'a GoCodegen<'a>) -> OrdinaryLoopGuard<'a> {
    OrdinaryLoopGuard {
        codegen,
        previous: codegen.push_ordinary_loop(),
    }
}

/// The entry's raw `args` binding: the arguments after the program name,
/// which is `os.Args[0]` and never an element of the list.
fn write_entry_args_local(codegen: &GoCodegen<'_>, local: &HirLocal, writer: &mut CodeWriter) {
    let name = codegen.resolve_def(local.def_id);
    writer.write(name);
    writer.writeln(" := os.Args[1:]");
    if !codegen.is_used(local.def_id) {
        writer.write("_ = ");
        writer.writeln(name);
    }
}

/// Emit a single HIR statement.
///
/// # Errors
///
/// Returns `CodegenError` when the statement contains an unsupported form.
#[allow(clippy::too_many_lines)]
#[allow(clippy::match_same_arms)]
pub fn generate_stmt(
    codegen: &GoCodegen<'_>,
    stmt: &HirStatement,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if let Some(route) = codegen.perge_routes().open(stmt) {
        return generate_perge_routed_fac(codegen, stmt, writer, current_return_ty, route);
    }
    match &stmt.kind {
        HirStatementKind::Local(local) if codegen.is_entry_args_local(local) => {
            write_entry_args_local(codegen, local, writer);
        }
        HirStatementKind::Local(local) => {
            codegen
                .integer_binding_names
                .borrow_mut()
                .insert(local.def_id, local.name);
            // A `let size N ← …` declaration names a run-time int, so explicit
            // `size N` operands at call sites read its Go spelling from the
            // witness map; register it before any emission path returns.
            if local.size != HirLocalSize::None {
                codegen.insert_size_witness_local(local.name, &codegen.resolve_def(local.def_id));
            }
            // WHY: Go uses := for short variable declarations with inferred types,
            // and var for explicit types without initializers or nil values.
            let await_store_init = local.await_store_init(codegen.types);
            // `mut T x ← copy y`: the declared type carries the copy mode, so
            // a place initializer is wrapped in the same value-side marker
            // `x ← copy y` takes and emits the same independent duplicate.
            let copy_marked_init = copy_marked_local_init(codegen, local);
            if let Some(init) = await_store_init
                .as_ref()
                .or(copy_marked_init.as_ref())
                .or(local.init.as_ref())
            {
                // A shared list carrier stores the header pointer. The
                // declaration forms below unpack a call, parse text or
                // declare a typed nil: none of them can allocate the fresh
                // header the carrier needs, so they refuse by name instead
                // of emitting Go that silently shares the wrong header.
                let shared_list = codegen.is_shared_list(local.def_id);
                if shared_list
                    && (await_store_init.is_some()
                        || is_direct_failable_call(codegen, init)
                        || bare_parse_conversio_target(init, codegen).is_some()
                        || conversio_assign_parse_binding(codegen, local, init).is_some()
                        || conversio_assign_valor_collection(codegen, local, init).is_some()
                        || matches!(
                            init.kind,
                            HirExpressionKind::Literal(radix_hir::HirLiteral::Nil)
                        )
                        || nil_init_type(init).is_some()
                        || local
                            .ty
                            .is_some_and(|ty| local_init_requires_explicit_go_type(ty, codegen)))
                {
                    return Err(CodegenError {
                        message: "a shared list binding's initializer needs a Go declaration form that cannot allocate the fresh header the carrier stores".to_owned(),
                        args: vec![DiagnosticArg::new(
                            "issue",
                            crate::alias_hazard::ISSUE_LIST_ALIAS_LENGTH_CHANGE,
                        )],
                    });
                }
                if local.ty.or(init.ty).is_some_and(|ty| {
                    matches!(
                        normalize_receiver_type(codegen.types.get(ty), codegen.types),
                        Type::Primitive(Primitive::Void)
                    )
                }) {
                    write_expr_stmt(codegen, init, writer, current_return_ty)?;
                    return Ok(());
                }
                let name = codegen.resolve_def(local.def_id);
                let nil_init_ty = nil_init_type(init);
                if crate::copy_value::register_class_store_copies(codegen, init) {
                    // `b ← a` on a register-class vector is a copy
                    // (operator ruling 7b25889f R1): the carrier's `Duplicata`
                    // rebuilds the lanes, so a later lane write through `name`
                    // never reaches the source.
                    writer.write(name);
                    writer.write(" := (");
                    generate_expr(codegen, init, writer)?;
                    writer.writeln(").Duplicata()");
                    return Ok(());
                }
                hoist_operands_of_bare_parse_or_all(codegen, init, writer, current_return_ty)?;
                if is_direct_failable_call(codegen, init) {
                    require_failable_context(codegen)?;
                    writer.write(name);
                    writer.write(", err := ");
                    codegen.mark_raw_failable_call(init);
                    generate_expr(codegen, init, writer)?;
                    writer.newline();
                    write_call_error_propagation_check(
                        codegen,
                        init,
                        current_return_ty,
                        writer,
                        "err",
                    )?;
                } else if let Some(target) =
                    bare_parse_conversio_target(init, codegen).filter(|_| {
                        codegen.in_failable_context()
                            && codegen.hoisted_failable_call(init).is_none()
                    })
                {
                    generate_bare_parse_conversio_assignment(
                        codegen, init, target, name, "err", writer,
                    )?;
                    writer.newline();
                    write_error_propagation_check(codegen, current_return_ty, writer, "err")?;
                } else if let Some((source, target)) =
                    conversio_assign_parse_binding(codegen, local, init)
                {
                    // `let T x ↤ text` in a failable body: the parse failure
                    // leaves the frame through the error channel.
                    crate::expr::generate_parse_binding(
                        codegen,
                        source,
                        &[],
                        target,
                        name,
                        "err",
                        writer,
                    )?;
                    writer.newline();
                    write_error_propagation_check(codegen, current_return_ty, writer, "err")?;
                } else if let Some((source, target)) =
                    conversio_assign_valor_collection(codegen, local, init)
                {
                    // `let list<T>|map<K, V> x ↤ value` in a failable body: a
                    // root or element of the wrong shape leaves the frame
                    // through the error channel.
                    writer.write(name);
                    writer.write(", err := ");
                    codegen.arm_loud_exit(source);
                    let emitted = crate::expr::generate_conversio_expr(
                        codegen,
                        source,
                        target,
                        &[],
                        None,
                        writer,
                    );
                    let taken = codegen.disarm_loud_exit();
                    emitted?;
                    if !taken {
                        return Err(CodegenError {
                            message:
                                "Go cannot return this conversio's failure through the error channel"
                                    .to_owned(),
                            args: vec![radix_diagnostics::DiagnosticArg::new(
                                "issue",
                                "go_bare_conversio_in_failable_context",
                            )],
                        });
                    }
                    writer.newline();
                    write_error_propagation_check(codegen, current_return_ty, writer, "err")?;
                } else if matches!(
                    init.kind,
                    HirExpressionKind::Literal(radix_hir::HirLiteral::Nil)
                ) || nil_init_ty.is_some()
                {
                    writer.write("var ");
                    writer.write(name);
                    if let Some(ty) = local.ty.or(init.ty).or(nil_init_ty) {
                        writer.write(" ");
                        writer.write(&type_to_go(codegen, ty)?);
                    } else {
                        writer.write(" any");
                    }
                    writer.write(" = nil");
                    writer.newline();
                } else if let Some(ty) = local
                    .ty
                    .filter(|ty| local_init_requires_explicit_go_type(*ty, codegen))
                    && !matches!(
                        &init.kind,
                        HirExpressionKind::ConversionAssign { target, .. }
                            if matches!(&target.kind, HirExpressionKind::Path(def) if *def == local.def_id)
                    )
                {
                    writer.write("var ");
                    writer.write(name);
                    writer.write(" ");
                    writer.write(&type_to_go(codegen, ty)?);
                    writer.write(" = ");
                    // `var x any = any(v)` is redundant: Go boxes implicitly
                    // against an `any` declaration target.
                    if let HirExpressionKind::Conversion {
                        source,
                        target: HirConversionTarget::Type(target_ty),
                        ..
                    } = &init.kind
                    {
                        if matches!(
                            normalize_receiver_type(codegen.types.get(*target_ty), codegen.types),
                            Type::Primitive(Primitive::Value)
                        ) && !crate::expr::source_is_sermo(source, codegen)
                        {
                            let _arm_frame = conversio_arm_begin(source.ty, Some(*target_ty));
                            generate_expr(codegen, source, writer)?;
                        } else {
                            generate_expr_for_go_type(codegen, init, ty, writer)?;
                        }
                    } else {
                        generate_expr_for_go_type(codegen, init, ty, writer)?;
                    }
                    writer.newline();
                } else if !shared_list
                    && try_generate_list_algebra_statement(codegen, name, init, writer)?
                {
                    // Already emitted as a statement block; no `:=` binding.
                } else {
                    writer.write(name);
                    writer.write(" := ");
                    if shared_list {
                        // A shared list carrier binds the header pointer:
                        // paths, conditionals, coalesces, and forwarding calls
                        // keep the existing pointer; fresh values allocate one.
                        crate::expr::generate_list_ref_expr(codegen, init, writer)?;
                    } else if let Some(ty) = local.ty {
                        if let HirExpressionKind::ConversionAssign {
                            target,
                            source,
                            recovery,
                            ..
                        } = &init.kind
                        {
                            if matches!(
                                &target.kind,
                                HirExpressionKind::Path(def) if *def == local.def_id
                            ) {
                                // `sit T x ↤ value`: the binding's store is the
                                // declaration itself, so the initializer value is
                                // `source ↦ T ⊥ recovery` (the conversion result) —
                                // not an assignment expression (`x := x = v` is
                                // invalid Go). A ConversioAssign initializer whose
                                // target is a *different* place (`sit T x ← (y ↤ v)`)
                                // falls through to ordinary expression emission.
                                generate_conversio_expr(
                                    codegen,
                                    source,
                                    ty,
                                    &[],
                                    recovery.as_deref(),
                                    writer,
                                )?;
                            } else {
                                generate_expr_for_go_type(codegen, init, ty, writer)?;
                            }
                        } else {
                            generate_short_decl_initializer(codegen, init, ty, writer)?;
                        }
                    } else {
                        generate_expr(codegen, init, writer)?;
                    }
                    writer.newline();
                }
                if let HirExpressionKind::Conversion {
                    implicit: Some(site),
                    ..
                } = &init.kind
                    && let Some(origin) = site.inferred_from
                    && codegen
                        .promoted_integer_origins
                        .borrow_mut()
                        .remove(&(origin.start, origin.end))
                {
                    codegen
                        .promoted_integer_bindings
                        .borrow_mut()
                        .insert(local.def_id, site.clone());
                }
                if !codegen.is_used(local.def_id) {
                    writer.write("_ = ");
                    writer.writeln(name);
                }
            } else {
                writer.write("var ");
                writer.write(codegen.resolve_def(local.def_id));
                if let Some(ty) = local.ty {
                    writer.write(" ");
                    // A shared list carrier stores the header pointer, so its
                    // uninitialized declaration is `var x *[]T`.
                    if codegen.is_shared_list(local.def_id) {
                        writer.write("*");
                    }
                    writer.write(&type_to_go(codegen, ty)?);
                }
                writer.newline();
                if !codegen.is_used(local.def_id) {
                    writer.write("_ = ");
                    writer.writeln(codegen.resolve_def(local.def_id));
                }
            }
        }
        HirStatementKind::Expr(expr) => {
            write_expr_stmt(codegen, expr, writer, current_return_ty)?;
        }
        HirStatementKind::ReturnThread(value) => {
            if value.is_some() {
                return Err(CodegenError::not_yet(
                    "return thread lowering is pending".to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "return_thread_lowering_pending",
                    )],
                ));
            }
            let Some(launch) = codegen.kernel_launch() else {
                return Err(CodegenError::not_yet(
                    "return thread lowering is pending".to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "return_thread_lowering_pending",
                    )],
                ));
            };
            writer.writeln(&format!("continue {}", launch.return_label));
        }
        HirStatementKind::ReduceNext(value) => {
            let context = codegen.carried_step.borrow().clone();
            let Some(context) = context.as_ref() else {
                return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("go"));
            };
            let Some(next) = &context.next else {
                return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("go"));
            };
            writer.write(codegen.resolve_def(context.carry));
            writer.write(" = ");
            generate_expr_for_go_type(codegen, value, context.ty, writer)?;
            writer.writeln(&format!("; goto {next}"));
        }
        HirStatementKind::ReduceStop => {
            let context = codegen.carried_step.borrow();
            let Some(context) = context.as_ref().filter(|context| context.next.is_some()) else {
                return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("go"));
            };
            writer.writeln(&format!("goto {}", context.stop));
        }
        HirStatementKind::UnsupportedReduceStop => {
            return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("go"));
        }
        HirStatementKind::Return(expr) => {
            if let Some(expr) = expr {
                hoist_operands_of_bare_parse_or_all(codegen, expr, writer, current_return_ty)?;
                if is_direct_failable_call(codegen, expr) {
                    require_failable_context(codegen)?;
                    codegen.mark_raw_failable_call(expr);
                    let success_ty = current_return_ty.or_else(|| codegen.current_return_ty());
                    if success_ty.is_some_and(|ty| {
                        type_to_go(codegen, ty).is_ok_and(|go_ty| go_ty.is_empty())
                    }) {
                        writer.write("err := ");
                        generate_expr(codegen, expr, writer)?;
                        writer.newline();
                        write_call_error_propagation_check(
                            codegen,
                            expr,
                            current_return_ty,
                            writer,
                            "err",
                        )?;
                        if !write_yield_consumer_success(codegen, current_return_ty, writer, None)?
                        {
                            writer.writeln("return nil");
                        }
                    } else {
                        let value_name = codegen.temp_name('v', codegen.next_site_key());
                        writer.write(&value_name);
                        writer.write(", err := ");
                        generate_expr(codegen, expr, writer)?;
                        writer.newline();
                        write_call_error_propagation_check(
                            codegen,
                            expr,
                            current_return_ty,
                            writer,
                            "err",
                        )?;
                        // A success value returned through an optional result
                        // (`T ∪ none`, a Go pointer) is stored as its address.
                        let optional_result = success_ty
                            .and_then(|ty| type_to_go(codegen, ty).ok())
                            .is_some_and(|go_ty| go_ty.starts_with('*'))
                            && declared_call_result_ty(codegen, expr)
                                .and_then(|ty| type_to_go(codegen, ty).ok())
                                .is_some_and(|go_ty| !go_ty.starts_with('*'));
                        let mut emit_returned = |writer: &mut CodeWriter| {
                            if optional_result {
                                writer.write("&");
                            }
                            writer.write(&value_name);
                            Ok(())
                        };
                        if !write_yield_consumer_success(
                            codegen,
                            current_return_ty,
                            writer,
                            Some(&mut emit_returned),
                        )? {
                            writer.write("return ");
                            emit_returned(writer)?;
                            writer.writeln(", nil");
                        }
                    }
                } else if crate::expr::is_sermo_unit_failure_conversio(codegen, expr) {
                    write_expr_stmt(codegen, expr, writer, current_return_ty)?;
                    if !write_yield_consumer_success(codegen, current_return_ty, writer, None)? {
                        write_error_return(codegen, current_return_ty, writer, |writer| {
                            writer.write("nil");
                            Ok(())
                        })?;
                        writer.newline();
                    }
                } else if let Some(target) =
                    bare_parse_conversio_target(expr, codegen).filter(|_| {
                        codegen.in_failable_context()
                            && codegen.hoisted_failable_call(expr).is_none()
                    })
                {
                    let value_name = codegen.temp_name('v', codegen.next_site_key());
                    generate_bare_parse_conversio_assignment(
                        codegen,
                        expr,
                        target,
                        &value_name,
                        "err",
                        writer,
                    )?;
                    writer.newline();
                    write_error_propagation_check(codegen, current_return_ty, writer, "err")?;
                    let mut emit_returned = |writer: &mut CodeWriter| {
                        writer.write(&value_name);
                        Ok(())
                    };
                    if !write_yield_consumer_success(
                        codegen,
                        current_return_ty,
                        writer,
                        Some(&mut emit_returned),
                    )? {
                        writer.write("return ");
                        emit_returned(writer)?;
                        writer.writeln(", nil");
                    }
                } else {
                    let mut emit_returned = |writer: &mut CodeWriter| {
                        if codegen.current_shared_list_return() {
                            crate::expr::generate_list_ref_expr(codegen, expr, writer)
                        } else if let Some(return_ty) =
                            current_return_ty.or_else(|| codegen.current_return_ty())
                        {
                            generate_expr_for_go_type(codegen, expr, return_ty, writer)
                        } else {
                            generate_expr(codegen, expr, writer)
                        }
                    };
                    if !write_yield_consumer_success(
                        codegen,
                        current_return_ty,
                        writer,
                        Some(&mut emit_returned),
                    )? {
                        writer.write("return ");
                        emit_returned(writer)?;
                        if codegen.in_failable_context() {
                            writer.write(", nil");
                        }
                        writer.newline();
                    }
                }
            } else if !write_yield_consumer_success(codegen, current_return_ty, writer, None)? {
                if codegen.in_failable_context() {
                    write_error_return(codegen, current_return_ty, writer, |writer| {
                        writer.write("nil");
                        Ok(())
                    })?;
                    writer.newline();
                } else {
                    writer.writeln("return");
                }
            }
        }
        HirStatementKind::Break(None) => {
            if codegen.at_yield_consumer_boundary() {
                // Stop the drain. The failure slot stays clear: this is loop
                // control, not a producer or consumer error.
                writer.writeln("return false");
            } else {
                writer.writeln("break");
            }
        }
        HirStatementKind::Break(Some(_)) | HirStatementKind::Continue(Some(_)) => {
            return Err(radix_codegen_shared::targeted_control_target_unsupported_named("go"));
        }
        HirStatementKind::Continue(None) => {
            write_perge(codegen, writer, codegen.perge_routes().route(stmt.id));
        }
        HirStatementKind::Pass => writer.writeln("{ /* tacet: explicit noop */ }"),
        HirStatementKind::IncDec(inc_dec) => {
            if crate::expr::inc_dec_applies(codegen, &inc_dec.target) {
                // d11-6 row 4: `↑`/`↓` is a checked store, never a silent `++`.
                crate::expr::generate_inc_dec(
                    codegen,
                    &inc_dec.target,
                    inc_dec.op == radix_hir::HirIncDecOp::Inc,
                    writer,
                )?;
                writer.newline();
            } else {
                generate_expr(codegen, &inc_dec.target, writer)?;
                writer.writeln(match inc_dec.op {
                    radix_hir::HirIncDecOp::Inc => "++",
                    radix_hir::HirIncDecOp::Dec => "--",
                });
            }
        }
        HirStatementKind::Guard(custodi) => {
            for clause in &custodi.clauses {
                writer.write("if ");
                generate_expr(codegen, &clause.cond, writer)?;
                writer.write(" ");
                write_stmt_block(codegen, &clause.body, writer, current_return_ty)?;
                writer.newline();
            }
        }
    }
    Ok(())
}

/// The Go place a statement-form mutator writes through, as source text.
///
/// A plain `Path` receiver is its binding. `xs!.verb(..)` asserts an optional
/// binding (Go storage `*T`), so the place is the dereference `(*xs)`; a nil
/// pointer panics there, the Go form of the shared non-null trap. Any other
/// receiver shape has no statement-form place.
fn statement_mutator_place(
    codegen: &GoCodegen<'_>,
    receiver: &radix_hir::HirExpression,
) -> Option<String> {
    match &receiver.kind {
        HirExpressionKind::Path(def_id) => Some(codegen.place_name(*def_id)),
        HirExpressionKind::NonNull(object, radix_hir::HirNonNullKind::Value) => {
            let def_id = path_def_id(object)?;
            let name = codegen.place_name(def_id);
            let stores_option = object.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen.types),
                    Type::Option(_)
                )
            });
            Some(if stores_option {
                format!("(*{name})")
            } else {
                name
            })
        }
        _ => None,
    }
}

/// Whether `receiver` is an element or field place of a genus, record, or list
/// (`b.marks`, `a.h.marks`, `grid[i].marks`) whose type is a list-like
/// collection: the receiver of a statement-form mutator that is not a bare
/// binding. A set is excluded (its `adde` stores through the map reference) as
/// is a number (its field form is the stored-expression one).
fn is_collection_field_place(codegen: &GoCodegen<'_>, receiver: &radix_hir::HirExpression) -> bool {
    matches!(
        receiver.kind,
        HirExpressionKind::Field(..) | HirExpressionKind::Index(..)
    ) && receiver.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::Queue(_)
                | Type::Stack(_)
                | Type::BoundedQueue { .. }
                | Type::BoundedStack { .. }
                | Type::Primitive(Primitive::Bytes)
        )
    }) && is_place_chain(codegen, receiver)
}

/// Whether `expr` is a path, or a field of a genus or record place, or an element of a
/// list place: a chain [`render_mutator_place`] can render as one assignable Go
/// place.
fn is_place_chain(codegen: &GoCodegen<'_>, expr: &radix_hir::HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Path(_) => true,
        HirExpressionKind::Field(object, _) => {
            object.ty.is_some_and(|ty| {
                matches!(
                    normalize_receiver_type(codegen.types.get(ty), codegen.types),
                    Type::Record(_)
                ) || crate::expr::is_genus_value_type(
                    normalize_receiver_type(codegen.types.get(ty), codegen.types),
                    codegen.types,
                )
            }) && is_place_chain(codegen, object)
        }
        HirExpressionKind::Index(object, index) => {
            !matches!(index.kind, HirExpressionKind::Range { .. })
                && object.ty.is_some_and(|ty| {
                    matches!(
                        normalize_receiver_type(codegen.types.get(ty), codegen.types),
                        Type::Array(_) | Type::BoundedArray { .. } | Type::Map(_, _)
                    )
                })
                && is_place_chain(codegen, object)
        }
        _ => false,
    }
}

/// Whether `lhs` is a field of a list element (`grid[i].n`, `grid[i].h.n`): a
/// write target whose read form is a copy of the element, so it must be
/// rendered as a place instead.
fn is_element_field_place(codegen: &GoCodegen<'_>, lhs: &radix_hir::HirExpression) -> bool {
    fn through_element(expr: &radix_hir::HirExpression) -> bool {
        match &expr.kind {
            HirExpressionKind::Field(object, _) => through_element(object),
            HirExpressionKind::Index(..) => true,
            _ => false,
        }
    }
    matches!(lhs.kind, HirExpressionKind::Field(..))
        && through_element(lhs)
        && is_place_chain(codegen, lhs)
}

/// The Go place text of a binding, field or element receiver (see
/// [`is_collection_field_place`]). An element step binds and bounds-checks its
/// index in statements written to `writer` first, with the list's trap text,
/// so the returned place is assignable and read once per use.
fn render_mutator_place(
    codegen: &GoCodegen<'_>,
    expr: &radix_hir::HirExpression,
    writer: &mut CodeWriter,
) -> Result<String, CodegenError> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Ok(codegen.place_name(*def_id)),
        HirExpressionKind::Field(object, field) => {
            if let HirExpressionKind::Path(def_id) = object.kind {
                if let Some(var) = codegen.static_field_var(def_id, *field) {
                    return Ok(var.to_owned());
                }
                if codegen.is_struct_def(def_id) {
                    return Ok(format!(
                        "self.{}",
                        capitalize(codegen.resolve_symbol(*field))
                    ));
                }
            }
            let base = render_mutator_place(codegen, object, writer)?;
            Ok(format!(
                "{base}.{}",
                capitalize(codegen.resolve_symbol(*field))
            ))
        }
        HirExpressionKind::Index(object, index) => {
            let base = render_mutator_place(codegen, object, writer)?;
            let slot = codegen.temp_name('i', codegen.next_site_key());
            let map_key_ty = object.ty.and_then(|ty| {
                match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                    Type::Map(key, _) => Some(*key),
                    _ => None,
                }
            });
            if let Some(key_ty) = map_key_ty {
                // A map element is read through its key; a missing key traps
                // like the bracket read does.
                let mut text = CodeWriter::new();
                crate::expr::generate_map_key_expr(codegen, index, key_ty, &mut text)?;
                let missing = crate::trap_form::fail(codegen, "map missing key");
                writer.write(&format!(
                    "{slot} := {}; if _, ok := {base}[{slot}]; !ok {{ {missing} }}",
                    text.finish()
                ));
                writer.newline();
                return Ok(format!("{base}[{slot}]"));
            }
            let mut text = CodeWriter::new();
            generate_expr(codegen, index, &mut text)?;
            let negative =
                crate::trap_form::fail(codegen, radix_runtime_contract::trap::text::NEGATIVE_INDEX);
            let outside = crate::trap_form::fail(
                codegen,
                radix_runtime_contract::trap::text::LIST_INDEX_OUT_OF_BOUNDS,
            );
            // Keep the source-width index: a large u64 is out of bounds,
            // not a negative authored index.
            writer.write(&format!(
                "{slot} := {}; if {slot} < 0 {{ {negative} }}; if uint64({slot}) >= uint64(len({base})) {{ {outside} }}",
                text.finish()
            ));
            writer.newline();
            Ok(format!("{base}[{slot}]"))
        }
        _ => Err(CodegenError {
            message: "Go mutating method receiver was not a place".to_owned(),
            args: Vec::new(),
        }),
    }
}

/// The place a statement-form mutator writes through: a binding (as before)
/// or a field/element place rendered by [`render_mutator_place`].
fn mutator_place_text(
    codegen: &GoCodegen<'_>,
    receiver: &radix_hir::HirExpression,
    writer: &mut CodeWriter,
) -> Result<String, CodegenError> {
    match statement_mutator_place(codegen, receiver) {
        Some(name) => Ok(name),
        None => render_mutator_place(codegen, receiver, writer),
    }
}

/// A receiver of a user-declared type (genus, enum, pactum) owns its method
/// names, so a method called `adde` on it is an ordinary method call, not the
/// collection or numeric intrinsic.
fn receiver_is_user_nominal(codegen: &GoCodegen<'_>, receiver: &radix_hir::HirExpression) -> bool {
    receiver.ty.is_some_and(|ty| {
        let ty = normalize_receiver_type(codegen.types.get(ty), codegen.types);
        matches!(ty, Type::Struct(_) | Type::Enum(_) | Type::Interface(_))
            || crate::expr::is_genus_value_type(ty, codegen.types)
    })
}

/// Extract the `DefId` from a receiver whose match guard already verified it is a
/// `Path`. WHY: consolidates three identical `let-else` guard assertions so the
/// unreachable budget is not paid once per guarded method-call arm.
fn path_def_id(receiver: &radix_hir::HirExpression) -> Option<radix_hir::DefId> {
    match receiver.kind {
        radix_hir::HirExpressionKind::Path(id) => Some(id),
        _ => None,
    }
}

#[allow(clippy::match_same_arms)]
fn local_init_requires_explicit_go_type(ty: TypeId, codegen: &GoCodegen<'_>) -> bool {
    matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        // Valor and union-typed locals need an explicit `var x any = ...`
        // declaration; a short-decl `x := init` would fix the Go binding to the
        // initializer's concrete type and lose the union/value carrier shape.
        Type::Primitive(Primitive::Value) | Type::Union(_)
        // A raw-bits local keeps its exact unsigned carrier: `x := 243` would
        // bind a plain `int` and lose the width law.
        | Type::Bits(_)
        // A signed local keeps its `int64` carrier: `x := 0` would bind a
        // plain Go `int` and mismatch `int64` assignments or returns.
        | Type::Primitive(Primitive::Signed)
        // A contract-typed local is the Go interface carrier: `x := concrete`
        // would bind the concrete pointer, so a `mut` call could not borrow it
        // as `*Iface` nor write a rebound value back through it.
        | Type::Interface(_)
        // An enum is the marker interface and each member a distinct struct: a
        // short-decl would bind the member's struct, so a later store of a
        // different member (`m ← Color.blue`) or a comparison against one would
        // not type-check.
        | Type::Enum(_)
    )
}

/// Lower a statement-position list-algebra initializer (array spread or
/// stdlib list method) to a plain statement block.
fn try_generate_list_algebra_statement(
    codegen: &GoCodegen<'_>,
    name: &str,
    init: &radix_hir::HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    match &init.kind {
        HirExpressionKind::Array(elements) => crate::expr::try_generate_array_spread_statement(
            codegen, name, init, elements, None, writer,
        ),
        HirExpressionKind::MethodCall(receiver, method, type_args, args, _) => {
            let call = MethodCall {
                method: *method,
                type_args,
                args,
                result_ty: init.ty,
            };
            crate::expr::try_generate_list_method_statement(codegen, name, receiver, &call, writer)
        }
        _ => Ok(false),
    }
}

/// A direct call of a failable function that the statement forms below must
/// unpack into `value, err`. Failable generators are hoisted as stream drains
/// instead, and an unhandled call directly in `main` falls through to the
/// expression form, which panics on the error.
fn is_direct_failable_call(codegen: &GoCodegen<'_>, expr: &radix_hir::HirExpression) -> bool {
    if let HirExpressionKind::MethodCall(receiver, method, _, _, _) = &expr.kind
        && is_failable_tensor_method_call(codegen, receiver, *method)
    {
        // With no handler and no `⇥` channel the tensor call is statically in
        // range: it stays an expression that panics (see the method-call arm).
        return codegen.in_failable_context();
    }
    !codegen.unhandled_call_panics()
        && crate::expr::failable_generator_call(codegen, expr).is_none()
        && is_failable_call_expr(codegen, expr)
}

/// The result type the callee of a call declares (the call node's own type may
/// already carry the coercion to its context).
fn declared_call_result_ty(
    codegen: &GoCodegen<'_>,
    expr: &radix_hir::HirExpression,
) -> Option<TypeId> {
    if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
        && let HirExpressionKind::Path(def_id) = callee.kind
        && let Some(ty) = codegen.function_ret_ty(def_id)
    {
        return Some(ty);
    }
    expr.ty
}

pub(crate) fn is_failable_call_expr(
    codegen: &GoCodegen<'_>,
    expr: &radix_hir::HirExpression,
) -> bool {
    match &expr.kind {
        HirExpressionKind::Call(callee, _, _, _) => match &callee.kind {
            HirExpressionKind::Path(def_id) => {
                codegen.is_failable_def(*def_id)
                    || is_failable_closure_value(codegen, *def_id, callee)
            }
            HirExpressionKind::Field(module, member) => {
                imported_failable_member_err_ty(codegen, module, *member).is_some()
            }
            _ => false,
        },
        HirExpressionKind::MethodCall(receiver, method, _, _, _) => {
            imported_failable_member_err_ty(codegen, receiver, *method).is_some()
                || is_failable_genus_method_call(codegen, receiver, *method)
                || is_failable_tensor_method_call(codegen, receiver, *method)
                || is_failable_at_read_call(codegen, receiver, *method)
                || is_failable_list_window_call(codegen, receiver, codegen.resolve_symbol(*method))
                || is_failable_float_round_call(codegen, receiver, codegen.resolve_symbol(*method))
        }
        _ => false,
    }
}

/// Whether the receiver names an import binding and the imported function
/// `module.member` declares a `⇥` channel.
pub(crate) fn imported_failable_member_err_ty(
    codegen: &GoCodegen<'_>,
    module: &radix_hir::HirExpression,
    member: radix_lexer::Symbol,
) -> Option<()> {
    match module.kind {
        HirExpressionKind::Path(def_id) => codegen
            .imported_failable_member(def_id, member)
            .then_some(()),
        _ => None,
    }
}

/// Whether `receiver` is a list, map, text or matrix: the receivers whose `at`
/// read (la `apud`) is the failable positional / coordinate read.
pub(crate) fn is_at_read_method(
    codegen: &GoCodegen<'_>,
    receiver: &radix_hir::HirExpression,
) -> bool {
    receiver.ty.is_some_and(|ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(ty), codegen.types),
            Type::Array(_)
                | Type::BoundedArray { .. }
                | Type::Map(_, _)
                | Type::Matrix(_, _)
                | Type::Primitive(Primitive::String | Primitive::Ascii)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
        )
    })
}

/// Whether `method` on `receiver` is the failable `at` read: a `(T, error)`
/// carrier unpacked like any failable call.
pub(crate) fn is_failable_at_read_call(
    codegen: &GoCodegen<'_>,
    receiver: &radix_hir::HirExpression,
    method: radix_lexer::Symbol,
) -> bool {
    codegen.resolve_symbol(method) == "apud" && is_at_read_method(codegen, receiver)
}

/// Whether `method` on a list, byte-list, or text/ASCII receiver is the
/// failable window or count (`sectio` / `prima` / `ultima` / `omissa`).
pub(crate) fn is_failable_list_window_call(
    codegen: &GoCodegen<'_>,
    receiver: &radix_hir::HirExpression,
    method: &str,
) -> bool {
    let Some(id) = radix_intrinsics::IntrinsicId::from_canonical_key(method) else {
        return false;
    };
    receiver.ty.is_some_and(|ty| {
        let receiver = normalize_receiver_type(codegen.types.get(ty), codegen.types);
        match receiver {
            Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::Primitive(Primitive::Bytes)
            | Type::BoundedBytes { .. } => matches!(
                id,
                radix_intrinsics::IntrinsicId::Slice
                    | radix_intrinsics::IntrinsicId::Take
                    | radix_intrinsics::IntrinsicId::TakeLast
                    | radix_intrinsics::IntrinsicId::Drop
            ),
            Type::Primitive(Primitive::String | Primitive::Ascii)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. } => id == radix_intrinsics::IntrinsicId::Slice,
            _ => false,
        }
    })
}

/// Whether `method` on `receiver` is a failable `Fractus` rounding method
/// (`pavimentum` / `rotunda` / `tectum` / `trunca`, without the glyph prefix).
pub(crate) fn is_failable_float_round_call(
    codegen: &GoCodegen<'_>,
    receiver: &radix_hir::HirExpression,
    method: &str,
) -> bool {
    matches!(
        radix_intrinsics::IntrinsicId::from_canonical_key(method),
        Some(
            radix_intrinsics::IntrinsicId::Floor
                | radix_intrinsics::IntrinsicId::Round
                | radix_intrinsics::IntrinsicId::Ceiling
                | radix_intrinsics::IntrinsicId::Truncate
        )
    ) && receiver.ty.is_some_and(|ty| {
        let receiver = normalize_receiver_type(codegen.types.get(ty), codegen.types);
        matches!(
            receiver,
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
        )
    })
}

/// Whether `method` is a failable tensor read/store or checked matrix store:
/// tensor runtime methods return `(T, error)` / `error`; the matrix store
/// emits an `error` closure. Both unpack like any failable genus method.
pub(crate) fn is_failable_tensor_method_call(
    codegen: &GoCodegen<'_>,
    receiver: &radix_hir::HirExpression,
    method: radix_lexer::Symbol,
) -> bool {
    receiver.ty.is_some_and(|ty| {
        match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
            Type::Tensor(_, _) => matches!(
                crate::expr::method_intrinsic(codegen.resolve_symbol(method)),
                Some(radix_intrinsics::IntrinsicId::Get | radix_intrinsics::IntrinsicId::Set)
            ),
            Type::Matrix(_, _) => {
                crate::expr::method_intrinsic(codegen.resolve_symbol(method))
                    == Some(radix_intrinsics::IntrinsicId::Set)
            }
            _ => false,
        }
    })
}

/// Whether a path callee is a function value (a closure binding or a
/// function-typed parameter) whose type declares its own `⇥` channel. Such a
/// value is a Go `func(..) (T, error)`, unpacked like a named failable call.
fn is_failable_closure_value(
    codegen: &GoCodegen<'_>,
    def_id: radix_hir::DefId,
    callee: &radix_hir::HirExpression,
) -> bool {
    codegen
        .binding_type(def_id)
        .or(callee.ty)
        .is_some_and(|ty| {
            matches!(
                normalize_receiver_type(codegen.types.get(ty), codegen.types),
                Type::Func(sig) if sig.err.is_some()
            )
        })
}

/// Emit the body of a closure that declares its own `⇥` channel: a Go function
/// literal returning `(T, error)` (or `error` for a void closure). The caller
/// has entered the closure frame; this opens the closure's own failable frame,
/// so `iace` returns the error and a failable call inside is unpacked.
pub(crate) fn write_failable_closure_body(
    codegen: &GoCodegen<'_>,
    ret_ty: Option<TypeId>,
    err_ty: TypeId,
    body: &radix_hir::HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ret_go = match ret_ty {
        Some(ty) => type_to_go(codegen, ty)?,
        None => String::new(),
    };
    let err_go = crate::types::failable_error_type_to_go(codegen, Some(err_ty))?;
    writer.write(" ");
    if ret_go.is_empty() {
        writer.write(&err_go);
    } else {
        writer.write(&format!("({ret_go}, {err_go})"));
    }
    writer.writeln(" {");

    let previous_return_ty = codegen.replace_current_return_ty(ret_ty);
    let previous_failable = codegen.replace_current_failable(true);
    let previous_err_ty = codegen.replace_current_err_ty(Some(err_ty));
    let was_main = codegen.replace_in_main_frame(false);
    let mut result = Ok(());
    writer.indented(|writer| {
        result =
            write_failable_closure_statements(codegen, ret_ty, !ret_go.is_empty(), body, writer);
    });
    codegen.replace_in_main_frame(was_main);
    codegen.replace_current_err_ty(previous_err_ty);
    codegen.replace_current_failable(previous_failable);
    codegen.replace_current_return_ty(previous_return_ty);
    result?;
    writer.write("}");
    Ok(())
}

fn write_failable_closure_statements(
    codegen: &GoCodegen<'_>,
    ret_ty: Option<TypeId>,
    has_value: bool,
    body: &radix_hir::HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (statements, tail): (&[HirStatement], Option<&radix_hir::HirExpression>) = match &body.kind
    {
        HirExpressionKind::Block(block) => (&block.statements, block.expr.as_deref()),
        _ => (&[], Some(body)),
    };
    for stmt in statements {
        generate_stmt(codegen, stmt, writer, ret_ty)?;
    }
    if let Some(expr) = tail {
        if has_value {
            writer.write("return ");
            match ret_ty {
                Some(ret_ty) => generate_expr_for_go_type(codegen, expr, ret_ty, writer)?,
                None => generate_expr(codegen, expr, writer)?,
            }
            writer.writeln(", nil");
        } else {
            write_expr_stmt(codegen, expr, writer, ret_ty)?;
            writer.writeln("return nil");
        }
    } else if statements.last().is_none_or(|last| {
        !matches!(
            &last.kind,
            HirStatementKind::Return(_)
                | HirStatementKind::Expr(radix_hir::HirExpression {
                    kind: HirExpressionKind::Throw(_),
                    ..
                })
        )
    }) {
        writer.write("return ");
        if has_value && let Some(ret_ty) = ret_ty {
            writer.write(&zero_value_to_go(codegen, ret_ty)?);
            writer.write(", ");
        }
        writer.writeln("nil");
    }
    Ok(())
}

/// Whether `receiver.method(..)` calls a failable genus (or contract) method.
pub(crate) fn is_failable_genus_method_call(
    codegen: &GoCodegen<'_>,
    receiver: &radix_hir::HirExpression,
    method: radix_lexer::Symbol,
) -> bool {
    receiver
        .ty
        .and_then(
            |ty| match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                Type::Struct(def_id) | Type::Interface(def_id) => Some(*def_id),
                _ => None,
            },
        )
        .is_some_and(|genus| codegen.is_failable_genus_method(genus, method))
}

/// Emit an imported `norma:console` sink write as the raw write the console
/// library body makes: `console.out` to stdout (`consolum:dic`) and
/// `console.err` to stderr (`consolum:mone`), neither appending a newline.
///
/// WHY: a whole-module `norma:console` import has no Go namespace binding for
/// its `out`/`err` constants (the assembled namespace variable carries the
/// library's functions only), so spelling the two-segment receiver would
/// reference an undeclared `console`. The write's I/O error keeps the
/// alternate-exit handling the genus sink path gives it for authored calls;
/// compatibility writes abort even inside a failable function.
fn write_console_sink(
    codegen: &GoCodegen<'_>,
    kind: crate::ConsoleSink,
    item: &radix_hir::HirExpression,
    current_return_ty: Option<TypeId>,
    fatal: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let write = match kind {
        crate::ConsoleSink::Out => "fmt.Print(",
        crate::ConsoleSink::Err => "fmt.Fprint(os.Stderr, ",
    };
    writer.write("if _, err := ");
    writer.write(write);
    generate_expr(codegen, item, writer)?;
    writer.write("); err != nil {");
    writer.newline();
    let mut result = Ok(());
    writer.indented(|writer| {
        if fatal || !codegen.in_failable_context() || codegen.unhandled_call_panics() {
            writer.writeln(&crate::trap_form::fail_unhandled_raw(
                codegen,
                "err.Error()",
            ));
        } else {
            result = write_error_return(codegen, current_return_ty, writer, |writer| {
                writer.write("err");
                Ok(())
            });
            if result.is_ok() {
                writer.newline();
            }
        }
    });
    result?;
    writer.writeln("}");
    Ok(())
}

fn require_failable_context(codegen: &GoCodegen<'_>) -> Result<(), CodegenError> {
    if codegen.in_failable_context() {
        Ok(())
    } else {
        Err(CodegenError {
            message: "direct failable Go call requires a failable function or fac/cape handler"
                .to_owned(),
            args: Vec::new(),
        })
    }
}

/// A successful `return` inside a failable-generator callback (`func(T) bool`).
/// Stores the result, if the owner has one, and stops iteration. The caller
/// replays the return. Returns false when this statement is not in that callback.
fn write_yield_consumer_success(
    codegen: &GoCodegen<'_>,
    current_return_ty: Option<TypeId>,
    writer: &mut CodeWriter,
    value: Option<&mut dyn FnMut(&mut CodeWriter) -> Result<(), CodegenError>>,
) -> Result<bool, CodegenError> {
    let Some(exit) = codegen.yield_consumer_exit() else {
        return Ok(false);
    };
    if let Some(slot) = exit.value {
        writer.write(&slot);
        writer.write(" = ");
        if let Some(value) = value {
            value(writer)?;
        } else if let Some(return_ty) = current_return_ty.or_else(|| codegen.current_return_ty()) {
            writer.write(&zero_value_to_go(codegen, return_ty)?);
        }
        writer.writeln(";");
    } else if let Some(value) = value {
        // Void owner: still run the operand (a call can fail or print).
        value(writer)?;
        writer.writeln(";");
    }
    writer.write(&exit.flag);
    writer.writeln(" = true; return false");
    Ok(true)
}

pub(crate) fn write_error_return(
    codegen: &GoCodegen<'_>,
    current_return_ty: Option<TypeId>,
    writer: &mut CodeWriter,
    err_expr: impl FnOnce(&mut CodeWriter) -> Result<(), CodegenError>,
) -> Result<(), CodegenError> {
    if let Some(slot) = codegen.yield_consumer_error() {
        // The consumer of a failable generator is `func(T) bool`. Stash the
        // failure for the caller and stop the iterator.
        writer.write(&slot);
        writer.write(" = ");
        err_expr(writer)?;
        writer.write("; return false");
        return Ok(());
    }
    if codegen.current_error_return() == ErrorReturn::WideReduction {
        writer.write("return nil, ");
        return err_expr(writer);
    }
    if codegen.current_error_return() == ErrorReturn::ExactReduction {
        writer.write(&format!(
            "return {}{{}}, ",
            codegen.rt_helper(&radix_codegen_shared::runtime_api::EXACT_X)?
        ));
        return err_expr(writer);
    }
    if let ErrorReturn::LaneFault { lane } = codegen.current_error_return() {
        // WHY: the chunk callback has no value result; its only return carries
        // the lane and recoverable error back to KernelLaunch.
        writer.write("return &rt.LaneFault{Lane: ");
        writer.write(lane);
        writer.write(", Err: ");
        err_expr(writer)?;
        writer.write("}");
        return Ok(());
    }
    writer.write("return ");
    let return_ty = current_return_ty.or_else(|| codegen.current_return_ty());
    if let Some(return_ty) = return_ty {
        let ret = type_to_go(codegen, return_ty)?;
        if !ret.is_empty() {
            writer.write(&zero_value_to_go(codegen, return_ty)?);
            writer.write(", ");
        }
    }
    err_expr(writer)
}

/// The error a failable call propagates: the callee's own error, or - when
/// typecheck selected a declared conversion row for the call - that error
/// converted into the enclosing function's channel.
fn write_call_error_value(
    codegen: &GoCodegen<'_>,
    call: &radix_hir::HirExpression,
    writer: &mut CodeWriter,
    err_name: &str,
) -> Result<(), CodegenError> {
    match crate::error_conversion::call_conversion(call) {
        Some(row) => writer.write(&codegen.converted_call_error_expr(row, err_name)?),
        None => writer.write(err_name),
    }
    Ok(())
}

/// [`write_error_propagation_check`] for the error of the failable call `call`.
pub(crate) fn write_call_error_propagation_check(
    codegen: &GoCodegen<'_>,
    call: &radix_hir::HirExpression,
    current_return_ty: Option<TypeId>,
    writer: &mut CodeWriter,
    err_name: &str,
) -> Result<(), CodegenError> {
    writer.write("if ");
    writer.write(err_name);
    writer.writeln(" != nil {");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = write_error_return(codegen, current_return_ty, writer, |writer| {
            write_call_error_value(codegen, call, writer, err_name)
        });
        if result.is_ok() {
            writer.newline();
        }
    });
    result?;
    writer.writeln("}");
    Ok(())
}

/// The source and target of a bare `let T x ↤ source` whose parse a failable
/// body reads as a `(value, error)` pair: no recovery, a parse-backed target,
/// and the declaration itself is the store.
fn conversio_assign_parse_binding<'e>(
    codegen: &GoCodegen<'_>,
    local: &HirLocal,
    init: &'e radix_hir::HirExpression,
) -> Option<(&'e radix_hir::HirExpression, TypeId)> {
    if !codegen.in_failable_context() {
        return None;
    }
    let HirExpressionKind::ConversionAssign {
        target,
        source,
        params,
        recovery: None,
        ..
    } = &init.kind
    else {
        return None;
    };
    if !matches!(&target.kind, HirExpressionKind::Path(def) if *def == local.def_id) {
        return None;
    }
    let ty = local.ty?;
    (crate::expr::parse_backed_conversio(source, ty, params, codegen)
        || (crate::expr::decimal_target_width(codegen, ty).is_some()
            && crate::expr::is_float_source(source, codegen)))
    .then_some((source, ty))
}

/// Hoists the failable calls of a statement's expression. A bare parse
/// conversion that is the whole expression is emitted by the statement form
/// itself (`n, err := strconv.Atoi(..)`), so only its operand is hoisted.
fn hoist_operands_of_bare_parse_or_all(
    codegen: &GoCodegen<'_>,
    expr: &radix_hir::HirExpression,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if codegen.in_failable_context()
        && bare_parse_conversio_target(expr, codegen).is_some()
        && let HirExpressionKind::Conversion { source, .. } = &expr.kind
    {
        return hoist_nested_failable_calls(
            codegen,
            source,
            is_direct_failable_call(codegen, source),
            writer,
            current_return_ty,
        );
    }
    hoist_nested_failable_calls(
        codegen,
        expr,
        is_direct_failable_call(codegen, expr),
        writer,
        current_return_ty,
    )
}

/// `let list<T>|map<K, V> x ↤ dynamic` inside a failable body: the dynamic
/// value read into a collection, whose wrong-shape failure is an error result.
fn conversio_assign_valor_collection<'e>(
    codegen: &GoCodegen<'_>,
    local: &HirLocal,
    init: &'e radix_hir::HirExpression,
) -> Option<(&'e radix_hir::HirExpression, TypeId)> {
    if !codegen.in_failable_context() {
        return None;
    }
    let HirExpressionKind::ConversionAssign {
        target,
        source,
        recovery: None,
        ..
    } = &init.kind
    else {
        return None;
    };
    if !matches!(&target.kind, HirExpressionKind::Path(def) if *def == local.def_id) {
        return None;
    }
    let ty = local.ty?;
    let dynamic_source = source.ty.is_some_and(|source_ty| {
        matches!(
            normalize_receiver_type(codegen.types.get(source_ty), codegen.types),
            Type::Primitive(Primitive::Value)
        )
    });
    let collection_target = matches!(
        normalize_receiver_type(codegen.types.get(ty), codegen.types),
        Type::Array(_) | Type::Map(_, _)
    );
    (dynamic_source && collection_target).then_some((source, ty))
}

pub(crate) fn write_error_propagation_check(
    codegen: &GoCodegen<'_>,
    current_return_ty: Option<TypeId>,
    writer: &mut CodeWriter,
    err_name: &str,
) -> Result<(), CodegenError> {
    writer.write("if ");
    writer.write(err_name);
    writer.writeln(" != nil {");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = write_error_return(codegen, current_return_ty, writer, |writer| {
            writer.write(err_name);
            Ok(())
        });
        if result.is_ok() {
            writer.newline();
        }
    });
    result?;
    writer.writeln("}");
    Ok(())
}

fn write_throw_stmt(
    codegen: &GoCodegen<'_>,
    value: &radix_hir::HirExpression,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if !codegen.in_failable_context() {
        // An unhandled throw is the explicit program abort (`abort: <text>`),
        // never a native Go panic.
        if let Some(lit) = crate::expr::string_literal_text(codegen, value) {
            writer.write(&crate::trap_form::abort_raw(codegen, &lit));
        } else {
            codegen.note_trap_family();
            writer.write("panic(rt.TrapAbort(fmt.Sprint(");
            generate_expr(codegen, value, writer)?;
            writer.write(")))");
        }
        writer.newline();
        return Ok(());
    }

    write_error_return(codegen, current_return_ty, writer, |writer| {
        if let Some(ty) = codegen.current_err_ty()
            && crate::types::wraps_error_payload(codegen.types, ty)
        {
            writer.write(&format!(
                "faberPayloadError[{}]{{value: ",
                type_to_go(codegen, ty)?
            ));
            generate_expr_for_go_type(codegen, value, ty, writer)?;
            writer.write("}");
            return Ok(());
        }
        // Enum/struct ⇥ channels carry the variant as the `error` value
        // (variants implement `Error()`). text/ascii channels stringify.
        if !crate::types::throw_payload_stringifies(codegen, codegen.current_err_ty()) {
            generate_expr(codegen, value, writer)?;
            return Ok(());
        }
        // Literal error text emits errors.New instead of fmt.Errorf("%v", …).
        if let Some(lit) = crate::expr::string_literal_text(codegen, value) {
            writer.write("errors.New(");
            writer.write(&lit);
            writer.write(")");
        } else {
            writer.write("fmt.Errorf(\"%v\", ");
            generate_expr(codegen, value, writer)?;
            writer.write(")");
        }
        Ok(())
    })?;
    writer.newline();
    Ok(())
}

fn handled_effective_body(body: &HirBlock) -> &HirBlock {
    if body.statements.is_empty()
        && let Some(expr) = body.expr.as_deref()
        && let HirExpressionKind::Block(inner) = &expr.kind
    {
        return inner;
    }
    body
}

fn handled_body_return_ty(body: &HirBlock, codegen: &GoCodegen<'_>) -> Option<TypeId> {
    body.statements
        .iter()
        .find_map(|stmt| handled_stmt_return_ty(stmt, codegen))
        .or_else(|| {
            body.expr
                .as_deref()
                .and_then(|expr| handled_expr_return_ty(expr, codegen))
        })
}

#[allow(clippy::match_same_arms)]
fn handled_stmt_return_ty(stmt: &HirStatement, codegen: &GoCodegen<'_>) -> Option<TypeId> {
    match &stmt.kind {
        HirStatementKind::Return(Some(expr)) => expr.ty,
        HirStatementKind::Return(None) => {
            Some(codegen.types.primitive(radix_types::Primitive::Void))
        }
        HirStatementKind::Expr(expr) => handled_expr_return_ty(expr, codegen),
        HirStatementKind::Guard(custodi) => custodi
            .clauses
            .iter()
            .find_map(|clause| handled_body_return_ty(&clause.body, codegen)),
        _ => None,
    }
}

#[allow(clippy::match_same_arms)]
fn handled_expr_return_ty(
    expr: &radix_hir::HirExpression,
    codegen: &GoCodegen<'_>,
) -> Option<TypeId> {
    match &expr.kind {
        HirExpressionKind::Block(block) => handled_body_return_ty(block, codegen),
        HirExpressionKind::If {
            then_block,
            then_catch,
            else_block,
            ..
        } => handled_body_return_ty(then_block, codegen)
            .or_else(|| {
                then_catch
                    .as_deref()
                    .and_then(|catch| handled_body_return_ty(&catch.body, codegen))
            })
            .or_else(|| {
                else_block
                    .as_ref()
                    .and_then(|block| handled_body_return_ty(block, codegen))
            }),
        HirExpressionKind::Match { arms, .. } => arms
            .iter()
            .find_map(|arm| handled_expr_return_ty(&arm.body, codegen)),
        HirExpressionKind::For { body: block, .. } => handled_body_return_ty(block, codegen),
        _ => None,
    }
}

/// Writes the `return` that abandons a lazy generator whose consumer
/// stopped, without the trailing newline. At the generator-callback level a
/// bare `return` ends the body; inside a `fac`/`cape` error closure (depth >
/// 0) Go rejects that form, so return the closure's success value with a nil
/// error instead.
fn write_lazy_stop_return(
    codegen: &GoCodegen<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if codegen.handled_closure_depth() == 0 {
        if codegen.generator_is_lazy() && codegen.in_failable_context() {
            writer.write("return nil");
        } else {
            writer.write("return");
        }
        return Ok(());
    }
    match codegen.current_return_ty() {
        Some(ty) => {
            if type_to_go(codegen, ty)?.is_empty() {
                writer.write("return nil");
            } else {
                writer.write("return ");
                writer.write(&zero_value_to_go(codegen, ty)?);
                writer.write(", nil");
            }
        }
        None => writer.write("return nil"),
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn write_handled_stmt(
    codegen: &GoCodegen<'_>,
    body: &HirBlock,
    catch: &radix_hir::HirCatch,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let body = handled_effective_body(body);
    let body_return_ty = handled_body_return_ty(body, codegen);
    let success_ty =
        body_return_ty.unwrap_or_else(|| codegen.types.primitive(radix_types::Primitive::Void));
    let success_go = type_to_go(codegen, success_ty)?;
    let success_is_vacuum = success_go.is_empty();
    // The error binding is the handler's own name, declared in the `if` header
    // so it scopes to the `if`/`else`; the success value is a temporary. The
    // declaration spells the binding exactly as its reference sites do (the
    // catalog's `l_`-prefixed lexical name), or the handler's own body would
    // reference a name the header never declared.
    let result_name = if success_is_vacuum {
        String::new()
    } else {
        codegen.temp_name('v', codegen.next_site_key())
    };
    let err_name = codegen.resolve_def(catch.binding_def_id);

    writer.write("if ");
    if success_is_vacuum {
        writer.write(err_name);
        writer.writeln(" := func() error {");
    } else {
        writer.write(&result_name);
        writer.write(", ");
        writer.write(err_name);
        writer.write(" := func() (");
        writer.write(&success_go);
        writer.writeln(", error) {");
    }

    let previous_return_ty = codegen.replace_current_return_ty(Some(success_ty));
    let previous_failable = codegen.replace_current_failable(true);
    let previous_err_ty = codegen.replace_current_err_ty(catch.binding_ty);
    let previous_depth = codegen.replace_handled_closure_depth(codegen.handled_closure_depth() + 1);
    let mut result = Ok(());
    writer.indented(|writer| {
        // A pass-through `perge` (ruling R3) leaves through the same labeled
        // wrapper loop a `rumpe` uses, then the closure's success return.
        let label = codegen
            .perge_routes()
            .wrapper(body)
            .map(|route| codegen.temp_name('k', route));
        let needs_breakable_loop =
            radix_codegen_shared::breakable::block_contains_rumpe(body) || label.is_some();
        if needs_breakable_loop {
            radix_codegen_shared::breakable::write_labeled_breakable_scope(
                body,
                writer,
                radix_codegen_shared::breakable::BreakableLoopStyle::Go,
                label.as_deref(),
                |writer| {
                    let _ordinary = enter_ordinary_loop(codegen);
                    for stmt in &body.statements {
                        if result.is_err() {
                            return;
                        }
                        result = generate_stmt(codegen, stmt, writer, Some(success_ty));
                    }
                },
            );
            writer.newline();
        } else {
            for stmt in &body.statements {
                if result.is_err() {
                    return;
                }
                result = generate_stmt(codegen, stmt, writer, Some(success_ty));
            }
        }
        if result.is_err() {
            return;
        }
        if let Some(expr) = body.expr.as_deref() {
            if needs_breakable_loop {
                writer.newline();
            }
            if success_is_vacuum {
                result = write_expr_stmt(codegen, expr, writer, Some(success_ty));
                if result.is_ok() {
                    writer.writeln("return nil");
                }
            } else if matches!(
                expr.kind,
                HirExpressionKind::Match { .. } | HirExpressionKind::If { .. }
            ) && handled_expr_return_ty(expr, codegen).is_some()
            {
                // A dispatch whose arms `redde` is a statement: its arms leave
                // with the closure's `(value, error)` pair, and what falls out
                // of it is the default success.
                result = write_expr_stmt(codegen, expr, writer, Some(success_ty));
                if result.is_ok() && !dispatch_always_leaves(expr) {
                    match zero_value_to_go(codegen, success_ty) {
                        Ok(zero) => {
                            writer.write("return ");
                            writer.write(&zero);
                            writer.writeln(", nil");
                        }
                        Err(err) => result = Err(err),
                    }
                }
            } else {
                writer.write("return ");
                result = generate_expr_for_go_type(codegen, expr, success_ty, writer);
                if result.is_ok() {
                    writer.writeln(", nil");
                }
            }
        }
        if result.is_ok() && (block_can_fall_through(body) || label.is_some()) {
            if needs_breakable_loop {
                writer.newline();
            }
            if success_is_vacuum {
                writer.writeln("return nil");
            } else {
                writer.write("return ");
                match zero_value_to_go(codegen, success_ty) {
                    Ok(zero) => {
                        writer.write(&zero);
                        writer.writeln(", nil");
                    }
                    Err(err) => result = Err(err),
                }
            }
        }
    });
    codegen.replace_current_err_ty(previous_err_ty);
    codegen.replace_current_failable(previous_failable);
    codegen.replace_current_return_ty(previous_return_ty);
    codegen.replace_handled_closure_depth(previous_depth);
    result?;
    writer.write("}(); ");
    writer.write(err_name);
    writer.write(" != nil ");
    write_prefixed_block(codegen, &catch.body, writer, current_return_ty, |_| Ok(()))?;

    if body_return_ty.is_some() {
        // The body returns on success; a handler that does not itself leave
        // falls through to what follows the block (the same arm shape as
        // Rust's `Ok(v) => return v, Err(e) => { handler }`).
        writer.writeln(" else {");
        let mut replay = Ok(());
        writer.indented(|writer| {
            if success_is_vacuum {
                match write_yield_consumer_success(codegen, current_return_ty, writer, None) {
                    Ok(true) => {}
                    Ok(false) => {
                        if codegen.in_failable_context() {
                            writer.writeln("return nil");
                        } else {
                            writer.writeln("return");
                        }
                    }
                    Err(err) => replay = Err(err),
                }
            } else {
                let mut emit_returned = |writer: &mut CodeWriter| {
                    writer.write(&result_name);
                    Ok(())
                };
                match write_yield_consumer_success(
                    codegen,
                    current_return_ty,
                    writer,
                    Some(&mut emit_returned),
                ) {
                    Ok(true) => {}
                    Ok(false) => {
                        writer.write("return ");
                        writer.write(&result_name);
                        if codegen.in_failable_context() {
                            writer.write(", nil");
                        }
                        writer.newline();
                    }
                    Err(err) => replay = Err(err),
                }
            }
        });
        replay?;
        writer.writeln("}");
    } else {
        writer.newline();
        // A body that only throws, under a handler that always leaves, never
        // falls out of the statement; Go cannot see that.
        if matches!(
            body.statements.last().map(|stmt| &stmt.kind),
            Some(HirStatementKind::Expr(radix_hir::HirExpression {
                kind: HirExpressionKind::Throw(_),
                ..
            }))
        ) && radix_codegen_shared::terminates::block_always_terminates(&catch.body)
        {
            writer.writeln(&crate::trap_form::fail(codegen, "unreachable"));
        }
    }
    if let Some(stop) = codegen.lazy_yield_stop() {
        // A `cede` in the handled body set the stop flag when the consumer
        // declined: the nil error skips the `cape` clause, and this leaves the
        // generator before the rest of the body runs.
        writer.write("if ");
        writer.write(&stop);
        writer.write(" { ");
        write_lazy_stop_return(codegen, writer)?;
        writer.writeln(" }");
    }
    Ok(())
}

fn write_failable_generator_iteration(
    codegen: &GoCodegen<'_>,
    call: &HirExpression,
    yield_ty: TypeId,
    binding: radix_hir::DefId,
    body: &HirBlock,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    // Function arguments are evaluated before generator execution. Hoist any
    // nested failable argument first, but leave the generator root to the
    // callback drain below.
    hoist_nested_failable_calls(codegen, call, true, writer, current_return_ty)?;
    let element_ty = type_to_go(codegen, yield_ty)?;
    let element_ty = if element_ty.is_empty() {
        "struct{}"
    } else {
        &element_ty
    };
    let err = codegen.temp_name('r', codegen.next_site_key());
    let consumer_error = codegen.temp_name('e', codegen.next_site_key());
    writer.write("var ");
    writer.write(&consumer_error);
    writer.writeln(" error");
    let return_ty = current_return_ty.or_else(|| codegen.current_return_ty());
    let value_slot = match return_ty {
        Some(ty) if !type_to_go(codegen, ty)?.is_empty() => {
            let slot = codegen.temp_name('u', codegen.next_site_key());
            writer.write("var ");
            writer.write(&slot);
            writer.write(" ");
            writer.writeln(&type_to_go(codegen, ty)?);
            Some(slot)
        }
        _ => None,
    };
    let exit_flag = codegen.temp_name('q', codegen.next_site_key());
    writer.write("var ");
    writer.write(&exit_flag);
    writer.writeln(" bool");
    let previous_consumer = codegen.replace_yield_consumer_error(Some((
        consumer_error.clone(),
        codegen.handled_closure_depth(),
    )));
    let previous_exit = codegen.replace_yield_consumer_exit(Some(crate::YieldConsumerExit {
        depth: codegen.handled_closure_depth(),
        flag: exit_flag.clone(),
        value: value_slot.clone(),
    }));
    writer.write(&err);
    writer.write(" := ");
    codegen.set_raw_generator_call();
    crate::expr::generate_expr(codegen, call, writer)?;
    writer.write("(func(");
    writer.write(crate::expr::live_range_binder(codegen, binding));
    writer.write(" ");
    writer.write(element_ty);
    writer.writeln(") bool {");
    let mut result = Ok(());
    let previous_loops = codegen.begin_yield_consumer();
    writer.indented(|writer| {
        result = write_stmt_block(codegen, body, writer, current_return_ty);
        if result.is_ok() {
            writer.ensure_line_start();
            writer.writeln("return true");
        }
    });
    codegen.end_yield_consumer(previous_loops);
    result?;
    writer.writeln("})");
    codegen.replace_yield_consumer_error(previous_consumer);
    codegen.replace_yield_consumer_exit(previous_exit);
    writer.write("if ");
    writer.write(&consumer_error);
    writer.write(" != nil { ");
    if codegen.unhandled_call_panics() {
        writer.write(&crate::trap_form::fail_unhandled_raw(
            codegen,
            &format!("{consumer_error}.Error()"),
        ));
    } else {
        write_error_return(codegen, current_return_ty, writer, |writer| {
            writer.write(&consumer_error);
            Ok(())
        })?;
    }
    writer.writeln(" }");
    if codegen.unhandled_call_panics() {
        writer.write("if ");
        writer.write(&err);
        writer.write(" != nil { ");
        writer.write(&crate::trap_form::fail_unhandled_raw(
            codegen,
            &format!("{err}.Error()"),
        ));
        writer.writeln(" }");
    } else {
        write_call_error_propagation_check(codegen, call, current_return_ty, writer, &err)?;
    }
    writer.write("if ");
    writer.write(&exit_flag);
    writer.write(" { ");
    // Inside an outer consumer callback a direct `return` has the wrong
    // arity for `func(T) bool`; replay through the outer exit instead so
    // it stashes the value, sets its flag, and returns false.
    let replayed = match &value_slot {
        Some(slot) => {
            let mut emit = |w: &mut CodeWriter| {
                w.write(slot);
                Ok(())
            };
            write_yield_consumer_success(codegen, current_return_ty, writer, Some(&mut emit))?
        }
        None => write_yield_consumer_success(codegen, current_return_ty, writer, None)?,
    };
    if !replayed {
        if let Some(slot) = &value_slot {
            writer.write("return ");
            writer.write(slot);
            if codegen.in_failable_context() {
                writer.write(", nil");
            }
        } else if codegen.in_failable_context() {
            writer.write("return nil");
        } else {
            writer.write("return");
        }
    }
    writer.writeln(" }");
    Ok(())
}

pub(crate) fn write_expr_stmt(
    codegen: &GoCodegen<'_>,
    expr: &radix_hir::HirExpression,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    // Only the selected nest loop may install the step's next target. This
    // distinguishes authored bodies from other blocks with the same span.
    let targeted = codegen
        .carried_step
        .borrow()
        .as_ref()
        .is_some_and(|context| context.bodies.iter().any(|(id, _)| *id == expr.id));
    let previous = if targeted {
        codegen
            .carried_step
            .borrow_mut()
            .as_mut()
            .and_then(|context| context.active_loop.replace(expr.id))
    } else {
        None
    };
    let result = write_expr_stmt_inner(codegen, expr, writer, current_return_ty);
    if targeted && let Some(context) = codegen.carried_step.borrow_mut().as_mut() {
        context.active_loop = previous;
    }
    result
}

#[allow(clippy::too_many_lines)]
fn write_expr_stmt_inner(
    codegen: &GoCodegen<'_>,
    expr: &radix_hir::HirExpression,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if let HirExpressionKind::Assign(target, _) = &expr.kind {
        crate::expr::reject_narrowed_union_subplace(codegen, target)?;
    }
    // A statement-position mutating method call writes through its receiver:
    // tensor `reple`, in-place sort/reverse, a list `append` rebinding, a
    // numeric operator-assign. On a narrowed union subject that place is the
    // `any` slot behind a type assertion, so the write has no addressable
    // form; refuse it by name instead of emitting a pointer-receiver call on
    // a non-addressable assertion. A user nominal receiver keeps its own
    // methods (a genus is a Go pointer), so it is not gated here.
    if let HirExpressionKind::MethodCall(receiver, method, _, _, _) = &expr.kind
        && !receiver_is_user_nominal(codegen, receiver)
        && (is_statement_form_mutator(codegen.resolve_symbol(*method))
            || crate::expr::method_intrinsic(codegen.resolve_symbol(*method))
                == Some(radix_intrinsics::IntrinsicId::Fill))
    {
        crate::expr::reject_narrowed_union_receiver_mutation(codegen, receiver)?;
    }
    // Some Faber expressions become Go statements when their result is not
    // consumed. Keep these rewrites here so expression emission can stay focused
    // on value contexts.
    hoist_nested_failable_calls(
        codegen,
        expr,
        is_direct_failable_call(codegen, expr),
        writer,
        current_return_ty,
    )?;
    match &expr.kind {
        HirExpressionKind::Throw(value) => {
            write_throw_stmt(codegen, value, writer, current_return_ty)
        }
        // A statement-position tensor fill (`reple`) mutates its receiver in
        // place — the Go runtime `Reple` returns nothing, so the expression
        // path must never see the dropped-value form (it would emit the
        // value-position filled-copy IIFE and silently drop the mutation).
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if codegen.resolve_symbol(*method) == "reple"
                && args.len() == 1
                && receiver.ty.is_some_and(|ty| {
                    matches!(
                        normalize_receiver_type(codegen.types.get(ty), codegen.types),
                        Type::Tensor(..)
                    )
                }) =>
        {
            write_method_receiver(codegen, receiver, writer)?;
            writer.write(".Reple(");
            generate_expr(codegen, &args[0].expr, writer)?;
            writer.write(")");
            writer.newline();
            Ok(())
        }
        HirExpressionKind::Conversion { .. }
            if crate::expr::is_sermo_unit_failure_conversio(codegen, expr) =>
        {
            // `call 'route' ↦ void` in a failable body: the leaf fault leaves
            // the frame through the channel instead of trapping.
            let mut drain = CodeWriter::new();
            let fault = crate::expr::generate_sermo_unit_failure_drain(codegen, expr, &mut drain)?;
            writer.write("if err := ");
            writer.write(&drain.finish());
            writer.writeln("; err != nil {");
            let mut result = Ok(());
            writer.indented(|writer| {
                result = write_error_return(codegen, current_return_ty, writer, |writer| {
                    writer.write(&fault);
                    Ok(())
                });
                if result.is_ok() {
                    writer.newline();
                }
            });
            result?;
            writer.writeln("}");
            Ok(())
        }
        HirExpressionKind::Conversion { .. } if codegen.hoisted_failable_call(expr).is_some() => {
            // A failable `↦` run for its failure alone (`pat ↦ regex`): the
            // hoisted temporary holds a value nobody reads.
            writer.write("_ = ");
            generate_expr(codegen, expr, writer)?;
            writer.newline();
            Ok(())
        }
        HirExpressionKind::Handled { body, catch } => {
            write_handled_stmt(codegen, body, catch, writer, current_return_ty)
        }
        // An imported `norma:console` sink write: the module's constant sink
        // has no Go namespace binding (a whole-module import emits a
        // namespace variable for the library's functions only), so the write
        // lowers to the raw write the console body makes, with the same
        // alternate-exit handling the spelled-out two-segment receiver keeps.
        HirExpressionKind::SinkInto { sink, item } if codegen.console_sink(sink).is_some() => {
            match codegen.console_sink(sink) {
                Some(kind) => write_console_sink(
                    codegen,
                    kind,
                    item,
                    current_return_ty,
                    codegen.is_compatibility_sink(sink),
                    writer,
                ),
                None => Err(CodegenError {
                    message: "a console sink write lost its installed sink identity".to_owned(),
                    args: Vec::new(),
                }),
            }
        }
        // The sinking contract's twin: `c ⇇ item` on a genus is its `sink`
        // method call (MIR lowers the same desugar). In a failable frame the
        // call's error propagates through the channel, exactly as the
        // spelled-out `c.sink(item)` statement does.
        HirExpressionKind::SinkInto { sink, item } if receiver_is_user_nominal(codegen, sink) => {
            let Some(method) = codegen.interner.lookup("sink") else {
                return Err(CodegenError {
                    message: "sink-into on a genus needs the sinking method interned".to_owned(),
                    args: Vec::new(),
                });
            };
            let failable = is_failable_genus_method_call(codegen, sink, method);
            writer.write(if failable { "if err := " } else { "" });
            crate::expr::write_method_receiver(codegen, sink, writer)?;
            writer.write(".Sink(");
            generate_expr(codegen, item, writer)?;
            writer.write(")");
            if failable {
                writer.write("; err != nil {");
                writer.newline();
                let mut result = Ok(());
                writer.indented(|writer| {
                    if !codegen.in_failable_context() || codegen.unhandled_call_panics() {
                        writer.writeln(&crate::trap_form::fail_unhandled_raw(
                            codegen,
                            "err.Error()",
                        ));
                    } else {
                        result = write_error_return(codegen, current_return_ty, writer, |writer| {
                            writer.write("err");
                            Ok(())
                        });
                        if result.is_ok() {
                            writer.newline();
                        }
                    }
                });
                result?;
                writer.writeln("}");
            } else {
                writer.newline();
            }
            Ok(())
        }
        HirExpressionKind::Yield(value)
            if let Some(yield_ty) = codegen.current_generator_yield_ty() =>
        {
            if let Some(conv) = codegen.yield_sink() {
                return crate::frame_shim::write_serve_yield(
                    codegen, conv, value, yield_ty, writer,
                );
            }
            if codegen.generator_is_lazy() && !codegen.buffered_yield() {
                // Lazy iterator: hand the value to the consumer; a false
                // return means the consumer stopped, so the body ends here.
                // Inside a handled closure the bare `return` only closes the
                // closure, so record the stop for the enclosing generator.
                writer.write("if !");
                writer.write(hygiene::YIELD_FN);
                writer.write("(");
                generate_expr_for_go_type(codegen, value, yield_ty, writer)?;
                writer.write(") { ");
                if let Some(stop) = codegen.lazy_yield_stop() {
                    writer.write(&stop);
                    writer.write(" = true; ");
                }
                write_lazy_stop_return(codegen, writer)?;
                writer.writeln(" }");
                return Ok(());
            }
            writer.write(hygiene::YIELDED);
            writer.write(" = append(");
            writer.write(hygiene::YIELDED);
            writer.write(", ");
            generate_expr_for_go_type(codegen, value, yield_ty, writer)?;
            writer.write(")");
            writer.newline();
            Ok(())
        }
        HirExpressionKind::Call(_, _, _, _) | HirExpressionKind::MethodCall(..)
            if is_direct_failable_call(codegen, expr) =>
        {
            require_failable_context(codegen)?;
            codegen.mark_raw_failable_call(expr);
            writer.write("if ");
            let success_ty = expr.ty;
            if success_ty
                .is_some_and(|ty| type_to_go(codegen, ty).is_ok_and(|go_ty| go_ty.is_empty()))
            {
                writer.write("err := ");
            } else {
                writer.write("_, err := ");
            }
            generate_expr(codegen, expr, writer)?;
            writer.writeln("; err != nil {");
            let mut result = Ok(());
            writer.indented(|writer| {
                result = write_error_return(codegen, current_return_ty, writer, |writer| {
                    write_call_error_value(codegen, expr, writer, "err")
                });
                if result.is_ok() {
                    writer.newline();
                }
            });
            result?;
            writer.writeln("}");
            Ok(())
        }
        HirExpressionKind::Block(block) => {
            write_stmt_block(codegen, block, writer, current_return_ty)?;
            writer.newline();
            Ok(())
        }
        HirExpressionKind::Assign(lhs, rhs)
            if let HirExpressionKind::Index(object, index) = &lhs.kind
                && object.ty.is_some_and(|ty| {
                    matches!(
                        normalize_receiver_type(codegen.types.get(ty), codegen.types),
                        Type::Matrix(..)
                    )
                }) =>
        {
            let HirExpressionKind::Array(axes) = &index.kind else {
                return Err(CodegenError::not_yet(
                    "Go matrix store requires two scalar coordinates".to_owned(),
                    vec![DiagnosticArg::new("issue", "go_matrix_index_unsupported")],
                ));
            };
            if axes.len() != 2 {
                return Err(CodegenError::not_yet(
                    "Go matrix store requires two scalar coordinates".to_owned(),
                    vec![DiagnosticArg::new("issue", "go_matrix_index_unsupported")],
                ));
            }
            writer.write("(");
            generate_expr(codegen, object, writer)?;
            writer.write(").WriteAt([]int{");
            for (axis_index, axis) in axes.iter().enumerate() {
                let radix_hir::HirArrayElement::Expr(axis) = axis else {
                    return Err(CodegenError::not_yet(
                        "Go matrix store does not support spread coordinates".to_owned(),
                        vec![DiagnosticArg::new("issue", "go_matrix_index_unsupported")],
                    ));
                };
                if matches!(axis.kind, HirExpressionKind::Range { .. }) {
                    return Err(CodegenError::not_yet(
                        "Go matrix store requires scalar coordinates".to_owned(),
                        vec![DiagnosticArg::new("issue", "go_matrix_index_unsupported")],
                    ));
                }
                if axis_index > 0 {
                    writer.write(", ");
                }
                writer.write("int(");
                generate_expr(codegen, axis, writer)?;
                writer.write(")");
            }
            writer.write("}, ");
            if let Some(element) = lhs.ty {
                generate_expr_for_go_type(codegen, rhs, element, writer)?;
            } else {
                generate_expr(codegen, rhs, writer)?;
            }
            writer.writeln(")");
            Ok(())
        }
        HirExpressionKind::Assign(lhs, rhs) if is_element_field_place(codegen, lhs) => {
            // `grid[i].n ← v`: the element is bound and bounds-checked once,
            // then the field is written through `grid[i0].N`; the read form
            // (a copy of the element) is not an lvalue.
            let place = render_mutator_place(codegen, lhs, writer)?;
            writer.write(&place);
            writer.write(" = ");
            crate::expr::write_assign_value(codegen, lhs, rhs, writer)?;
            writer.newline();
            Ok(())
        }
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if radix_intrinsics::IntrinsicId::from_canonical_key(
                codegen.resolve_symbol(*method),
            ) == Some(radix_intrinsics::IntrinsicId::Put)
                && args.len() == 2
                && matches!(receiver.kind, HirExpressionKind::Path(_))
                && receiver.ty.is_some_and(|ty| {
                    matches!(
                        normalize_receiver_type(codegen.types.get(ty), codegen.types),
                        Type::Map(_, _)
                    )
                }) =>
        {
            let Some(def_id) = path_def_id(receiver) else {
                return Err(CodegenError {
                    message: "Go map assignment receiver was not a path".to_owned(),
                    args: Vec::new(),
                });
            };
            let Some((key_ty, value_ty)) =
                receiver.ty.and_then(|ty| {
                    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
                        Type::Map(key, value) => Some((*key, *value)),
                        _ => None,
                    }
                })
            else {
                return Err(CodegenError {
                    message: "Go map assignment receiver was not a map".to_owned(),
                    args: Vec::new(),
                });
            };
            let name = &codegen.place_name(def_id);
            writer.write(name);
            writer.write("[");
            crate::expr::generate_map_key_expr(codegen, &args[0].expr, key_ty, writer)?;
            writer.write("] = ");
            generate_expr_for_go_type(codegen, &args[1].expr, value_ty, writer)?;
            writer.newline();
            Ok(())
        }
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if (statement_mutator_place(codegen, receiver).is_some()
                || is_collection_field_place(codegen, receiver))
                && matches!(
                    radix_intrinsics::IntrinsicId::from_canonical_key(
                        codegen.resolve_symbol(*method)
                    ),
                    Some(
                        radix_intrinsics::IntrinsicId::Append
                            | radix_intrinsics::IntrinsicId::Add
                            | radix_intrinsics::IntrinsicId::Extend
                            | radix_intrinsics::IntrinsicId::Sink
                    )
                )
                && !receiver_is_user_nominal(codegen, receiver) =>
        {
            let name = mutator_place_text(codegen, receiver, writer)?;
            let name = &name;
            let method_id =
                radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method));
            let Some(receiver_ty_id) = receiver.ty else {
                return Err(CodegenError {
                    message: "Go mutating method receiver was missing type information".to_owned(),
                    args: Vec::new(),
                });
            };
            let receiver_ty = crate::expr::declared_receiver_type(
                codegen.types.get(receiver_ty_id),
                codegen.types,
            );
            match receiver_ty {
                // The list join: the Go slice append spreads the source slice,
                // so `xs.extende(xs)` reads the source header before it grows.
                Type::Array(_) | Type::Primitive(Primitive::Bytes)
                    if method_id == Some(radix_intrinsics::IntrinsicId::Extend)
                        && args.len() == 1 =>
                {
                    let Some(source_ty) = args[0].expr.ty else {
                        return Err(CodegenError {
                            message: "Go list extend source was missing type information"
                                .to_owned(),
                            args: Vec::new(),
                        });
                    };
                    writer.write(name);
                    writer.write(" = append(");
                    writer.write(name);
                    writer.write(", ");
                    generate_expr_for_go_type(codegen, &args[0].expr, source_ty, writer)?;
                    writer.write("...)");
                }
                Type::BoundedQueue {
                    element: elem_ty,
                    capacity,
                }
                | Type::BoundedStack {
                    element: elem_ty,
                    capacity,
                } => {
                    let IndexExpr::Literal(capacity) = codegen.types.get_index(*capacity) else {
                        return Err(CodegenError::not_yet(
                            "Go bounded queue/stack append requires a literal capacity".to_owned(),
                            vec![radix_diagnostics::DiagnosticArg::new(
                                "issue",
                                "go_queue_stack_capacity_unsupported",
                            )],
                        ));
                    };
                    writer.write("if len(");
                    writer.write(name);
                    writer.write(") >= ");
                    writer.write(&capacity.to_string());
                    writer.write(" {");
                    writer.newline();
                    let mut result = Ok(());
                    writer.indented(|writer| {
                        if !codegen.in_failable_context() || codegen.unhandled_call_panics() {
                            // `main` has no error channel. Overflow is the same
                            // loud trap a bounded list uses outside `fac`/`cape`.
                            writer.write(&crate::trap_form::fail(
                                codegen,
                                "queue/stack append overflow",
                            ));
                            writer.newline();
                        } else {
                            result =
                                write_error_return(codegen, current_return_ty, writer, |writer| {
                                    writer.write("errors.New(\"queue/stack append overflow\")");
                                    Ok(())
                                });
                            if result.is_ok() {
                                writer.newline();
                            }
                        }
                    });
                    result?;
                    writer.writeln("}");
                    writer.write(name);
                    writer.write(" = append(");
                    writer.write(name);
                    for arg in args {
                        writer.write(", ");
                        generate_expr_for_go_type(codegen, &arg.expr, *elem_ty, writer)?;
                    }
                    writer.write(")");
                }
                Type::BoundedArray {
                    element: elem_ty,
                    capacity,
                } if is_catalog_append(codegen, receiver_ty_id, *method, args.len()) => {
                    // WHY: a push onto a full bounded list traps with the
                    // runner's law; the guard is the catalog `Append` op's
                    // capacity contract, not a method-name match.
                    let capacity = crate::expr::literal_list_capacity(codegen, *capacity)?;
                    let trap =
                        crate::trap_form::fail(codegen, crate::expr::BOUNDED_PUSH_AT_CAPACITY);
                    writer.write(&format!("if len({name}) >= {capacity} {{ {trap} }}"));
                    writer.newline();
                    writer.write(name);
                    writer.write(" = append(");
                    writer.write(name);
                    for arg in args {
                        writer.write(", ");
                        generate_expr_for_go_type(codegen, &arg.expr, *elem_ty, writer)?;
                    }
                    writer.write(")");
                }
                Type::BoundedBytes { capacity }
                    if is_catalog_append(codegen, receiver_ty_id, *method, args.len()) =>
                {
                    // The bounded byte list keeps the same capacity law; its
                    // element carrier is `u8`.
                    let elem_ty = codegen
                        .types
                        .find_sized_numeric(Primitive::Int, radix_types::NumericWidth::U8)
                        .ok_or_else(|| CodegenError {
                            message: "Go bounded byte-list append requires interned u8 type"
                                .to_owned(),
                            args: Vec::new(),
                        })?;
                    let capacity = crate::expr::literal_list_capacity(codegen, *capacity)?;
                    let trap =
                        crate::trap_form::fail(codegen, crate::expr::BOUNDED_PUSH_AT_CAPACITY);
                    writer.write(&format!("if len({name}) >= {capacity} {{ {trap} }}"));
                    writer.newline();
                    writer.write(name);
                    writer.write(" = append(");
                    writer.write(name);
                    for arg in args {
                        writer.write(", ");
                        generate_expr_for_go_type(codegen, &arg.expr, elem_ty, writer)?;
                    }
                    writer.write(")");
                }
                Type::Queue(elem_ty) | Type::Stack(elem_ty) | Type::Array(elem_ty) => {
                    writer.write(name);
                    writer.write(" = append(");
                    writer.write(name);
                    for arg in args {
                        writer.write(", ");
                        generate_expr_for_go_type(codegen, &arg.expr, *elem_ty, writer)?;
                    }
                    writer.write(")");
                }
                Type::Primitive(Primitive::Bytes)
                    if method_id == Some(radix_intrinsics::IntrinsicId::Append) =>
                {
                    let elem_ty = codegen
                        .types
                        .find_sized_numeric(Primitive::Int, radix_types::NumericWidth::U8)
                        .ok_or_else(|| CodegenError {
                            message: "Go list<b8>.appende lowering requires interned u8 type"
                                .to_owned(),
                            args: Vec::new(),
                        })?;
                    writer.write(name);
                    writer.write(" = append(");
                    writer.write(name);
                    for arg in args {
                        writer.write(", ");
                        generate_expr_for_go_type(codegen, &arg.expr, elem_ty, writer)?;
                    }
                    writer.write(")");
                }
                Type::Set(elem_ty)
                    if matches!(
                        method_id,
                        Some(
                            radix_intrinsics::IntrinsicId::Add
                                | radix_intrinsics::IntrinsicId::Sink
                        )
                    ) && args.len() == 1 =>
                {
                    // `adde` and the sink twin `immerge` insert; a present
                    // member stays a no-op.
                    writer.write(name);
                    writer.write("[");
                    crate::expr::generate_set_key_expr(codegen, &args[0].expr, *elem_ty, writer)?;
                    writer.write("] = struct{}{}");
                }
                // Modular words ride the sized Go carrier, whose `+=` wraps.
                Type::Primitive(Primitive::Int | Primitive::Float) | Type::ModularWord(_)
                    if method_id == Some(radix_intrinsics::IntrinsicId::Add) && args.len() == 1 =>
                {
                    writer.write(name);
                    writer.write(" += ");
                    generate_expr_for_go_type(codegen, &args[0].expr, receiver_ty_id, writer)?;
                }
                _ => {
                    return Err(CodegenError::not_yet("Go adde/appende receiver was not a supported mutable collection or numeric value"
                            .to_owned(), Vec::new()));
                }
            }
            writer.newline();
            Ok(())
        }
        HirExpressionKind::MethodCall(receiver, method, _, args, _)
            if !receiver_is_user_nominal(codegen, receiver)
                && matches!(receiver.kind, HirExpressionKind::Path(_))
                && matches!(
                    radix_intrinsics::IntrinsicId::from_canonical_key(
                        codegen.resolve_symbol(*method)
                    ),
                    Some(
                        radix_intrinsics::IntrinsicId::Subtract
                            | radix_intrinsics::IntrinsicId::Multiply
                            | radix_intrinsics::IntrinsicId::Divide
                            | radix_intrinsics::IntrinsicId::ModuloAssign
                            | radix_intrinsics::IntrinsicId::BitAndAssign
                            | radix_intrinsics::IntrinsicId::BitOrAssign
                            | radix_intrinsics::IntrinsicId::Flip
                            | radix_intrinsics::IntrinsicId::ShiftLeft
                            | radix_intrinsics::IntrinsicId::ShiftRight
                    )
                )
                && args.len() == 1 =>
        {
            let Some(def_id) = path_def_id(receiver) else {
                return Err(CodegenError {
                    message: "Go numeric method receiver was not a path".to_owned(),
                    args: Vec::new(),
                });
            };
            let Some(receiver_ty) = receiver.ty else {
                return Err(CodegenError {
                    message: "Go numeric method receiver was missing type information".to_owned(),
                    args: Vec::new(),
                });
            };
            let method_name = codegen.resolve_symbol(*method);
            let method_id = radix_intrinsics::IntrinsicId::from_canonical_key(method_name);
            if matches!(
                method_id,
                Some(
                    radix_intrinsics::IntrinsicId::Divide
                        | radix_intrinsics::IntrinsicId::ModuloAssign
                        | radix_intrinsics::IntrinsicId::ShiftLeft
                        | radix_intrinsics::IntrinsicId::ShiftRight
                )
            ) {
                return Err(CodegenError::not_yet(
                    format!(
                        "Go failable scalar arithmetic method `{method_name}` has no error-channel lowering"
                    ),
                    vec![radix_diagnostics::DiagnosticArg::new(
                        "issue",
                        "go_failable_scalar_arith_unsupported",
                    )],
                ));
            }
            let op = match method_id {
                Some(radix_intrinsics::IntrinsicId::Subtract) => "-=",
                Some(radix_intrinsics::IntrinsicId::Multiply) => "*=",
                Some(radix_intrinsics::IntrinsicId::BitAndAssign) => "&=",
                Some(radix_intrinsics::IntrinsicId::BitOrAssign) => "|=",
                Some(radix_intrinsics::IntrinsicId::Flip) => "^=",
                _ => {
                    return Err(CodegenError::not_yet(
                        "unsupported Go numeric assignment method".to_owned(),
                        Vec::new(),
                    ));
                }
            };
            let name = &codegen.place_name(def_id);
            writer.write(name);
            writer.write(" ");
            writer.write(op);
            writer.write(" ");
            generate_expr_for_go_type(codegen, &args[0].expr, receiver_ty, writer)?;
            writer.newline();
            Ok(())
        }
        HirExpressionKind::MethodCall(receiver, method, _, the_args, _)
            if !receiver_is_user_nominal(codegen, receiver)
                && matches!(receiver.kind, HirExpressionKind::Path(_))
                && matches!(
                    radix_intrinsics::IntrinsicId::from_canonical_key(
                        codegen.resolve_symbol(*method)
                    ),
                    Some(
                        radix_intrinsics::IntrinsicId::Negate
                            | radix_intrinsics::IntrinsicId::Complement
                    )
                )
                && the_args.is_empty() =>
        {
            let Some(def_id) = path_def_id(receiver) else {
                return Err(CodegenError {
                    message: "Go numeric method receiver was not a path".to_owned(),
                    args: Vec::new(),
                });
            };
            let name = &codegen.place_name(def_id);
            writer.write(name);
            writer.write(" = ");
            if radix_intrinsics::IntrinsicId::from_canonical_key(codegen.resolve_symbol(*method))
                == Some(radix_intrinsics::IntrinsicId::Negate)
            {
                writer.write("-");
            } else {
                writer.write("^");
            }
            writer.write(name);
            writer.newline();
            Ok(())
        }
        HirExpressionKind::MethodCall(receiver, method, _, _args, _)
            if !receiver_is_user_nominal(codegen, receiver)
                && (matches!(receiver.kind, HirExpressionKind::Path(_))
                    || is_collection_field_place(codegen, receiver))
                && radix_intrinsics::IntrinsicId::from_canonical_key(
                    codegen.resolve_symbol(*method),
                ) == Some(radix_intrinsics::IntrinsicId::Reverse) =>
        {
            let name = &mutator_place_text(codegen, receiver, writer)?;
            writer.write("for i, j := 0, len(");
            writer.write(name);
            writer.write(")-1; i < j; i, j = i+1, j-1 { ");
            writer.write(name);
            writer.write("[i], ");
            writer.write(name);
            writer.write("[j] = ");
            writer.write(name);
            writer.write("[j], ");
            writer.write(name);
            writer.write("[i] }");
            writer.newline();
            Ok(())
        }
        HirExpressionKind::MethodCall(receiver, method, type_args, args, _)
            if !receiver_is_user_nominal(codegen, receiver)
                && (matches!(receiver.kind, HirExpressionKind::Path(_))
                    || is_collection_field_place(codegen, receiver))
                && radix_intrinsics::IntrinsicId::from_canonical_key(
                    codegen.resolve_symbol(*method),
                ) == Some(radix_intrinsics::IntrinsicId::Sort) =>
        {
            if !type_args.is_empty() {
                return Err(CodegenError::not_yet(
                    "list sort direction policy is not supported on the Go target yet",
                    Vec::new(),
                ));
            }
            let name = &mutator_place_text(codegen, receiver, writer)?;
            if let [key] = args.as_slice() {
                // D1.7: keyed sort is stable (`sort.SliceStable`); Go string
                // `<` is byte order, which is code-point order for UTF-8. An
                // `inf` key is a `*big.Int` and orders through `rt.InfCmp`.
                let key_fn = codegen.temp_name('m', codegen.next_site_key());
                let less = crate::expr::less_than(
                    codegen,
                    crate::expr::key_result_type(codegen, &key.expr),
                    &format!("{key_fn}({name}[i])"),
                    &format!("{key_fn}({name}[j])"),
                )?;
                writer.write(&format!("{{ {key_fn} := "));
                generate_expr(codegen, &key.expr, writer)?;
                writer.write("; sort.SliceStable(");
                writer.write(name);
                writer.write(&format!(", func(i, j int) bool {{ return {less} }}) }}"));
                writer.newline();
                return Ok(());
            }
            let elem_ty = match receiver
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
            {
                Some(Type::Array(elem) | Type::BoundedArray { element: elem, .. }) => Some(*elem),
                _ => None,
            };
            let less = crate::expr::less_than(
                codegen,
                elem_ty,
                &format!("{name}[i]"),
                &format!("{name}[j]"),
            )?;
            writer.write("sort.Slice(");
            writer.write(name);
            writer.write(&format!(", func(i, j int) bool {{ return {less} }})"));
            writer.newline();
            Ok(())
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block,
        } => {
            write_if_chain(
                codegen,
                cond,
                then_block,
                else_block.as_ref(),
                writer,
                current_return_ty,
                true,
            )?;
            writer.ensure_line_start();
            Ok(())
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: Some(catch),
            else_block,
        } => {
            // A `cape` clause on the `si` arm covers that arm only: the arm
            // runs as a handled block, and a throw out of it takes the
            // handler. The else arm keeps its own error flow.
            hoist_nested_failable_calls(codegen, cond, false, writer, current_return_ty)?;
            writer.write("if ");
            crate::expr::generate_narrowed_use_expr(codegen, cond, writer)?;
            writer.writeln(" {");
            let mut result = Ok(());
            writer.indented(|writer| {
                result = write_handled_stmt(codegen, then_block, catch, writer, current_return_ty);
            });
            result?;
            writer.write("}");
            if let Some(else_block) = else_block {
                writer.write(" else ");
                if let Some((nested_cond, nested_then, nested_else)) =
                    chainable_else_if(codegen, else_block).filter(|(cond, _, _)| {
                        !codegen.in_failable_context()
                            || (!crate::failable_hoist::expression_has_failable_conversion(
                                codegen, cond,
                            ) && !crate::failable_hoist::expression_has_failable_call(
                                codegen, cond,
                            ))
                    })
                {
                    write_if_chain(
                        codegen,
                        nested_cond,
                        nested_then,
                        nested_else,
                        writer,
                        current_return_ty,
                        false,
                    )?;
                } else {
                    write_stmt_block(codegen, else_block, writer, current_return_ty)?;
                }
            }
            writer.ensure_line_start();
            Ok(())
        }
        HirExpressionKind::ForFields {
            source,
            name_binding,
            value_binding,
            steps,
            ..
        } => {
            // Only concrete records and emitted genus fields have this Go
            // selector representation. In particular, sponte fields may be
            // stored as pointers rather than their checked value type.
            let supported = source.ty.is_some_and(|ty| {
                let mut subject_ty = normalize_receiver_type(codegen.types.get(ty), codegen.types);
                if let Type::Applied(base, _) = subject_ty {
                    subject_ty = normalize_receiver_type(codegen.types.get(*base), codegen.types);
                }
                match subject_ty {
                    Type::Record(fields) => {
                        steps.iter().all(|step| fields.contains_key(&step.name))
                    }
                    Type::Struct(def) => {
                        crate::types::is_genus_pointer(codegen, ty)
                            && codegen.is_struct_def(*def)
                            && steps.iter().all(|step| {
                                codegen.struct_field_type(*def, step.name).is_some()
                                    && !codegen.struct_field_is_sponte(*def, step.name)
                            })
                    }
                    _ => false,
                }
            });
            if !supported {
                return Err(CodegenError::not_yet(
                    "field-walk subject or field representation is not emitted".to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "go_field_walk_subject_unsupported",
                    )],
                ));
            }
            // A Go switch captures a bare break, whereas a Faber match does
            // not. Until breaks carry explicit target labels, refuse that
            // combination rather than exiting only the generated switch.
            struct BreakInMatch {
                depth: usize,
                found: bool,
            }
            impl radix_hir::visit::HirVisitor for BreakInMatch {
                fn visit_expr(&mut self, expression: &HirExpression) {
                    let is_match = matches!(expression.kind, HirExpressionKind::Match { .. });
                    self.depth += usize::from(is_match);
                    radix_hir::visit::walk_expr(self, expression);
                    self.depth -= usize::from(is_match);
                }
                fn visit_stmt(&mut self, statement: &HirStatement) {
                    if self.depth > 0 && matches!(statement.kind, HirStatementKind::Break(_)) {
                        self.found = true;
                    }
                    radix_hir::visit::walk_stmt(self, statement);
                }
            }
            let mut finder = BreakInMatch {
                depth: 0,
                found: false,
            };
            for step in steps {
                radix_hir::visit::HirVisitor::visit_block(&mut finder, &step.body);
            }
            if finder.found {
                return Err(CodegenError::not_yet(
                    "break inside a field-walk match is not emitted".to_owned(),
                    vec![DiagnosticArg::new(
                        "issue",
                        "go_field_walk_match_break_unsupported",
                    )],
                ));
            }
            hoist_nested_failable_calls(codegen, source, false, writer, current_return_ty)?;
            let subject = codegen.temp_name('u', expr.id.0);
            let index = codegen.temp_name('w', expr.id.0);
            writer.writeln("{");
            let mut result = Ok(());
            writer.indented(|writer| {
                writer.write(&format!("{subject} := "));
                if let Err(err) = generate_expr(codegen, source, writer) {
                    result = Err(err);
                    return;
                }
                writer.newline();
                writer.writeln(&format!("_ = {subject}"));
                if !steps.is_empty() {
                    writer.writeln(&format!(
                        "for {index} := 0; {index} < {}; {index}++ {{",
                        steps.len()
                    ));
                    writer.indented(|writer| {
                        let _ordinary = enter_ordinary_loop(codegen);
                        for (i, step) in steps.iter().enumerate() {
                            writer.writeln(&format!("if {index} == {i} {{"));
                            writer.indented(|writer| {
                                let name = codegen.resolve_def(*name_binding);
                                let value = codegen.resolve_def(*value_binding);
                                let field = codegen.resolve_symbol(step.name);
                                writer.writeln(&format!(
                                    "{name} := {}",
                                    crate::expr::literal::go_quote(field)
                                ));
                                writer.writeln(&format!("_ = {name}"));
                                writer.writeln(&format!(
                                    "{value} := {subject}.{}",
                                    capitalize(field)
                                ));
                                writer.writeln(&format!("_ = {value}"));
                                if result.is_ok() {
                                    result = write_stmt_block(
                                        codegen,
                                        &step.body,
                                        writer,
                                        current_return_ty,
                                    );
                                    writer.newline();
                                }
                            });
                            writer.writeln("}");
                        }
                    });
                    writer.writeln("}");
                }
            });
            result?;
            writer.writeln("}");
            Ok(())
        }
        HirExpressionKind::For {
            mode,
            coordinates,
            binding: def_id,
            iter,
            guard_prelude_len,
            guard,
            filter,
            body: block,
            mutable,
            filum,
            ..
        } => {
            let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
                block,
                *guard_prelude_len,
                guard.as_ref(),
                filter.as_deref(),
                expr.ty,
            );
            let block = materialized.as_ref();
            // WHY: a lane loop has exactly one lowering, the goroutine chunk
            // launch. A kernel lane loop that reaches here would be read by
            // the host as parallel while running on one thread.
            if filum.is_some() {
                return crate::kernel::write_host_lane(codegen, expr, writer);
            }
            if !coordinates.is_empty() {
                hoist_nested_failable_calls(codegen, iter, true, writer, current_return_ty)?;
            }
            // An indexed `apud` walk over a map whose body bracket-stores
            // into the same map takes the map size guard like the plain
            // walk: the length is remembered before the `for` header, so the
            // header is written once the guard is known.
            let mut header = CodeWriter::new();
            if let Some(prelude) = crate::expr::write_apud_range_header(
                codegen,
                coordinates,
                *def_id,
                iter,
                &mut header,
            )? {
                let size_guard = crate::expr::MapSizeGuard::detect(codegen, *mode, iter, block);
                if let Some(guard) = &size_guard {
                    writer.write("{ ");
                    guard.write_open(codegen, writer)?;
                }
                writer.write(&header.finish());
                writer.writeln("{");
                let mut result = Ok(());
                writer.indented(|writer| {
                    let _ordinary = enter_ordinary_loop(codegen);
                    if let Some(guard) = &size_guard {
                        result = guard.head_check(codegen, writer).map(|_| writer.newline());
                        if result.is_err() {
                            return;
                        }
                    }
                    writer.writeln(&prelude);
                    result = write_stmt_block(codegen, block, writer, current_return_ty);
                    writer.newline();
                });
                result?;
                writer.writeln("}");
                if let Some(guard) = &size_guard {
                    guard.write_after_loop(codegen, writer)?;
                    writer.write(" }");
                }
                writer.newline();
                return Ok(());
            }
            if *mode == radix_hir::HirForMode::Range
                && let HirExpressionKind::Range {
                    start,
                    end,
                    step,
                    kind,
                    descending,
                    implied_start,
                    ..
                } = &iter.kind
            {
                hoist_nested_failable_calls(codegen, iter, false, writer, current_return_ty)?;
                let loop_spec = CountedRangeLoop {
                    def_id: *def_id,
                    start,
                    end,
                    step: step.as_deref(),
                    kind: *kind,
                    implied_start: *implied_start,
                    descending: *descending,
                    cursor_name: None,
                    mutable: *mutable,
                };
                generate_counted_range_loop(codegen, loop_spec, writer, |writer| {
                    let _ordinary = enter_ordinary_loop(codegen);
                    write_stmt_block(codegen, block, writer, current_return_ty)
                })?;
                writer.newline();
                return Ok(());
            }
            if crate::expr::is_stored_intervallum_iter(codegen, *mode, iter) {
                hoist_nested_failable_calls(codegen, iter, false, writer, current_return_ty)?;
                let prelude = crate::expr::write_intervallum_cursor_header(
                    codegen, *def_id, iter, *mutable, writer,
                )?;
                let _ordinary = enter_ordinary_loop(codegen);
                write_stmt_block_with_prelude(codegen, block, writer, current_return_ty, &prelude)?;
                writer.newline();
                return Ok(());
            }
            // A Go set is a map of its keys; an `inf` key is a decimal string
            // the loop would hand back unconverted (the runner has no set
            // iteration either), so the loop names itself instead.
            let iter_is_set = if let Some(Type::Set(elem)) = iter
                .ty
                .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
            {
                if crate::expr::mentions_inf(codegen, *elem) {
                    return Err(crate::expr::inf_not_yet(
                        "iteration over a `copia` of `inf`",
                    ));
                }
                true
            } else {
                false
            };
            let lazy_source = *mode == radix_hir::HirForMode::From
                && crate::expr::lazy_generator_call(codegen, iter).is_some();
            if *mode == radix_hir::HirForMode::From
                && let Some(yield_ty) = crate::expr::failable_generator_call(codegen, iter)
            {
                return write_failable_generator_iteration(
                    codegen,
                    iter,
                    yield_ty,
                    *def_id,
                    block,
                    writer,
                    current_return_ty,
                );
            }
            // The range source is evaluated before the first iteration. Any
            // failable call nested inside an ordinary source is unpacked and
            // propagated before it becomes Go's range operand.
            hoist_nested_failable_calls(codegen, iter, false, writer, current_return_ty)?;
            let size_guard = crate::expr::MapSizeGuard::detect(codegen, *mode, iter, block);
            if let Some(guard) = &size_guard {
                writer.write("{ ");
                guard.write_open(codegen, writer)?;
            }
            writer.write("for ");
            let binder = crate::expr::live_range_binder(codegen, *def_id);
            match mode {
                _ if lazy_source => {
                    // Range-over-func yields the value alone.
                    crate::expr::write_range_binders(writer, &[binder]);
                    writer.write("range ");
                    codegen.set_raw_generator_call();
                }
                // A set is a `map[T]struct{}`: the element is the key, so the
                // range binds the key alone (the value is the empty struct).
                _ if iter_is_set => {
                    crate::expr::write_range_binders(writer, &[binder]);
                    writer.write("range ");
                }
                radix_hir::HirForMode::Ref => {
                    crate::expr::write_range_binders(writer, &[binder, "_"]);
                    writer.write("range ");
                }
                radix_hir::HirForMode::From | radix_hir::HirForMode::Range => {
                    crate::expr::write_range_binders(writer, &["_", binder]);
                    writer.write("range ");
                }
            }
            crate::expr::generate_itera_source(codegen, *mode, iter, writer)?;
            writer.write(" ");
            let _ordinary = enter_ordinary_loop(codegen);
            write_stmt_block_guarded(
                codegen,
                block,
                writer,
                current_return_ty,
                size_guard.as_ref(),
            )?;
            if let Some(guard) = &size_guard {
                guard.write_after_loop(codegen, writer)?;
                writer.write(" }");
            }
            writer.newline();
            Ok(())
        }
        HirExpressionKind::Match {
            scrutinees, arms, ..
        } => write_discerne_stmt(codegen, scrutinees, arms, ArmTail::Statement, writer),
        // Pure values as statements: Go rejects "x is not used". Blank-assign
        // only these constructors — never Scribe (fmt.Println multi-result),
        // Adfirma (void IIFE), or ordinary calls. Forma captures lower as Verte.
        HirExpressionKind::Struct(..)
        | HirExpressionKind::Ascribe { .. }
        | HirExpressionKind::Literal(_)
        | HirExpressionKind::Array(_)
        | HirExpressionKind::Tuple(_, _)
        | HirExpressionKind::Path(_)
        | HirExpressionKind::Empty => {
            writer.write("_ = ");
            generate_expr(codegen, expr, writer)?;
            writer.newline();
            Ok(())
        }
        HirExpressionKind::ForLockstep {
            sources,
            coordinates,
            bindings,
            guard_prelude_len,
            guard,
            filter,
            body,
            thread,
            ..
        } => {
            if thread.is_some() {
                return Err(crate::expr::threaded_lockstep_unsupported());
            }
            let materialized = radix_codegen_shared::for_guards::materialize_for_guards(
                body,
                *guard_prelude_len,
                guard.as_ref(),
                filter.as_deref(),
                expr.ty,
            );
            let body = materialized.as_ref();
            // Statement position emits the walk inline (no IIFE) so `redde`
            // and `perge`/`rumpe` routing keep their enclosing-function
            // meaning, mirroring the single-source `itera` arms above.
            crate::expr::generate_statement_lockstep_walk(
                codegen,
                sources,
                coordinates,
                bindings,
                writer,
                current_return_ty,
                |writer, prelude| {
                    let _ordinary = enter_ordinary_loop(codegen);
                    write_stmt_block_with_prelude(codegen, body, writer, current_return_ty, prelude)
                },
            )?;
            writer.newline();
            Ok(())
        }
        HirExpressionKind::ForRange {
            ranges,
            bindings,
            body,
            mutable,
            ..
        } => {
            crate::failable_hoist::hoist_loop_sources(codegen, ranges, writer, current_return_ty)?;
            crate::expr::generate_range_product_walk(
                codegen,
                ranges,
                bindings,
                *mutable,
                writer,
                |writer| {
                    let _ordinary = enter_ordinary_loop(codegen);
                    write_stmt_block(codegen, body, writer, current_return_ty)
                },
            )?;
            writer.newline();
            Ok(())
        }
        _ => {
            generate_expr(codegen, expr, writer)?;
            writer.newline();
            Ok(())
        }
    }
}

/// Stable Go name for a string-typed local, parameter, or constant scrutinee.
///
/// Returns `None` for computed or other-typed scrutinees.
fn simple_string_scrutinee_name(
    codegen: &GoCodegen<'_>,
    scrutinee: &HirExpression,
) -> Option<String> {
    let HirExpressionKind::Path(def_id) = scrutinee.kind else {
        return None;
    };
    if codegen.is_variant_def(def_id) || codegen.is_struct_def(def_id) {
        return None;
    }
    let is_textus = scrutinee
        .ty
        .map(|ty| normalize_receiver_type(codegen.types.get(ty), codegen.types))
        .is_some_and(|ty| matches!(ty, Type::Primitive(Primitive::String)));
    if !is_textus {
        return None;
    }
    Some(codegen.resolve_def(def_id).to_owned())
}

/// How a `discerne` arm body leaves its arm.
///
/// Go has no expression `discerne`; the exact-decimal form is a statement
/// `switch` inside a `func() rt.DecCarrier` literal, so the arm hands its tail back
/// as an exact value instead of running as a statement (n5c). This is the
/// parameter OD-1 allows where Go must hoist.
#[derive(Clone, Copy)]
enum ArmTail {
    Statement,
    ExactDecimal,
}

/// Write one `discerne` arm body in the tail shape `tail` names.
///
/// A body that is a block loses its braces: a `case` clause or `if` arm is
/// already a scope, so the block only matters when one of its own
/// declarations would collide with a name `pattern` binds in that scope.
fn write_arm_body(
    codegen: &GoCodegen<'_>,
    pattern: &radix_hir::HirPattern,
    body: &radix_hir::HirExpression,
    tail: ArmTail,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let unbraced = match &body.kind {
        HirExpressionKind::Block(block) if arm_block_needs_no_braces(codegen, pattern, block) => {
            Some(block)
        }
        _ => None,
    };
    match tail {
        ArmTail::Statement => match unbraced {
            Some(block) => {
                for stmt in &block.statements {
                    generate_stmt(codegen, stmt, writer, None)?;
                }
                match block.expr.as_deref() {
                    Some(expr) => write_expr_stmt(codegen, expr, writer, None),
                    None => Ok(()),
                }
            }
            None => write_expr_stmt(codegen, body, writer, None),
        },
        ArmTail::ExactDecimal => {
            if let Some(block) = unbraced {
                return write_exact_decimal_body(codegen, block, writer);
            }
            if let HirExpressionKind::Block(block) = &body.kind {
                write_exact_decimal_block(codegen, block, writer)?;
                writer.newline();
                return Ok(());
            }
            writer.write("return ");
            crate::expr::write_exact_decimal(codegen, body, writer)?;
            writer.newline();
            Ok(())
        }
    }
}

/// Whether an arm body block can be written without its own braces: it is a
/// plain scope (no breakable loop shell, no `custodi` section) and declares no
/// name the arm's pattern already binds in the clause scope.
///
/// `err` counts as bound because a failable call in the body writes a bare
/// `err :=` at statement level.
fn arm_block_needs_no_braces(
    codegen: &GoCodegen<'_>,
    pattern: &radix_hir::HirPattern,
    block: &HirBlock,
) -> bool {
    if block.breakable.is_some() {
        return false;
    }
    let mut bound = Vec::new();
    collect_pattern_bindings(codegen, pattern, &mut bound);
    if bound.contains(&"err") {
        return false;
    }
    block.statements.iter().all(|stmt| match &stmt.kind {
        HirStatementKind::Local(local) => !bound.contains(&codegen.resolve_def(local.def_id)),
        HirStatementKind::Guard(_) => false,
        _ => true,
    })
}

/// The Go spelling of one lexical pattern binding: the shared catalog's
/// `l_`-prefixed name for the binding's own `DefId`, which is exactly the
/// spelling a reference to that binding emits. A pattern arm declares its
/// payload and alias binders through this, so declaration and use agree.
fn pattern_binding_name<'a>(codegen: &'a GoCodegen<'_>, def_id: radix_hir::DefId) -> &'a str {
    codegen.resolve_def(def_id)
}

/// Every Go name a `discerne` pattern declares in its arm scope.
fn collect_pattern_bindings<'a>(
    codegen: &'a GoCodegen<'_>,
    pattern: &radix_hir::HirPattern,
    out: &mut Vec<&'a str>,
) {
    match pattern {
        radix_hir::HirPattern::Binding(def_id, _) => {
            out.push(pattern_binding_name(codegen, *def_id));
        }
        radix_hir::HirPattern::TypeTest {
            binding: Some((def_id, _)),
            ..
        }
        | radix_hir::HirPattern::Family {
            binding: Some((def_id, _)),
            ..
        } => out.push(pattern_binding_name(codegen, *def_id)),
        radix_hir::HirPattern::Alias(def_id, _, inner) => {
            out.push(pattern_binding_name(codegen, *def_id));
            collect_pattern_bindings(codegen, inner, out);
        }
        radix_hir::HirPattern::Variant(_, bindings) => {
            for binding in bindings {
                collect_pattern_bindings(codegen, binding, out);
            }
        }
        radix_hir::HirPattern::Or(patterns) => {
            for pattern in patterns {
                collect_pattern_bindings(codegen, pattern, out);
            }
        }
        radix_hir::HirPattern::TypeTest { binding: None, .. }
        | radix_hir::HirPattern::Family { binding: None, .. }
        | radix_hir::HirPattern::Wildcard
        | radix_hir::HirPattern::Literal(_)
        | radix_hir::HirPattern::NegatedLiteral(_) => {}
    }
}

/// A block whose tail returns an exact `rt.DecCarrier` through `write_dec`, so no
/// rounding happens inside the branch.
pub(super) fn write_exact_decimal_block(
    codegen: &GoCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.writeln("{");
    let mut result = Ok(());
    writer.indented(|writer| result = write_exact_decimal_body(codegen, block, writer));
    result?;
    writer.write("}");
    Ok(())
}

/// A block's statements and its tail `return` of an exact `rt.DecCarrier`, without
/// braces, so a caller can write the block un-nested after a returning arm.
pub(super) fn write_exact_decimal_body(
    codegen: &GoCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for stmt in &block.statements {
        generate_stmt(codegen, stmt, writer, codegen.current_return_ty())?;
    }
    if let Some(expr) = &block.expr {
        writer.write("return ");
        crate::expr::write_exact_decimal(codegen, expr, writer)?;
        writer.newline();
    }
    Ok(())
}

/// A `discerne` as an exact `rt.DecCarrier` value: an immediately-invoked function
/// whose arms each return their body as an exact decimal (n5c).
pub(super) fn write_exact_discerne(
    codegen: &GoCodegen<'_>,
    scrutinees: &[radix_hir::HirExpression],
    arms: &[radix_hir::HirMatchArm],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.writeln(&format!(
        "func() {} {{",
        codegen.rt_helper(&radix_codegen_shared::runtime_api::DEC_CARRIER)?
    ));
    let mut result = Ok(());
    writer.indented(|writer| {
        result = write_discerne_stmt(codegen, scrutinees, arms, ArmTail::ExactDecimal, writer);
        // A switch with no catch-all arm can fall out of the function.
        let terminates = arms
            .iter()
            .flat_map(|arm| arm.patterns.iter())
            .any(|pattern| matches_variant_pattern(pattern) || pattern_is_catch_all(pattern));
        if result.is_ok() && !terminates {
            writer.writeln(&crate::trap_form::fail(codegen, "non-exhaustive match"));
        }
    });
    result?;
    writer.write("}()");
    Ok(())
}

fn write_discerne_stmt(
    codegen: &GoCodegen<'_>,
    scrutinees: &[radix_hir::HirExpression],
    arms: &[radix_hir::HirMatchArm],
    tail: ArmTail,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Every family pattern, wherever an alias/or wraps it and in whichever
    // subject column it sits, must resolve to a Go carrier the dispatchers
    // below can discriminate. A family nested in a variant payload has no
    // column of its own here and stays fail-closed.
    for arm in arms {
        for (index, pattern) in arm.patterns.iter().enumerate() {
            if !pattern_contains_family(pattern) {
                continue;
            }
            let Some(subject_ty) = scrutinees.get(index).and_then(|s| s.ty) else {
                return Err(CodegenError::not_yet(
                    "family pattern without subject type",
                    Vec::new(),
                ));
            };
            let mut targets = Vec::new();
            collect_family_targets(pattern, &mut targets)?;
            for ty in targets {
                validate_family_target(codegen, subject_ty, ty)?;
            }
        }
    }
    if scrutinees.len() != 1 {
        return write_multi_subject_discerne_stmt(codegen, scrutinees, arms, tail, writer);
    }

    if arms
        .iter()
        .flat_map(|arm| arm.patterns.iter())
        .any(matches_variant_pattern)
    {
        return write_variant_discerne_stmt(codegen, &scrutinees[0], arms, tail, writer);
    }
    if arms
        .iter()
        .flat_map(|arm| arm.patterns.iter())
        .any(pattern_is_type_test_or_family)
    {
        return write_type_test_discerne_stmt(codegen, &scrutinees[0], arms, tail, writer);
    }

    let littera_ty = switch_littera_type(codegen, &scrutinees[0]);
    // An option-typed subject (not narrowed: the use site is still the
    // optional) keeps `*T` storage; the runner matches literal arms against
    // the payload and never matches one on null. Emit the nil-guarded form
    // instead of switching on the pointer.
    if crate::expr::optional_subject_needs_guard(codegen, &scrutinees[0])
        && arms.iter().all(|arm| {
            arm.patterns.len() == 1
                && matches!(
                    arm.patterns[0],
                    radix_hir::HirPattern::Literal(_)
                        | radix_hir::HirPattern::NegatedLiteral(_)
                        | radix_hir::HirPattern::Wildcard
                )
        })
    {
        return write_option_subject_switch(
            codegen,
            &scrutinees[0],
            arms,
            tail,
            littera_ty,
            writer,
        );
    }

    // String-typed local/parameter scrutinees switch on the name directly
    // (`switch condicio {`); binding arms reuse that same name. Non-string
    // or computed scrutinees keep a single-evaluation `__radixMatch` temp.
    let direct_name = simple_string_scrutinee_name(codegen, &scrutinees[0]);
    let direct_name = direct_name.as_deref();
    let scrutinee_name = direct_name.unwrap_or("__radixMatch");
    // An `inf` scrutinee is a `*big.Int`, which Go cannot `case` on by value:
    // the switch tag is its canonical decimal string and each literal arm
    // matches that string, while bindings still read the `*big.Int`.
    let inf_subject = crate::expr::is_inf_expr(codegen, &scrutinees[0]);
    if let Some(name) = direct_name {
        writer.write("switch ");
        writer.write(name);
        writer.writeln(" {");
    } else {
        writer.write("switch ");
        writer.write(scrutinee_name);
        writer.write(" := ");
        crate::expr::generate_narrowed_use_expr(codegen, &scrutinees[0], writer)?;
        writer.write("; ");
        if inf_subject {
            writer.write(&format!(
                "{}({scrutinee_name})",
                codegen.rt_helper(&radix_codegen_shared::runtime_api::INF_KEY)?
            ));
        } else {
            writer.write(scrutinee_name);
        }
        writer.writeln(" {");
    }

    for arm in arms {
        if arm.patterns.len() != 1 {
            return Err(CodegenError::not_yet(
                "multi-pattern discerne arms are not yet supported for Go codegen".to_owned(),
                Vec::new(),
            ));
        }

        let mut result = Ok(());
        writer.indented(|writer| {
            result = write_non_variant_discerne_arm(
                codegen,
                &arm.patterns[0],
                &arm.body,
                scrutinee_name,
                DiscerneSwitchFacts {
                    inf_subject,
                    littera_ty,
                },
                tail,
                writer,
            );
        });
        result?;

        if pattern_is_catch_all(&arm.patterns[0]) {
            break;
        }
    }
    writer.write("}");
    writer.newline();
    Ok(())
}

fn switch_littera_type(
    _codegen: &GoCodegen<'_>,
    _scrutinee: &radix_hir::HirExpression,
) -> Option<TypeId> {
    None
}

/// The nil-guarded switch for an option-typed subject: a nil storage runs
/// the wildcard arm (when present) and matches no literal arm; a non-nil
/// storage switches on the dereferenced payload. Every arm is a literal,
/// negated literal or wildcard (guaranteed by the caller).
fn write_option_subject_switch(
    codegen: &GoCodegen<'_>,
    scrutinee: &radix_hir::HirExpression,
    arms: &[radix_hir::HirMatchArm],
    tail: ArmTail,
    littera_ty: Option<radix_types::TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let wildcard = arms
        .iter()
        .position(|arm| pattern_is_catch_all(&arm.patterns[0]));
    writer.writeln("{");
    let mut result = Ok(());
    writer.indented(|writer| {
        if let Some(index) = wildcard {
            // WHY: the wildcard runs under nil, and a non-nil payload that
            // matches no literal arm takes it too (the runner's default
            // semantics), so it also stays in the switch as `default`. The
            // if/else shape keeps Go's flow analysis exhaustive.
            let arm = &arms[index];
            writer.write("if ");
            result = crate::expr::generate_expr(codegen, scrutinee, writer);
            if result.is_ok() {
                writer.writeln(" == nil {");
                writer.indented(|writer| {
                    result = write_arm_body(codegen, &arm.patterns[0], &arm.body, tail, writer);
                });
            }
            if result.is_ok() {
                writer.writeln(" } else {");
            }
        } else {
            writer.write("if ");
            result = crate::expr::generate_expr(codegen, scrutinee, writer);
            if result.is_ok() {
                writer.writeln(" != nil {");
            }
        }
        if result.is_ok() {
            writer.indented(|writer| {
                writer.write("switch __radixMatch := (*");
                result = crate::expr::generate_expr(codegen, scrutinee, writer);
                if result.is_ok() {
                    writer.writeln("); __radixMatch {");
                    writer.indented(|writer| {
                        for arm in arms {
                            if result.is_err() {
                                return;
                            }
                            writer.indented(|writer| {
                                result = write_non_variant_discerne_arm(
                                    codegen,
                                    &arm.patterns[0],
                                    &arm.body,
                                    "__radixMatch",
                                    DiscerneSwitchFacts {
                                        inf_subject: false,
                                        littera_ty,
                                    },
                                    tail,
                                    writer,
                                );
                            });
                        }
                    });
                }
                if result.is_ok() {
                    writer.writeln("}");
                }
            });
            if result.is_ok() {
                writer.writeln(" }");
            }
        }
    });
    result?;
    writer.writeln("}");
    Ok(())
}

/// A multi-subject `discerne` (`match a and b { case X and Y { } }`).
///
/// Each subject is evaluated once into a temporary. Each arm is an `if` over its
/// non-wildcard columns, tested left to right with `&&`; a full hit binds the
/// payloads and runs the body, a miss falls to the next arm's `else`. An arm
/// with no testing column is the default and closes the chain; a chain without
/// one panics, as the single-subject type-test chain does.
fn write_multi_subject_discerne_stmt(
    codegen: &GoCodegen<'_>,
    scrutinees: &[radix_hir::HirExpression],
    arms: &[radix_hir::HirMatchArm],
    tail: ArmTail,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let subjects: Vec<String> = scrutinees
        .iter()
        .map(|_| codegen.temp_name('s', codegen.next_site_key()))
        .collect();
    let type_args = scrutinees
        .iter()
        .map(|scrutinee| variant_case_type_args(codegen, scrutinee))
        .collect::<Result<Vec<_>, _>>()?;
    writer.writeln("{");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = write_multi_subject_chain(
            codegen, scrutinees, &subjects, &type_args, arms, tail, writer,
        );
    });
    result?;
    writer.write("}");
    writer.newline();
    Ok(())
}

fn write_multi_subject_chain(
    codegen: &GoCodegen<'_>,
    scrutinees: &[radix_hir::HirExpression],
    subjects: &[String],
    type_args: &[Option<String>],
    arms: &[radix_hir::HirMatchArm],
    tail: ArmTail,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for (name, scrutinee) in subjects.iter().zip(scrutinees) {
        writer.write(name);
        writer.write(" := ");
        generate_expr(codegen, scrutinee, writer)?;
        writer.newline();
        // A column whose every arm is a wildcard never reads its subject.
        writer.write("_ = ");
        writer.writeln(name);
    }
    let mut opened = false;
    let mut closed = false;
    for arm in arms {
        if arm.patterns.len() != subjects.len() {
            return Err(CodegenError {
                message: "multi-subject discerne arm pattern count differs from subject count"
                    .to_owned(),
                args: Vec::new(),
            });
        }
        let mut conditions = Vec::new();
        for (index, pattern) in arm.patterns.iter().enumerate() {
            let mut core = pattern;
            while let radix_hir::HirPattern::Alias(_, _, inner) = core {
                core = inner;
            }
            if matches!(core, radix_hir::HirPattern::Wildcard) {
                continue;
            }
            conditions.push(multi_subject_pattern_condition(
                codegen,
                pattern,
                &subjects[index],
                type_args[index].as_deref(),
            )?);
        }
        if opened {
            writer.write(" else ");
        }
        if conditions.is_empty() {
            writer.writeln("{");
            closed = true;
        } else {
            writer.write("if ");
            writer.write(&conditions.join(" && "));
            writer.writeln(" {");
        }
        opened = true;
        let mut result = Ok(());
        writer.indented(|writer| {
            result = write_multi_subject_arm(codegen, subjects, type_args, arm, tail, writer);
        });
        result?;
        writer.write("}");
        if closed {
            break;
        }
    }
    if !closed {
        if opened {
            writer.write(" else ");
        }
        writer.writeln("{");
        writer.indented(|writer| {
            writer.writeln(&crate::trap_form::fail(codegen, "non-exhaustive match"));
        });
        writer.write("}");
    }
    writer.newline();
    Ok(())
}

/// The runtime predicate for one multi-subject column pattern, through any
/// alias/or wrappers. A wildcard alternative is `true`.
fn multi_subject_pattern_condition(
    codegen: &GoCodegen<'_>,
    pattern: &radix_hir::HirPattern,
    subject: &str,
    type_args: Option<&str>,
) -> Result<String, CodegenError> {
    match pattern {
        radix_hir::HirPattern::Alias(_, _, inner) => {
            multi_subject_pattern_condition(codegen, inner, subject, type_args)
        }
        radix_hir::HirPattern::Wildcard => Ok("true".to_owned()),
        radix_hir::HirPattern::Variant(def_id, _) => {
            let mut variant_ty = codegen.resolve_def(*def_id).to_owned();
            if let Some(args) = type_args {
                variant_ty.push_str(args);
            }
            Ok(format!(
                "func(v any) bool {{ _, ok := v.({variant_ty}); return ok }}({subject})"
            ))
        }
        radix_hir::HirPattern::Family {
            resolved: Some(ty), ..
        } => {
            let go_ty = type_to_go(codegen, *ty)?;
            Ok(format!(
                "func(v any) bool {{ _, ok := v.({go_ty}); return ok }}({subject})"
            ))
        }
        radix_hir::HirPattern::Family { .. } => Err(CodegenError::not_yet(
            "family pattern without a resolved member type",
            Vec::new(),
        )),
        radix_hir::HirPattern::Or(alternatives) => {
            let mut parts = Vec::new();
            for alternative in alternatives {
                parts.push(multi_subject_pattern_condition(
                    codegen,
                    alternative,
                    subject,
                    type_args,
                )?);
            }
            if parts.is_empty() {
                return Err(CodegenError::not_yet(
                    "no alternatives in match arm",
                    Vec::new(),
                ));
            }
            Ok(format!("({})", parts.join(" || ")))
        }
        _ => Err(CodegenError {
            message: "multi-subject discerne arms must be variant, family or wildcard patterns in Go codegen"
                .to_owned(),
            args: Vec::new(),
        }),
    }
}

/// Bindings for one or-pattern column of a multi-subject arm. Only a uniform
/// family or (every non-wildcard alternative is the same resolved family) can
/// bind here: the arm runs when any alternative matched, so an assertion to
/// one alternative's type is sound only when all of them share it. Mixed
/// or-patterns with bindings stay fail-closed; binding-free ones bind nothing.
/// Returns the value an outer alias should capture.
fn write_multi_subject_or_bindings(
    codegen: &GoCodegen<'_>,
    subject: &str,
    pattern: &radix_hir::HirPattern,
    writer: &mut CodeWriter,
) -> Result<String, CodegenError> {
    let radix_hir::HirPattern::Or(alternatives) = pattern else {
        return Ok(subject.to_owned());
    };
    let mut family_ty: Option<radix_types::TypeId> = None;
    let mut family_binding: Option<radix_hir::DefId> = None;
    let mut uniform_family = true;
    let mut needs_binding = false;
    for alternative in alternatives {
        if pattern_needs_case_binding(alternative) {
            needs_binding = true;
        }
        match alternative {
            radix_hir::HirPattern::Wildcard => {}
            radix_hir::HirPattern::Family {
                resolved: Some(ty),
                binding,
                ..
            } => match family_ty {
                None => {
                    family_ty = Some(*ty);
                    family_binding = binding.map(|(def, _)| def);
                }
                Some(previous) if codegen.types.equals(previous, *ty) => {}
                Some(_) => uniform_family = false,
            },
            _ => uniform_family = false,
        }
    }
    if !needs_binding {
        return Ok(subject.to_owned());
    }
    let Some(ty) = family_ty.filter(|_| uniform_family) else {
        return Err(CodegenError::not_yet(
            "mixed alternatives cannot bind in one arm",
            Vec::new(),
        ));
    };
    let go_ty = type_to_go(codegen, ty)?;
    let case_name = codegen.temp_name('c', codegen.next_site_key());
    writer.write(&case_name);
    writer.writeln(&format!(" := any({subject}).({go_ty})"));
    writer.write("_ = ");
    writer.writeln(&case_name);
    if let Some(def) = family_binding {
        let name = pattern_binding_name(codegen, def);
        writer.write(name);
        writer.write(" := ");
        writer.writeln(&case_name);
        if !codegen.is_used(def) {
            write_blank_use(name, writer);
        }
    }
    Ok(case_name)
}

/// Bind one arm's payloads and aliases column by column, then write its body.
fn write_multi_subject_arm(
    codegen: &GoCodegen<'_>,
    subjects: &[String],
    type_args: &[Option<String>],
    arm: &radix_hir::HirMatchArm,
    tail: ArmTail,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for (index, pattern) in arm.patterns.iter().enumerate() {
        let mut aliases: Vec<radix_hir::DefId> = Vec::new();
        let mut core = pattern;
        while let radix_hir::HirPattern::Alias(def, _, inner) = core {
            aliases.push(*def);
            core = inner;
        }
        let subject = subjects[index].as_str();
        let mut value = subject.to_owned();
        match core {
            radix_hir::HirPattern::Variant(def_id, bindings)
                if !(bindings.is_empty() && aliases.is_empty()) =>
            {
                let mut variant_ty = codegen.resolve_def(*def_id).to_owned();
                if let Some(args) = &type_args[index] {
                    variant_ty.push_str(args);
                }
                let case_name = codegen.temp_name('c', codegen.next_site_key());
                writer.write(&case_name);
                writer.writeln(&format!(" := any({subject}).({variant_ty})"));
                writer.write("_ = ");
                writer.writeln(&case_name);
                write_variant_field_bindings(codegen, &case_name, *def_id, bindings, writer)?;
                value = case_name;
            }
            radix_hir::HirPattern::Family {
                resolved: Some(ty),
                binding,
                ..
            } => {
                if binding.is_some() || !aliases.is_empty() {
                    let go_ty = type_to_go(codegen, *ty)?;
                    let case_name = codegen.temp_name('c', codegen.next_site_key());
                    writer.write(&case_name);
                    writer.writeln(&format!(" := any({subject}).({go_ty})"));
                    writer.write("_ = ");
                    writer.writeln(&case_name);
                    value = case_name.clone();
                    if let Some((def, _)) = binding {
                        let name = pattern_binding_name(codegen, *def);
                        writer.write(name);
                        writer.write(" := ");
                        writer.writeln(&case_name);
                        if !codegen.is_used(*def) {
                            write_blank_use(name, writer);
                        }
                    }
                }
            }
            radix_hir::HirPattern::Family { .. } => {
                return Err(CodegenError::not_yet(
                    "family pattern without a resolved member type",
                    Vec::new(),
                ));
            }
            radix_hir::HirPattern::Or(_) => {
                value = write_multi_subject_or_bindings(codegen, subject, core, writer)?;
            }
            radix_hir::HirPattern::Binding(def, _) => {
                let name = pattern_binding_name(codegen, *def);
                writer.write(name);
                writer.write(" := ");
                writer.writeln(subject);
                if !codegen.is_used(*def) {
                    write_blank_use(name, writer);
                }
            }
            _ => {}
        }
        for def in &aliases {
            let name = pattern_binding_name(codegen, *def);
            writer.write(name);
            writer.write(" := ");
            writer.writeln(&value);
            if !codegen.is_used(*def) {
                write_blank_use(name, writer);
            }
        }
    }
    // WHY: one synthetic or-pattern lets the brace check see every column's
    // bindings, so a body local that shadows any of them keeps its own scope.
    let combined = radix_hir::HirPattern::Or(arm.patterns.clone());
    write_arm_body(codegen, &combined, &arm.body, tail, writer)
}

fn write_type_test_discerne_stmt(
    codegen: &GoCodegen<'_>,
    scrutinee: &radix_hir::HirExpression,
    arms: &[radix_hir::HirMatchArm],
    tail: ArmTail,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Each or-alternative becomes its own branch of the chain with the same
    // body, so a family or type-test inside an or (or under an alias) is a
    // plain branch here.
    let mut expanded: Vec<(radix_hir::HirPattern, &radix_hir::HirExpression)> = Vec::new();
    for arm in arms {
        if arm.patterns.len() != 1 {
            return Err(CodegenError::not_yet(
                "multi-pattern match arms are not yet supported for Go codegen".to_owned(),
                Vec::new(),
            ));
        }
        for alternative in expand_alias_or_alternatives(&arm.patterns[0]) {
            expanded.push((alternative, &arm.body));
        }
    }
    if expanded.is_empty() {
        return Err(CodegenError {
            message: "empty type-test discerne arm".to_owned(),
            args: Vec::new(),
        });
    }
    writer.write("{ __radixMatch := ");
    generate_expr(codegen, scrutinee, writer)?;
    writer.writeln("; _ = __radixMatch");
    let mut result = Ok(());
    writer.indented(|writer| {
        let mut closed_by_catch_all = false;
        for (index, (pattern, body)) in expanded.iter().enumerate() {
            if result.is_err() {
                return;
            }
            if index > 0 {
                writer.write("else ");
            }
            // Peel alias wrappers: each alias binds the whole scrutinee value
            // before the core pattern binds its narrowed view.
            let mut aliases: Vec<radix_hir::DefId> = Vec::new();
            let mut core = pattern;
            while let radix_hir::HirPattern::Alias(def_id, _, inner) = core {
                aliases.push(*def_id);
                core = inner;
            }
            match core {
                radix_hir::HirPattern::TypeTest { ty, binding, .. }
                | radix_hir::HirPattern::Family {
                    resolved: Some(ty),
                    binding,
                    ..
                } => {
                    if matches!(core, radix_hir::HirPattern::TypeTest { .. })
                        && matches!(
                            normalize_receiver_type(codegen.types.get(*ty), codegen.types),
                            Type::Record(_) | Type::Tensor(_, _)
                        )
                    {
                        result = Err(CodegenError {
                            message: "Go type-test pattern has no runtime predicate".to_owned(),
                            args: Vec::new(),
                        });
                        return;
                    }
                    writer.write("if ");
                    let static_match = scrutinee
                        .ty
                        .is_some_and(|subject| codegen.types.equals(subject, *ty));
                    if static_match {
                        writer.write("true");
                    } else {
                        result = write_type_test_value(codegen, *ty, "__radixMatch", writer);
                    }
                    if result.is_err() {
                        return;
                    }
                    writer.writeln(" {");
                    writer.indented(|writer| {
                        for alias_def in &aliases {
                            let alias_name = pattern_binding_name(codegen, *alias_def);
                            writer.write(alias_name);
                            writer.write(" := __radixMatch");
                            writer.newline();
                            if !codegen.is_used(*alias_def) {
                                write_blank_use(alias_name, writer);
                            }
                        }
                        if let Some((def_id, _)) = binding {
                            writer.write(pattern_binding_name(codegen, *def_id));
                            writer.write(" := __radixMatch");
                            if !static_match {
                                match type_to_go(codegen, *ty) {
                                    Ok(go_ty) => {
                                        writer.write(".(");
                                        writer.write(&go_ty);
                                        writer.write(")");
                                    }
                                    Err(err) => {
                                        result = Err(err);
                                        return;
                                    }
                                }
                            }
                            writer.newline();
                            if !codegen.is_used(*def_id) {
                                write_blank_use(pattern_binding_name(codegen, *def_id), writer);
                            }
                        }
                        result = write_arm_body(codegen, pattern, body, tail, writer);
                    });
                    writer.write("}");
                }
                radix_hir::HirPattern::Family { .. } => {
                    result = Err(CodegenError::not_yet(
                        "family pattern without a resolved member type",
                        Vec::new(),
                    ));
                }
                radix_hir::HirPattern::Wildcard | radix_hir::HirPattern::Binding(_, _) => {
                    writer.writeln("{");
                    writer.indented(|writer| {
                        for alias_def in &aliases {
                            let alias_name = pattern_binding_name(codegen, *alias_def);
                            writer.write(alias_name);
                            writer.writeln(" := __radixMatch");
                            if !codegen.is_used(*alias_def) {
                                write_blank_use(alias_name, writer);
                            }
                        }
                        if let radix_hir::HirPattern::Binding(def_id, _) = core {
                            writer.write(pattern_binding_name(codegen, *def_id));
                            writer.writeln(" := __radixMatch");
                        }
                        result = write_arm_body(codegen, pattern, body, tail, writer);
                    });
                    writer.write("}");
                    closed_by_catch_all = true;
                    break;
                }
                _ => {
                    result = Err(CodegenError {
                        message: "type-test discerne arms cannot mix other pattern kinds"
                            .to_owned(),
                        args: Vec::new(),
                    });
                }
            }
            if result.is_ok() && index + 1 < expanded.len() {
                // Go ends a statement at `}` before a newline, so the
                // `else` must share the closing brace's line.
                writer.write(" ");
            }
        }
        if result.is_ok() {
            if !closed_by_catch_all {
                // An `if`/`else if` chain with no final `else` can fall out of a
                // value-returning function; the checker already calls it
                // non-exhaustive, like the variant `discerne` default arm.
                writer.writeln(" else {");
                writer.indented(|writer| {
                    writer.writeln(&crate::trap_form::fail(codegen, "non-exhaustive match"));
                });
                writer.write("}");
            }
            writer.newline();
        }
    });
    result?;
    writer.write("}");
    writer.newline();
    Ok(())
}

fn write_type_test_value(
    codegen: &GoCodegen<'_>,
    ty: radix_types::TypeId,
    value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Primitive(Primitive::None) => {
            writer.write(value);
            writer.write(" == nil");
        }
        Type::Primitive(Primitive::Bool) => {
            writer.write("func(v any) bool { _, ok := v.(bool); return ok }(");
            writer.write(value);
            writer.write(")");
        }
        Type::Primitive(Primitive::Int) => {
            writer.write("func(v any) bool { _, ok := v.(int); return ok }(");
            writer.write(value);
            writer.write(")");
        }
        Type::Primitive(Primitive::Float) => {
            writer.write("func(v any) bool { _, ok := v.(float64); return ok }(");
            writer.write(value);
            writer.write(")");
        }
        Type::Primitive(Primitive::String) => {
            writer.write("func(v any) bool { _, ok := v.(string); return ok }(");
            writer.write(value);
            writer.write(")");
        }
        Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Record(_)
        | Type::Tensor(_, _) => {
            let go_ty = type_to_go(codegen, ty)?;
            writer.write("func(v any) bool { _, ok := v.(");
            writer.write(&go_ty);
            writer.write("); return ok }(");
            writer.write(value);
            writer.write(")");
        }
        _ => {
            return Err(CodegenError {
                message: "Go type-test pattern has no runtime predicate".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

fn write_discerne_literal(
    codegen: &GoCodegen<'_>,
    literal: &radix_hir::HirLiteral,
    littera_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let (Some(ty), radix_hir::HirLiteral::Ascii(_)) = (littera_ty, literal) {
        let expr = HirExpression {
            id: radix_hir::HirId(0),
            kind: HirExpressionKind::Literal(literal.clone()),
            ty: Some(ty),
            span: radix_lexer::Span::new(0, 0),
        };
        if let Some(rune) = crate::expr::littera_literal_rune(codegen, &expr) {
            writer.write(&rune);
            return Ok(());
        }
    }
    crate::expr::literal::generate_literal(codegen, literal, writer)
}

#[derive(Clone, Copy)]
struct DiscerneSwitchFacts {
    inf_subject: bool,
    littera_ty: Option<TypeId>,
}

fn write_non_variant_discerne_arm(
    codegen: &GoCodegen<'_>,
    pattern: &radix_hir::HirPattern,
    body: &radix_hir::HirExpression,
    scrutinee_name: &str,
    facts: DiscerneSwitchFacts,
    tail: ArmTail,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let DiscerneSwitchFacts {
        inf_subject,
        littera_ty,
    } = facts;
    match pattern {
        radix_hir::HirPattern::Literal(lit) | radix_hir::HirPattern::NegatedLiteral(lit) => {
            writer.write("case ");
            let negated = matches!(pattern, radix_hir::HirPattern::NegatedLiteral(_));
            if inf_subject {
                // The decimal digits of an integer literal, as the key string.
                let digits = match lit {
                    radix_hir::HirLiteral::Int(value)
                    | radix_hir::HirLiteral::IntText { value, .. } => value.to_string(),
                    radix_hir::HirLiteral::BigInt(text) => text.to_string(),
                    _ => String::new(),
                };
                let sign = if negated { "-" } else { "" };
                writer.write(&format!(
                    "{sign_digits:?}",
                    sign_digits = format!("{sign}{digits}")
                ));
            } else {
                if negated {
                    writer.write("-");
                }
                write_discerne_literal(codegen, lit, littera_ty, writer)?;
            }
            writer.writeln(":");
            let mut result = Ok(());
            writer.indented(|writer| {
                result = write_arm_body(codegen, pattern, body, tail, writer);
            });
            result
        }
        radix_hir::HirPattern::Or(alternatives) => {
            if alternatives.is_empty() {
                return Err(CodegenError::not_yet(
                    "empty Go or-pattern cannot be emitted".to_owned(),
                    Vec::new(),
                ));
            }
            writer.write("case ");
            for (index, alternative) in alternatives.iter().enumerate() {
                if index > 0 {
                    writer.write(", ");
                }
                let (literal, negated) = match alternative {
                    radix_hir::HirPattern::Literal(literal) => (literal, false),
                    radix_hir::HirPattern::NegatedLiteral(literal) => (literal, true),
                    _ => {
                        return Err(CodegenError {
                            message: "Go value or-patterns require literal alternatives".to_owned(),
                            args: Vec::new(),
                        });
                    }
                };
                if inf_subject {
                    let digits = match literal {
                        radix_hir::HirLiteral::Int(value)
                        | radix_hir::HirLiteral::IntText { value, .. } => value.to_string(),
                        radix_hir::HirLiteral::BigInt(text) => text.to_string(),
                        _ => String::new(),
                    };
                    let sign = if negated { "-" } else { "" };
                    writer.write(&format!("{sign}{digits:?}"));
                } else {
                    if negated {
                        writer.write("-");
                    }
                    write_discerne_literal(codegen, literal, littera_ty, writer)?;
                }
            }
            writer.writeln(":");
            let mut result = Ok(());
            writer.indented(|writer| {
                result = write_arm_body(codegen, pattern, body, tail, writer);
            });
            result
        }
        radix_hir::HirPattern::Wildcard => {
            writer.writeln("default:");
            let mut result = Ok(());
            writer.indented(|writer| {
                result = write_arm_body(codegen, pattern, body, tail, writer);
            });
            result
        }
        radix_hir::HirPattern::Binding(def_id, _) => {
            writer.writeln("default:");
            let mut result = Ok(());
            writer.indented(|writer| {
                writer.write(pattern_binding_name(codegen, *def_id));
                writer.write(" := ");
                writer.writeln(scrutinee_name);
                result = write_arm_body(codegen, pattern, body, tail, writer);
            });
            result
        }
        radix_hir::HirPattern::Alias(def_id, _, inner) => {
            if pattern_has_or_alternative(pattern) {
                // Each synthetic arm gets its own Go case scope, so the shared
                // alias names can be declared once per alternative without
                // changing which matched value they capture.
                let alternatives = expand_alias_or_alternatives(pattern);
                if alternatives.is_empty() {
                    return Err(CodegenError::not_yet(
                        "empty Go or-pattern cannot be emitted".to_owned(),
                        Vec::new(),
                    ));
                }
                for alternative in alternatives {
                    write_non_variant_discerne_arm(
                        codegen,
                        &alternative,
                        body,
                        scrutinee_name,
                        DiscerneSwitchFacts {
                            inf_subject,
                            littera_ty,
                        },
                        tail,
                        writer,
                    )?;
                    if pattern_is_catch_all(&alternative) {
                        break;
                    }
                }
                return Ok(());
            }
            write_non_variant_discerne_header(codegen, inner, littera_ty, writer)?;
            let mut result = Ok(());
            writer.indented(|writer| {
                let alias_name = pattern_binding_name(codegen, *def_id);
                writer.write(alias_name);
                writer.write(" := ");
                writer.writeln(scrutinee_name);
                if !codegen.is_used(*def_id) {
                    write_blank_use(alias_name, writer);
                }
                if let radix_hir::HirPattern::Binding(inner_def, _) = inner.as_ref() {
                    let inner_name = pattern_binding_name(codegen, *inner_def);
                    writer.write(inner_name);
                    writer.write(" := ");
                    writer.writeln(scrutinee_name);
                    if !codegen.is_used(*inner_def) {
                        write_blank_use(inner_name, writer);
                    }
                }
                result = write_arm_body(codegen, pattern, body, tail, writer);
            });
            result
        }
        radix_hir::HirPattern::Variant(_, _) => Err(CodegenError {
            message: "variant discerne pattern reached non-variant Go codegen path".to_owned(),
            args: Vec::new(),
        }),
        radix_hir::HirPattern::TypeTest { .. } | radix_hir::HirPattern::Family { .. } => {
            Err(CodegenError {
                message: "type-test pattern requires Go guard emission".to_owned(),
                args: Vec::new(),
            })
        }
    }
}

fn write_non_variant_discerne_header(
    codegen: &GoCodegen<'_>,
    pattern: &radix_hir::HirPattern,
    littera_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match pattern {
        radix_hir::HirPattern::Literal(lit) | radix_hir::HirPattern::NegatedLiteral(lit) => {
            writer.write("case ");
            if matches!(pattern, radix_hir::HirPattern::NegatedLiteral(_)) {
                writer.write("-");
            }
            write_discerne_literal(codegen, lit, littera_ty, writer)?;
            writer.writeln(":");
            Ok(())
        }
        radix_hir::HirPattern::Wildcard | radix_hir::HirPattern::Binding(_, _) => {
            writer.writeln("default:");
            Ok(())
        }
        radix_hir::HirPattern::Alias(_, _, inner) => {
            write_non_variant_discerne_header(codegen, inner, littera_ty, writer)
        }
        radix_hir::HirPattern::Or(_) => Err(CodegenError::not_yet(
            "or-patterns are not supported in Go discerne emission".to_owned(),
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "go_or_pattern_discerne_unsupported",
            )],
        )),
        radix_hir::HirPattern::Variant(_, _) => Err(CodegenError {
            message: "variant discerne pattern reached non-variant Go codegen path".to_owned(),
            args: Vec::new(),
        }),
        radix_hir::HirPattern::TypeTest { .. } | radix_hir::HirPattern::Family { .. } => {
            Err(CodegenError {
                message: "type-test pattern requires Go guard emission".to_owned(),
                args: Vec::new(),
            })
        }
    }
}

fn write_variant_discerne_stmt(
    codegen: &GoCodegen<'_>,
    scrutinee: &radix_hir::HirExpression,
    arms: &[radix_hir::HirMatchArm],
    tail: ArmTail,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let case_type_args = variant_case_type_args(codegen, scrutinee)?;
    let needs_case_binding = arms
        .iter()
        .flat_map(|arm| arm.patterns.iter())
        .any(pattern_needs_case_binding);
    // WHY: a type switch needs an interface operand. An enum-typed scrutinee
    // is already the generated marker interface, so `any(...)` wraps it only
    // when the static type is not that interface.
    let is_interface = scrutinee_is_enum_interface(codegen, scrutinee);
    // The case variable is a per-switch temporary; only a payload binding reads it.
    let case_name = if needs_case_binding {
        codegen.temp_name('c', codegen.next_site_key())
    } else {
        String::new()
    };
    writer.write("switch ");
    if needs_case_binding {
        writer.write(&case_name);
        writer.write(" := ");
    }
    if !is_interface {
        writer.write("any(");
    }
    generate_expr(codegen, scrutinee, writer)?;
    if !is_interface {
        writer.write(")");
    }
    writer.writeln(".(type) {");
    let mut result = Ok(());
    writer.indented(|writer| {
        for arm in arms {
            if result.is_err() {
                return;
            }
            if arm.patterns.len() != 1 {
                result = Err(CodegenError::not_yet(
                    "multi-pattern discerne arms are not yet supported for Go codegen".to_owned(),
                    Vec::new(),
                ));
                return;
            }
            result = write_variant_discerne_arm(
                codegen,
                &case_name,
                &arm.patterns[0],
                &arm.body,
                case_type_args.as_deref(),
                tail,
                writer,
            );
        }
        // WHY: a wildcard or binding arm already wrote the switch's `default:`,
        // and Go rejects a second one.
        let has_catch_all = arms
            .iter()
            .flat_map(|arm| arm.patterns.iter())
            .any(pattern_is_catch_all);
        if result.is_ok() && !has_catch_all {
            writer.writeln("default:");
            writer.indented(|writer| {
                writer.writeln(&crate::trap_form::fail(codegen, "non-exhaustive match"));
            });
        }
    });
    result?;
    writer.write("}");
    writer.newline();
    Ok(())
}

fn write_variant_discerne_arm(
    codegen: &GoCodegen<'_>,
    case_name: &str,
    pattern: &radix_hir::HirPattern,
    body: &radix_hir::HirExpression,
    case_type_args: Option<&str>,
    tail: ArmTail,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match pattern {
        radix_hir::HirPattern::Wildcard | radix_hir::HirPattern::Binding(_, _) => {
            writer.writeln("default:");
            let mut result = Ok(());
            writer.indented(|writer| {
                result = write_arm_body(codegen, pattern, body, tail, writer);
            });
            result
        }
        radix_hir::HirPattern::Alias(alias_def, _, inner) => match inner.as_ref() {
            radix_hir::HirPattern::Variant(def_id, bindings) => {
                write_variant_case_header(codegen, *def_id, case_type_args, writer);
                let mut result = Ok(());
                writer.indented(|writer| {
                    let alias_name = pattern_binding_name(codegen, *alias_def);
                    writer.write(alias_name);
                    writer.write(" := ");
                    writer.writeln(case_name);
                    if !codegen.is_used(*alias_def) {
                        write_blank_use(alias_name, writer);
                    }
                    if result.is_err() {
                        return;
                    }
                    result =
                        write_variant_field_bindings(codegen, case_name, *def_id, bindings, writer);
                    if result.is_err() {
                        return;
                    }
                    result = write_arm_body(codegen, pattern, body, tail, writer);
                });
                result
            }
            radix_hir::HirPattern::Family {
                resolved: Some(ty),
                binding,
                ..
            } => {
                let go_ty = type_to_go(codegen, *ty)?;
                writer.write("case ");
                writer.write(&go_ty);
                writer.writeln(":");
                let mut result = Ok(());
                writer.indented(|writer| {
                    let alias_name = pattern_binding_name(codegen, *alias_def);
                    writer.write(alias_name);
                    writer.write(" := ");
                    writer.writeln(case_name);
                    if !codegen.is_used(*alias_def) {
                        write_blank_use(alias_name, writer);
                    }
                    if let Some((def_id, _)) = binding {
                        let name = pattern_binding_name(codegen, *def_id);
                        writer.write(&name);
                        writer.write(" := ");
                        writer.writeln(case_name);
                        if !codegen.is_used(*def_id) {
                            write_blank_use(&name, writer);
                        }
                    }
                    result = write_arm_body(codegen, pattern, body, tail, writer);
                });
                result
            }
            radix_hir::HirPattern::Or(_) => {
                let mut result = Ok(());
                for alternative in expand_alias_or_alternatives(pattern) {
                    if result.is_err() {
                        break;
                    }
                    result = write_variant_discerne_arm(
                        codegen,
                        case_name,
                        &alternative,
                        body,
                        case_type_args,
                        tail,
                        writer,
                    );
                }
                result
            }
            radix_hir::HirPattern::Wildcard | radix_hir::HirPattern::Binding(_, _) => {
                writer.writeln("default:");
                let mut result = Ok(());
                writer.indented(|writer| {
                    let alias_name = pattern_binding_name(codegen, *alias_def);
                    writer.write(alias_name);
                    writer.write(" := ");
                    writer.writeln(case_name);
                    if !codegen.is_used(*alias_def) {
                        write_blank_use(alias_name, writer);
                    }
                    if let radix_hir::HirPattern::Binding(def_id, _) = inner.as_ref() {
                        let name = pattern_binding_name(codegen, *def_id);
                        writer.write(&name);
                        writer.write(" := ");
                        writer.writeln(case_name);
                        if !codegen.is_used(*def_id) {
                            write_blank_use(&name, writer);
                        }
                    }
                    result = write_arm_body(codegen, pattern, body, tail, writer);
                });
                result
            }
            _ => Err(CodegenError {
                message: "alias discerne patterns must wrap a variant in Go codegen".to_owned(),
                args: Vec::new(),
            }),
        },
        radix_hir::HirPattern::Variant(def_id, bindings) => {
            write_variant_case_header(codegen, *def_id, case_type_args, writer);
            let mut result = Ok(());
            writer.indented(|writer| {
                if !case_name.is_empty() && !pattern_needs_case_binding(pattern) {
                    write_blank_use(case_name, writer);
                }
                result =
                    write_variant_field_bindings(codegen, case_name, *def_id, bindings, writer);
                if result.is_err() {
                    return;
                }
                result = write_arm_body(codegen, pattern, body, tail, writer);
            });
            result
        }
        radix_hir::HirPattern::Or(alternatives) => {
            let mut result = Ok(());
            for alternative in alternatives {
                if result.is_err() {
                    break;
                }
                result = write_variant_discerne_arm(
                    codegen,
                    case_name,
                    alternative,
                    body,
                    case_type_args,
                    tail,
                    writer,
                );
            }
            result
        }
        radix_hir::HirPattern::Literal(_) | radix_hir::HirPattern::NegatedLiteral(_) => {
            Err(CodegenError {
                message:
                    "literal discerne patterns cannot be mixed with variant patterns in Go codegen"
                        .to_owned(),
                args: Vec::new(),
            })
        }
        // A record family arm is one more concrete `case` of the same type
        // switch: the caller-level guard already checked every union member
        // is distinguishable from the family's Go carrier in Go, so the case
        // variable carries the record's Go type inside the arm.
        radix_hir::HirPattern::Family {
            resolved: Some(ty),
            binding,
            ..
        } => {
            let go_ty = type_to_go(codegen, *ty)?;
            writer.write("case ");
            writer.write(&go_ty);
            writer.writeln(":");
            let mut result = Ok(());
            writer.indented(|writer| {
                if let Some((def_id, _)) = binding {
                    let name = pattern_binding_name(codegen, *def_id);
                    writer.write(&name);
                    writer.write(" := ");
                    writer.writeln(case_name);
                    if !codegen.is_used(*def_id) {
                        write_blank_use(&name, writer);
                    }
                } else if !case_name.is_empty() {
                    write_blank_use(case_name, writer);
                }
                result = write_arm_body(codegen, pattern, body, tail, writer);
            });
            result
        }
        radix_hir::HirPattern::TypeTest { .. } | radix_hir::HirPattern::Family { .. } => {
            Err(CodegenError {
                message: "type-test patterns cannot be mixed with variant patterns in Go codegen"
                    .to_owned(),
                args: Vec::new(),
            })
        }
    }
}

fn write_variant_case_header(
    codegen: &GoCodegen<'_>,
    def_id: radix_hir::DefId,
    case_type_args: Option<&str>,
    writer: &mut CodeWriter,
) {
    writer.write("case ");
    writer.write(codegen.resolve_def(def_id));
    if let Some(case_type_args) = case_type_args {
        writer.write(case_type_args);
    }
    writer.writeln(":");
}

/// Whether the scrutinee is an enum interface value by construction in Go.
///
/// WHY: a Faber enum is the generated marker interface, so a type switch can
/// take it directly, but only where the Go operand really has that type: a
/// parameter, a struct field, or a call result declared with the enum type.
/// A local initialised from a variant literal is declared `x := variant{}`
/// with the concrete variant struct, and a variant constructor call emits the
/// struct literal, so those keep the `any(...)` wrapper.
fn scrutinee_is_enum_interface(
    codegen: &GoCodegen<'_>,
    scrutinee: &radix_hir::HirExpression,
) -> bool {
    let Some(ty) = scrutinee.ty else {
        return false;
    };
    let is_enum = match normalize_receiver_type(codegen.types.get(ty), codegen.types) {
        Type::Enum(_) => true,
        Type::Applied(base, _) => matches!(
            normalize_receiver_type(codegen.types.get(*base), codegen.types),
            Type::Enum(_)
        ),
        _ => false,
    };
    if !is_enum {
        return false;
    }
    match &scrutinee.kind {
        HirExpressionKind::Path(def_id) => {
            !codegen.is_variant_def(*def_id)
                && !codegen.binding_stores_option(*def_id)
                && codegen
                    .function_params
                    .values()
                    .any(|params| params.iter().any(|param| param.def_id == *def_id))
        }
        HirExpressionKind::Field(..) | HirExpressionKind::MethodCall(..) => true,
        HirExpressionKind::Call(callee, ..) => !matches!(
            &callee.kind,
            HirExpressionKind::Path(def_id) if codegen.is_variant_def(*def_id)
        ),
        _ => false,
    }
}

fn variant_case_type_args(
    codegen: &GoCodegen<'_>,
    scrutinee: &radix_hir::HirExpression,
) -> Result<Option<String>, CodegenError> {
    let Some(scrutinee_ty) = scrutinee.ty else {
        return Ok(None);
    };
    let Type::Applied(_, args) =
        normalize_receiver_type(codegen.types.get(scrutinee_ty), codegen.types)
    else {
        return Ok(None);
    };
    if args.is_empty() {
        return Ok(None);
    }

    let mut rendered = String::from("[");
    for (idx, arg) in args.iter().enumerate() {
        if idx > 0 {
            rendered.push_str(", ");
        }
        let radix_types::AppliedArg::Type(id) = arg else {
            return Err(CodegenError::not_yet(
                "size generic arguments are unsupported on this target".to_owned(),
                Vec::new(),
            ));
        };
        rendered.push_str(&type_to_go(codegen, *id)?);
    }
    rendered.push(']');
    Ok(Some(rendered))
}

fn write_variant_field_bindings(
    codegen: &GoCodegen<'_>,
    case_name: &str,
    def_id: radix_hir::DefId,
    bindings: &[radix_hir::HirPattern],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(fields) = codegen.variant_fields(def_id) else {
        return Err(CodegenError {
            message: format!(
                "missing variant field metadata for {}",
                codegen.resolve_def(def_id)
            ),
            args: Vec::new(),
        });
    };
    if bindings.len() > fields.len() {
        return Err(CodegenError {
            message: format!(
                "variant pattern for {} binds {} fields but variant has only {}",
                codegen.resolve_def(def_id),
                bindings.len(),
                fields.len()
            ),
            args: Vec::new(),
        });
    }

    for (pattern, field) in bindings.iter().zip(fields.iter()) {
        write_variant_binding_pattern(codegen, case_name, pattern, *field, writer)?;
    }
    Ok(())
}

fn write_variant_field_binding(
    codegen: &GoCodegen<'_>,
    case_name: &str,
    name: &str,
    field: radix_lexer::Symbol,
    writer: &mut CodeWriter,
) {
    writer.write(name);
    writer.write(" := ");
    writer.write(case_name);
    writer.write(".");
    writer.writeln(&capitalize(codegen.resolve_symbol(field)));
}

/// Go rejects a declared-and-unused local, so an unused payload binder is
/// consumed once.
fn write_blank_use(name: &str, writer: &mut CodeWriter) {
    writer.write("_ = ");
    writer.writeln(name);
}

fn write_variant_binding_pattern(
    codegen: &GoCodegen<'_>,
    case_name: &str,
    pattern: &radix_hir::HirPattern,
    field: radix_lexer::Symbol,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match pattern {
        radix_hir::HirPattern::Wildcard => Ok(()),
        radix_hir::HirPattern::Binding(def_id, _) => {
            let name = pattern_binding_name(codegen, *def_id);
            write_variant_field_binding(codegen, case_name, name, field, writer);
            if !codegen.is_used(*def_id) {
                write_blank_use(name, writer);
            }
            Ok(())
        }
        radix_hir::HirPattern::Alias(alias_def, _, inner) => match inner.as_ref() {
            radix_hir::HirPattern::Binding(_, _) => {
                let name = pattern_binding_name(codegen, *alias_def);
                write_variant_field_binding(codegen, case_name, name, field, writer);
                if !codegen.is_used(*alias_def) {
                    write_blank_use(name, writer);
                }
                write_variant_binding_pattern(codegen, case_name, inner, field, writer)
            }
            _ => write_variant_binding_pattern(codegen, case_name, inner, field, writer),
        },
        other => Err(CodegenError::not_yet(
            format!("unsupported nested variant binding pattern in Go codegen: {other:?}"),
            Vec::new(),
        )),
    }
}

/// Whether a pattern is, or an alias/or wraps, a type-test or family core.
fn pattern_is_type_test_or_family(pattern: &radix_hir::HirPattern) -> bool {
    match pattern {
        radix_hir::HirPattern::TypeTest { .. } | radix_hir::HirPattern::Family { .. } => true,
        radix_hir::HirPattern::Alias(_, _, inner) => pattern_is_type_test_or_family(inner),
        radix_hir::HirPattern::Or(patterns) => patterns.iter().any(pattern_is_type_test_or_family),
        radix_hir::HirPattern::Wildcard
        | radix_hir::HirPattern::Binding(_, _)
        | radix_hir::HirPattern::Variant(_, _)
        | radix_hir::HirPattern::Literal(_)
        | radix_hir::HirPattern::NegatedLiteral(_) => false,
    }
}

/// Collect the resolved type of every family pattern an alias/or wraps.
/// A family inside a variant payload pattern belongs to the payload field,
/// not to this subject column, so it stays fail-closed here.
fn collect_family_targets(
    pattern: &radix_hir::HirPattern,
    out: &mut Vec<radix_types::TypeId>,
) -> Result<(), CodegenError> {
    match pattern {
        radix_hir::HirPattern::Family {
            resolved: Some(ty), ..
        } => {
            out.push(*ty);
            Ok(())
        }
        radix_hir::HirPattern::Family { .. } => Err(CodegenError::not_yet(
            "family pattern without a resolved member type",
            Vec::new(),
        )),
        radix_hir::HirPattern::Alias(_, _, inner) => collect_family_targets(inner, out),
        radix_hir::HirPattern::Or(patterns) => {
            for pattern in patterns {
                collect_family_targets(pattern, out)?;
            }
            Ok(())
        }
        radix_hir::HirPattern::Variant(_, bindings)
            if bindings.iter().any(pattern_contains_family) =>
        {
            Err(CodegenError::not_yet(
                "family pattern nested in a variant payload pattern",
                Vec::new(),
            ))
        }
        radix_hir::HirPattern::Wildcard
        | radix_hir::HirPattern::Binding(_, _)
        | radix_hir::HirPattern::Variant(_, _)
        | radix_hir::HirPattern::TypeTest { .. }
        | radix_hir::HirPattern::Literal(_)
        | radix_hir::HirPattern::NegatedLiteral(_) => Ok(()),
    }
}

/// Check one resolved family type against its subject column's type: on a
/// union every member must be open-free and distinguishable from the family's
/// Go carrier; off a union the family must be the subject type itself.
fn validate_family_target(
    codegen: &GoCodegen<'_>,
    subject_ty: radix_types::TypeId,
    ty: radix_types::TypeId,
) -> Result<(), CodegenError> {
    match normalize_receiver_type(codegen.types.get(subject_ty), codegen.types) {
        Type::Union(members) => {
            let target = type_to_go(codegen, ty)?;
            for member in members {
                if matches!(
                    normalize_receiver_type(codegen.types.get(*member), codegen.types),
                    Type::Interface(_) | Type::Primitive(Primitive::Value | Primitive::Unknown)
                ) {
                    return Err(CodegenError::not_yet(
                        "family pattern with open Go union member",
                        Vec::new(),
                    ));
                }
                if !codegen.types.equals(*member, ty) && type_to_go(codegen, *member)? == target {
                    return Err(CodegenError::not_yet(
                        "family pattern with indistinguishable Go union members",
                        Vec::new(),
                    ));
                }
            }
            Ok(())
        }
        _ if codegen.types.equals(subject_ty, ty) => Ok(()),
        _ => Err(CodegenError::not_yet(
            "family pattern on unsupported Go carrier",
            Vec::new(),
        )),
    }
}

fn pattern_contains_family(pattern: &radix_hir::HirPattern) -> bool {
    match pattern {
        radix_hir::HirPattern::Family { .. } => true,
        radix_hir::HirPattern::Alias(_, _, inner) => pattern_contains_family(inner),
        radix_hir::HirPattern::Or(patterns) | radix_hir::HirPattern::Variant(_, patterns) => {
            patterns.iter().any(pattern_contains_family)
        }
        radix_hir::HirPattern::Wildcard
        | radix_hir::HirPattern::Binding(_, _)
        | radix_hir::HirPattern::TypeTest { .. }
        | radix_hir::HirPattern::Literal(_)
        | radix_hir::HirPattern::NegatedLiteral(_) => false,
    }
}

fn pattern_has_or_alternative(pattern: &radix_hir::HirPattern) -> bool {
    match pattern {
        radix_hir::HirPattern::Or(_) => true,
        radix_hir::HirPattern::Alias(_, _, inner) => pattern_has_or_alternative(inner),
        radix_hir::HirPattern::Wildcard
        | radix_hir::HirPattern::Binding(_, _)
        | radix_hir::HirPattern::Literal(_)
        | radix_hir::HirPattern::NegatedLiteral(_)
        | radix_hir::HirPattern::Variant(_, _)
        | radix_hir::HirPattern::TypeTest { .. }
        | radix_hir::HirPattern::Family { .. } => false,
    }
}

/// Distribute nested aliases over an or-pattern so each alternative becomes
/// an independent arm with the same bindings and body.
fn expand_alias_or_alternatives(pattern: &radix_hir::HirPattern) -> Vec<radix_hir::HirPattern> {
    match pattern {
        radix_hir::HirPattern::Or(alternatives) => alternatives
            .iter()
            .flat_map(expand_alias_or_alternatives)
            .collect(),
        radix_hir::HirPattern::Alias(def_id, name, inner) => expand_alias_or_alternatives(inner)
            .into_iter()
            .map(|alternative| radix_hir::HirPattern::Alias(*def_id, *name, Box::new(alternative)))
            .collect(),
        other => vec![other.clone()],
    }
}

fn matches_variant_pattern(pattern: &radix_hir::HirPattern) -> bool {
    match pattern {
        radix_hir::HirPattern::Variant(_, _) => true,
        radix_hir::HirPattern::Alias(_, _, inner) => matches_variant_pattern(inner),
        radix_hir::HirPattern::Or(patterns) => patterns.iter().any(matches_variant_pattern),
        radix_hir::HirPattern::Wildcard
        | radix_hir::HirPattern::Binding(_, _)
        | radix_hir::HirPattern::Literal(_)
        | radix_hir::HirPattern::NegatedLiteral(_)
        | radix_hir::HirPattern::TypeTest { .. }
        | radix_hir::HirPattern::Family { .. } => false,
    }
}

#[allow(clippy::match_same_arms)]
fn pattern_needs_case_binding(pattern: &radix_hir::HirPattern) -> bool {
    match pattern {
        radix_hir::HirPattern::Binding(_, _) => true,
        radix_hir::HirPattern::Alias(_, _, _) => true,
        radix_hir::HirPattern::Variant(_, bindings) => {
            bindings.iter().any(pattern_needs_case_binding)
        }
        radix_hir::HirPattern::TypeTest { binding, .. } => binding.is_some(),
        radix_hir::HirPattern::Family { binding, .. } => binding.is_some(),
        radix_hir::HirPattern::Or(alternatives) => {
            alternatives.iter().any(pattern_needs_case_binding)
        }
        radix_hir::HirPattern::Wildcard
        | radix_hir::HirPattern::Literal(_)
        | radix_hir::HirPattern::NegatedLiteral(_) => false,
    }
}

/// Whether a dispatch has a catch-all arm and every arm leaves its block, so
/// Go sees the statement as terminating and wants nothing after it.
fn dispatch_always_leaves(expr: &radix_hir::HirExpression) -> bool {
    let HirExpressionKind::Match { arms, .. } = &expr.kind else {
        return false;
    };
    arms.iter()
        .flat_map(|arm| arm.patterns.iter())
        .any(pattern_is_catch_all)
        && arms.iter().all(|arm| match &arm.body.kind {
            HirExpressionKind::Block(block) => {
                radix_codegen_shared::terminates::block_always_terminates(block)
            }
            _ => false,
        })
}

fn pattern_is_catch_all(pattern: &radix_hir::HirPattern) -> bool {
    match pattern {
        radix_hir::HirPattern::Wildcard | radix_hir::HirPattern::Binding(_, _) => true,
        radix_hir::HirPattern::Alias(_, _, inner) => pattern_is_catch_all(inner),
        radix_hir::HirPattern::Or(patterns) => patterns.iter().any(pattern_is_catch_all),
        radix_hir::HirPattern::Literal(_)
        | radix_hir::HirPattern::NegatedLiteral(_)
        | radix_hir::HirPattern::Variant(_, _)
        | radix_hir::HirPattern::TypeTest { .. }
        | radix_hir::HirPattern::Family { .. } => false,
    }
}

/// Whether `method` on a receiver of `receiver_ty` is the catalog's collection
/// `Append` op (identity from `radix_intrinsics`, not a Latin spelling).
fn is_catalog_append(
    codegen: &GoCodegen<'_>,
    receiver_ty: radix_types::TypeId,
    method: radix_lexer::Symbol,
    arg_count: usize,
) -> bool {
    radix_intrinsics::lookup_method_for_type_id(
        receiver_ty,
        codegen.types,
        codegen.resolve_symbol(method),
        arg_count,
    )
    .is_some_and(|entry| {
        matches!(
            entry.mir_kind,
            radix_intrinsics::IntrinsicMirKind::Collection(radix_types::MirCollectionOp::Append)
        )
    })
}

#[cfg(test)]
#[path = "stmt_test.rs"]
mod stmt_test;

/// The initializer of a `copy` binding rewritten with the value-side `copy`
/// marker, when the initializer is a place that Go would otherwise alias.
fn copy_marked_local_init(
    codegen: &GoCodegen<'_>,
    local: &radix_hir::HirLocal,
) -> Option<HirExpression> {
    let ty = local.ty?;
    if !matches!(
        codegen.types.get(ty),
        Type::Ref(radix_types::SemanticMutability::Copy, _)
    ) {
        return None;
    }
    let init = local.init.as_ref()?;
    if !matches!(
        init.kind,
        HirExpressionKind::Path(_)
            | HirExpressionKind::Field(..)
            | HirExpressionKind::Index(..)
            | HirExpressionKind::NonNull(..)
    ) {
        return None;
    }
    Some(HirExpression {
        id: init.id,
        kind: HirExpressionKind::Marked {
            marker: radix_hir::HirArgMarker::Copy,
            expr: Box::new(init.clone()),
        },
        ty: init.ty,
        span: init.span,
    })
}
