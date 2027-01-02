//! Control-flow expression lowering for the Swift backend.
//!
//! Maps Faber control-flow expressions to Swift equivalents. Swift has native
//! `if`/`else`, `while`, `for ... in`, `switch`, `guard`, and `repeat ... while`
//! forms, so most lowering is direct. The exception is a value conditional in
//! operand position: Swift takes a bare `if` expression only as a statement,
//! a `return` source, an assignment source or an initializer, so elsewhere it
//! is wrapped in an immediately invoked closure.
//!
//! RANGE ITERATION
//! ===============
//! `itera de`/`itera ex` over an `Intervallum` lowers to `for x in range`.
//! HIR keeps bounds in source order. The reverse head starts at the last
//! included integer, independent of step magnitude.
//!
//! DO-WHILE
//! ========
//! `fac { body } dum cond` is represented in HIR as
//! `Loop { body; if !cond { rumpe } }`. This module detects that shape and
//! emits `repeat { body } while cond`. Plain infinite loops emit
//! `while true { ... }`.

use super::lane_launch;
use crate::SwiftCodegen;
use crate::stmt::generate_block_stmts;
use crate::types::type_to_swift;
use radix_codegen_shared::names::{BindingKind, prefixed_binding_name};
use radix_codegen_shared::runtime_api::REGEX_COMPILE;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{
    HirBlock, HirCatch, HirExpression, HirExpressionKind, HirFieldStep, HirForMode, HirId,
    HirLiteral, HirMatchArm, HirPattern, HirRangeKind, HirStatementKind,
};
use radix_runtime_contract::trap::{self, TrapKind};
use radix_types::numeric_width::checked_integer_conversio;
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId};

use super::collection;
use super::generate_expr;
use super::generate_slot_expr;
use super::variants;

/// Emit an `si`/`sin`/`secus` chain as Swift `if`/`else if`/`else`.
///
/// This is the bare form. Swift accepts a bare `if` expression only as a
/// statement, a `return`/`throw` source, an assignment source or an
/// initializer, so the callers that reach it are exactly those positions
/// (`generate_slot_expr`). A value conditional in any other position, such as
/// an operand or an argument, is wrapped by `generate_value_if_closure`.
/// Nested `Si` inside an else-block is flattened to `else if` when the
/// else-block has no extra statements.
///
/// Optional binding: when the condition is `Assign(Path(name), expr)` and
/// the expression type is optional, emit `if let name = expr` (SC-007).
pub(super) fn generate_if_expr(
    codegen: &SwiftCodegen<'_>,
    cond: &HirExpression,
    then_block: &HirBlock,
    else_block: Option<&HirBlock>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_if_chain(
        codegen,
        cond,
        then_block,
        else_block,
        BranchForm::Bare,
        writer,
    )?;
    writer.newline();
    Ok(())
}

/// How the branches of an `if` chain are written.
#[derive(Clone, Copy)]
enum BranchForm {
    /// Statements, then the tail as the branch value (a bare `if` expression).
    Bare,
    /// Statements, then `return tail` with the enclosing conditional's result type.
    Returning(Option<TypeId>),
}

fn write_if_chain(
    codegen: &SwiftCodegen<'_>,
    cond: &HirExpression,
    then_block: &HirBlock,
    else_block: Option<&HirBlock>,
    form: BranchForm,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("if ");
    write_if_condition(codegen, cond, writer)?;
    write_branch(codegen, then_block, form, writer)?;

    let mut else_block = else_block;
    while let Some(else_blk) = else_block {
        if let Some(nested) = as_sin_branch(else_blk) {
            writer.write(" else if ");
            write_if_condition(codegen, nested.cond, writer)?;
            write_branch(codegen, nested.then_block, form, writer)?;
            else_block = nested.else_block;
        } else {
            writer.write(" else");
            write_branch(codegen, else_blk, form, writer)?;
            break;
        }
    }
    Ok(())
}

fn write_branch(
    codegen: &SwiftCodegen<'_>,
    block: &HirBlock,
    form: BranchForm,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match form {
        BranchForm::Bare => write_braced_block(codegen, block, writer),
        BranchForm::Returning(destination) => {
            writer.writeln(" {");
            let mut result = Ok(());
            writer.indented(|writer| {
                result = write_returning_body(codegen, block, destination, writer);
            });
            result?;
            writer.write("}");
            Ok(())
        }
    }
}

fn write_returning_body(
    codegen: &SwiftCodegen<'_>,
    block: &HirBlock,
    destination: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for stmt in &block.statements {
        crate::stmt::generate_stmt(codegen, stmt, writer)?;
    }
    if let Some(tail) = &block.expr {
        writer.write("return ");
        if let Some(destination) = destination {
            super::generate_expr_for_dest(codegen, tail, Some(destination), writer)?;
        } else {
            generate_expr(codegen, tail, writer)?;
        }
        writer.newline();
    }
    Ok(())
}

/// The Swift result type when `expr` is a value conditional that can be wrapped
/// in a closure: an `si` with an `else` at every level of its `sin` chain, no
/// structured handler, a value type Swift can name, and a tail value in every
/// branch. A branch whose own statements leave the enclosing function or loop
/// (`redde`, `rumpe`, `perge`) or whose tail throws would change meaning inside
/// a closure, so such a conditional stays in the bare form.
pub(super) fn value_if_swift_type(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
) -> Option<String> {
    let HirExpressionKind::If {
        then_catch: None,
        then_block,
        else_block: Some(else_block),
        ..
    } = &expr.kind
    else {
        return None;
    };
    let ty = expr.ty?;
    if matches!(
        codegen.ty(ty),
        Type::Primitive(Primitive::Void | Primitive::None | Primitive::Never)
    ) {
        return None;
    }
    if !is_value_branch(then_block) || !chain_is_value(else_block) {
        return None;
    }
    crate::types::type_to_swift(codegen, ty).ok()
}

fn chain_is_value(else_block: &HirBlock) -> bool {
    match as_sin_branch(else_block) {
        Some(nested) => {
            is_value_branch(nested.then_block) && nested.else_block.is_some_and(chain_is_value)
        }
        None => is_value_branch(else_block),
    }
}

fn is_value_branch(block: &HirBlock) -> bool {
    let Some(tail) = &block.expr else {
        return false;
    };
    !matches!(tail.kind, HirExpressionKind::Throw(_))
        && !block.statements.iter().any(|stmt| {
            matches!(
                stmt.kind,
                HirStatementKind::Return(_)
                    | HirStatementKind::Break(_)
                    | HirStatementKind::Continue(_)
            )
        })
}

/// Emit a value conditional as `{ () -> T in if c { return a } else { return b } }()`.
///
/// Callers check `value_if_swift_type` first and pass the type it returned.
pub(super) fn generate_value_if_closure(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    ty: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::If {
        cond,
        then_block,
        else_block,
        ..
    } = &expr.kind
    else {
        return Err(CodegenError {
            message: "value conditional closure requires a conditional expression".to_owned(),
            args: vec![DiagnosticArg::new(
                "issue",
                "swift_value_conditional_closure_requires_conditional",
            )],
        });
    };
    // A closure whose body calls a throwing function is itself throwing, so
    // its call carries the `try`.
    let mut closure = CodeWriter::new();
    closure.write(&format!("{{ () -> {ty} in "));
    write_if_chain(
        codegen,
        cond,
        then_block,
        else_block.as_ref(),
        BranchForm::Returning(expr.ty.filter(|ty| {
            super::is_value_union_type(codegen, *ty)
                || super::bounded_string::is_bounded(codegen, *ty)
        })),
        &mut closure,
    )?;
    closure.write(" }()");
    let closure = closure.finish();
    if closure.contains("try ") {
        writer.write("try ");
    }
    writer.write(&closure);
    Ok(())
}

/// Emit the condition of an `if` or `else if` clause.
///
/// When the condition is `Assign(Path(_), rhs)` and `rhs` has optional type,
/// emit `let name = rhs` (Swift `if let` optional binding).
fn write_if_condition(
    codegen: &SwiftCodegen<'_>,
    cond: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some((name, rhs)) = as_optional_binding(codegen, cond) {
        writer.write("let ");
        writer.write(&name);
        writer.write(" = ");
        super::generate_expr_paren_if_closure(codegen, rhs, writer)?;
    } else {
        super::generate_expr_paren_if_closure(codegen, cond, writer)?;
    }
    Ok(())
}

/// Detect an optional binding pattern: `Assign(Path(def_id), rhs)`
/// where `rhs` has an optional type.
///
/// Returns `Some((name_str, rhs_ref))` when the condition is an optional
/// binding, `None` otherwise. The `name_str` is the resolved Swift name.
fn as_optional_binding<'a>(
    codegen: &SwiftCodegen<'_>,
    expr: &'a HirExpression,
) -> Option<(String, &'a HirExpression)> {
    let HirExpressionKind::Assign(lhs, rhs) = &expr.kind else {
        return None;
    };
    // The assignment target must be a path we can resolve.
    let HirExpressionKind::Path(def_id) = &lhs.kind else {
        return None;
    };
    // The rhs type must be optional (Promissum or Option).
    let is_optional = rhs
        .ty
        .is_some_and(|ty_id| matches!(codegen.ty(ty_id), Type::Option(_) | Type::Promise(_)));
    if !is_optional {
        return None;
    }
    Some((codegen.resolve_def(*def_id).into_owned(), rhs))
}

/// Detect an else-block that is semantically a `sin` (else-if) branch.
///
/// HIR nests `else if` as an else block whose sole content is another `Si`
/// expression with no structured handler.
struct SinBranch<'a> {
    cond: &'a HirExpression,
    then_block: &'a HirBlock,
    else_block: Option<&'a HirBlock>,
}

fn as_sin_branch(block: &HirBlock) -> Option<SinBranch<'_>> {
    if !block.statements.is_empty() {
        return None;
    }
    let expr = block.expr.as_ref()?;
    if let HirExpressionKind::If {
        cond,
        then_block,
        then_catch: None,
        else_block,
    } = &expr.kind
    {
        Some(SinBranch {
            cond,
            then_block,
            else_block: else_block.as_ref(),
        })
    } else {
        None
    }
}

/// Emit a concrete field walk (`itera ex` over a record or genus subject).
///
/// The subject is evaluated once into a local temporary, then each unrolled
/// field step runs inside a `for stepIndex in 0..<steps.len()` dispatch so
/// `perge` advances to the next field and `rumpe` exits the walk early.
pub(super) fn generate_itera_campi_expr(
    codegen: &SwiftCodegen<'_>,
    expr_id: HirId,
    source: &HirExpression,
    name_binding: radix_types::DefId,
    value_binding: radix_types::DefId,
    steps: &[HirFieldStep],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if steps.is_empty() {
        writer.write("_ = ");
        generate_expr(codegen, source, writer)?;
        writer.newline();
        return Ok(());
    }

    let subject_temp = radix_codegen_shared::hygiene::temp(expr_id.0);
    let step_temp = format!("__faber_campi_{}", expr_id.0);
    let name_ident = codegen.resolve_def(name_binding).into_owned();
    let value_ident = codegen.resolve_def(value_binding).into_owned();

    writer.writeln("do {");
    let mut result = Ok(());
    writer.indented(|writer| {
        writer.write("let ");
        writer.write(&subject_temp);
        writer.write(" = ");
        result = generate_expr(codegen, source, writer);
        if result.is_err() {
            return;
        }
        writer.newline();

        writer.writeln(&format!("for {step_temp} in 0..<{} {{", steps.len()));
        writer.indented(|writer| {
            for (index, step) in steps.iter().enumerate() {
                if index == 0 {
                    writer.writeln(&format!("if {step_temp} == {index} {{"));
                } else {
                    writer.writeln(&format!("}} else if {step_temp} == {index} {{"));
                }
                writer.indented(|writer| {
                    let field_spelling = codegen.resolve_symbol(step.name);
                    let field_ident = codegen.resolve_ident(step.name);
                    writer.writeln(&format!("let {name_ident} = {field_spelling:?}"));
                    writer.writeln(&format!("let {value_ident} = {subject_temp}.{field_ident}"));
                    if let Err(err) = generate_block_stmts(codegen, &step.body, writer) {
                        result = Err(err);
                    }
                });
                if result.is_err() {
                    return;
                }
            }
            writer.writeln("}");
        });
        writer.writeln("}");
    });
    result?;
    writer.writeln("}");
    Ok(())
}

/// Emit an aligned N-ary list walk. Sources are captured once in source order,
/// checked for equal lengths before the first iteration, and indexed together;
/// unlike Swift's `zip`, this cannot silently truncate to the shortest list.
/// A range-bearing head instead takes the aligned range walk in
/// [`super::lockstep`], which traps unequal lengths before its walk.
pub(super) fn generate_lockstep_walk(
    codegen: &SwiftCodegen<'_>,
    sources: &[HirExpression],
    coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    bindings: &[(radix_hir::DefId, radix_lexer::Symbol)],
    mutable: bool,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if sources.len() < 2 || sources.len() != bindings.len() || coordinates.len() > 1 {
        return Err(CodegenError {
            message:
                "Swift lockstep iteration requires at least two sources, one binder per source, and at most one coordinate"
                    .to_owned(),
            args: vec![DiagnosticArg::new("issue", "swift_lockstep_arity_invalid")],
        });
    }
    // A range-bearing head takes the aligned range walk: every entry is held
    // once in source order, a written step is validated even for an empty
    // range, and unequal lengths trap before the walk. A list-only head
    // keeps the list walk below.
    if sources.iter().any(|source| {
        matches!(source.kind, HirExpressionKind::Range { .. })
            || source.ty.is_some_and(|ty| is_intervallum_type(codegen, ty))
    }) {
        return super::lockstep::generate_range_lockstep_walk(
            codegen,
            sources,
            coordinates,
            bindings,
            mutable,
            block,
            writer,
        );
    }

    if sources
        .iter()
        .any(|source| super::lockstep::is_tensor_source(codegen, source))
    {
        return Err(CodegenError::not_yet(
            "Swift lockstep walk cannot walk tensor sources".to_owned(),
            vec![DiagnosticArg::new("issue", "swift_lockstep_tensor_source")],
        ));
    }

    let seed = bindings[0].0.0;
    let mut lists: Vec<String> = Vec::with_capacity(sources.len());
    let index = coordinates.first().map_or_else(
        || format!("_fablockstep{seed}_index"),
        |(def, _)| codegen.resolve_def(*def).into_owned(),
    );

    // The mismatch is a Faber program-logic trap, not a Swift collection
    // precondition. Mark the helper even if a case happens to be statically
    // equal length: the same generated code handles runtime-sized inputs.
    codegen.uses_trap_helpers.set(true);
    writer.writeln("do {");
    let mut result = Ok(());
    writer.indented(|writer| {
        for (position, source) in sources.iter().enumerate() {
            if let Some(super::product::HeldEntry::Collection { temp }) =
                codegen.product_entry(source.id)
            {
                lists.push(temp);
                continue;
            }
            let name = format!("_fablockstep{seed}_{position}");
            writer.write("let ");
            writer.write(&name);
            writer.write(" = ");
            result = generate_expr(codegen, source, writer);
            if result.is_err() {
                return;
            }
            writer.newline();
            lists.push(name);
        }
        for name in &lists[1..] {
            writer.write("if ");
            writer.write(name);
            writer.write(".count != ");
            writer.write(&lists[0]);
            writer
                .writeln(".count { faberFail(\"iteration sources must have equal length\", 70) }");
        }
        writer.write(for_keyword(mutable));
        writer.write(&index);
        writer.write(" in 0..<");
        writer.write(&lists[0]);
        writer.write(".count");
        writer.writeln(" {");
        result = Ok(());
        writer.indented(|writer| {
            for ((binding, _), list) in bindings.iter().zip(&lists) {
                writer.write(if mutable { "var " } else { "let " });
                writer.write(&codegen.resolve_def(*binding));
                writer.write(" = ");
                writer.write(list);
                writer.write("[");
                writer.write(&index);
                writer.writeln("]");
                writer.writeln(&format!("_ = {}", codegen.resolve_def(*binding)));
            }
            result = generate_block_stmts(codegen, block, writer);
        });
        if result.is_err() {
            return;
        }
        writer.write("}");
        writer.newline();
    });
    result?;
    writer.write("}");
    writer.newline();
    Ok(())
}

/// Row-major `for from matrix [at [r, c]] let cell` walk over `FaberMatrix`.
#[allow(clippy::too_many_arguments)]
fn write_matrix_ex_loop(
    codegen: &SwiftCodegen<'_>,
    coordinates: &[(radix_types::DefId, radix_lexer::Symbol)],
    binding_name: radix_lexer::Symbol,
    mutable: bool,
    element_ty: TypeId,
    iter: &HirExpression,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let binding = prefixed_binding_name(BindingKind::Local, codegen.resolve_symbol(binding_name));
    if let [(_, row_sym), (_, col_sym)] = coordinates {
        let row_name = prefixed_binding_name(BindingKind::Local, codegen.resolve_symbol(*row_sym));
        let col_name = prefixed_binding_name(BindingKind::Local, codegen.resolve_symbol(*col_sym));
        let elem_swift = crate::types::type_to_swift(codegen, element_ty)?;
        let iter_item = if mutable {
            "__fab_mat_item".to_owned()
        } else {
            format!("({row_name}, {col_name}, {binding})")
        };
        writer.write(&format!(
            "for {iter_item} in ({{ () -> [(Int, Int, {elem_swift})] in let __m = "
        ));
        generate_expr(codegen, iter, writer)?;
        writer.write(&format!(
            "; var __items: [(Int, Int, {elem_swift})] = []; __items.reserveCapacity(__m.data.count); for __r in 0..<__m.rows {{ for __c in 0..<__m.cols {{ __items.append((__r, __c, __m.data[__r * __m.cols + __c])) }} }}; return __items }})()"
        ));
        if mutable {
            writer.writeln(" {");
            let mut result = Ok(());
            writer.indented(|writer| {
                writer.writeln(&format!("let {row_name} = __fab_mat_item.0"));
                writer.writeln(&format!("let {col_name} = __fab_mat_item.1"));
                writer.writeln(&format!("var {binding} = __fab_mat_item.2"));
                result = generate_block_stmts(codegen, block, writer);
            });
            result?;
            writer.writeln("}");
        } else {
            write_braced_block(codegen, block, writer)?;
            writer.newline();
        }
        return Ok(());
    }
    writer.write(for_keyword(mutable));
    writer.write(&binding);
    writer.write(" in (");
    generate_expr(codegen, iter, writer)?;
    writer.write(").data");
    write_braced_block(codegen, block, writer)?;
    writer.newline();
    Ok(())
}

/// Emit an `itera` loop as Swift `for binding in iterable { body }`.
///
/// Range iteration (`itera de`/`itera ex`/`itera ab` over `Intervallum`)
/// lowers to Swift range expressions. Stepped ranges use `stride`.
///
/// Collection iteration delegates to `generate_collection_iter_expr`,
/// which handles pair iteration for maps (ex mode) and key/index
/// iteration (de mode) via `.keys` / `.indices`.
#[allow(clippy::too_many_arguments)]
pub(super) fn generate_for_expr(
    codegen: &SwiftCodegen<'_>,
    mode: HirForMode,
    coordinates: &[(radix_types::DefId, radix_lexer::Symbol)],
    has_filum: bool,
    binding: radix_types::DefId,
    binding_name: radix_lexer::Symbol,
    binding_ty: Option<TypeId>,
    mutable: bool,
    iter: &HirExpression,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A `thread lane` loop inside a kernel body lowers onto the
    // `FaberLaneLaunch` chunk executor. A lane body the lowering does not
    // cover refuses by name; it never falls back to sequential emission.
    if codegen.current_kernel().is_some() && has_filum {
        return lane_launch::try_emit_kernel_lane_loop(
            codegen,
            mode,
            coordinates,
            binding_name,
            mutable,
            iter,
            block,
            writer,
        );
    }
    if radix_hir::is_unbounded_intervallum(iter) {
        use radix_hir::visit::{HirVisitor, walk_expr};
        struct Uses {
            binding: radix_types::DefId,
            found: bool,
        }
        impl HirVisitor for Uses {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if matches!(&expr.kind, HirExpressionKind::Path(id) if *id == self.binding) {
                    self.found = true;
                }
                walk_expr(self, expr);
            }
        }
        let mut uses = Uses {
            binding,
            found: false,
        };
        radix_hir::visit::walk_block(&mut uses, block);
        if !has_filum
            && coordinates.is_empty()
            && matches!(
                &iter.kind,
                HirExpressionKind::Range {
                    implied_start: true,
                    step: None,
                    ..
                }
            )
            && !uses.found
        {
            writer.write("while true");
            write_braced_block(codegen, block, writer)?;
            writer.newline();
            return Ok(());
        }
        return Err(CodegenError::not_yet(
            "Swift cannot lower this unbounded range loop".to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "unbounded_range_loop_target_unsupported",
            )],
        ));
    }
    let coordinate_name = coordinates.first().map(|(_, name)| *name);
    // A failable generator has no `Sequence` conformance: its pull rethrows
    // the producer's error, so the loop is an explicit `while let` over
    // `try next()`. The error then reaches the enclosing handler, or aborts
    // the run where nothing handles it (D17.8).
    if mode == HirForMode::From && super::call::failable_generator_call(codegen, iter).is_some() {
        return write_failable_generator_walk(codegen, binding_name, mutable, iter, block, writer);
    }
    // A range whose bound or binder is the unbounded integer walks as an
    // explicit `Magnus` while-loop: `stride` and Swift's `Range` are both
    // bounded carriers and would trap or lose exactness.
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        descending,
        ..
    } = &iter.kind
        && inf_range(codegen, start, end, step.as_deref(), binding_ty)
    {
        let binding =
            prefixed_binding_name(BindingKind::Local, codegen.resolve_symbol(binding_name));
        return write_inf_range_loop(
            codegen,
            start,
            end,
            step.as_deref(),
            *kind,
            *descending,
            &binding,
            binding_ty,
            mutable,
            block,
            writer,
        );
    }
    // A map loop whose body bracket-stores into that same map checks the
    // size at every step (need b5ecd2a4, ruling O1(3)).
    let guarded = map_loop_stores_into_same_map(codegen, iter, block);
    if guarded {
        writer.writeln("do {");
        writer.indent();
        writer.write("let ");
        writer.write(MAP_ITERATION_SIZE_TEMP);
        writer.write(" = ");
        generate_expr(codegen, iter, writer)?;
        writer.writeln(".count");
    }
    // For range sources, emit the Swift range directly.
    if let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        descending,
        ..
    } = &iter.kind
    {
        let binding =
            prefixed_binding_name(BindingKind::Local, codegen.resolve_symbol(binding_name));
        writer.write(for_keyword(mutable));
        writer.write(&binding);
        writer.write(" in ");
        if let Some(super::product::HeldEntry::Range(held)) = codegen.product_entry(iter.id) {
            write_held_swift_range(&held, writer);
        } else {
            let target_swift = iter
                .ty
                .and_then(|ty| intervallum_element_swift(codegen, ty));
            write_typed_swift_range(
                codegen,
                start,
                end,
                step.as_deref(),
                *kind,
                *descending,
                target_swift.as_deref(),
                writer,
            )?;
        }
    } else if let Some(interval_ty) = iter.ty.filter(|ty| is_intervallum_type(codegen, *ty)) {
        let binding =
            prefixed_binding_name(BindingKind::Local, codegen.resolve_symbol(binding_name));
        writer.write(for_keyword(mutable));
        writer.write(&binding);
        writer.write(" in ");
        write_stored_intervallum_walk(codegen, iter, interval_ty, writer)?;
    } else if mode == HirForMode::From
        && let Some((element_ty, _)) = iter
            .ty
            .and_then(|ty| collection::matrix_type_parts(codegen, Some(ty)))
    {
        return write_matrix_ex_loop(
            codegen,
            coordinates,
            binding_name,
            mutable,
            element_ty,
            iter,
            block,
            writer,
        );
    } else {
        collection::generate_collection_iter_expr(
            codegen,
            mode,
            coordinate_name,
            binding_name,
            mutable,
            iter,
            writer,
        )?;
    }

    if guarded {
        writer.writeln(" {");
        let mut result = Ok(());
        writer.indented(|writer| {
            result = write_map_size_check(codegen, iter, writer)
                .and_then(|()| generate_block_stmts(codegen, block, writer));
        });
        result?;
        writer.writeln("}");
        // The last step's insert is caught after the final body run.
        write_map_size_check(codegen, iter, writer)?;
        writer.dedent();
        writer.writeln("}");
    } else {
        write_braced_block(codegen, block, writer)?;
        writer.newline();
    }
    Ok(())
}

/// Emit `itera ex` over a failable generator as an explicit throwing pull
/// loop. An uncaught failure in `main` fails the run through `faberFail`, the
/// same `error:` report a bare unhandled failable call gives (D17.8).
fn write_failable_generator_walk(
    codegen: &SwiftCodegen<'_>,
    binding_name: radix_lexer::Symbol,
    mutable: bool,
    iter: &HirExpression,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let temp = radix_codegen_shared::hygiene::temp(iter.id.0);
    let unhandled = codegen.unhandled_call_aborts();
    // The pull rethrows the producer's error. Only a handler, `main`'s abort
    // or a `⇥` frame can carry it; inside a non-throwing producer closure a
    // bare `try` would not compile, so refuse that shape by name.
    if !unhandled && codegen.throwing_call_try().is_none() {
        return Err(CodegenError::not_yet(
            "a Swift failable generator pull needs a frame that can carry its error".to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "swift_failable_generator_unhandled_frame",
            )],
        ));
    }
    if unhandled {
        codegen.uses_trap_helpers.set(true);
        writer.writeln("do {");
        writer.indent();
    }
    writer.write("var __faber_iter_");
    writer.write(&temp);
    writer.write(" = ");
    // The root call starts the producer; a failure it raises is carried by the
    // pull below, so the call itself is never forced on its own.
    let was_main = codegen.replace_in_main_frame(false);
    let was_walk = codegen.replace_in_throwing_generator_walk(true);
    let call = generate_expr(codegen, iter, writer);
    codegen.replace_in_throwing_generator_walk(was_walk);
    codegen.replace_in_main_frame(was_main);
    call?;
    writer.newline();
    writer.write("while ");
    writer.write(if mutable { "var " } else { "let " });
    writer.write(&prefixed_binding_name(
        BindingKind::Local,
        codegen.resolve_symbol(binding_name),
    ));
    writer.write(" = try __faber_iter_");
    writer.write(&temp);
    writer.writeln(".next() {");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = generate_block_stmts(codegen, block, writer);
    });
    result?;
    writer.writeln("}");
    if unhandled {
        writer.dedent();
        writer.writeln("} catch {");
        writer.indent();
        writer.write("faberFail(FaberRuntimeError.message(from: error), ");
        writer.write(&trap::exit_class(TrapKind::ProgramLogic).to_string());
        writer.writeln(")");
        writer.dedent();
        writer.writeln("}");
    }
    Ok(())
}

/// Whether a range walk crosses the unbounded integer: any bound, the step,
/// or the binder itself is `inf`. A wholly bounded range keeps its `for … in`
/// shape, so a bounded binder stays bounded.
pub(super) fn inf_range(
    codegen: &SwiftCodegen<'_>,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    binding_ty: Option<TypeId>,
) -> bool {
    [Some(start), Some(end), step]
        .into_iter()
        .flatten()
        .any(|bound| super::inf::is_inf_expr(codegen, bound))
        || binding_ty.is_some_and(|ty| super::inf::is_inf_type(codegen, ty))
}

/// Emit an `inf` range walk as an explicit `Magnus` while-loop, the Swift
/// evaluating the extents and positive stride once in source order.
///
/// The cursor advances through a `defer`, so a `perge` in the body still takes
/// the step (Go's `for` header post statement) while `rumpe` and `redde` leave
/// the loop.
#[allow(clippy::too_many_arguments)]
fn write_inf_range_loop(
    codegen: &SwiftCodegen<'_>,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: HirRangeKind,
    descending: bool,
    binding: &str,
    binding_ty: Option<TypeId>,
    mutable: bool,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // An unbounded endpoint cannot be represented by a bounded binder.
    let bound_inf = [start, end]
        .into_iter()
        .any(|part| super::inf::is_inf_expr(codegen, part));
    if bound_inf && binding_ty.is_some_and(|ty| !super::inf::is_inf_type(codegen, ty)) {
        return Err(super::inf::unsupported(
            "a counted range with an `inf` bound and a bounded loop variable",
        ));
    }
    let bounded_binder = match binding_ty {
        Some(ty) if !super::inf::is_inf_type(codegen, ty) => {
            Some(crate::types::type_to_swift(codegen, ty)?)
        }
        _ => None,
    };
    codegen.uses_trap_helpers.set(true);
    writer.writeln("do {");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = write_inf_range_walk(
            codegen,
            start,
            end,
            step,
            kind,
            descending,
            binding,
            bounded_binder.as_deref(),
            mutable,
            block,
            writer,
        );
    });
    result?;
    writer.writeln("}");
    Ok(())
}

/// The body of an `inf` range walk: the hoisted extents, written
/// direction, and counted `while`.
#[allow(clippy::too_many_arguments)]
fn write_inf_range_walk(
    codegen: &SwiftCodegen<'_>,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: HirRangeKind,
    descending: bool,
    binding: &str,
    bounded_binder: Option<&str>,
    mutable: bool,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("let _faberFrom = ");
    super::inf::write_inf_destination(codegen, start, writer)?;
    writer.writeln("");
    writer.write("let _faberTo = ");
    super::inf::write_inf_destination(codegen, end, writer)?;
    writer.writeln("");
    writer.write("let _faberStep = ");
    match step {
        Some(step) => super::inf::write_inf_destination(codegen, step, writer)?,
        None => writer.write("Magnus(Int64(1))"),
    }
    writer.writeln("");
    writer.writeln(
        "if _faberStep <= Magnus.zero() { faberFail(\"range step must be positive\", 70) }",
    );
    if descending {
        writer.writeln("let _faberAdvance = -_faberStep");
        writer.writeln(match kind {
            HirRangeKind::Exclusive => "var _faberCursor = _faberTo - Magnus.one()",
            HirRangeKind::Inclusive => "var _faberCursor = _faberTo",
        });
        writer.writeln("while _faberCursor >= _faberFrom {");
    } else {
        writer.writeln("let _faberAdvance = _faberStep");
        writer.writeln("var _faberCursor = _faberFrom");
        writer.writeln(match kind {
            HirRangeKind::Exclusive => "while _faberCursor < _faberTo {",
            HirRangeKind::Inclusive => "while _faberCursor <= _faberTo {",
        });
    }
    let mut body = Ok(());
    writer.indented(|writer| {
        writer.writeln("defer { _faberCursor = _faberCursor + _faberAdvance }");
        writer.write(if mutable { "var " } else { "let " });
        writer.write(binding);
        if let Some(ty) = bounded_binder {
            // Admitted cursors lie between the bounded endpoints.
            let accessor = if ty.starts_with("UInt") {
                "toUInt64"
            } else {
                "toInt64"
            };
            writer.writeln(&format!(" = {ty}(_faberCursor.{accessor}()!)"));
        } else {
            writer.writeln(" = _faberCursor");
        }
        body = generate_block_stmts(codegen, block, writer);
    });
    body?;
    writer.writeln("}");
    Ok(())
}

/// Temp holding a guarded map loop's size before its first step.
const MAP_ITERATION_SIZE_TEMP: &str = "_fabmapsize";

/// Trap message for a map that grew under a loop over it; every target
/// spells it the same way (need b5ecd2a4, ruling O1(3)).
const MAP_ITERATION_SIZE_TRAP: &str = "map changed size during iteration";

/// `if <map>.count != _fabmapsize { faberFail("...", 70) }`
fn write_map_size_check(
    codegen: &SwiftCodegen<'_>,
    iter: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("if ");
    super::generate_expr_paren_if_closure(codegen, iter, writer)?;
    writer.write(".count != ");
    writer.write(MAP_ITERATION_SIZE_TEMP);
    writer.write(" { faberFail(\"");
    writer.write(MAP_ITERATION_SIZE_TRAP);
    writer.writeln("\", 70) }");
    Ok(())
}

/// True when `iter` is a map held in a local or parameter and `block` holds a
/// bracket store `m[k] ← v` into that same local or parameter. The same
/// sameness rule as the MIR lowering and the loop-shape check.
pub(super) fn map_loop_stores_into_same_map(
    codegen: &SwiftCodegen<'_>,
    iter: &HirExpression,
    block: &HirBlock,
) -> bool {
    use radix_hir::visit::HirVisitor;
    struct Stores {
        def: radix_hir::DefId,
        found: bool,
    }
    impl Stores {
        fn is_target(&self, target: &HirExpression) -> bool {
            let HirExpressionKind::Index(object, _) = &target.kind else {
                return false;
            };
            let object = match &object.kind {
                HirExpressionKind::NonNull(inner, radix_hir::HirNonNullKind::Value) => inner,
                _ => object,
            };
            matches!(&object.kind, HirExpressionKind::Path(def) if *def == self.def)
        }
    }
    impl HirVisitor for Stores {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::Assign(target, _)
                | HirExpressionKind::ConversionAssign { target, .. }
                    if self.is_target(target) =>
                {
                    self.found = true;
                }
                _ => {}
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let is_map = iter
        .ty
        .is_some_and(|ty| matches!(codegen.types.get(ty), radix_types::Type::Map(_, _)));
    let HirExpressionKind::Path(def) = &iter.kind else {
        return false;
    };
    if !is_map {
        return false;
    }
    let mut stores = Stores {
        def: *def,
        found: false,
    };
    stores.visit_block(block);
    stores.found
}

/// Swift loop-header opener: a `varia` binder is `for var`, otherwise `for`.
pub(super) fn for_keyword(mutable: bool) -> &'static str {
    if mutable { "for var " } else { "for " }
}

/// True for a range type after peeling aliases and access markers.
pub(super) fn is_intervallum_type(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Range(..) => return true,
            _ => return false,
        }
    }
}

/// Whether a stored range's source type carries an explicit non-unit step.
pub(super) fn intervallum_has_step(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Range(_, step) => {
                return !matches!(codegen.types.get_index(*step), IndexExpr::Literal(1));
            }
            _ => return false,
        }
    }
}

/// Format a range expression `operand` as its user-facing glyph form rather
/// than Swift's tuple description.
pub(crate) fn format_intervallum_display(
    codegen: &SwiftCodegen<'_>,
    interval_ty: TypeId,
    operand: &str,
) -> Result<String, CodegenError> {
    let peeled = super::peel_transparent_type(codegen, interval_ty);
    let swift_ty = type_to_swift(codegen, peeled)?;
    let bound_ty = match codegen.ty(peeled) {
        Type::Range(bound, _) => Some(*bound),
        _ => None,
    };
    let show_bound = |slot: &str| -> String {
        let Some(bound) = bound_ty else {
            return format!("String(describing: {slot})");
        };
        let bound_peeled = super::peel_transparent_type(codegen, bound);
        match codegen.ty(bound_peeled) {
            Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => {
                format!("faberDecFmt(faberDecOf({slot}))")
            }
            Type::Bits(_) => crate::bits::show_bits(codegen, slot, bound_peeled)
                .unwrap_or_else(|| format!("String(describing: {slot})")),
            _ => crate::float_display::show_float(codegen, slot, bound_peeled)
                .unwrap_or_else(|| format!("String(describing: {slot})")),
        }
    };
    let start = show_bound("r.0");
    let end = show_bound("r.1");
    let tail = if intervallum_has_step(codegen, peeled) {
        " + \" per \" + String(describing: r.3)"
    } else {
        ""
    };
    Ok(format!(
        "({{ (r: {swift_ty}) -> String in return {start} + (r.2 ? \"…\" : \"‥\") + {end}{tail} }})({operand})"
    ))
}

/// Emit a range's user-facing glyph form rather than Swift's tuple description.
pub(super) fn write_swift_intervallum_display(
    codegen: &SwiftCodegen<'_>,
    interval: &HirExpression,
    interval_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut operand = CodeWriter::new();
    generate_expr(codegen, interval, &mut operand)?;
    let rendered = format_intervallum_display(codegen, interval_ty, &operand.finish())?;
    writer.write(&rendered);
    Ok(())
}

/// Emit a range literal in its stored-value representation. The implied
/// zero start rides in the carrier's fifth slot so every stored consumer
/// keeps the ascending-only walk of the head it came from.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_swift_intervallum_value(
    codegen: &SwiftCodegen<'_>,
    range_ty: Option<TypeId>,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: HirRangeKind,
    implied_start: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let bound_ty = range_ty.and_then(|ty| {
        let mut ty = ty;
        loop {
            match codegen.ty(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Range(bound, _) => return Some(*bound),
                _ => return None,
            }
        }
    });
    let write_bound = |expr: &HirExpression, writer: &mut CodeWriter| -> Result<(), CodegenError> {
        let Some(bound) = bound_ty else {
            return generate_expr(codegen, expr, writer);
        };
        if super::inf::is_inf_type(codegen, bound) {
            return super::inf::write_inf_destination(codegen, expr, writer);
        }
        super::ops::write_membership_probe_value(codegen, expr, bound, false, writer)
    };
    writer.write("(");
    write_bound(start, writer)?;
    writer.write(", ");
    write_bound(end, writer)?;
    writer.write(if kind == HirRangeKind::Inclusive {
        ", true, "
    } else {
        ", false, "
    });
    if let Some(step) = step {
        generate_expr(codegen, step, writer)?;
    } else {
        writer.write("1");
    }
    writer.write(if implied_start { ", true)" } else { ", false)" });
    Ok(())
}

/// Stored intervals ascend in source order. Reverse is a loop-head modifier.
fn write_stored_intervallum_walk(
    codegen: &SwiftCodegen<'_>,
    interval: &HirExpression,
    interval_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen.uses_trap_helpers.set(true);
    writer.write("({ (r: ");
    writer.write(&type_to_swift(codegen, interval_ty)?);
    writer.write(") in if r.3 <= 0 { faberFail(\"interval step must be positive\", 70) }; return stride(from: r.0, through: r.1, by: r.3).filter { r.2 || $0 != r.1 } })(");
    generate_expr(codegen, interval, writer)?;
    writer.write(")");
    Ok(())
}

pub(super) fn intervallum_element_swift(
    codegen: &SwiftCodegen<'_>,
    mut ty: TypeId,
) -> Option<String> {
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Range(elem, _) => {
                if super::inf::is_inf_type(codegen, *elem) {
                    return None;
                }
                return crate::types::type_to_swift(codegen, *elem).ok();
            }
            _ => return None,
        }
    }
}

pub(super) fn write_range_bound(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    target_swift: Option<&str>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(target) = target_swift {
        // An exact integer node's value may lie past its own type (ruling
        // 17b: no slot, no store), so a wide-carrier target binds the exact
        // operand directly instead of narrowing through a checked store,
        // which would trap a legal cap-typed step before validation.
        if target == "Int128" && super::exact::is_exact_node(codegen, expr) {
            super::exact::generate_exact_operand(codegen, expr, writer)?;
            return Ok(());
        }
        let expr_swift = expr
            .ty
            .and_then(|ty| crate::types::type_to_swift(codegen, ty).ok());
        // Size-generic locals and lane-launch coordinates are emitted as Swift
        // `Int` even when HIR types them as `i32`, so coerce non-`Int` targets.
        let needs_coerce = expr_swift.as_deref() != Some(target)
            || (target != "Int" && matches!(expr.kind, HirExpressionKind::Path(_)));
        if needs_coerce {
            writer.write(target);
            writer.write("(");
            generate_expr(codegen, expr, writer)?;
            writer.write(")");
            return Ok(());
        }
    }
    generate_expr(codegen, expr, writer)
}

/// Emit a Swift range expression from HIR `Intervallum` components.
pub(super) fn write_swift_range(
    codegen: &SwiftCodegen<'_>,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: HirRangeKind,
    descending: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_typed_swift_range(codegen, start, end, step, kind, descending, None, writer)
}

fn range_cursor_params(
    descending: bool,
    kind: HirRangeKind,
) -> (&'static str, &'static str, &'static str) {
    match (descending, kind) {
        (false, HirRangeKind::Exclusive) => {
            ("Int128(faberFrom)", ">= Int128(faberTo)", "faberStep")
        }
        (false, HirRangeKind::Inclusive) => ("Int128(faberFrom)", "> Int128(faberTo)", "faberStep"),
        (true, HirRangeKind::Exclusive) => {
            ("Int128(faberTo) - 1", "< Int128(faberFrom)", "-faberStep")
        }
        (true, HirRangeKind::Inclusive) => ("Int128(faberTo)", "< Int128(faberFrom)", "-faberStep"),
    }
}

/// Emit the sequence traversal for an already-captured range without
/// re-evaluating its operands or repeating its entry step validation.
fn write_held_swift_range(held: &super::product::HeldRange, writer: &mut CodeWriter) {
    let target = held.target_swift.as_deref().unwrap_or("Int");
    let (first, stop, advance) = range_cursor_params(held.descending, held.kind);
    writer.write(&format!(
        "({{ faberFrom, faberTo, faberStep in return sequence(state: (cursor: {first}, done: false), next: {{ (state: inout (cursor: Int128, done: Bool)) -> {target}? in if state.done || state.cursor {stop} {{ return nil }}; let value = {target}(state.cursor); let (next, overflow) = state.cursor.addingReportingOverflow({advance}); state.cursor = next; state.done = overflow; return value }}) }}("
    ));
    writer.write(&held.from);
    writer.write(", ");
    writer.write(&held.to);
    writer.write(", ");
    if let Some(step) = &held.step {
        writer.write("Int128(");
        writer.write(step);
        writer.write(")");
    } else {
        writer.write("Int128(1)");
    }
    writer.write("))");
}

/// Emit a Swift range expression from HIR `Intervallum` components, coercing
/// bounds and step to `target_swift` when their Swift types differ.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_typed_swift_range(
    codegen: &SwiftCodegen<'_>,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    kind: HirRangeKind,
    descending: bool,
    target_swift: Option<&str>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let target = target_swift.unwrap_or("Int");
    if !descending
        && step.is_none()
        && target == "Int"
        && let (
            HirExpressionKind::Literal(HirLiteral::Int(a)),
            HirExpressionKind::Literal(HirLiteral::Int(b)),
        ) = (&start.kind, &end.kind)
        && a <= b
        && *b < i64::MAX as u64
    {
        writer.write(&format!(
            "{a}{}{b}",
            if kind == HirRangeKind::Exclusive {
                "..<"
            } else {
                "..."
            }
        ));
        return Ok(());
    }
    // Widen before adjusting an exclusive reverse endpoint, even for
    // UInt64.zero. Detect overflow before advancing past the last member.
    codegen.uses_trap_helpers.set(true);
    writer.write("({ faberFrom, faberTo, faberStep in if faberStep <= 0 { faberFail(\"range step must be positive\", 70) }; ");
    let (first, stop, advance) = range_cursor_params(descending, kind);
    writer.write(&format!("return sequence(state: (cursor: {first}, done: false), next: {{ (state: inout (cursor: Int128, done: Bool)) -> {target}? in if state.done || state.cursor {stop} {{ return nil }}; let value = {target}(state.cursor); let (next, overflow) = state.cursor.addingReportingOverflow({advance}); state.cursor = next; state.done = overflow; return value }}) }}("));
    write_range_bound(codegen, start, target_swift, writer)?;
    writer.write(", ");
    write_range_bound(codegen, end, target_swift, writer)?;
    writer.write(", ");
    if let Some(step) = step {
        write_range_bound(codegen, step, Some("Int128"), writer)?;
    } else {
        writer.write("Int128(1)");
    }
    writer.write("))");
    Ok(())
}

/// Emit a `discerne`/`elige` as Swift `switch`.
///
/// For value (enum) subjects, Swift natively enforces exhaustiveness, so no
/// `default: break` fallback is appended. For all other subjects the old
/// behaviour is preserved.
pub(super) fn generate_discerne_expr(
    codegen: &SwiftCodegen<'_>,
    scrutinees: &[HirExpression],
    arms: &[HirMatchArm],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_switch(codegen, scrutinees, arms, ArmTail::Statement, writer)
}

/// Emit a `discerne` as a `switch` whose arms each `return` their body as an
/// exact `FaberDec` (n5c). The caller wraps it in the exact-decimal closure.
pub(super) fn generate_exact_decimal_discerne(
    codegen: &SwiftCodegen<'_>,
    scrutinees: &[HirExpression],
    arms: &[HirMatchArm],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    write_switch(codegen, scrutinees, arms, ArmTail::ExactDecimal, writer)
}

/// How a `switch` arm body leaves its arm: as a statement, or (n5c) returning
/// the exact decimal pair so a `discerne` operand of decimal arithmetic rounds
/// only at the store.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ArmTail {
    Statement,
    ExactDecimal,
}

fn write_switch(
    codegen: &SwiftCodegen<'_>,
    scrutinees: &[HirExpression],
    arms: &[HirMatchArm],
    tail: ArmTail,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("switch ");
    if scrutinees.len() == 1 {
        generate_expr(codegen, &scrutinees[0], writer)?;
    } else {
        // Multiple scrutinees: Swift requires a tuple subject.
        writer.write("(");
        for (i, scr) in scrutinees.iter().enumerate() {
            if i > 0 {
                writer.write(", ");
            }
            generate_expr(codegen, scr, writer)?;
        }
        writer.write(")");
    }
    writer.writeln(" {");

    // Single enum scrutinee → Swift enforces exhaustiveness; omit default.
    let is_enum_subject = scrutinees.len() == 1
        && scrutinees[0]
            .ty
            .is_some_and(|ty| crate::types::enum_def_of_type(codegen, ty).is_some());
    let is_union_subject = scrutinees.len() == 1
        && scrutinees[0].ty.is_some_and(|ty| {
            codegen
                .union_members_for_type(ty)
                .is_some_and(|members| codegen.union_carrier_name_for(&members).is_some())
        });
    let is_closed_subject = is_enum_subject || is_union_subject;

    let mut has_default = false;
    let mut result = Ok(());
    writer.indented(|writer| {
        for arm in arms {
            if result.is_err() {
                return;
            }
            result = write_switch_arm(
                codegen,
                arm,
                writer,
                &mut has_default,
                is_enum_subject,
                is_union_subject,
                scrutinees.len() > 1,
                scrutinees.first(),
                tail,
            );
        }
        if result.is_ok() && !has_default && !is_closed_subject {
            writer.writeln("default:");
            writer.indented(|writer| {
                // An exact-decimal closure must return on every path.
                writer.writeln(match tail {
                    ArmTail::Statement => "break",
                    ArmTail::ExactDecimal => "faberFail(\"non-exhaustive match\", 70)",
                });
            });
        }
    });
    result?;
    writer.writeln("}");
    Ok(())
}

/// Emit one `switch` case arm.
///
/// Variant patterns (value subjects) are lowered through
/// [`variants::write_variant_switch_case`] so that `case let .variant(x):`
/// syntax is emitted correctly. Or-patterns use comma-joined case labels;
/// tuple subjects expand column alternatives as a Cartesian product.
#[allow(clippy::too_many_arguments)]
fn write_switch_arm(
    codegen: &SwiftCodegen<'_>,
    arm: &HirMatchArm,
    writer: &mut CodeWriter,
    has_default: &mut bool,
    is_enum_subject: bool,
    is_union_subject: bool,
    is_tuple_subject: bool,
    scrutinee: Option<&HirExpression>,
    tail: ArmTail,
) -> Result<(), CodegenError> {
    // `<variant> as whole`: the case label stays the variant's and the whole
    // scrutinee binds to the alias at the top of the arm body.
    let mut whole_alias: Option<radix_lexer::Symbol> = None;
    let mut narrowed_scrutinee_alias: Option<(String, String)> = None;
    if arm.patterns.is_empty() || is_wildcard_only(&arm.patterns) {
        *has_default = true;
        writer.writeln("default:");
    } else if is_tuple_subject {
        // Multi-subject arm: one pattern per subject column of the tuple
        // subject. An or-pattern in any column expands to the Cartesian
        // product of the column alternatives.
        if arm
            .patterns
            .iter()
            .any(|pattern| matches!(pattern, HirPattern::Or(_)))
        {
            let alternatives: Vec<Vec<&HirPattern>> = arm
                .patterns
                .iter()
                .map(|pattern| {
                    let mut alternatives = Vec::new();
                    collect_case_alternatives(pattern, &mut alternatives);
                    alternatives
                })
                .collect();
            let mut selected = Vec::with_capacity(arm.patterns.len());
            let mut first_label = true;
            write_tuple_case_product(
                codegen,
                &arm.patterns,
                &alternatives,
                0,
                &mut selected,
                &mut first_label,
                writer,
            )?;
            writer.writeln(":");
        } else {
            writer.write("case (");
            for (i, pat) in arm.patterns.iter().enumerate() {
                if i > 0 {
                    writer.write(", ");
                }
                write_tuple_column_pattern(codegen, pat, writer)?;
            }
            writer.writeln("):");
        }
    } else if arm.patterns.len() == 1
        && let HirPattern::Or(alternatives) = &arm.patterns[0]
    {
        writer.write("case ");
        let mut first_alternative = true;
        for alternative in alternatives {
            write_case_alternative(codegen, alternative, writer, &mut first_alternative)?;
        }
        writer.writeln(":");
    } else if is_enum_subject
        && arm.patterns.len() == 1
        && let HirPattern::Alias(_, sym, inner) = &arm.patterns[0]
    {
        // A whole-value alias arm: label with the aliased pattern, bind the
        // scrutinee inside the body. The scrutinee is re-read for the
        // binding; enum arm scrutinees are param/local reads.
        write_enum_case_label(codegen, inner, writer)?;
        whole_alias = Some(*sym);
    } else if is_enum_subject
        && arm.patterns.len() == 1
        && let HirPattern::Variant(def_id, ref subpatterns) = arm.patterns[0]
    {
        // Faber enum variant arm — emit `case let .variant(binds):` syntax.
        variants::write_variant_switch_case(codegen, def_id, subpatterns, writer)?;
    } else if is_union_subject
        && arm.patterns.len() == 1
        && let HirPattern::Variant(variant, ref subpatterns) = arm.patterns[0]
    {
        let subject_ty = scrutinee.and_then(|subject| subject.ty).ok_or_else(|| {
            CodegenError::not_yet(
                "Swift union match has no typed subject".to_owned(),
                Vec::new(),
            )
        })?;
        let parent = codegen.variant_parent(variant).ok_or_else(|| {
            CodegenError::not_yet("Swift union variant has no parent".to_owned(), Vec::new())
        })?;
        let member = codegen
            .union_members_for_type(subject_ty)
            .and_then(|members| {
                members
                    .into_iter()
                    .find(|ty| crate::types::enum_def_of_type(codegen, *ty) == Some(parent))
            })
            .ok_or_else(|| {
                CodegenError::not_yet("Swift union variant is not a member".to_owned(), Vec::new())
            })?;
        let (_, case_name) = codegen
            .union_case_for_types(subject_ty, member)
            .ok_or_else(|| {
                CodegenError::not_yet("Swift union variant has no case".to_owned(), Vec::new())
            })?;
        writer.write("case .");
        writer.write(&crate::ident::swift_ident(&case_name));
        writer.write("(");
        variants::write_variant_column_pattern(codegen, variant, subpatterns, writer)?;
        writer.writeln("):");
    } else if is_union_subject
        && arm.patterns.len() == 1
        && let Some((ty, binding)) = match &arm.patterns[0] {
            HirPattern::TypeTest { ty, binding, .. } => Some((*ty, *binding)),
            HirPattern::Family {
                resolved: Some(ty),
                binding,
                ..
            } => Some((*ty, *binding)),
            _ => None,
        }
    {
        let subject_ty = scrutinee.and_then(|subject| subject.ty).ok_or_else(|| {
            CodegenError::not_yet(
                "Swift union match has no typed subject".to_owned(),
                Vec::new(),
            )
        })?;
        narrowed_scrutinee_alias =
            write_union_type_case(codegen, subject_ty, ty, binding, scrutinee, writer)?;
    } else {
        writer.write("case ");
        for (i, pat) in arm.patterns.iter().enumerate() {
            if i > 0 {
                writer.write(", ");
            }
            write_pattern(codegen, pat, writer)?;
        }
        writer.writeln(":");
    }

    let mut body_result = Ok(());
    writer.indented(|writer| {
        if let Some(sym) = whole_alias {
            let Some(scr) = scrutinee else {
                body_result = Err(CodegenError {
                    message: "whole-alias arm has no scrutinee to bind".to_owned(),
                    args: Vec::new(),
                });
                return;
            };
            writer.write("let ");
            writer.write(&prefixed_binding_name(
                BindingKind::Local,
                codegen.resolve_symbol(sym),
            ));
            writer.write(" = ");
            if let Err(e) = generate_expr(codegen, scr, writer) {
                body_result = Err(e);
                return;
            }
            writer.newline();
        }
        if let Some((scrutinee_ident, alias_ident)) = &narrowed_scrutinee_alias {
            writer.write("let ");
            writer.write(scrutinee_ident);
            writer.write(" = ");
            writer.writeln(alias_ident);
            writer.write("_ = ");
            writer.writeln(scrutinee_ident);
        }
        // Arm body is an expression; emit it as a statement.
        // Swift does not fall through, so no explicit break is needed
        // unless the body is empty.
        if tail == ArmTail::ExactDecimal {
            body_result = super::decimal::write_exact_arm_body(codegen, &arm.body, writer);
        } else if let HirExpressionKind::Block(body_block) = &arm.body.kind {
            let start_len = writer.as_str().len();
            body_result = generate_block_stmts(codegen, body_block, writer);
            if body_result.is_ok()
                && whole_alias.is_none()
                && narrowed_scrutinee_alias.is_none()
                && writer.as_str()[start_len..].trim().is_empty()
            {
                writer.writeln("break");
            }
        } else {
            body_result = generate_slot_expr(codegen, &arm.body, writer);
            if body_result.is_ok() {
                writer.newline();
            }
        }
    });
    body_result?;
    Ok(())
}

/// Emit a type-test pattern as the matching associated-value case of a union.
///
/// When both an explicit alias binding and a `Path` scrutinee are present,
/// returns `(scrutinee_ident, alias_ident)` so the arm body also shadows the
/// scrutinee with the narrowed payload.
fn write_union_type_case(
    codegen: &SwiftCodegen<'_>,
    subject_ty: TypeId,
    member_ty: TypeId,
    binding: Option<(radix_hir::DefId, radix_lexer::Symbol)>,
    scrutinee: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<Option<(String, String)>, CodegenError> {
    let Some((_, case_name)) = codegen.union_case_for_types(subject_ty, member_ty) else {
        return Err(CodegenError::not_yet(
            "Swift match type is not a member of its union carrier".to_owned(),
            vec![DiagnosticArg::new("issue", "swift_expr_not_implemented")],
        ));
    };
    let path_scrutinee_ident = match scrutinee {
        Some(HirExpression {
            kind: HirExpressionKind::Path(def_id),
            ..
        }) if !codegen.is_variant_def(*def_id) && !codegen.is_struct_def(*def_id) => {
            Some(codegen.resolve_def(*def_id).into_owned())
        }
        _ => None,
    };
    writer.write("case ");
    if let Some((_, name)) = binding {
        let alias_ident = prefixed_binding_name(BindingKind::Local, codegen.resolve_symbol(name));
        writer.write("let .");
        writer.write(&crate::ident::swift_ident(&case_name));
        writer.write("(");
        writer.write(&alias_ident);
        writer.writeln("):");
        let shadow = path_scrutinee_ident
            .filter(|scrutinee_ident| scrutinee_ident != &alias_ident)
            .map(|scrutinee_ident| (scrutinee_ident, alias_ident));
        return Ok(shadow);
    } else if let Some(scrutinee_ident) = path_scrutinee_ident {
        // Flow-sensitive narrowing: bind the scrutinee name to the unwrapped
        // case payload so bare references inside the arm body see the member type.
        writer.write("let .");
        writer.write(&crate::ident::swift_ident(&case_name));
        writer.write("(");
        writer.write(&scrutinee_ident);
        writer.writeln("):");
    } else {
        writer.write(".");
        writer.write(&crate::ident::swift_ident(&case_name));
        writer.writeln("(_):");
    }
    Ok(None)
}

/// Emit a `case` label for an enum-arm pattern: a variant through the
/// variant switch case, anything else through the generic pattern spelling.
fn write_enum_case_label(
    codegen: &SwiftCodegen<'_>,
    pattern: &HirPattern,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let HirPattern::Variant(def_id, subpatterns) = pattern {
        variants::write_variant_switch_case(codegen, *def_id, subpatterns, writer)
    } else {
        writer.write("case ");
        write_pattern(codegen, pattern, writer)?;
        writer.writeln(":");
        Ok(())
    }
}

/// Emit alternatives in a case label, flattening nested `Or` patterns.
/// Variant alternatives use tuple-column spelling so payload bindings are
/// visible to the shared arm body.
fn write_case_alternative(
    codegen: &SwiftCodegen<'_>,
    pattern: &HirPattern,
    writer: &mut CodeWriter,
    first_alternative: &mut bool,
) -> Result<(), CodegenError> {
    match pattern {
        HirPattern::Or(alternatives) => {
            for alternative in alternatives {
                write_case_alternative(codegen, alternative, writer, first_alternative)?;
            }
        }
        HirPattern::Variant(def_id, subpatterns) => {
            if !*first_alternative {
                writer.write(", ");
            }
            *first_alternative = false;
            variants::write_variant_column_pattern(codegen, *def_id, subpatterns, writer)?;
        }
        other => {
            if !*first_alternative {
                writer.write(", ");
            }
            *first_alternative = false;
            write_pattern(codegen, other, writer)?;
        }
    }
    Ok(())
}

/// Recursively collect the flattened alternatives of one tuple column.
fn collect_case_alternatives<'a>(pattern: &'a HirPattern, output: &mut Vec<&'a HirPattern>) {
    if let HirPattern::Or(alternatives) = pattern {
        for alternative in alternatives {
            collect_case_alternatives(alternative, output);
        }
    } else {
        output.push(pattern);
    }
}

/// Write the Cartesian product of tuple-column alternatives as tuple labels.
fn write_tuple_case_product<'a>(
    codegen: &SwiftCodegen<'_>,
    columns: &[HirPattern],
    alternatives: &[Vec<&'a HirPattern>],
    column: usize,
    selected: &mut Vec<&'a HirPattern>,
    first_label: &mut bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if column == columns.len() {
        writer.write(if *first_label { "case (" } else { ", (" });
        *first_label = false;
        for (index, pattern) in selected.iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            if matches!(columns[index], HirPattern::Or(_)) {
                let mut first_alternative = true;
                write_case_alternative(codegen, pattern, writer, &mut first_alternative)?;
            } else {
                write_tuple_column_pattern(codegen, pattern, writer)?;
            }
        }
        writer.write(")");
        return Ok(());
    }

    for alternative in &alternatives[column] {
        selected.push(alternative);
        write_tuple_case_product(
            codegen,
            columns,
            alternatives,
            column + 1,
            selected,
            first_label,
            writer,
        )?;
        selected.pop();
    }
    Ok(())
}

/// Emit one column of a multi-subject tuple pattern.
///
/// A variant column spells `.Name(let a, _)` (or `.Name` for a unit variant)
/// so its payload bindings stay visible to the arm body. Every other pattern
/// uses the single-subject label spelling, which is also valid in a tuple.
fn write_tuple_column_pattern(
    codegen: &SwiftCodegen<'_>,
    pattern: &HirPattern,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match pattern {
        HirPattern::Variant(def_id, subpatterns) => {
            variants::write_variant_column_pattern(codegen, *def_id, subpatterns, writer)
        }
        HirPattern::Alias(_, sym, inner) if matches!(inner.as_ref(), HirPattern::Wildcard) => {
            writer.write("let ");
            writer.write(&prefixed_binding_name(
                BindingKind::Local,
                codegen.resolve_symbol(*sym),
            ));
            Ok(())
        }
        HirPattern::Alias(..) => Err(CodegenError::not_yet(
            "a multi-subject discerne column cannot bind a name and test a pattern in Swift"
                .to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "swift_multi_subject_alias_pattern_unsupported",
            )],
        )),
        other => write_pattern(codegen, other, writer),
    }
}

/// Whether all patterns in a list are wildcards (maps to `default`).
fn is_wildcard_only(patterns: &[HirPattern]) -> bool {
    !patterns.is_empty() && patterns.iter().all(|p| matches!(p, HirPattern::Wildcard))
}

/// Emit a single pattern as Swift case label text.
fn write_pattern(
    codegen: &SwiftCodegen<'_>,
    pattern: &HirPattern,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match pattern {
        HirPattern::Wildcard => writer.write("_"),
        HirPattern::Literal(lit) => write_literal_pattern(codegen, lit, writer)?,
        HirPattern::NegatedLiteral(lit) => {
            writer.write("-");
            write_literal_pattern(codegen, lit, writer)?;
        }
        HirPattern::Binding(_, sym) => {
            writer.write("let ");
            writer.write(&prefixed_binding_name(
                BindingKind::Local,
                codegen.resolve_symbol(*sym),
            ));
        }
        HirPattern::Alias(_, sym, inner) => {
            writer.write("let ");
            writer.write(&prefixed_binding_name(
                BindingKind::Local,
                codegen.resolve_symbol(*sym),
            ));
            writer.write(" = ");
            write_pattern(codegen, inner, writer)?;
        }
        HirPattern::Variant(def_id, subpatterns) => {
            // Variant patterns with associated values lowered through
            // variants::write_variant_switch_case by write_switch_arm.
            // If we reach here, the arm isn't on a value subject — emit
            // a qualified constructor name as a fallback.
            writer.write(&codegen.variant_qualified_name(*def_id));
            if !subpatterns.is_empty() {
                writer.write("(");
                writer.write("_,".repeat(subpatterns.len()).trim_end_matches(','));
                writer.write(")");
            }
        }
        HirPattern::Or(_) => {
            return Err(CodegenError::not_yet(
                "or-patterns are not supported in nested Swift pattern positions".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "swift_or_pattern_nested_unsupported",
                )],
            ));
        }
        HirPattern::Family { resolved: None, .. } => {
            return Err(CodegenError::not_yet(
                "unresolved family pattern reached Swift codegen".to_owned(),
                Vec::new(),
            ));
        }
        HirPattern::TypeTest { ty, binding, .. }
        | HirPattern::Family {
            resolved: Some(ty),
            binding,
            ..
        } => {
            writer.write("let ");
            if let Some((_, name)) = binding {
                writer.write(&prefixed_binding_name(
                    BindingKind::Local,
                    codegen.resolve_symbol(*name),
                ));
            } else {
                writer.write("_");
            }
            writer.write(" as ");
            writer.write(&crate::types::type_to_swift(codegen, *ty)?);
        }
    }
    Ok(())
}

/// Emit a literal value as a Swift case pattern.
fn write_literal_pattern(
    codegen: &SwiftCodegen<'_>,
    lit: &HirLiteral,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match lit {
        HirLiteral::Int(v) | HirLiteral::IntText { value: v, .. } => writer.write(&v.to_string()),
        // Swift `case` labels are expression patterns (`~=`), so infinity
        // spells as the `Double.infinity` constant; a negated pattern's `-`
        // prefix applies to it unchanged.
        HirLiteral::Infinity => writer.write("Double.infinity"),
        HirLiteral::NaN => writer.write("Double.nan"),
        HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. } if v.is_infinite() => {
            writer.write(if v.is_sign_negative() {
                "-Double.infinity"
            } else {
                "Double.infinity"
            });
        }
        HirLiteral::Float(v) | HirLiteral::FloatText { value: v, .. } => {
            let s = v.to_string();
            writer.write(&s);
            if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                writer.write(".0");
            }
        }
        HirLiteral::Bool(b) => writer.write(if *b { "true" } else { "false" }),
        HirLiteral::String(sym) => {
            let raw = codegen.resolve_symbol(*sym);
            writer.write(&escape_swift_string(raw));
        }
        HirLiteral::Nil => writer.write("nil"),
        HirLiteral::Ascii(_) | HirLiteral::Bytes(_) => {
            super::literal::generate_literal(codegen, lit, writer)?;
        }
        // A value pattern beyond the 64-bit carriers is the `Magnus` literal.
        HirLiteral::BigInt(decimal) => {
            writer.write(&format!("faberMBig({:?})", decimal.as_ref()));
        }
        HirLiteral::Regex(_, _) => {
            return Err(CodegenError::not_yet(
                "Swift switch does not support this literal pattern yet".to_owned(),
                vec![
                    DiagnosticArg::new("issue", "swift_switch_literal_pattern_unsupported"),
                    DiagnosticArg::new("kind", "Regex"),
                ],
            ));
        }
        HirLiteral::JsonValue(_) => {
            return Err(CodegenError::not_yet(
                "Swift switch does not support this literal pattern yet".to_owned(),
                vec![
                    DiagnosticArg::new("issue", "swift_switch_literal_pattern_unsupported"),
                    DiagnosticArg::new("kind", "JsonValor"),
                ],
            ));
        }
    }
    Ok(())
}

/// Escape a string for a Swift string literal token.
fn escape_swift_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            ch => out.push(ch),
        }
    }
    out.push('"');
    out
}

/// Emit a block expression.
///
/// Breakable blocks use `repeat { ... break } while true` so `rumpe` can exit.
/// Non-breakable blocks with a tail value use a closure IIFE so the value is
/// available at the call site.
pub(super) fn generate_block_expr(
    codegen: &SwiftCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if block.breakable.is_some() {
        return write_breakable_block(codegen, block, writer);
    }
    if block.end.is_none()
        && block.expr.is_none()
        && block.discipline == Default::default()
        && matches!(
            block.statements.as_slice(),
            [radix_hir::HirStatement {
                kind: radix_hir::HirStatementKind::Pass,
                ..
            }]
        )
    {
        writer.write("()");
        return Ok(());
    }

    // A single-expression closure returns its expression implicitly; with any
    // preceding statement the tail needs an explicit `return`.
    writer.write("{ ");
    if block.statements.is_empty() {
        let mut result = Ok(());
        writer.indented(|writer| {
            if let Some(expr) = block.expr.as_deref() {
                result = generate_slot_expr(codegen, expr, writer);
            }
        });
        result?;
    } else {
        let mut result = Ok(());
        writer.indented(|writer| {
            for statement in &block.statements {
                if let Err(error) = crate::stmt::generate_stmt(codegen, statement, writer) {
                    result = Err(error);
                    return;
                }
            }
            if let Some(expr) = block.expr.as_deref() {
                writer.write("return ");
                result = if expr
                    .ty
                    .is_some_and(|ty| super::bounded_string::is_bounded(codegen, ty))
                {
                    super::generate_expr_for_dest(codegen, expr, expr.ty, writer)
                } else {
                    generate_expr(codegen, expr, writer)
                };
                writer.newline();
            }
        });
        result?;
    }
    writer.write("}()");
    writer.newline();
    Ok(())
}

/// Emit a breakable block using Swift `repeat { ... } while true`.
fn write_breakable_block(
    codegen: &SwiftCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(route) = codegen.perge_routes().wrapper(block) {
        writer.write(&radix_codegen_shared::hygiene::perge_route(route));
        writer.write(": ");
    }
    writer.writeln("repeat {");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = generate_block_stmts(codegen, block, writer);
    });
    result?;
    // Fallthrough break ensures the loop exits after one pass.
    if radix_codegen_shared::breakable::block_needs_fallthrough_break(block) {
        writer.indented(|writer| {
            writer.writeln("break");
        });
    }
    writer.writeln("} while true");
    Ok(())
}

/// Emit a braced block body: ` {` + indented statements + `}`.
///
/// The opening brace is on the same line as the preceding keyword. The
/// closing brace has no trailing newline — the caller controls spacing.
pub(super) fn write_braced_block(
    codegen: &SwiftCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.writeln(" {");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = generate_block_stmts(codegen, block, writer);
    });
    result?;
    writer.write("}");
    Ok(())
}

/// Emit a `cape ... iace ... mori` block as a Swift `do { try ... } catch { ... }`.
///
/// The body is emitted inside a `do` block with `try` on failable calls.
/// The `cape` clauses become `catch` blocks binding the error value.
pub(super) fn generate_handled_expr(
    codegen: &SwiftCodegen<'_>,
    body: &HirBlock,
    catch: &HirCatch,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.writeln("do {");
    let mut body_result = Ok(());
    let was_err_ty = codegen.replace_current_err_ty(catch.binding_ty);
    writer.indented(|writer| {
        body_result = codegen.within_handler(|| generate_block_stmts(codegen, body, writer));
    });
    codegen.replace_current_err_ty(was_err_ty);
    body_result?;
    writer.writeln("} catch {");
    let mut catch_result = Ok(());
    writer.indented(|writer| {
        write_catch_binding(codegen, catch, writer);
        writer.newline();
        catch_result = generate_block_stmts(codegen, &catch.body, writer);
    });
    catch_result?;
    writer.write("}");
    Ok(())
}

/// Whether `block` references `target` anywhere via a `Path(target)` expression.
fn block_references_def(block: &HirBlock, target: radix_hir::DefId) -> bool {
    struct Finder {
        target: radix_hir::DefId,
        found: bool,
    }
    impl radix_hir::visit::HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if let HirExpressionKind::Path(def_id) = expr.kind
                && def_id == self.target
            {
                self.found = true;
                return;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        target,
        found: false,
    };
    radix_hir::visit::walk_block(&mut finder, block);
    finder.found
}

/// Emit the `catch` clause binding (`let <name> = error`).
///
/// When the caught error type is a primitive (e.g. a thrown textus), the
/// `throw` site wrapped the value in a `FaberRuntimeError` (see the `Throw`
/// arm in the expression dispatcher); the binding must unwrap the payload so
/// the catch body observes the original value, not the wrapper. Nominal
/// error types (structs/enums conforming to `Error`) bind the error directly.
/// When the catch binding is unreferenced in the handler body, emit `_ = ...`
/// so Swift does not warn about an unused immutable binding.
fn write_catch_binding(codegen: &SwiftCodegen<'_>, cape: &HirCatch, writer: &mut CodeWriter) {
    let binding_used = block_references_def(&cape.body, cape.binding_def_id);
    if binding_used {
        let name = prefixed_binding_name(
            BindingKind::Local,
            codegen.resolve_symbol(cape.binding_name),
        );
        writer.write("let ");
        writer.write(&name);
    } else {
        writer.write("_");
    }
    // Peel any alias chain first: an alias of a primitive (e.g. `typus M =
    // string` used as an error channel) is wrapped in `FaberRuntimeError` at
    // the `throw` site exactly like the primitive itself, because the wrapper
    // is chosen by the thrown carrier, not by the alias name.
    let peeled = cape.binding_ty.map(|mut ty| {
        loop {
            match codegen.ty(ty) {
                Type::Alias(_, inner) => ty = *inner,
                other => break other,
            }
        }
    });
    let is_text_or_ignotum = peeled.is_some_and(|ty| {
        matches!(
            ty,
            Type::Primitive(Primitive::String | Primitive::Ascii | Primitive::Unknown)
                | Type::BoundedAscii { .. }
        )
    });
    // Only unwrap when the program imports the FaberRuntime package (a
    // primitive throw exists somewhere, or a regex conversion can throw its
    // construct-id payload) — otherwise the catch binding would
    // dangle-reference a module that is never imported. Text/ignotum errors
    // extract their message via `FaberRuntimeError.message(from:)`; typed
    // non-Error payloads (e.g. `Int`, `Bool`) unwrap via
    // `FaberRuntimeError.unwrap(error, as: T.self)`.
    if codegen.uses_faber_runtime() && is_text_or_ignotum {
        writer.write(" = FaberRuntimeError.message(from: error)");
    } else if let Some(nominal) = cape
        .binding_ty
        .filter(|ty| is_nominal_error_type(codegen, *ty))
    {
        // Swift's catch value is `any Error`; a nominal payload is read back as
        // the declared type so its members are reachable.
        writer.write(" = error as! ");
        if let Ok(spelling) = crate::types::type_to_swift(codegen, nominal) {
            writer.write(&spelling);
        }
    } else if let Some(union_ty) = cape
        .binding_ty
        .filter(|ty| super::is_value_union_type(codegen, *ty))
        && let Some(members) = codegen.union_members_for_type(union_ty)
        && let Some(carrier) = codegen.union_carrier_name_for(&members)
    {
        if binding_used {
            writer.write(": ");
            writer.write(&carrier);
        }
        writer.write(" = { ");
        if codegen.uses_faber_runtime() {
            writer.write("if let _fabu = FaberRuntimeError.tryUnwrap(error, as: ");
            writer.write(&carrier);
            writer.write(".self) { return _fabu }; ");
        } else {
            writer.write("if let _fabu = error as? ");
            writer.write(&carrier);
            writer.write(" { return _fabu }; ");
        }
        for member in &members {
            if let Ok(member_swift) = crate::types::type_to_swift(codegen, *member)
                && let Some(case_name) = codegen.union_member_case_name(&members, *member)
            {
                let case_ident = crate::ident::swift_ident(&case_name);
                if codegen.uses_faber_runtime() {
                    writer.write("if let _fabm = FaberRuntimeError.tryUnwrap(error, as: ");
                    writer.write(&member_swift);
                    writer.write(".self) { return ");
                } else {
                    writer.write("if let _fabm = error as? ");
                    writer.write(&member_swift);
                    writer.write(" { return ");
                }
                writer.write(&carrier);
                writer.write(".");
                writer.write(&case_ident);
                writer.write("(_fabm) }; ");
            }
        }
        writer.write("return error as! ");
        writer.write(&carrier);
        writer.write(" }()");
    } else if codegen.uses_faber_runtime()
        && let Some(binding_ty) = cape.binding_ty
        && let Ok(spelling) = crate::types::type_to_swift(codegen, binding_ty)
    {
        writer.write(" = FaberRuntimeError.unwrap(error, as: ");
        writer.write(&spelling);
        writer.write(".self)");
    } else {
        writer.write(" = error");
    }
}

/// Whether a caught type is a declared class or enum, through aliases.
fn is_nominal_error_type(codegen: &SwiftCodegen<'_>, mut ty: TypeId) -> bool {
    loop {
        match codegen.ty(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Struct(_) | Type::Enum(_) => return true,
            _ => return false,
        }
    }
}

/// Emit a `si` expression with a `cape` (catch) handler.
///
/// Swift `do-catch` does not support `else`, so when an `else` block is
/// present the condition must be evaluated inside the `do` block and the
/// then/else branches become an inner `if`/`else`:
///
/// ```swift
/// do {
///   if try cond {
///     then_block
///   } else {
///     else_block
///   }
/// } catch {
///   ...
/// }
/// ```
///
/// When there is no `else` block the simpler form is used:
///
/// ```swift
/// do { if try cond { then } } catch { ... }
/// ```
pub(super) fn generate_si_with_cape(
    codegen: &SwiftCodegen<'_>,
    cond: &HirExpression,
    then_block: &HirBlock,
    cape: &HirCatch,
    else_block: Option<&HirBlock>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(else_blk) = else_block {
        // F-097: do-catch cannot have an else clause. Wrap then/else inside
        // the do block as an if/else so the catch is the only clause.
        writer.writeln("do {");
        let mut inner_result = Ok(());
        let was_err_ty = codegen.replace_current_err_ty(cape.binding_ty);
        writer.indented(|writer| {
            inner_result = codegen.within_handler(|| {
                writer.write("if try ");
                super::generate_expr_paren_if_closure(codegen, cond, writer)?;
                write_braced_block(codegen, then_block, writer)?;
                writer.write(" else");
                write_braced_block(codegen, else_blk, writer)?;
                writer.newline();
                Ok(())
            });
        });
        codegen.replace_current_err_ty(was_err_ty);
        inner_result?;
        writer.writeln("} catch {");
    } else {
        writer.write("do { if try ");
        let was_err_ty = codegen.replace_current_err_ty(cape.binding_ty);
        let cond_result = codegen.within_handler(|| {
            super::generate_expr_paren_if_closure(codegen, cond, writer)?;
            write_braced_block(codegen, then_block, writer)
        });
        codegen.replace_current_err_ty(was_err_ty);
        cond_result?;
        writer.writeln(" } catch {");
    }
    let mut result = Ok(());
    writer.indented(|writer| {
        write_catch_binding(codegen, cape, writer);
        writer.newline();
        if result.is_ok() {
            result = generate_block_stmts(codegen, &cape.body, writer);
        }
    });
    result?;
    writer.write("}");
    writer.newline();
    Ok(())
}

/// Emit a `conversio` expression (↦) with optional recovery value.
///
/// For conversion targets that can fail (parsing), we emit the conversion
/// inline. If a recovery value is provided, it's used in the error path.
/// In a failable context, errors propagate via `throw`.
pub(crate) fn generate_conversio_expr(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: &radix_hir::HirConversionTarget,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if crate::sermo::is_sermo_expr(codegen, source) {
        return crate::sermo::generate_sermo_conversion(codegen, source, target, recovery, writer);
    }
    // `↦ tensor<…>`: the reference carrier built from the flat source. The
    // ordinary cast fallback (`as!`) could never succeed at runtime.
    if let radix_hir::HirConversionTarget::Type(target_ty) = target
        && super::collection::tensor_from_flat_applies(codegen, source, *target_ty)
    {
        return super::collection::generate_tensor_from_flat(codegen, source, *target_ty, writer);
    }
    // `↦ saturating<W>`: convert to the bare float of the cell's width, then
    // route NaN to the authored `⊥` recovery (else trap with exit 70) and
    // clamp `±∞` / overflow to `±T.greatestFiniteMagnitude` while preserving
    // `-0.0`. Inline.
    if let radix_hir::HirConversionTarget::Type(target_ty) = target
        && let Some(width) = super::exact::saturating_float_cell(codegen, *target_ty)
    {
        let swift_ty = crate::types::type_to_swift(codegen, *target_ty)?;
        let message = format!(
            "NaN does not fit in `saturating<{}>`",
            width.faber_spelling("float")
        );
        if recovery.is_none() {
            codegen.uses_trap_helpers.set(true);
        }
        return super::exact::write_saturating_float_check(
            &swift_ty,
            |writer| generate_conversio_routes(codegen, source, target, params, recovery, writer),
            |writer| {
                if let Some(rec) = recovery {
                    writer.write("return ");
                    generate_expr(codegen, rec, writer)
                } else {
                    writer.write(&format!("faberFail({message:?}, 70)"));
                    Ok(())
                }
            },
            writer,
        );
    }
    // `↦ trapping<W>` (N7e D1, D3): the conversion to the bare float of the
    // cell's width, checked once on its result. A non-finite result takes the
    // authored `⊥` recovery, else traps with `integer overflow`. Inline.
    if let radix_hir::HirConversionTarget::Type(target_ty) = target
        && super::exact::trapping_float_cell(codegen, *target_ty).is_some()
    {
        let swift_ty = crate::types::type_to_swift(codegen, *target_ty)?;
        return super::exact::write_finite_check(
            &swift_ty,
            |writer| generate_conversio_routes(codegen, source, target, params, recovery, writer),
            |writer| {
                if let Some(rec) = recovery {
                    writer.write("return ");
                    generate_expr(codegen, rec, writer)
                } else {
                    writer.write("faberFail(\"integer overflow\", 70)");
                    Ok(())
                }
            },
            writer,
        );
    }
    generate_conversio_routes(codegen, source, target, params, recovery, writer)
}

/// The rounding a float or decimal takes into an integer (`via floor|ceil|
/// half_even|trunc`, need ea7cfde1).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Rounding {
    Floor,
    Ceil,
    HalfEven,
    Trunc,
}

impl Rounding {
    /// The Swift `FloatingPointRoundingRule` case.
    fn rule(self) -> &'static str {
        match self {
            Self::Floor => ".down",
            Self::Ceil => ".up",
            Self::HalfEven => ".toNearestOrEven",
            Self::Trunc => ".towardZero",
        }
    }

    /// The `FaberDec` helper name suffix; half-even is the bare helper.
    pub(super) fn dec_suffix(self) -> &'static str {
        match self {
            Self::Floor => "Floor",
            Self::Ceil => "Ceil",
            Self::HalfEven => "",
            Self::Trunc => "Trunc",
        }
    }
}

/// The rounding hint of a conversion, when its `via` names one.
pub(super) fn rounding_hint(
    codegen: &SwiftCodegen<'_>,
    params: &[radix_lexer::Symbol],
) -> Option<Rounding> {
    params
        .iter()
        .find_map(|param| match codegen.resolve_symbol(*param) {
            "floor" => Some(Rounding::Floor),
            "ceil" => Some(Rounding::Ceil),
            "half_even" => Some(Rounding::HalfEven),
            "trunc" => Some(Rounding::Trunc),
            _ => None,
        })
}

fn instans_precision_digits(precision: radix_types::instant_precision::InstansPrecision) -> u8 {
    match precision {
        radix_types::instant_precision::InstansPrecision::Millis => 3,
        radix_types::instant_precision::InstansPrecision::Micros => 6,
        radix_types::instant_precision::InstansPrecision::Nanos => 9,
    }
}

/// The conversion routes of `↦`, by target; a float cell reads as its bare
/// float here, and the `trapping` check wraps the result in
/// [`generate_conversio_expr`].
fn generate_conversio_routes(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target: &radix_hir::HirConversionTarget,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A `value` source unboxes by the target's tag: strict per case (a
    // `.text` payload never parses into a number), with the `number →
    // float` widening. A failed extraction without `⊥` is the conversion
    // fault; with `⊥` the recovery is the value.
    let source_carries_valor = source.ty.is_some_and(|ty| match codegen.ty(ty) {
        Type::Primitive(Primitive::Value) => true,
        Type::Array(elem) => matches!(codegen.types.get(*elem), Type::Primitive(Primitive::Value)),
        Type::Map(_, value) => {
            matches!(codegen.types.get(*value), Type::Primitive(Primitive::Value))
        }
        _ => false,
    });
    if source_carries_valor && let radix_hir::HirConversionTarget::Type(target_ty) = target {
        if matches!(codegen.ty(*target_ty), Type::Primitive(Primitive::Json)) {
            codegen.uses_trap_helpers.set(true);
            writer.write("({ guard let _fabjson = faberValorToJSON(");
            generate_expr(codegen, source, writer)?;
            writer.write(") else { ");
            if let Some(rec) = recovery {
                writer.write("return ");
                generate_expr(codegen, rec, writer)?;
                writer.write(" }; return _fabjson })()");
            } else {
                writer.write(
                    "faberFail(\"value to json conversion failed\", 65) }; return _fabjson })()",
                );
            }
            return Ok(());
        }
        return write_valor_unbox(codegen, source, *target_ty, recovery, writer);
    }
    let radix_hir::HirConversionTarget::Type(mut target_ty) = *target;
    while let Type::Alias(_, inner) = codegen.ty(target_ty) {
        target_ty = *inner;
    }
    if super::exact::generate_inf_conversio(codegen, source, target_ty, recovery, writer)? {
        return Ok(());
    }
    if super::inf::try_generate_conversio(codegen, source, target_ty, params, recovery, writer)? {
        return Ok(());
    }

    // `genus ↦ json` and `json ↦ genus`: the field-by-field wire conversions.
    if crate::json_genus::try_generate_conversio(codegen, source, target_ty, recovery, writer)? {
        return Ok(());
    }
    if crate::bits::try_decode_bytes_list(
        codegen,
        source,
        target_ty,
        endian_hint(codegen, params),
        recovery,
        writer,
    )? {
        return Ok(());
    }
    validate_conversio_pair(codegen, source, target_ty, params)?;
    if try_generate_early_conversio(codegen, source, target_ty, params, recovery, writer)? {
        return Ok(());
    }
    if try_generate_checked_integer_conversio(codegen, source, target_ty, recovery, writer)? {
        return Ok(());
    }
    if try_generate_float_integer_conversio(codegen, source, target_ty, params, recovery, writer)? {
        return Ok(());
    }

    // For primitive conversion targets that may need parsing, wrap in
    // a do-catch with recovery.
    match codegen.ty(target_ty) {
        Type::SizedNumeric(radix_types::Primitive::Int, target_width)
            if target_width.is_decimal() =>
        {
            generate_decimal_target_conversio(codegen, source, *target_width, recovery, writer)?;
        }
        Type::Option(_)
        | Type::Promise(_)
        | Type::PromiseFailable(_, _)
        | Type::AsyncCursor(_, _) => {
            writer.write("try? ");
            let prev = codegen.in_call_default.replace(true);
            let result = generate_expr(codegen, source, writer);
            codegen.in_call_default.set(prev);
            result?;
        }
        Type::Primitive(radix_types::Primitive::Int | radix_types::Primitive::Signed) => {
            generate_numerus_target_conversio(
                codegen, source, target_ty, params, recovery, writer,
            )?;
        }
        Type::SizedNumeric(..) => {
            generate_sized_numeric_target_conversio(
                codegen, source, target_ty, params, recovery, writer,
            )?;
        }
        Type::ModularWord(_) => {
            generate_modular_word_target_conversio(codegen, source, target_ty, params, writer)?;
        }
        Type::Primitive(Primitive::Value) => {
            // `X ↦ value`: box the source's Swift value; collections walk
            // one level inside the helper.
            write_valor_box(codegen, source, Some(target_ty), writer)?;
        }
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            // `text ↦ instans`: the ISO-8601 parse (fractional seconds
            // accepted); a failed parse is the conversion fault or the `⊥`.
            let target_precision = match codegen.ty(target_ty) {
                Type::SizedInstant(p) => Some(*p),
                _ => None,
            };
            let source_is_text = source
                .ty
                .is_some_and(|ty| matches!(codegen.ty(ty), Type::Primitive(Primitive::String)));
            let source_is_numeric = source.ty.is_some_and(|ty| {
                let mut peeled = codegen.ty(ty);
                while let Type::Alias(_, inner) | Type::Ref(_, inner) = peeled {
                    peeled = codegen.types.get(*inner);
                }
                matches!(
                    peeled,
                    Type::Primitive(Primitive::Int | Primitive::Float)
                        | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
                )
            });
            let source_instans_precision = source.ty.and_then(|ty| {
                let mut peeled = codegen.ty(ty);
                while let Type::Alias(_, inner) | Type::Ref(_, inner) = peeled {
                    peeled = codegen.types.get(*inner);
                }
                match peeled {
                    Type::Primitive(Primitive::Instant) => Some(None),
                    Type::SizedInstant(p) => Some(Some(*p)),
                    _ => None,
                }
            });
            if source_is_text {
                let can_throw = recovery.is_none() && codegen.can_throw();
                if can_throw {
                    codegen.uses_runtime_error.set(true);
                    writer.write("try ");
                }
                if let Some(p) = target_precision {
                    let digits = instans_precision_digits(p);
                    writer.write("({ guard let _fabins = faberSizedInstansParse(");
                    generate_expr(codegen, source, writer)?;
                    writer.write(&format!(", {digits}) else {{ "));
                } else {
                    writer.write("({ guard let _fabins = faberInstansParse(");
                    generate_expr(codegen, source, writer)?;
                    writer.write(") else { ");
                }
                if let Some(rec) = recovery {
                    writer.write("return ");
                    generate_expr(codegen, rec, writer)?;
                    writer.write(" }; return _fabins })()");
                } else if can_throw {
                    writer.write(
                        "throw FaberRuntimeError.error(\"text to instant conversion failed\") }; return _fabins })()",
                    );
                } else {
                    codegen.uses_trap_helpers.set(true);
                    writer.write("faberFail(\"text to instant conversion failed\", 65) }; return _fabins })()");
                }
            } else if source_is_numeric {
                if let Some(p) = target_precision {
                    let digits = instans_precision_digits(p);
                    let units_per_sec = match p {
                        radix_types::instant_precision::InstansPrecision::Millis => "1_000",
                        radix_types::instant_precision::InstansPrecision::Micros => "1_000_000",
                        radix_types::instant_precision::InstansPrecision::Nanos => "1_000_000_000",
                    };
                    let is_fractional = source.ty.is_some_and(|ty| {
                        let mut peeled = codegen.ty(ty);
                        while let Type::Alias(_, inner) | Type::Ref(_, inner) = peeled {
                            peeled = codegen.types.get(*inner);
                        }
                        matches!(
                            peeled,
                            Type::Primitive(Primitive::Float)
                                | Type::SizedNumeric(Primitive::Float, _)
                        )
                    });
                    if is_fractional {
                        writer.write("FaberSizedInstans.fromEpochUnits(Double(");
                        generate_expr(codegen, source, writer)?;
                        writer.write(&format!("), {units_per_sec}, digits: {digits})"));
                    } else {
                        writer.write("FaberSizedInstans.fromIntegerUnits(");
                        generate_expr(codegen, source, writer)?;
                        writer.write(&format!(", {units_per_sec}, digits: {digits})"));
                    }
                } else {
                    writer.write("Date(timeIntervalSince1970: Double(");
                    generate_expr(codegen, source, writer)?;
                    writer.write("))");
                }
            } else if let Some(src_prec) = source_instans_precision {
                match (src_prec, target_precision) {
                    (None, None) => generate_expr(codegen, source, writer)?,
                    (None, Some(dp)) => {
                        let digits = instans_precision_digits(dp);
                        writer.write("FaberSizedInstans(sec: Int64(floor((");
                        generate_expr(codegen, source, writer)?;
                        writer.write(&format!(
                            ").timeIntervalSince1970)), nsec: 0, digits: {digits})"
                        ));
                    }
                    (Some(_), None) => {
                        writer.write("Date(timeIntervalSince1970: Double((");
                        generate_expr(codegen, source, writer)?;
                        writer.write(").wholeSeconds))");
                    }
                    (Some(sp), Some(dp)) => {
                        let dst_digits = instans_precision_digits(dp);
                        if dst_digits != instans_precision_digits(sp) {
                            writer.write("(");
                            generate_expr(codegen, source, writer)?;
                            writer.write(&format!(").truncated(toDigits: {dst_digits})"));
                        } else {
                            generate_expr(codegen, source, writer)?;
                        }
                    }
                }
            } else {
                return write_conversion_fallback(codegen, source, target_ty, recovery, writer);
            }
        }
        Type::SaturatingWord(_) => {
            // A float source rounds first (its `via` hint), then the slot's
            // clamp applies: `f ↦ saturating<u8> via floor`. Integer sources
            // stay on the checked route above (D11.1).
            let swift_ty = crate::types::type_to_swift(codegen, target_ty)?;
            if float_conversio_source(codegen, source) && recovery.is_none() {
                // A float source rounds first (its `via` hint), then the
                // slot's clamp applies: `f ↦ saturating<u8> via floor`.
                write_float_rounded_word(codegen, source, params, "clamping:", &swift_ty, writer)?;
            } else {
                // Integer sources and `⇥`-recovering conversions stay on the
                // checked route (D11.1: range-checks, never clamps).
                return write_conversion_fallback(codegen, source, target_ty, recovery, writer);
            }
        }
        Type::Primitive(radix_types::Primitive::Float | radix_types::Primitive::Bool) => {
            generate_scalar_target_conversio(codegen, source, target_ty, recovery, writer)?;
        }
        Type::Primitive(radix_types::Primitive::String) => {
            let source_instans = source.ty.and_then(|ty| match codegen.ty(ty) {
                Type::Primitive(Primitive::Instant) => Some(None),
                Type::SizedInstant(p) => Some(Some(*p)),
                _ => None,
            });
            if let Some(precision) = source_instans {
                match precision {
                    None => {
                        writer.write("faberInstansText(");
                        generate_expr(codegen, source, writer)?;
                        writer.write(")");
                    }
                    Some(p) => {
                        writer.write("faberSizedInstansText(");
                        generate_expr(codegen, source, writer)?;
                        writer.write(&format!(", {})", instans_precision_digits(p)));
                    }
                }
            } else {
                generate_textus_target_conversio(codegen, source, target_ty, recovery, writer)?;
            }
        }
        Type::Primitive(Primitive::Json) => {
            // JSON accepts only an object root. Dynamic conversion validates
            // both the root tag and every nested JSON-compatible value.
            if source
                .ty
                .is_some_and(|ty| matches!(codegen.ty(ty), Type::Primitive(Primitive::Json)))
            {
                generate_expr(codegen, source, writer)?;
            } else {
                return write_conversion_fallback(codegen, source, target_ty, recovery, writer);
            }
        }
        Type::Primitive(radix_types::Primitive::Bytes) => {
            generate_octeti_target_conversio(codegen, source, target_ty, writer)?;
        }
        Type::Primitive(radix_types::Primitive::Ascii) => {
            generate_ascii_target_conversio(codegen, source, target_ty, recovery, writer)?;
        }
        Type::BoundedAscii { .. } => {
            generate_bounded_ascii_target_conversio(codegen, source, target_ty, recovery, writer)?;
        }
        Type::BoundedString { .. } => {
            generate_bounded_textus_target_conversio(codegen, source, target_ty, recovery, writer)?;
        }
        Type::Primitive(radix_types::Primitive::Regex) => {
            generate_regex_target_conversio(codegen, source, target_ty, writer)?;
        }
        Type::Cursor(element) => {
            if conversio_list_element(codegen, source).is_some() {
                let elem_swift = crate::types::type_to_swift(codegen, *element)?;
                let ret_ty = format!("FaberSyncGenerator<{elem_swift}>");
                let mut body_writer = CodeWriter::new();
                body_writer.write("let _fabcursor = ");
                generate_expr(codegen, source, &mut body_writer)?;
                body_writer.write(&format!(
                    "; return {ret_ty} {{ _fabyield in for _fabitem in _fabcursor {{ if !_fabyield(_fabitem) {{ break }} }} }}"
                ));
                write_effect_propagating_iife(&ret_ty, &body_writer.finish(), writer);
            } else {
                write_conversion_fallback(codegen, source, target_ty, recovery, writer)?;
            }
        }
        Type::Array(_) | Type::BoundedArray { .. } | Type::BoundedBytes { .. } | Type::Set(_) => {
            generate_collection_target_conversio(
                codegen, source, target_ty, params, recovery, writer,
            )?;
        }
        _ => write_conversion_fallback(codegen, source, target_ty, recovery, writer)?,
    }

    Ok(())
}

/// Emit the `number` target `conversion` arm.
fn generate_numerus_target_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match codegen.ty(target_ty) {
        Type::Primitive(radix_types::Primitive::Int | radix_types::Primitive::Signed) => {
            // Check if source is bool → emit (source ? 1 : 0).
            let source_is_bool = source.ty.is_some_and(|ty| {
                matches!(
                    codegen.ty(ty),
                    Type::Primitive(radix_types::Primitive::Bool)
                )
            });
            // Check if source is already numeric → direct cast.
            // Bivalens is excluded: Int(Bool) is not valid in Swift.
            if source_is_bool {
                writer.write("(");
                generate_expr(codegen, source, writer)?;
                writer.write(" ? 1 : 0)");
            } else if decimal_source_width(codegen, source).is_some() {
                // D11.7: a decimal rounds half-even to an integer.
                let suffix = rounding_hint(codegen, params).map_or("", Rounding::dec_suffix);
                writer.write(&format!("Int(faberDecToInt{suffix}("));
                super::decimal::write_dec(codegen, source, writer)?;
                writer.write("))");
            } else if let Some(optional) = numeric_conversio_source(codegen, source) {
                write_numeric_source(codegen, source, optional, "Int", writer)?;
            } else if !params.is_empty() || recovery.is_some() {
                write_numeric_conversio(codegen, source, recovery, target_ty, "Int", writer)?;
            } else {
                // No `⊥` default: keep the failed parse loud instead of
                // inventing a silent default (the old `?? 0`). The parse and
                // the range check carry the runner's two distinct words.
                write_textus_numerus_parse(
                    codegen,
                    source,
                    "Int",
                    I64_BOUNDS.0,
                    I64_BOUNDS.1,
                    writer,
                )?;
            }
        }
        _ => {
            return Err(CodegenError {
                message: "conversion target route mismatch".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// Emit the sized-numeric target `conversion` arm.
fn generate_sized_numeric_target_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match codegen.ty(target_ty) {
        Type::SizedNumeric(..) => {
            if source.ty.is_some_and(|ty| is_b8_list(codegen, ty))
                && endian_hint(codegen, params).is_some()
            {
                return generate_bytes_endian_numeric_conversio(
                    codegen, source, target_ty, params, recovery, writer,
                );
            }
            // decimal-widths D5: decimal source → sized integer/float rounds
            // half-even (d→i) or divides by the scale (d→float).
            if decimal_source_width(codegen, source).is_some() {
                if matches!(
                    codegen.ty(target_ty),
                    Type::SizedNumeric(Primitive::Float, _)
                ) {
                    let swift_ty = crate::types::type_to_swift(codegen, target_ty)?;
                    if swift_ty != "Double" {
                        writer.write(&format!("{swift_ty}("));
                        super::decimal::write_dec_f64(codegen, source, writer)?;
                        writer.write(")");
                    } else {
                        super::decimal::write_dec_f64(codegen, source, writer)?;
                    }
                } else {
                    let suffix = rounding_hint(codegen, params).map_or("", Rounding::dec_suffix);
                    writer.write("Int64(");
                    writer.write(&format!("faberDecToInt{suffix}("));
                    super::decimal::write_dec(codegen, source, writer)?;
                    writer.write("))");
                }
                return Ok(());
            }
            // S7-U4 stdlib surface: conversions to fixed-width numeric types
            // (`octet`, `int<u8>`, `i32 via hex`, `float<f32>`, …). The
            // sized Swift carrier (`UInt8`, `Int32`, …) is used directly so
            // the value is never silently widened to `Int`.
            let swift_ty = crate::types::type_to_swift(codegen, target_ty)?;
            let source_is_bool = source.ty.is_some_and(|ty| {
                matches!(
                    codegen.ty(ty),
                    Type::Primitive(radix_types::Primitive::Bool)
                )
            });
            if source_is_bool {
                writer.write("(");
                generate_expr(codegen, source, writer)?;
                writer.write(" ? 1 : 0)");
            } else if let Some(optional) = numeric_conversio_source(codegen, source) {
                write_numeric_source(codegen, source, optional, &swift_ty, writer)?;
            } else if let Some(radix) = radix_of_params(codegen, params) {
                // Radix-parameterized parse (`"ff" ↦ i32 via hex` →
                // `Int32("ff", radix: 16)`).
                if let Some(rec) = recovery {
                    writer.write(&swift_ty);
                    writer.write("(");
                    generate_expr(codegen, source, writer)?;
                    writer.write(&format!(", radix: {radix}) ?? "));
                    generate_expr(codegen, rec, writer)?;
                } else {
                    let message = "text to integer conversion failed".to_owned();
                    write_conversion_or_abort(
                        codegen,
                        source,
                        &format!("{swift_ty}("),
                        &format!(", radix: {radix})"),
                        &message,
                        writer,
                    )?;
                }
            } else {
                write_numeric_conversio(codegen, source, recovery, target_ty, &swift_ty, writer)?;
            }
        }
        _ => {
            return Err(CodegenError {
                message: "conversion target route mismatch".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// Emit the modular-word target `conversion` arm.
fn generate_modular_word_target_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match codegen.ty(target_ty) {
        Type::ModularWord(_) => {
            // S7-U5: conversion to a modular-word carrier uses the fixed-width
            // initializer (identity for a same-width word, numeric coercion
            // otherwise) — never a Swift `as!` cast, which traps at runtime
            // for unrelated integer codegen.types.
            let swift_ty = crate::types::type_to_swift(codegen, target_ty)?;
            if float_conversio_source(codegen, source) {
                // A float source rounds first (its `via` hint), then the
                // word's wrap applies: `f ↦ wrapping<u8> via floor`.
                write_float_rounded_word(
                    codegen,
                    source,
                    params,
                    "truncatingIfNeeded:",
                    &swift_ty,
                    writer,
                )?;
            } else if let Some(optional) = numeric_conversio_source(codegen, source) {
                write_numeric_source(codegen, source, optional, &swift_ty, writer)?;
            } else {
                generate_expr(codegen, source, writer)?;
                writer.write(" as! ");
                writer.write(&swift_ty);
            }
        }
        _ => {
            return Err(CodegenError {
                message: "conversion target route mismatch".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// Emit the scalar target `conversion` arm.
fn generate_scalar_target_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match codegen.ty(target_ty) {
        Type::Primitive(radix_types::Primitive::Float) => {
            let source_is_bool = source.ty.is_some_and(|ty| {
                matches!(
                    codegen.ty(ty),
                    Type::Primitive(radix_types::Primitive::Bool)
                )
            });
            if source_is_bool {
                writer.write("(");
                generate_expr(codegen, source, writer)?;
                writer.write(" ? 1.0 : 0.0)");
            } else if decimal_source_width(codegen, source).is_some() {
                super::decimal::write_dec_f64(codegen, source, writer)?;
            } else {
                write_numeric_conversio(codegen, source, recovery, target_ty, "Double", writer)?;
            }
        }
        Type::Primitive(radix_types::Primitive::Bool) => {
            // Numeric → bivalens: non-zero is truthy.
            let source_is_numeric = source.ty.is_some_and(|ty| {
                matches!(
                    codegen.ty(ty),
                    Type::Primitive(radix_types::Primitive::Int | radix_types::Primitive::Float,)
                        | Type::SizedNumeric(_, _)
                )
            });
            if source_is_numeric {
                writer.write("(");
                generate_expr(codegen, source, writer)?;
                writer.write(" != 0)");
            } else {
                write_bool_conversio(codegen, source, recovery, writer)?;
            }
        }
        // SC-008: text(expr) → String(describing: expr)
        // bytes → text: UTF-8 decode via String(data: ..., encoding: .utf8)
        _ => {
            return Err(CodegenError {
                message: "conversion target route mismatch".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// Emit the `text` target `conversion` arm.
fn generate_textus_target_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match codegen.ty(target_ty) {
        Type::Primitive(radix_types::Primitive::String) => {
            let source_is_text = source.ty.is_some_and(|ty| {
                matches!(
                    codegen.ty(ty),
                    Type::Primitive(radix_types::Primitive::String) | Type::BoundedString { .. }
                )
            });
            let source_is_byte_list = source.ty.is_some_and(|ty| is_b8_list(codegen, ty));
            let source_is_octeti = source_is_byte_list
                || source.ty.is_some_and(|ty| {
                    matches!(
                        codegen.ty(ty),
                        Type::Primitive(radix_types::Primitive::Bytes)
                    )
                });
            // `ascii` / `ascii<N>` (incl. the `ascii<1>` text element) are
            // `[UInt8]` on the Swift surface: decode the bytes, never
            // `describing:` the array.
            let source_is_ascii = source.ty.is_some_and(|ty| {
                matches!(
                    codegen.ty(ty),
                    Type::Primitive(radix_types::Primitive::Ascii) | Type::BoundedAscii { .. }
                )
            });
            if source_is_text {
                generate_expr(codegen, source, writer)?;
            } else if source_is_ascii {
                writer.write("String(decoding: ");
                generate_expr(codegen, source, writer)?;
                writer.write(", as: UTF8.self)");
            } else if source_is_octeti {
                // Data → String: decode UTF-8 with recovery fallback.
                // Without `⊥` default a failed decode stays loud; the old
                // `!` force-unwrap crashed with a generic optional-unwrap
                // message and hid the failure.
                // A `list<b8>` is `[UInt8]` (so is a window of one, an
                // `Array` slice copy); `String(data:)` takes `Data`, so the
                // bytes are rewrapped.
                let (open, close) = ("String(data: Data(", "), encoding: .utf8)");
                if let Some(rec) = recovery {
                    writer.write("(");
                    writer.write(open);
                    generate_expr(codegen, source, writer)?;
                    writer.write(close);
                    writer.write(" ?? ");
                    generate_expr(codegen, rec, writer)?;
                    writer.write(")");
                } else {
                    write_conversion_or_abort(
                        codegen,
                        source,
                        open,
                        close,
                        "list<b8> to text conversion failed",
                        writer,
                    )?;
                }
            } else if decimal_source_width(codegen, source).is_some() {
                // D2.6: a decimal renders in its shortest form.
                super::decimal::write_display(codegen, source, writer)?;
            } else {
                super::write_string_describing(codegen, source, writer)?;
            }
        }
        // SC-008: bytes(expr) → Data(expr.utf8) for text sources,
        // Data(expr) for byte-array sources (ascii / bytes).
        _ => {
            return Err(CodegenError {
                message: "conversion target route mismatch".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// Emit the `bytes` target `conversion` arm.
fn generate_octeti_target_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match codegen.ty(target_ty) {
        Type::Primitive(radix_types::Primitive::Bytes) => {
            let source_is_textus = source.ty.is_some_and(|ty| {
                matches!(
                    codegen.ty(ty),
                    Type::Primitive(radix_types::Primitive::String) | Type::BoundedString { .. }
                )
            });
            if source_is_textus {
                writer.write("Data(");
                generate_expr(codegen, source, writer)?;
                writer.write(".utf8)");
            } else {
                // For ascii ([UInt8]) and bytes (Data) sources, direct Data init.
                writer.write("Data(");
                generate_expr(codegen, source, writer)?;
                writer.write(")");
            }
        }
        // SC-008: ascii target — decode from text (String → [UInt8]) or bytes (Data → [UInt8]).
        _ => {
            return Err(CodegenError {
                message: "conversion target route mismatch".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// Emit the `ascii` target `conversion` arm.
fn generate_ascii_target_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match codegen.ty(target_ty) {
        Type::Primitive(radix_types::Primitive::Ascii) => {
            let source_is_textus = source.ty.is_some_and(|ty| {
                matches!(
                    codegen.ty(ty),
                    Type::Primitive(radix_types::Primitive::String) | Type::BoundedString { .. }
                )
            });
            let source_is_octeti = source.ty.is_some_and(|ty| {
                is_b8_list(codegen, ty)
                    || matches!(
                        codegen.ty(ty),
                        Type::Primitive(radix_types::Primitive::Bytes)
                    )
            });
            // ASCII validation: every byte must be < 128, as the Rust lane's
            // `Ascii::try_from_textus` / `try_from_bytes` check. The source
            // is bound once so side effects are not evaluated twice.
            if source_is_textus {
                write_ascii_narrowing(
                    codegen,
                    source,
                    ".utf8",
                    recovery,
                    "text to ascii conversion failed",
                    writer,
                )?;
            } else if source_is_octeti {
                write_ascii_narrowing(
                    codegen,
                    source,
                    "",
                    recovery,
                    "list<b8> to ascii conversion failed",
                    writer,
                )?;
            } else {
                // Identity or unknown source.
                generate_expr(codegen, source, writer)?;
            }
        }
        // `↦ ascii<N>` (D7): the `[UInt8]` carrier takes the bytes of an
        // `ascii` / `ascii<M>` source after a length check against `N` at
        // the store. A source longer than `N` takes the authored `⊥`
        // recovery, else traps (fail closed, no truncation).
        _ => {
            return Err(CodegenError {
                message: "conversion target route mismatch".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// Emit the bounded-`ascii` target `conversion` arm.
fn generate_bounded_ascii_target_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match codegen.ty(target_ty) {
        Type::BoundedAscii { capacity } => {
            let capacity = match codegen.types.get_index(*capacity) {
                radix_types::IndexExpr::Literal(n) => *n,
                _ => {
                    return Err(CodegenError::not_yet("a bounded ascii conversion with a symbolic capacity is not supported in the Swift backend"
                            .to_owned(), vec![DiagnosticArg::new(
                            "issue",
                            "swift_bounded_ascii_symbolic_capacity_unsupported",
                        )]));
                }
            };
            let source_is_ascii = source.ty.is_some_and(|ty| {
                matches!(
                    codegen.ty(ty),
                    Type::Primitive(radix_types::Primitive::Ascii) | Type::BoundedAscii { .. }
                )
            });
            if !source_is_ascii {
                return Err(CodegenError::not_yet("a conversion into a bounded ascii cell from this source is not supported in the Swift backend"
                        .to_owned(), vec![DiagnosticArg::new(
                        "issue",
                        "swift_bounded_ascii_conversion_unsupported",
                    )]));
            }
            writer.write("({ let ");
            writer.write(CONVERSIO_TEMP);
            writer.write(" = ");
            generate_expr(codegen, source, writer)?;
            writer.write(&format!("; if {CONVERSIO_TEMP}.count > {capacity} {{ "));
            if let Some(rec) = recovery {
                writer.write("return ");
                generate_expr(codegen, rec, writer)?;
            } else {
                writer.write(&format!(
                    // The runner's shared bounded-ascii conversion failure (class 65).
                    "faberFail(\"ascii to bounded ascii conversion failed\", 65)"
                ));
            }
            writer.write(&format!(" }}; return {CONVERSIO_TEMP} }})()"));
        }
        // `↦ string<N>`: the `String` carrier takes the scalars of a `text`
        // / `string<M>` source after a scalar-count check against `N` at the
        // store. A longer source takes the authored `⊥` recovery, else traps
        // (fail closed, no truncation).
        _ => {
            return Err(CodegenError {
                message: "conversion target route mismatch".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// Emit the bounded-`text` target `conversion` arm.
fn generate_bounded_textus_target_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match codegen.ty(target_ty) {
        Type::BoundedString { capacity } => {
            let radix_types::IndexExpr::Literal(capacity) = codegen.types.get_index(*capacity)
            else {
                return Err(CodegenError::not_yet("a bounded text conversion with a symbolic capacity is not supported in the Swift backend"
                        .to_owned(), vec![DiagnosticArg::new(
                        "issue",
                        "swift_bounded_textus_symbolic_capacity_unsupported",
                    )]));
            };
            let source_is_text = source.ty.is_some_and(|ty| {
                matches!(
                    codegen.ty(ty),
                    Type::Primitive(radix_types::Primitive::String) | Type::BoundedString { .. }
                )
            });
            if !source_is_text {
                return Err(CodegenError::not_yet("a conversion into a bounded text cell from this source is not supported in the Swift backend"
                        .to_owned(), vec![DiagnosticArg::new(
                        "issue",
                        "swift_bounded_textus_conversion_unsupported",
                    )]));
            }
            writer.write("({ let ");
            writer.write(CONVERSIO_TEMP);
            writer.write(" = ");
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(
                "; if {CONVERSIO_TEMP}.unicodeScalars.count > {capacity} {{ "
            ));
            if let Some(rec) = recovery {
                writer.write("return ");
                super::generate_expr_for_dest(codegen, rec, Some(target_ty), writer)?;
            } else {
                writer.write(&format!(
                    // The runner's shared bounded-text conversion failure (class 65).
                    "faberFail(\"text to bounded text conversion failed\", 65)"
                ));
            }
            writer.write(&format!(
                " }}; return FaberBoundedString({CONVERSIO_TEMP}) }})()"
            ));
        }
        // `↦ regex` compiles the pattern once, here (RD-1): the runtime's
        // `Regex.compile` throws a construct-id payload for a pattern the
        // dialect rejects. A handler body catches it (`try`); directly in
        // `main` with no handler it aborts (`try!`). An `ascii` carrier is
        // `[UInt8]` on the Swift surface, so its pattern text is the decoded
        // bytes — never an `as!` cast, which traps at runtime.
        _ => {
            return Err(CodegenError {
                message: "conversion target route mismatch".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// Emit the `regex` target `conversion` arm.
fn generate_regex_target_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match codegen.ty(target_ty) {
        Type::Primitive(radix_types::Primitive::Regex) => {
            let try_keyword = if codegen.in_call_default.get() {
                ""
            } else {
                let Some(try_keyword) = codegen.throwing_call_try() else {
                    return Err(CodegenError::not_yet("a regex conversion whose failure no frame can carry (no handler, `main` or `⇥` function surrounds it) is not emitted by Swift codegen"
                            .to_owned(), vec![DiagnosticArg::new(
                            "issue",
                            "swift_regex_conversion_propagation_unsupported",
                        )]));
                };
                try_keyword
            };
            writer.write(try_keyword);
            writer.write(&crate::types::runtime_spelling(&REGEX_COMPILE)?);
            writer.write("(");
            if source.ty.is_some_and(|ty| {
                matches!(
                    codegen.ty(ty),
                    Type::Primitive(radix_types::Primitive::Ascii) | Type::BoundedAscii { .. }
                )
            }) {
                writer.write("String(decoding: ");
                generate_expr(codegen, source, writer)?;
                writer.write(", as: UTF8.self)");
            } else {
                generate_expr(codegen, source, writer)?;
            }
            writer.write(")");
        }
        // `string ↦ list<b8>` is the UTF-8 encode; `ascii`/`list<b8>` are
        // already `[UInt8]` and pass through (never an `as!` cast, which
        // traps at runtime).
        _ => {
            return Err(CodegenError {
                message: "conversion target route mismatch".to_owned(),
                args: Vec::new(),
            });
        }
    }
    Ok(())
}

/// Emit collection target conversions, checking bounded-list length at the store.
fn generate_collection_target_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if try_generate_numeric_list_conversio(codegen, source, target_ty, recovery, writer)? {
        return Ok(());
    }
    let mut target_shape = target_ty;
    while let Type::Alias(_, inner) = codegen.ty(target_shape) {
        target_shape = *inner;
    }
    if let Type::BoundedArray { capacity, .. } | Type::BoundedBytes { capacity } =
        codegen.ty(target_shape)
    {
        let radix_types::IndexExpr::Literal(capacity) = codegen.types.get_index(*capacity) else {
            return Err(CodegenError::not_yet("a bounded list conversion with a symbolic capacity is not supported in the Swift backend"
                    .to_owned(), vec![DiagnosticArg::new(
                    "issue",
                    "swift_bounded_array_symbolic_capacity_unsupported",
                )]));
        };
        codegen.uses_trap_helpers.set(true);
        let mut body = CodeWriter::new();
        body.write("let _fabbounded = ");
        generate_collection_target_value(
            codegen,
            source,
            target_shape,
            params,
            recovery,
            &mut body,
        )?;
        body.write(&format!("; if _fabbounded.count > {capacity} {{ "));
        if let Some(recovery) = recovery {
            body.write("return ");
            generate_expr(codegen, recovery, &mut body)?;
        } else {
            let message = if matches!(codegen.ty(target_shape), Type::BoundedBytes { .. }) {
                radix_runtime_contract::trap::text::BYTES_TO_BOUNDED_FAILED
            } else {
                radix_runtime_contract::trap::text::LIST_TO_BOUNDED_FAILED
            };
            body.write(&format!("faberFail(\"{message}\", 70)"));
        }
        body.write(" }; return _fabbounded");
        let body = body.finish();
        if collection::swift_expr_escaping_effects(&body) == (false, false) {
            writer.write(&format!("({{ {body} }})()"));
        } else {
            let swift = type_to_swift(codegen, target_shape)?;
            write_effect_propagating_iife(&swift, &body, writer);
        }
        return Ok(());
    }
    generate_collection_target_value(codegen, source, target_shape, params, recovery, writer)
}

/// Convert numeric list elements individually; Swift array casts do not perform
/// numeric conversion. Capacity and element failures share the same recovery.
fn try_generate_numeric_list_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    fn list_parts(
        codegen: &SwiftCodegen<'_>,
        mut ty: radix_types::TypeId,
    ) -> Option<(radix_types::TypeId, Option<radix_types::IndexId>)> {
        while let Type::Alias(_, inner) | Type::Ref(_, inner) = codegen.ty(ty) {
            ty = *inner;
        }
        match codegen.ty(ty) {
            Type::Array(element) => Some((*element, None)),
            Type::BoundedArray { element, capacity } => Some((*element, Some(*capacity))),
            _ => None,
        }
    }
    fn numeric(codegen: &SwiftCodegen<'_>, ty: radix_types::TypeId) -> Option<bool> {
        match codegen.ty(ty) {
            Type::Primitive(radix_types::Primitive::Int | radix_types::Primitive::Signed) => {
                Some(false)
            }
            Type::Primitive(radix_types::Primitive::Unsigned) => Some(true),
            Type::SizedNumeric(radix_types::Primitive::Int, width) if width.is_fixed_int() => {
                Some(false)
            }
            Type::Primitive(radix_types::Primitive::Float) => Some(true),
            Type::SizedNumeric(
                radix_types::Primitive::Float,
                radix_types::NumericWidth::F16
                | radix_types::NumericWidth::F32
                | radix_types::NumericWidth::F64,
            ) => Some(true),
            Type::Alias(_, inner) | Type::Ref(_, inner) => numeric(codegen, *inner),
            _ => None,
        }
    }
    let Some((source_element, _)) = source.ty.and_then(|ty| list_parts(codegen, ty)) else {
        return Ok(false);
    };
    let Some((target_element, capacity)) = list_parts(codegen, target_ty) else {
        return Ok(false);
    };
    if codegen.types.equals(source_element, target_element) {
        return Ok(false);
    }
    let (Some(source_float), Some(target_float)) = (
        numeric(codegen, source_element),
        numeric(codegen, target_element),
    ) else {
        return Ok(false);
    };
    let swift_ty = crate::types::type_to_swift(codegen, target_element)?;
    let throws = codegen.can_throw();
    if throws {
        codegen.uses_runtime_error.set(true);
        writer.write("try ");
    }
    codegen.uses_trap_helpers.set(true);
    writer.write("({ ()");
    if throws {
        writer.write(" throws");
    }
    writer.write(&format!(" -> [{swift_ty}] in let _fabsource = "));
    generate_expr(codegen, source, writer)?;
    let fail =
        |writer: &mut CodeWriter, message: &str, exit_code: u8| -> Result<(), CodegenError> {
            if let Some(rec) = recovery {
                writer.write("return ");
                generate_expr(codegen, rec, writer)?;
            } else if throws {
                writer.write(&format!("throw FaberRuntimeError.error({message:?})"));
            } else {
                writer.write(&format!("faberFail({message:?}, {exit_code})"));
            }
            Ok(())
        };
    writer.write(&format!(
        "; var _fabresult: [{swift_ty}] = []; for _fabitem in _fabsource {{ "
    ));
    if let Some(width) = super::exact::saturating_float_cell(codegen, target_element) {
        let message = format!(
            "NaN does not fit in `saturating<{}>`",
            width.faber_spelling("float")
        );
        writer.write(&format!(
            "let _fabvalue = {swift_ty}(_fabitem); if _fabvalue.isNaN {{ "
        ));
        if let Some(rec) = recovery {
            writer.write("return ");
            generate_expr(codegen, rec, writer)?;
        } else {
            writer.write(&format!("faberFail({message:?}, 70)"));
        }
        writer.write(&format!(
            " }}; if _fabvalue < -{swift_ty}.greatestFiniteMagnitude {{ _fabresult.append(-{swift_ty}.greatestFiniteMagnitude) }} else if _fabvalue > {swift_ty}.greatestFiniteMagnitude {{ _fabresult.append({swift_ty}.greatestFiniteMagnitude) }} else {{ _fabresult.append(_fabvalue) }}"
        ));
    } else if target_float {
        writer.write(&format!("_fabresult.append({swift_ty}(_fabitem))"));
    } else {
        writer.write(&format!(
            "guard let _fabvalue = {swift_ty}(exactly: _fabitem"
        ));
        if source_float {
            writer.write(".rounded(.towardZero)");
        }
        writer.write(") else { ");
        fail(
            writer,
            if capacity.is_some() {
                "list to bounded list conversion failed"
            } else {
                // The runner's shared contract words for a failing unbounded numeric
                // list element (CLIF and the interpreter raise `valor ↦ lista` failed).
                "value to list conversion failed"
            },
            65,
        )?;
        writer.write(" }; _fabresult.append(_fabvalue)");
    }
    writer.write(" }");
    if let Some(capacity) = capacity {
        let radix_types::IndexExpr::Literal(capacity) = codegen.types.get_index(capacity) else {
            return Err(CodegenError::not_yet(
                "symbolic numeric list capacity".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "swift_bounded_array_symbolic_capacity_unsupported",
                )],
            ));
        };
        writer.write(&format!("; if _fabresult.count > {capacity} {{ "));
        fail(writer, "list to bounded list conversion failed", 65)?;
        writer.write(" }");
    }
    writer.write("; return _fabresult })()");
    Ok(true)
}

/// Emit the carrier conversion underlying a list/set target, before any capacity check.
fn generate_collection_target_value(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(codegen.ty(target_ty), Type::BoundedBytes { .. })
        && let Some(hint) = endian_hint(codegen, params)
        && try_generate_numeric_endian_bytes(codegen, source, hint, writer)?
    {
        return Ok(());
    }
    if let Type::BoundedArray { element, .. } = codegen.ty(target_ty)
        && let Some(source_ty) = source.ty
        && let Some(mapping) = crate::bits::list_reinterpretation(codegen, source_ty, *element)
    {
        writer.write("(");
        generate_expr(codegen, source, writer)?;
        writer.write(").map { ");
        writer.write(mapping);
        writer.write(" }");
        return Ok(());
    }
    let target_element = match codegen.ty(target_ty) {
        Type::Array(element) | Type::BoundedArray { element, .. } => Some(*element),
        _ => None,
    };
    // `matrix<E, shape>` stores the same row-major flat cells as a tensor.
    // Any static shape (square or not) is that buffer; the shape is not
    // re-nested.
    let matrix_element =
        super::collection::matrix_type_parts(codegen, source.ty).map(|(element, _)| element);
    let source_flat_element =
        super::collection::tensor_element_type(codegen, source.ty).or(matrix_element);
    if let (Some(target_element), Some(source_element)) = (target_element, source_flat_element)
        && (codegen.types.equals(target_element, source_element)
            || (is_byte_element(codegen, target_element)
                && is_byte_element(codegen, source_element)))
    {
        // Tensor and matrix carriers store row-major flat elements in
        // `.data`; materialize that buffer as the corresponding Faber list.
        generate_expr(codegen, source, writer)?;
        writer.write(".data");
        return Ok(());
    }
    // A matrix whose element does not match the list declines by name. The
    // `as! [T]` fallback compiles and then traps: `FaberMatrix` is not an
    // `Array`.
    if matrix_element.is_some()
        && matches!(
            codegen.ty(target_ty),
            Type::Array(_) | Type::BoundedArray { .. }
        )
    {
        return Err(crate::types::not_yet("Matrix"));
    }

    match codegen.ty(target_ty) {
        Type::BoundedBytes { .. } => {
            let source_ty = source
                .ty
                .map(|ty| codegen.ty(codegen.types.peel_access_marker(ty).1));
            match source_ty {
                Some(Type::Primitive(Primitive::Bytes)) => {
                    writer.write("Array(");
                    generate_expr(codegen, source, writer)?;
                    writer.write(")");
                }
                Some(Type::Primitive(Primitive::String) | Type::BoundedString { .. }) => {
                    writer.write("Array((");
                    generate_expr(codegen, source, writer)?;
                    writer.write(").utf8)");
                }
                Some(
                    Type::Primitive(Primitive::Ascii)
                    | Type::BoundedAscii { .. }
                    | Type::BoundedBytes { .. },
                ) => {
                    generate_expr(codegen, source, writer)?;
                }
                _ if source.ty.is_some_and(|ty| is_b8_list(codegen, ty)) => {
                    generate_expr(codegen, source, writer)?;
                }
                _ => return Err(crate::types::not_yet("conversion to bounded byte list")),
            }
        }
        Type::Array(_) | Type::BoundedArray { .. }
            if is_b8_list(codegen, target_ty)
                && source.ty.is_some_and(|ty| {
                    is_b8_list(codegen, ty)
                        || matches!(
                            codegen.ty(ty),
                            Type::Primitive(
                                radix_types::Primitive::String | radix_types::Primitive::Ascii
                            ) | Type::BoundedAscii { .. }
                        )
                }) =>
        {
            let source_is_textus = source.ty.is_some_and(|ty| {
                matches!(
                    codegen.ty(ty),
                    Type::Primitive(radix_types::Primitive::String)
                )
            });
            if source_is_textus {
                writer.write("Array(");
                generate_expr(codegen, source, writer)?;
                writer.write(".utf8)");
            } else {
                generate_expr(codegen, source, writer)?;
            }
        }
        Type::Array(_) | Type::BoundedArray { .. }
            if source.ty.is_some_and(|ty| {
                matches!(
                    codegen.ty(ty),
                    Type::Primitive(radix_types::Primitive::Bytes) | Type::BoundedBytes { .. }
                )
            }) =>
        {
            // `bytes ↦ list<u8>`: `bytes` is a Foundation `Data`, so the
            // element list is a one-pass `Array(data)` copy — a `Data as! [UInt8]`
            // cast fails at run time.
            writer.write("Array(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        Type::Array(element) | Type::BoundedArray { element, .. }
            if source
                .ty
                .is_some_and(|ty| matches!(codegen.ty(ty), Type::Map(_, _))) =>
        {
            // `tabula<K, V> ↦ list<T>`: the target element type picks the
            // projection (keys when `T` is `K`, else values — the Rust and
            // runner law). Never an `as!` cast, which traps at runtime.
            let keys = source.ty.is_some_and(
                |ty| matches!(codegen.ty(ty), Type::Map(key, _) if codegen.types.equals(*key, *element)),
            );
            writer.write("Array(");
            generate_expr(codegen, source, writer)?;
            writer.write(if keys { ".keys)" } else { ".values)" });
        }
        Type::Array(_) | Type::BoundedArray { .. }
            if source
                .ty
                .is_some_and(|ty| matches!(codegen.ty(ty), Type::Set(_))) =>
        {
            // `copia<T> ↦ list<T>` materializes a copy (unordered); a bare
            // `as!` between `Set` and `Array` is a compile error.
            writer.write("Array(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        Type::Array(element) | Type::BoundedArray { element, .. }
            if source
                .ty
                .and_then(|ty| super::cursor_element_type(codegen, ty))
                .is_some_and(|item| codegen.types.equals(item, *element)) =>
        {
            // `cursor<T> ↦ lista<T>` materializes every yield in order;
            // the cursor value itself stays lazy until this conversion.
            writer.write("Array(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        Type::Set(_)
            if source.ty.is_some_and(|ty| {
                matches!(codegen.ty(ty), Type::Array(_) | Type::BoundedArray { .. })
            }) =>
        {
            // `list<T> ↦ copia<T>` dedupes into a new `Set`.
            writer.write("Set(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        Type::BoundedArray { capacity, .. }
            if source.ty.is_some_and(|ty| {
                matches!(codegen.ty(ty), Type::Array(_) | Type::BoundedArray { .. })
            }) =>
        {
            // `lista<T> ↦ list<T, size N>` checks the source length when the
            // conversion runs: a source that fits converts unchanged, a
            // longer source takes the recovery. The native carrier keeps the
            // values; only the count gate is added. An uncaught overflow
            // traps with the conversion's own wording in the conversion
            // class.
            let radix_types::IndexExpr::Literal(capacity) = codegen.types.get_index(*capacity)
            else {
                return Err(CodegenError::not_yet("a bounded list conversion with a symbolic capacity is not supported in the Swift backend"
                        .to_owned(), vec![DiagnosticArg::new(
                        "issue",
                        "swift_bounded_lista_symbolic_capacity_unsupported",
                    )]));
            };
            writer.write("({ let _fabboundsrc = ");
            generate_expr(codegen, source, writer)?;
            if let Some(rec) = recovery {
                writer.write("; return _fabboundsrc.count <= ");
                writer.write(&capacity.to_string());
                writer.write(" ? _fabboundsrc : ");
                generate_expr(codegen, rec, writer)?;
            } else {
                // `faberFail` is `Never`, so the guard is a statement, not a
                // ternary arm: Swift rejects mixed `[T]` / `Never` branches.
                codegen.uses_trap_helpers.set(true);
                writer.write("; if _fabboundsrc.count > ");
                writer.write(&capacity.to_string());
                writer.write(
                    " { faberFail(\"list to bounded list conversion failed\", 65) }; return _fabboundsrc",
                );
            }
            writer.write(" })()");
        }
        _ => return write_conversion_fallback(codegen, source, target_ty, recovery, writer),
    }
    Ok(())
}

/// Emit the ordinary direct-cast or recovering conversion fallback.
fn write_conversion_fallback(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // A tensor target reached the cast fallback: no row lowered it, and the
    // cast compiles yet can only fail at runtime, so decline by name instead.
    if super::collection::is_tensor_type(codegen, target_ty) {
        return Err(crate::types::not_yet("Tensor"));
    }
    if let Some(rec) = recovery {
        writer.write("(");
        generate_expr(codegen, source, writer)?;
        writer.write(" as? ");
        writer.write(&crate::types::type_to_swift(codegen, target_ty)?);
        writer.write(") ?? ");
        generate_expr(codegen, rec, writer)?;
    } else {
        generate_expr(codegen, source, writer)?;
        writer.write(" as! ");
        writer.write(&crate::types::type_to_swift(codegen, target_ty)?);
    }
    Ok(())
}

/// The Faber-facing name of a conversion target for the `value to …`
/// conversion fault text.
fn valor_target_name(codegen: &SwiftCodegen<'_>, target_ty: TypeId) -> Option<&'static str> {
    Some(match codegen.ty(target_ty) {
        Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned) => "integer",
        Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::Inf) => "integer",
        Type::Primitive(Primitive::Float) => "float",
        Type::Primitive(Primitive::String) => "text",
        Type::Primitive(Primitive::Bool) => "bool",
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => "instant",
        Type::Array(_) => "list",
        Type::Map(_, _) => "map",
        _ => return None,
    })
}

/// Emit a `value ↦ T` extraction: the typed getter, the target's Swift
/// initializer, and the failure shape (`⊥` default or conversion fault).
fn write_valor_unbox(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let (getter, init): (&str, Option<&str>) = match codegen.ty(target_ty) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => ("faberValorN", Some("Int")),
        Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::Inf) => {
            ("faberValorMagnus", None)
        }
        Type::Primitive(Primitive::Float) => ("faberValorF", None),
        Type::Primitive(Primitive::String) => ("faberValorS", None),
        Type::Primitive(Primitive::Bool) => ("faberValorB", None),
        Type::Primitive(Primitive::Instant) => ("faberValorD", None),
        Type::SizedInstant(precision) => match precision {
            radix_types::instant_precision::InstansPrecision::Millis => ("faberValorSizedD3", None),
            radix_types::instant_precision::InstansPrecision::Micros => ("faberValorSizedD6", None),
            radix_types::instant_precision::InstansPrecision::Nanos => ("faberValorSizedD9", None),
        },
        Type::Array(_) => ("faberValorL", None),
        Type::Map(_, _) => ("faberValorM", None),
        _ => {
            if valor_target_name(codegen, target_ty).is_none() {
                return Err(CodegenError::not_yet(
                    "Swift does not lower a valor extraction into this target".to_owned(),
                    vec![DiagnosticArg::new("issue", "swift_valor_unsupported")],
                ));
            }
            ("faberValorN", None)
        }
    };
    let fail_text = format!(
        "value to {} conversion failed",
        valor_target_name(codegen, target_ty).unwrap_or("value")
    );
    codegen.uses_trap_helpers.set(true);
    // A value-carrier collection source ([FaberValor] / [String: FaberValor])
    // is already the getter's shape: bind it directly.
    let source_is_collection = source
        .ty
        .is_some_and(|ty| matches!(codegen.ty(ty), Type::Array(_) | Type::Map(_, _)));
    if source_is_collection {
        writer.write("({ let _fabval = ");
        generate_expr(codegen, source, writer)?;
        writer.write("; ");
        if let Some(rec) = recovery {
            match codegen.ty(target_ty) {
                Type::Array(elem) => {
                    let elem_swift = crate::types::type_to_swift(codegen, *elem)?;
                    let (elem_getter, elem_init) = element_extraction(codegen, *elem)?;
                    writer.write(&format!("var _fabparsed: [{elem_swift}] = []; for el in _fabval {{ guard let u = {elem_getter}(el) else {{ return "));
                    generate_expr(codegen, rec, writer)?;
                    writer.write(&format!(
                        " }}; _fabparsed.append({elem_init}(u)) }}; return _fabparsed"
                    ));
                }
                Type::Map(key, value) => {
                    let key_swift = crate::types::type_to_swift(codegen, *key)?;
                    let value_swift = crate::types::type_to_swift(codegen, *value)?;
                    let (value_getter, value_init) = element_extraction(codegen, *value)?;
                    writer.write(&format!("var _fabparsed: [{key_swift}: {value_swift}] = [:]; for (key, el) in _fabval {{ guard let u = {value_getter}(el) else {{ return "));
                    generate_expr(codegen, rec, writer)?;
                    writer.write(&format!(
                        " }}; _fabparsed[key] = {value_init}(u) }}; return _fabparsed"
                    ));
                }
                _ => {
                    writer.write("return _fabval");
                }
            }
            writer.write(" })()");
            return Ok(());
        }
        writer.write("return ");
        let collection_init: Option<String> = match codegen.ty(target_ty) {
            Type::Array(elem) => {
                let elem_swift = crate::types::type_to_swift(codegen, *elem)?;
                let (elem_getter, elem_init) = element_extraction(codegen, *elem)?;
                let fail_text = format!(
                    "value to {} conversion failed",
                    valor_target_name(codegen, target_ty).unwrap_or("value")
                );
                Some(format!(
                    "_fabval.map {{ el in guard let u = {elem_getter}(el) else {{ faberFail(\"{fail_text}\", 65) }}; return {elem_init}(u) }} as [{elem_swift}]"
                ))
            }
            Type::Map(key, value) => {
                let key_swift = crate::types::type_to_swift(codegen, *key)?;
                let value_swift = crate::types::type_to_swift(codegen, *value)?;
                let (value_getter, value_init) = element_extraction(codegen, *value)?;
                let fail_text = format!(
                    "value to {} conversion failed",
                    valor_target_name(codegen, target_ty).unwrap_or("value")
                );
                Some(format!(
                    "_fabval.mapValues {{ el in guard let u = {value_getter}(el) else {{ faberFail(\"{fail_text}\", 65) }}; return {value_init}(u) }} as [{key_swift}: {value_swift}]"
                ))
            }
            _ => None,
        };
        if let Some(expr) = collection_init {
            writer.write(&expr);
        } else {
            writer.write("_fabval");
        }
        writer.write(" })()");
        return Ok(());
    }
    let catchable_failure = codegen.in_call_default.get() || codegen.at_read_try() == "try ";
    if catchable_failure {
        codegen.uses_runtime_error.set(true);
        if !codegen.in_call_default.get() {
            writer.write("try ");
        }
    }
    if matches!(
        codegen.ty(target_ty),
        Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::Inf)
    ) {
        if catchable_failure {
            writer.write("({ () throws -> Magnus in guard let _fabval = ");
        } else {
            writer.write("({ () -> Magnus in guard let _fabval = ");
        }
    } else {
        writer.write("({ guard let _fabval = ");
    }
    writer.write(getter);
    writer.write("(");
    codegen.within_throwing_closure(|| generate_expr(codegen, source, writer))?;
    writer.write(") else { ");
    if let Some(rec) = recovery {
        writer.write("return ");
        generate_expr(codegen, rec, writer)?;
        writer.write(" }; return ");
        match init {
            Some(init_ty) => writer.write(&format!("{init_ty}(_fabval)")),
            None => writer.write("_fabval"),
        }
        writer.write(" })()");
        return Ok(());
    }
    if catchable_failure {
        writer.write(&format!(
            "throw FaberRuntimeError.error({fail_text:?}) }}; return "
        ));
    } else {
        writer.write(&format!("faberFail({fail_text:?}, 65) }}; return "));
    }
    // A collection target maps its elements strictly: one element that
    // fails the tag fails the whole conversion (the runner's per-element
    // strictness).
    let collection_init: Option<String> = match codegen.ty(target_ty) {
        Type::Array(elem) => {
            let elem_swift = crate::types::type_to_swift(codegen, *elem)?;
            let (elem_getter, elem_init) = element_extraction(codegen, *elem)?;
            Some(format!(
                "_fabval.map {{ el in guard let u = {elem_getter}(el) else {{ faberFail(\"{fail_text}\", 65) }}; return {elem_init}(u) }} as [{elem_swift}]"
            ))
        }
        Type::Map(key, value) => {
            let key_swift = crate::types::type_to_swift(codegen, *key)?;
            let value_swift = crate::types::type_to_swift(codegen, *value)?;
            let (value_getter, value_init) = element_extraction(codegen, *value)?;
            Some(format!(
                "_fabval.mapValues {{ el in guard let u = {value_getter}(el) else {{ faberFail(\"{fail_text}\", 65) }}; return {value_init}(u) }} as [{key_swift}: {value_swift}]"
            ))
        }
        _ => None,
    };
    if let Some(expr) = collection_init {
        writer.write(&expr);
        writer.write(" })()");
        return Ok(());
    }
    match init {
        Some(init_ty) => writer.write(&format!("{init_ty}(_fabval)")),
        None => writer.write("_fabval"),
    }
    writer.write(" })()");
    Ok(())
}

/// The typed getter and Swift initializer for one element extraction out of
/// a value collection: the scalar tags unwrap directly.
fn element_extraction(
    codegen: &SwiftCodegen<'_>,
    elem_ty: TypeId,
) -> Result<(&'static str, String), CodegenError> {
    Ok(match codegen.ty(elem_ty) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => ("faberValorN", "Int".to_owned()),
        Type::Primitive(Primitive::Float) => ("faberValorF", "Double".to_owned()),
        Type::Primitive(Primitive::String) => ("faberValorS", "String".to_owned()),
        Type::Primitive(Primitive::Bool) => ("faberValorB", "Bool".to_owned()),
        _ => {
            return Err(CodegenError::not_yet(
                "Swift does not lower this valor collection element".to_owned(),
                vec![DiagnosticArg::new("issue", "swift_valor_unsupported")],
            ));
        }
    })
}

/// Emit a `X ↦ value` boxing: the source's Swift value walks one level of
/// collections inside `faberValorBox`. A collection-of-value destination is
/// already the unwrapped carrier, so its elements box directly.
pub(crate) fn write_valor_box(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    dest: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let dest_carries = dest.is_some_and(|ty| match codegen.ty(ty) {
        Type::Array(elem) => matches!(codegen.types.get(*elem), Type::Primitive(Primitive::Value)),
        Type::Map(_, value) => {
            matches!(codegen.types.get(*value), Type::Primitive(Primitive::Value))
        }
        _ => false,
    });
    if dest_carries {
        if matches!(dest.map(|ty| codegen.ty(ty)), Some(Type::Map(_, _))) {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(" as [String: Any]).mapValues { faberValorBox($0) }");
        } else {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(" as [Any]).map { faberValorBox($0) }");
        }
        return Ok(());
    }
    writer.write("faberValorBox(");
    generate_expr(codegen, source, writer)?;
    writer.write(")");
    Ok(())
}

/// Reject list conversions for which Swift has no correct byte representation.
fn validate_conversio_pair(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
) -> Result<(), CodegenError> {
    // A width-changing `list<bN>` decode or encode goes through the byte
    // stream; no Swift arm implements it (need 6a13d711).
    radix_codegen_shared::reject_list_width_decode(
        codegen.types,
        source.ty,
        target_ty,
        radix_codegen_shared::hints::endian_hint(params, |param| {
            radix_codegen_shared::hints::classify(codegen.resolve_symbol(*param))
        })
        .is_some(),
        "swift",
    )?;
    // `list<b16> ↦ string` (UTF-16 decode), `list<b32> ↦ string` (UTF-32)
    // and the encodes have no Swift arm: the describing and forced-cast
    // fallbacks are wrong programs. The 8-bit pair is the `bytes` (en
    // `bytes`) conversion and keeps its UTF-8 emission.
    if !source.ty.is_some_and(|source_ty| {
        radix_codegen_shared::is_byte_text_conversion(codegen.types, source_ty, target_ty)
    }) {
        radix_codegen_shared::reject_list_text_conversion(
            codegen.types,
            source.ty,
            target_ty,
            "swift",
        )?;
    }

    Ok(())
}

/// Emit the tensor-family crossings `matrix ↦ tensor`, `tensor ↦ matrix` and
/// `tensor ↦ vector` (Ruling 16; `vector ↦ tensor` rides the list arm above).
/// The checker admits a pair only when the element matches and the static
/// extents equal the source carrier's dimensions, so these constructions
/// cannot fail at runtime and need no throwing channel.
fn try_generate_tensor_family_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    let Some(source_ty) = source.ty else {
        return Ok(false);
    };
    // `matrix<T, [R, C]> ↦ tensor<T, [R, C]>`: the matrix carrier already
    // stores row-major cells, and its own rows and cols supply the shape.
    if let Type::Tensor(element, _) = codegen.ty(target_ty)
        && let Some((source_element, _)) = collection::matrix_type_parts(codegen, Some(source_ty))
    {
        if !codegen.types.equals(*element, source_element) {
            return Err(crate::types::not_yet("Tensor"));
        }
        writer.write("({ let _fabmatrix = ");
        generate_expr(codegen, source, writer)?;
        writer.write("; return FaberTensor<");
        writer.write(&type_to_swift(codegen, *element)?);
        writer.write(">(data: _fabmatrix.data, shape: [_fabmatrix.rows, _fabmatrix.cols]) })()");
        return Ok(true);
    }
    // `tensor<T, [R, C]> ↦ matrix<T, [R, C]>`: the flat cells and the
    // tensor's own shape become the matrix carrier's data, rows and cols.
    if let Type::Matrix(element, _) = codegen.ty(target_ty)
        && let Some((source_element, _)) = collection::tensor_type_parts(codegen, source_ty)
    {
        if !codegen.types.equals(*element, source_element) {
            return Err(crate::types::not_yet("Matrix"));
        }
        writer.write("({ let _fabtensor = ");
        generate_expr(codegen, source, writer)?;
        writer.write("; return FaberMatrix<");
        writer.write(&type_to_swift(codegen, *element)?);
        writer.write(
            ">(data: _fabtensor.data, rows: _fabtensor.shape[0], cols: _fabtensor.shape[1]) })()",
        );
        return Ok(true);
    }
    // `tensor<T, [n]> ↦ vector<T, n>`: the rank-one flat cells are the Swift
    // array itself.
    if let Type::Vector(element, _) = codegen.ty(target_ty)
        && let Some((source_element, _)) = collection::tensor_type_parts(codegen, source_ty)
    {
        if !codegen.types.equals(*element, source_element) {
            return Err(crate::types::not_yet("Vector"));
        }
        writer.write("(");
        generate_expr(codegen, source, writer)?;
        writer.write(".data)");
        return Ok(true);
    }
    // `tensor<E, shape> ↦ tensor<T, shape>`: the cells convert elementwise
    // and the carrier keeps its shape. An equal-element pair declines here
    // only by element mismatch; identity is not an admitted conversion.
    if let Type::Tensor(target_element, _) = codegen.ty(target_ty)
        && let Some((source_element, _)) = collection::tensor_type_parts(codegen, source_ty)
    {
        let target_swift = type_to_swift(codegen, *target_element)?;
        let source_swift = type_to_swift(codegen, source_element)?;
        if source_swift != target_swift
            && (!is_tensor_numeric_type(codegen, source_element)
                || !is_tensor_numeric_type(codegen, *target_element))
        {
            return Err(crate::types::not_yet("Tensor"));
        }
        writer.write("(");
        generate_expr(codegen, source, writer)?;
        if source_swift != target_swift {
            writer.write(".mapCells { ");
            writer.write(&target_swift);
            writer.write("($0) }");
        }
        writer.write(")");
        return Ok(true);
    }
    Ok(false)
}

/// Emit the `lista ↦ vector<E, n>` and `lista ↦ matrix<E, [R, C]>`
/// materializations. The checker admits a pair only when the elements match
/// (a literal adopts the target element) and the cell count fits the
/// target's static dimensions, so the construction cannot fail.
fn try_generate_list_materializatio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: TypeId,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // `lista<E> ↦ vector<E, n>`: the Swift vector is a plain array. A pair
    // outside the numeric element map keeps the ordinary fallback emission.
    if let Type::Vector(target_element, _) = codegen.ty(target_ty)
        && let Some(source_element) = conversio_list_element(codegen, source)
    {
        let source_swift = type_to_swift(codegen, source_element)?;
        let target_swift = type_to_swift(codegen, *target_element)?;
        if source_swift != target_swift
            && (!is_tensor_numeric_type(codegen, source_element)
                || !is_tensor_numeric_type(codegen, *target_element))
        {
            return Ok(false);
        }
        writer.write("(");
        generate_expr(codegen, source, writer)?;
        if source_swift != target_swift {
            writer.write(".map { ");
            writer.write(&target_swift);
            writer.write("($0) }");
        }
        writer.write(")");
        return Ok(true);
    }
    // `lista ↦ matrix<E, [R, C]>`: the shared carrier emitter flattens a
    // row-wise source and reads the static dimensions. A matrix source is
    // not a materialization, and a parametric shape has no runtime
    // dimensions on this route: both keep the ordinary fallback emission.
    if matches!(codegen.ty(target_ty), Type::Matrix(_, _))
        && conversio_list_element(codegen, source).is_some()
        && collection::matrix_type_parts(codegen, source.ty).is_none()
    {
        let dims_static = collection::matrix_type_parts(codegen, Some(target_ty))
            .is_some_and(|(_, shape)| collection::matrix_shape_dimensions(codegen, shape).is_ok());
        if !dims_static {
            return Ok(false);
        }
        collection::generate_matrix_from_source(codegen, source, target_ty, writer)?;
        return Ok(true);
    }
    Ok(false)
}

fn conversio_list_element(codegen: &SwiftCodegen<'_>, source: &HirExpression) -> Option<TypeId> {
    let mut ty = source.ty?;
    loop {
        ty = codegen.types.peel_access_marker(ty).1;
        match codegen.ty(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Array(element) | Type::BoundedArray { element, .. } => return Some(*element),
            // A vector is flat row-major storage too, so `vector<T, n> ↦
            // tensor<T, [n]>` rides the same list arm.
            Type::Vector(element, _) => return Some(*element),
            _ => return None,
        }
    }
}

fn is_tensor_numeric_type(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        codegen.ty(ty),
        Type::Primitive(Primitive::Int | Primitive::Float)
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
    )
}

fn write_tensor_conversio_try_prefix(codegen: &SwiftCodegen<'_>, writer: &mut CodeWriter) -> bool {
    codegen.uses_runtime_error.set(true);
    if codegen.in_call_default.get() {
        return false;
    }
    let prefix = codegen.at_read_try();
    let unhandled = prefix == "try! ";
    if unhandled {
        codegen.uses_try_bang.set(true);
        codegen.uses_trap_helpers.set(true);
        writer.write("faberTryBang { try ");
    } else {
        writer.write(prefix);
    }
    unhandled
}

/// Emit conversions handled before ordinary target-type conversions.
fn try_generate_early_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if let Type::Array(element) = codegen.ty(target_ty)
        && let Some(source_ty) = source.ty
        && let Some(mapping) = crate::bits::list_reinterpretation(codegen, source_ty, *element)
    {
        writer.write("(");
        generate_expr(codegen, source, writer)?;
        writer.write(").map { ");
        writer.write(mapping);
        writer.write(" }");
        return Ok(true);
    }
    // A raw-bits side reinterprets the pattern at one width; other pairs
    // decline by name.
    if crate::bits::try_generate_bits_conversio(codegen, source, target_ty, writer)? {
        return Ok(true);
    }
    if collection::try_generate_sparsa_conversion(codegen, source, target_ty, writer)? {
        return Ok(true);
    }
    // Route C (AEU-5): bounded `list<T, size N> ↦ tensor<T, [N]> [⊥ fill]`.
    // Snapshots the live prefix and pads slots len..N with `fill` (or the
    // numeric zero of `T` when no `⊥` default is authored). Only applies when
    // the requested tensor shape is the matching 1-D literal `[N]`; other
    // shapes fall through to the checked `fromList` conversion.
    if let Type::Tensor(tensor_elem, tensor_shape) = codegen.ty(target_ty)
        && let Some((source_elem, capacity)) = bounded_array_parts(codegen, source)
        && codegen.types.equals(source_elem, *tensor_elem)
        && let Some(bound) = matching_1d_tensor_capacity(codegen, *tensor_shape, capacity)
    {
        let elem_swift = crate::types::type_to_swift(codegen, *tensor_elem)?;
        let mut body_writer = CodeWriter::new();
        body_writer.write(&format!("let _fabpad: [{elem_swift}] = "));
        generate_expr(codegen, source, &mut body_writer)?;
        body_writer.write(&format!("; let _fabfill: {elem_swift} = "));
        if let Some(fill) = recovery {
            generate_expr(codegen, fill, &mut body_writer)?;
        } else {
            body_writer.write(numeric_zero_literal(codegen, *tensor_elem)?);
        }
        body_writer.write(&format!(
            "; return FaberTensor<{elem_swift}>(data: _fabpad + Array(repeating: _fabfill, count: Swift.max(0, {bound} - _fabpad.count)), shape: [{bound}])"
        ));
        let ret_ty = format!("FaberTensor<{elem_swift}>");
        write_effect_propagating_iife(&ret_ty, &body_writer.finish(), writer);
        return Ok(true);
    }

    // `lista<T> ↦ tensor<T, shape>` materializes the dense row-major
    // carrier. A byte list is not a numeric tensor conversion: that bulk
    // reinterpretation remains refused by name below.
    if let Type::Tensor(element, shape) = codegen.ty(target_ty)
        && let Some(source_element) = conversio_list_element(codegen, source)
    {
        if matches!(
            codegen.ty(source_element),
            Type::Primitive(Primitive::Bytes)
        ) {
            return Err(CodegenError::not_yet(
                "octeti to tensor conversio is not emitted by Swift codegen".to_owned(),
                vec![DiagnosticArg::new(
                    "issue",
                    "swift_list_b8_to_tensor_unsupported",
                )],
            ));
        }
        let source_swift = crate::types::type_to_swift(codegen, source_element)?;
        let target_swift = crate::types::type_to_swift(codegen, *element)?;
        if source_swift != target_swift
            && (!is_tensor_numeric_type(codegen, source_element)
                || !is_tensor_numeric_type(codegen, *element))
        {
            return Err(crate::types::not_yet("Tensor"));
        }
        // A target shape with exactly one inferable extent rides the holed
        // `fromList(data:holedShape:)` route, whose runtime pins the hole from
        // the flat count. Two or more holes stay underdetermined however many
        // elements arrive; the conversion refuses by name. Zero holes leave
        // the emit unchanged.
        let shape_holes = collection::tensor_shape_hole_count(codegen, *shape);
        if shape_holes > 1 {
            return Err(crate::types::not_yet("Tensor"));
        }
        let unhandled = if recovery.is_none() {
            write_tensor_conversio_try_prefix(codegen, writer)
        } else {
            writer.write("(try? ");
            false
        };
        writer.write("FaberTensor<");
        writer.write(&target_swift);
        writer.write(">.fromList(data: ");
        generate_expr(codegen, source, writer)?;
        if source_swift != target_swift {
            writer.write(".map { ");
            writer.write(&target_swift);
            writer.write("($0) }");
        }
        if shape_holes == 1 {
            writer.write(", holedShape: ");
            collection::write_tensor_holed_shape_literal(codegen, *shape, writer)?;
        } else {
            writer.write(", shape: ");
            collection::write_tensor_shape_literal(codegen, *shape, writer)?;
        }
        writer.write(")");
        if let Some(fallback) = recovery {
            // `try?` must wrap only the throwing conversion; otherwise Swift
            // propagates optionality through `??` and leaves the whole result
            // optional despite the fallback value.
            writer.write(") ?? ");
            generate_expr(codegen, fallback, writer)?;
        } else if unhandled {
            writer.write(" }");
        }
        return Ok(true);
    }
    // `bytes ↦ tensor<E, [shape]> via le|be` (bulk typed reinterpretation) has
    // no Swift emit arm: the pair declines by name.
    if matches!(codegen.ty(target_ty), Type::Tensor(_, _))
        && source.ty.is_some_and(|ty| {
            matches!(
                codegen.ty(ty),
                Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. }
            )
        })
    {
        return Err(CodegenError::not_yet(
            "octeti to tensor conversio is not emitted by Swift codegen".to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "swift_list_b8_to_tensor_unsupported",
            )],
        ));
    }
    // Ruling 16 family crossings: `matrix ↦ tensor`, `tensor ↦ matrix` and
    // `tensor ↦ vector`. (`vector ↦ tensor` rides the list arm above: the
    // Swift vector is already flat row-major storage.)
    if try_generate_tensor_family_conversio(codegen, source, target_ty, writer)? {
        return Ok(true);
    }
    // `lista ↦ vector` and `lista ↦ matrix` materializations.
    if try_generate_list_materializatio(codegen, source, target_ty, writer)? {
        return Ok(true);
    }
    // D10.6: `littera` text rows and the `code` hint.
    if super::littera_conversion::try_generate_littera_conversio(
        codegen, source, target_ty, params, recovery, writer,
    )? {
        return Ok(true);
    }
    // Ruling 24: into `wrapping<W>` / `saturating<W>` the exact source value
    // reduces or clamps; it never fails, so no recovery applies.
    if let Some(source_kind) = super::exact::word_conversio_source(codegen, source, target_ty) {
        return super::exact::generate_word_conversio(
            codegen,
            source,
            target_ty,
            source_kind,
            rounding_hint(codegen, params),
            writer,
        )
        .map(|()| true);
    }
    // A computed integer root converts from its exact value, not narrowed.
    if super::exact::try_generate_exact_root_conversio(
        codegen, source, target_ty, recovery, writer,
    )? {
        return Ok(true);
    }
    Ok(false)
}

/// Emit trapping/saturating integer conversions that use exact range checks.
fn try_generate_checked_integer_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // D11.1: into or out of `saturatus<W>` range-checks (never clamps). The
    // fixed-width initializer traps natively; `⇥` recovery uses `exactly:`.
    if source.ty.is_some_and(|source_ty| {
        radix_types::numeric_width::saturating_integer_conversio(
            codegen.types,
            source_ty,
            target_ty,
        )
        .is_some()
    }) {
        // A `ConversioFault` channel (and no `⊥` recovery) takes the typed
        // out-of-range member through the same `exactly:` guard as the
        // checked branch below, instead of the native trapping initializer.
        // Every other channel keeps the native initializer spelling.
        if recovery.is_none()
            && codegen.can_throw()
            && let Some(fault_target) =
                super::conversio_fault::enclosing_conversio_fault_target(codegen)
        {
            let swift_ty = crate::types::type_to_swift(codegen, target_ty)?;
            writer.write(&format!(
                "try ({{ guard let {CONVERSIO_TEMP} = {swift_ty}(exactly: "
            ));
            generate_expr(codegen, source, writer)?;
            writer.write(") else { ");
            super::conversio_fault::write_throw(
                writer,
                &fault_target,
                super::conversio_fault::FaultVariant::OutOfRange,
                "integer",
                super::conversio_fault::fault_target_name(codegen, target_ty),
            );
            writer.write(&format!(" }}; return {CONVERSIO_TEMP} }})()"));
            return Ok(true);
        }
        let swift_ty = crate::types::type_to_swift(codegen, target_ty)?;
        writer.write("(");
        writer.write(&swift_ty);
        if let Some(rec) = recovery {
            writer.write("(exactly: ");
            generate_expr(codegen, source, writer)?;
            writer.write(") ?? ");
            generate_expr(codegen, rec, writer)?;
        } else {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        writer.write(")");
        return Ok(true);
    }

    // D1.11: an integer `↦` whose target range does not hold every source
    // value is magnitude-checked. With `⊥` the failable `T(exactly:)` yields
    // the recovery; inside a handler or `⇥` function it throws
    // `FaberRuntimeError`; anywhere else the guard traps with the runner's
    // conversion fault (`faberFail`, 65) rather than letting the bare
    // fixed-width initializer abort with Swift's native fatal error.
    if source
        .ty
        .and_then(|source_ty| checked_integer_conversio(codegen.types, source_ty, target_ty))
        .is_some()
    {
        if let Some(rec) = recovery {
            let swift_ty = crate::types::type_to_swift(codegen, target_ty)?;
            writer.write("(");
            writer.write(&swift_ty);
            writer.write("(exactly: ");
            generate_expr(codegen, source, writer)?;
            writer.write(") ?? ");
            generate_expr(codegen, rec, writer)?;
            writer.write(")");
            return Ok(true);
        } else if codegen.can_throw() {
            let swift_ty = crate::types::type_to_swift(codegen, target_ty)?;
            writer.write(&format!(
                "try ({{ guard let {CONVERSIO_TEMP} = {swift_ty}(exactly: "
            ));
            generate_expr(codegen, source, writer)?;
            if let Some(fault_target) =
                super::conversio_fault::enclosing_conversio_fault_target(codegen)
            {
                writer.write(") else { ");
                super::conversio_fault::write_throw(
                    writer,
                    &fault_target,
                    super::conversio_fault::FaultVariant::OutOfRange,
                    "integer",
                    super::conversio_fault::fault_target_name(codegen, target_ty),
                );
                writer.write(&format!(" }}; return {CONVERSIO_TEMP} }})()"));
            } else {
                codegen.uses_runtime_error.set(true);
                writer.write(&format!(
                    ") else {{ throw FaberRuntimeError.error(\"integer conversion out of range\") }}; return {CONVERSIO_TEMP} }})()"
                ));
            }
            return Ok(true);
        } else {
            let swift_ty = crate::types::type_to_swift(codegen, target_ty)?;
            codegen.uses_trap_helpers.set(true);
            writer.write(&format!(
                "({{ guard let {CONVERSIO_TEMP} = {swift_ty}(exactly: "
            ));
            generate_expr(codegen, source, writer)?;
            writer.write(&format!(
                ") else {{ faberFail(\"integer conversion out of range\", 65) }}; return {CONVERSIO_TEMP} }})()"
            ));
            return Ok(true);
        }
    }

    Ok(false)
}

/// Emit a checked float-to-integer conversion, if this pair requires one.
fn try_generate_float_integer_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: radix_types::TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    // D1.11 / D11.8: `float ↦ int<W>` truncates toward zero and fails on NaN,
    // ±Inf, or a truncation outside `W`. `T(double)` traps natively without
    // recovery and rejects negative literals at compile time, so the check is
    // explicit and shared by the `⊥` and abort forms.
    if let Some(target_width) = source.ty.and_then(|source_ty| {
        // The shared rule knows only the bare floats; a cell reads as `float`.
        let source_ty = if matches!(codegen.types.get(source_ty), Type::PolicyFloat(_, _)) {
            codegen.types.primitive(Primitive::Float)
        } else {
            source_ty
        };
        radix_types::numeric_width::float_integer_conversio(codegen.types, source_ty, target_ty)
    }) {
        let (lo, hi) = target_width
            .float_truncation_bounds()
            .ok_or_else(|| CodegenError {
                message: "float conversio target is not an integer width".to_owned(),
                args: Vec::new(),
            })?;
        let swift_ty = crate::types::type_to_swift(codegen, target_ty)?;
        // An uncommitted rounding glyph is typed as its float receiver here,
        // but its ordinary emission produces an Int. Convert the receiver
        // directly so the destination checks the rounded value only once.
        let glyph = match &source.kind {
            HirExpressionKind::MethodCall(receiver, method, _, args, None) if args.is_empty() => {
                let rule = match codegen.resolve_symbol(*method) {
                    "__faber_glyph_round:floor" => Some(Rounding::Floor),
                    "__faber_glyph_round:ceiling" => Some(Rounding::Ceil),
                    "__faber_glyph_round:round" => Some(Rounding::HalfEven),
                    "__faber_glyph_round:truncate" => Some(Rounding::Trunc),
                    _ => None,
                };
                rule.map(|rule| (receiver.as_ref(), rule))
            }
            _ => None,
        };
        let (source, rule) = glyph.map_or(
            (source, rounding_hint(codegen, params)),
            |(receiver, rule)| (receiver, Some(rule)),
        );
        let rule = rule.map_or(".towardZero", Rounding::rule);
        let can_throw = recovery.is_none() && codegen.can_throw();
        // A `ConversioFault` channel takes the typed out-of-range member
        // (`from` `float`) through the closure's existing `throws`; every
        // other throwing channel keeps the text payload.
        let fault_target = if can_throw {
            super::conversio_fault::enclosing_conversio_fault_target(codegen)
        } else {
            None
        };
        if can_throw {
            if fault_target.is_none() {
                codegen.uses_runtime_error.set(true);
            }
            writer.write(&format!(
                "try ({{ (v: Double) throws -> {swift_ty} in let t = v.rounded({rule}); guard t.isFinite, t >= {lo}.0, t < {hi}.0 else {{ "
            ));
        } else {
            writer.write(&format!(
                "({{ (v: Double) -> {swift_ty} in let t = v.rounded({rule}); guard t.isFinite, t >= {lo}.0, t < {hi}.0 else {{ "
            ));
        }
        if let Some(rec) = recovery {
            writer.write("return ");
            generate_expr(codegen, rec, writer)?;
        } else if let Some(fault_target) = &fault_target {
            super::conversio_fault::write_throw(
                writer,
                fault_target,
                super::conversio_fault::FaultVariant::OutOfRange,
                "float",
                super::conversio_fault::fault_target_name(codegen, target_ty),
            );
        } else if can_throw {
            writer.write(&format!(
                "throw FaberRuntimeError.error({:?})",
                radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE
            ));
        } else {
            writer.write(&format!(
                "faberFail({:?}, 65)",
                radix_types::numeric_width::FLOAT_INTEGER_CONVERSIO_MESSAGE
            ));
        }
        // A `Double` source passes straight through (a folded `.nan` is
        // ambiguous inside a `Double(...)` initializer); narrower floats widen.
        let source_is_double = source.ty.is_some_and(|ty| {
            matches!(
                codegen.ty(ty),
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F64)
            )
        });
        writer.write(&format!(" }}; return {swift_ty}(t) }})("));
        if source_is_double {
            generate_expr(codegen, source, writer)?;
        } else {
            writer.write("Double(");
            generate_expr(codegen, source, writer)?;
            writer.write(")");
        }
        writer.write(")");
        return Ok(true);
    }

    Ok(false)
}

/// Compiler-inserted binding inside conversion IIFE closures.
///
/// The binding initializer is evaluated before the binding is in scope, so the
/// source expression can never observe it. Only the `⊥` default expression
/// (evaluated after the binding) could resolve to the closure's name; the
/// leading underscore makes that collision unlikely in practice.
const CONVERSIO_TEMP: &str = "_fabconv";

/// Emit `({ guard let _fabconv = <prefix><source><suffix> else {
/// faberFail(<message>, 65) }; return _fabconv })()`.
///
/// WHY: `↦` parse/decode without `⊥` default must keep failure loud — the
/// Rust lane emits `.unwrap()`/`expect` (radix-hir-rust convert.rs), and
/// this crate's design rejects silent fallbacks. The old silent defaults
/// (`?? 0`, `?? -1`) and the force-unwrap `!` hid the failure. Swift has no
/// throwing unwrap in expression position, so the fallible initializer is
/// bound once and fails through `faberFail` (Never) with conversion class 65.
fn write_conversion_or_abort(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    init_prefix: &str,
    init_suffix: &str,
    message: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("({ guard let ");
    writer.write(CONVERSIO_TEMP);
    writer.write(" = ");
    writer.write(init_prefix);
    generate_expr(codegen, source, writer)?;
    writer.write(init_suffix);
    writer.write(" else { faberFail(\"");
    writer.write(message);
    writer.write("\", 65) }; return ");
    writer.write(CONVERSIO_TEMP);
    writer.write(" })()");
    Ok(())
}

/// Emit `({ let _fabconv = <source>; return _fabconv<bytes>.allSatisfy
/// { $0 < 0x80 } ? Array(_fabconv<bytes>) : <recovery> })()`, or, with no
/// recovery, `({ let _fabconv = <source>; if _fabconv<bytes>.contains(where:
/// { $0 >= 0x80 }) { faberFail(<message>, 65) }; return Array(_fabconv<bytes>) })()`.
///
/// WHY: the ASCII narrowing needs the source twice (the validation predicate
/// and the byte array). The old emission repeated the source expression,
/// evaluating side effects twice; binding once keeps it single-eval.
/// `bytes_suffix` is `.utf8` for a `text` source and empty for a byte
/// carrier. Without `⊥` the failure stays loud, as the Rust lane's `expect`.
fn write_ascii_narrowing(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    bytes_suffix: &str,
    recovery: Option<&HirExpression>,
    message: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("({ let ");
    writer.write(CONVERSIO_TEMP);
    writer.write(" = ");
    generate_expr(codegen, source, writer)?;
    writer.write("; ");
    if let Some(rec) = recovery {
        writer.write(&format!(
            "return {CONVERSIO_TEMP}{bytes_suffix}.allSatisfy {{ $0 < 0x80 }} ? Array({CONVERSIO_TEMP}{bytes_suffix}) : "
        ));
        generate_expr(codegen, rec, writer)?;
    } else {
        writer.write(&format!(
            "if {CONVERSIO_TEMP}{bytes_suffix}.contains(where: {{ $0 >= 0x80 }}) {{ faberFail(\"{message}\", 65) }}; return Array({CONVERSIO_TEMP}{bytes_suffix})"
        ));
    }
    writer.write(" })()");
    Ok(())
}

fn write_numeric_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
    target_ty: TypeId,
    swift_type: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(rec) = recovery {
        writer.write(swift_type);
        writer.write("(String(describing: ");
        generate_expr(codegen, source, writer)?;
        writer.write(")) ?? ");
        generate_expr(codegen, rec, writer)?;
    } else if let Some((lower, upper)) = integer_target_bounds(codegen, target_ty) {
        // An integer target distinguishes a failed parse from an
        // out-of-range value, exactly as the runner words them.
        write_textus_numerus_parse(codegen, source, swift_type, &lower, &upper, writer)?;
    } else {
        // No `⊥` default: keep the failed parse loud instead of inventing a
        // silent default (the old `?? -1`).
        let message = format!("text to {swift_type} conversion failed: invalid input");
        write_conversion_or_abort(
            codegen,
            source,
            &format!("{swift_type}(String(describing: "),
            "))",
            &message,
            writer,
        )?;
    }
    Ok(())
}

/// The `Int128` range bounds of the bare `number` target (the 64-bit carrier).
const I64_BOUNDS: (&str, &str) = ("-9223372036854775808", "9223372036854775807");

/// The `Int128` range bounds of a sized integer width (`number<u8>` …
/// `modulus`-free `u64`), or `None` for a non-integer (float) target.
fn integer_target_bounds(
    codegen: &SwiftCodegen<'_>,
    target_ty: TypeId,
) -> Option<(String, String)> {
    let (lower, upper): (i128, i128) = match codegen.ty(target_ty) {
        // The bare `number` target parses into the 64-bit carrier.
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            (-9_223_372_036_854_775_808, 9_223_372_036_854_775_807)
        }
        Type::Primitive(Primitive::Unsigned) => (0, i128::from(u64::MAX)),
        Type::SizedNumeric(Primitive::Int, width) => match width {
            radix_types::NumericWidth::I8 => (-128_i128, 127),
            radix_types::NumericWidth::I16 => (-32_768, 32_767),
            radix_types::NumericWidth::I32 => (-2_147_483_648, 2_147_483_647),
            radix_types::NumericWidth::I64 => {
                (-9_223_372_036_854_775_808, 9_223_372_036_854_775_807)
            }
            radix_types::NumericWidth::U8 => (0, 255),
            radix_types::NumericWidth::U16 => (0, 65_535),
            radix_types::NumericWidth::U32 => (0, 4_294_967_295),
            radix_types::NumericWidth::U64 => (0, 18_446_744_073_709_551_615),
            _ => return None,
        },
        _ => return None,
    };
    Some((lower.to_string(), upper.to_string()))
}

/// A numeric source for a number-target conversion: whether the source's HIR
/// type is a number, a byte, or a sized/word carrier — and whether the
/// carrier is optional (`xs.accipe(i)` reads `T ∪ nihil`, which narrows at
/// the conversion because the use-site type is plain).
fn numeric_conversio_source(codegen: &SwiftCodegen<'_>, source: &HirExpression) -> Option<bool> {
    let ty = source.ty?;
    let mut peeled = match codegen.ty(ty) {
        Type::Option(inner) => codegen.ty(*inner),
        other => other,
    };
    let optional = matches!(codegen.ty(ty), Type::Option(_));
    while let Type::Alias(_, inner) | Type::Ref(_, inner) = peeled {
        peeled = codegen.types.get(*inner);
    }
    // A raw `bN` cell converts to a number through the same sized carrier
    // (bits.rs spells every `bN` as its unsigned `UIntN`), so it joins the
    // numeric sources here; the width fit is the store's own check.
    let numeric = matches!(
        peeled,
        Type::Primitive(Primitive::Int | Primitive::Float | Primitive::Bytes,)
            | Type::SizedNumeric(_, _)
            | Type::ModularWord(_)
            | Type::Bits(_)
    );
    numeric.then_some(optional)
}

/// Emit a numeric-source conversion into `swift_type`: a direct initializer,
/// force-unwrapping the carrier when the source read is optional-shaped.
fn write_numeric_source(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    optional: bool,
    swift_type: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(swift_type);
    writer.write("(");
    generate_expr(codegen, source, writer)?;
    if optional {
        writer.write("!");
    }
    writer.write(")");
    Ok(())
}

/// Emit a text → number conversion with no recovery: the text parses into
/// the exact `Int128` carrier first, so a parse failure and an out-of-range
/// value carry the runner's two distinct words (`text to number
/// conversion failed` / `… out of range`), both exiting as conversion faults.
fn write_textus_numerus_parse(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    swift_type: &str,
    lower: &str,
    upper: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let can_throw = codegen.can_throw();
    // A `ConversioFault` channel takes the typed member instead of the text
    // payload; both callers parse into an integer target, so the fault's
    // `to` is `integer` here. Off that channel the words below are unchanged.
    let fault_target = if can_throw {
        super::conversio_fault::enclosing_conversio_fault_target(codegen)
    } else {
        None
    };
    if can_throw {
        if fault_target.is_none() {
            codegen.uses_runtime_error.set(true);
        }
        writer.write("try ");
    } else {
        codegen.uses_trap_helpers.set(true);
    }
    let text = "_fabconvS";
    let wide = "_fabconvW";
    writer.write("({ let ");
    writer.write(text);
    writer.write(" = String(describing: ");
    generate_expr(codegen, source, writer)?;
    writer.write("); guard let ");
    writer.write(wide);
    writer.write(" = Int128(");
    writer.write(text);
    if let Some(fault_target) = &fault_target {
        writer.write(") else { ");
        super::conversio_fault::write_throw(
            writer,
            fault_target,
            super::conversio_fault::FaultVariant::Failed,
            "text",
            "integer",
        );
        writer.write(" }; guard ");
    } else if can_throw {
        writer.write(") else { throw FaberRuntimeError.error(\"text to integer conversion failed\") }; guard ");
    } else {
        writer.write(") else { faberFail(\"text to integer conversion failed\", 65) }; guard ");
    }
    writer.write(wide);
    writer.write(" >= ");
    writer.write(lower);
    writer.write(" && ");
    writer.write(wide);
    writer.write(" <= ");
    writer.write(upper);
    if let Some(fault_target) = &fault_target {
        writer.write(" else { ");
        super::conversio_fault::write_throw(
            writer,
            fault_target,
            super::conversio_fault::FaultVariant::OutOfRange,
            "text",
            "integer",
        );
        writer.write(" }; return ");
    } else if can_throw {
        writer.write(" else { throw FaberRuntimeError.error(\"text to integer conversion out of range\") }; return ");
    } else {
        writer
            .write(" else { faberFail(\"text to integer conversion out of range\", 65) }; return ");
    }
    writer.write(swift_type);
    writer.write("(");
    writer.write(wide);
    writer.write(") })()");
    Ok(())
}

/// Whether a conversion source is a float carrier (bare `float` or a sized
/// `float<W>`): such a source rounds before a word-width target's policy.
fn float_conversio_source(codegen: &SwiftCodegen<'_>, source: &HirExpression) -> bool {
    let Some(ty) = source.ty else {
        return false;
    };
    let mut peeled = codegen.ty(ty);
    while let Type::Alias(_, inner) | Type::Ref(_, inner) | Type::Option(inner) = peeled {
        peeled = codegen.types.get(*inner);
    }
    matches!(
        peeled,
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _)
    )
}

/// Emit a float source into a word-width target: round first (the `via`
/// hint, toward-zero when none names one), then the slot's policy applies —
/// wrapping words truncate mod `2^W`, saturating words clamp, and a plain
/// width keeps the fixed-width initializer's native trap.
fn write_float_rounded_word(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    params: &[radix_lexer::Symbol],
    policy: &str,
    swift_type: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let rule = rounding_hint(codegen, params).map_or(".towardZero", Rounding::rule);
    writer.write(swift_type);
    writer.write("(");
    writer.write(policy);
    writer.write(" Int64((");
    generate_expr(codegen, source, writer)?;
    writer.write(").rounded(");
    writer.write(rule);
    writer.write(")))");
    Ok(())
}

/// Map the conversion radix parameter symbols to Swift's numeric radix value.
/// `i32 via hex|bin|oct|dec` → 16/2/8/10. Returns `None` when no radix
/// parameter is present, in which case the decimal-parse path applies.
fn radix_of_params(codegen: &SwiftCodegen<'_>, params: &[radix_lexer::Symbol]) -> Option<u32> {
    params.iter().find_map(|sym| {
        let name = codegen.resolve_symbol(*sym);
        match name {
            "hex" => Some(16),
            "bin" => Some(2),
            "oct" => Some(8),
            "dec" => Some(10),
            _ => None,
        }
    })
}

/// `text ↦ bivalens` / `ascii ↦ bivalens` parses exactly the code locale's
/// two words (operator ruling 2026-10-15): the true word is `<true>` and the
/// false word is `<false>`, anything else is the `⊥` recovery value or, with
/// none, a trap. Non-emptiness is not truthiness. The source is bound once
/// because the word match reads it twice; an `ascii` source decodes first, its
/// carrier being `[UInt8]`. A numeric source never reaches here: the conversion
/// route emits non-zero truthiness for it before calling this function.
fn write_bool_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let source_primitive = source.ty.map(|ty| codegen.ty(ty));
    let source_is_textish = source_primitive.is_some_and(|ty| {
        matches!(
            ty,
            Type::Primitive(radix_types::Primitive::String | radix_types::Primitive::Ascii,)
        )
    });
    if source_is_textish {
        let tokens = codegen.display_tokens();
        writer.write("({ let ");
        writer.write(CONVERSIO_TEMP);
        writer.write(": String = ");
        if matches!(
            source_primitive,
            Some(Type::Primitive(radix_types::Primitive::Ascii))
        ) {
            // `ascii` is `[UInt8]` on the Swift surface: decode the bytes.
            writer.write("String(decoding: ");
            generate_expr(codegen, source, writer)?;
            writer.write(", as: UTF8.self)");
        } else {
            generate_expr(codegen, source, writer)?;
        }
        writer.write(&format!(
            "; if {CONVERSIO_TEMP} == \"{}\" {{ return true }}; if {CONVERSIO_TEMP} == \"{}\" {{ return false }}; ",
            tokens.true_, tokens.false_
        ));
        if let Some(rec) = recovery {
            writer.write("return ");
            generate_expr(codegen, rec, writer)?;
        } else {
            writer.write("faberFail(\"text to bool conversion failed\", 65)");
        }
        writer.write(" })()");
    } else {
        writer.write("(String(describing: ");
        generate_expr(codegen, source, writer)?;
        writer.write(") == \"true\" ? true : ");
        if let Some(rec) = recovery {
            generate_expr(codegen, rec, writer)?;
            writer.write(" != false)");
        } else {
            writer.write("false)");
        }
    }
    Ok(())
}

/// The declared decimal width of a flow/conversion source expression
/// (decimal-widths D5). A path recovers its binding type because the semantic
/// layer retypes the flow node to the destination width.
fn decimal_source_width(
    codegen: &SwiftCodegen<'_>,
    source: &radix_hir::HirExpression,
) -> Option<NumericWidth> {
    radix_codegen_shared::decimal::decimal_source_width(source, codegen.types, |def_id| {
        codegen.binding_type(def_id)
    })
}

/// Emit the decimal-target conversion rows (`i→d`, `float→d`, `text→d`,
/// `d64→d64`) over scaled carriers (decimal-widths D5).
fn generate_decimal_target_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &radix_hir::HirExpression,
    target_width: NumericWidth,
    recovery: Option<&radix_hir::HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let carrier = "Int64";
    let scale =
        radix_codegen_shared::decimal::decimal_scale_factor(target_width).ok_or_else(|| {
            CodegenError {
                message: "decimal conversio requires a decimal scale".to_owned(),
                args: Vec::new(),
            }
        })?;
    let source_width = decimal_source_width(codegen, source);
    if source_width.is_some()
        && (recovery.is_some() || super::decimal::is_computation(codegen, source))
    {
        // D11.7: an explicit `↦ d64` from a decimal stores the exact value:
        // half-even to scale 8; out of range fails (`⊥` recovers). Inline the
        // checked store so a failable function or handler can carry failure
        // through its error channel instead of aborting past its caller.
        let catchable = codegen.in_call_default.get() || codegen.at_read_try() == "try ";
        let throws_failure = recovery.is_none() && catchable;
        if throws_failure {
            codegen.uses_runtime_error.set(true);
            if !codegen.in_call_default.get() {
                writer.write("try ");
            }
        }
        writer.write("({ let __dec = ");
        codegen.within_throwing_closure(|| super::decimal::write_dec(codegen, source, writer))?;
        writer.write("; guard let __d64 = faberDecTryStore(__dec) else { ");
        if let Some(rec) = recovery {
            writer.write("return ");
            generate_expr(codegen, rec, writer)?;
        } else if throws_failure {
            writer.write(
                "throw FaberRuntimeError.error(\"text to integer conversion out of range\")",
            );
        } else {
            writer.write("faberFail(\"text to integer conversion out of range\", 65)");
        }
        writer.write(" }; return __d64 })()");
    } else if source_width.is_some() {
        // A stored decimal converts to its own width as an identity.
        generate_expr(codegen, source, writer)?;
    } else if matches!(
        source.ty.map(|ty| codegen.ty(ty)),
        Some(
            Type::Primitive(Primitive::Int | Primitive::Signed | Primitive::Unsigned)
                | Type::SizedNumeric(Primitive::Int, _),
        )
    ) {
        // integer → decimal: value × 10^k exactly in `Int128`, then narrowed
        // to the carrier with a runtime check. A host-constant multiply here
        // overflows the compile-time `Int` before the carrier's check could
        // ever run (`92233720369 ↦ d64` failed to build), so the out-of-range
        // scaled value is the conversion fault instead (`⊥` recovers, a
        // channel context rethrows).
        let catchable = codegen.in_call_default.get() || codegen.at_read_try() == "try ";
        let throws_failure = recovery.is_none() && catchable;
        if throws_failure {
            // A handler body or a failable function: the failure rides the
            // channel, so the handler (or the unhandled-call abort) sees it
            // like any thrown error.
            codegen.uses_runtime_error.set(true);
            if !codegen.in_call_default.get() {
                writer.write("try ");
            }
        }
        writer.write("({ let __dec = Int128(");
        codegen.within_throwing_closure(|| generate_expr(codegen, source, writer))?;
        writer.write(") * Int128(");
        writer.write(&scale.to_string());
        writer.write("); guard let __d64 = Int64(exactly: __dec) else { ");
        if let Some(rec) = recovery {
            writer.write("return ");
            generate_expr(codegen, rec, writer)?;
        } else if throws_failure {
            writer.write(
                "throw FaberRuntimeError.error(\"text to integer conversion out of range\")",
            );
        } else {
            // An unhandled frame (`main` or a plain function): the conversion
            // fault, in the runner's own class.
            writer.write("faberFail(\"text to integer conversion out of range\", 65)");
        }
        writer.write(" }; return __d64 })()");
    } else if matches!(
        source.ty.map(|ty| codegen.ty(ty)),
        Some(Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _))
    ) {
        // float → decimal: string round-trip at the fixed scale.
        writer.write(carrier);
        writer.write("(");
        write_decimal_parse_call(
            codegen,
            source,
            "String(describing: ",
            ")",
            target_width,
            recovery,
            writer,
        )?;
        writer.write(")");
    } else {
        // text → decimal: parse decimal text at the fixed scale.
        writer.write(carrier);
        writer.write("(");
        write_decimal_parse_call(codegen, source, "", "", target_width, recovery, writer)?;
        writer.write(")");
    }
    Ok(())
}

/// The decimal text parse of `source` at the target scale: the trapping
/// `faberDecimalParse` without `⊥`; with `⊥`, the non-trapping
/// `faberDecimalParseChecked` takes the fallback on any failure.
fn write_decimal_parse_call(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    source_prefix: &str,
    source_suffix: &str,
    target_width: NumericWidth,
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write(if recovery.is_some() {
        "faberDecimalParseChecked("
    } else {
        "faberDecimalParse("
    });
    writer.write(source_prefix);
    generate_expr(codegen, source, writer)?;
    writer.write(source_suffix);
    writer.write(", ");
    writer.write(&target_width.decimal_scale().unwrap_or(0).to_string());
    writer.write(")");
    if let Some(rec) = recovery {
        writer.write(" ?? ");
        generate_expr(codegen, rec, writer)?;
    }
    Ok(())
}

/// Byte-order modifier of a scalar conversion, when its `via` clause names
/// `Be` or `Le`.
fn endian_hint(
    codegen: &SwiftCodegen<'_>,
    params: &[radix_lexer::Symbol],
) -> Option<radix_codegen_shared::hints::EndianHint> {
    radix_codegen_shared::hints::endian_hint(params, |param| {
        radix_codegen_shared::hints::classify(codegen.resolve_symbol(*param))
    })
}

/// Encode a fixed-width scalar's bit pattern, evaluating the source once.
fn try_generate_numeric_endian_bytes(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    hint: radix_codegen_shared::hints::EndianHint,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    use radix_types::NumericWidth::*;
    let Some(ty) = source.ty else {
        return Ok(false);
    };
    let ty = codegen.types.peel_access_marker(ty).1;
    let (bytes, pattern) = match codegen.ty(ty) {
        Type::SizedNumeric(Primitive::Int, I16) => (2, "UInt64(UInt16(bitPattern: _fabvalue))"),
        Type::SizedNumeric(Primitive::Int, I32) => (4, "UInt64(UInt32(bitPattern: _fabvalue))"),
        Type::SizedNumeric(Primitive::Int, I64) => (8, "UInt64(bitPattern: _fabvalue)"),
        Type::SizedNumeric(Primitive::Int, U16) => (2, "UInt64(_fabvalue)"),
        Type::SizedNumeric(Primitive::Int, U32) => (4, "UInt64(_fabvalue)"),
        Type::SizedNumeric(Primitive::Int, U64) => (8, "_fabvalue"),
        Type::SizedNumeric(Primitive::Float, F32) => (4, "UInt64(_fabvalue.bitPattern)"),
        Type::SizedNumeric(Primitive::Float, F64) => (8, "_fabvalue.bitPattern"),
        _ => return Ok(false),
    };
    let mut body = CodeWriter::new();
    body.write("let _fabvalue = ");
    generate_expr(codegen, source, &mut body)?;
    body.write(&format!("; let _fabword: UInt64 = {pattern}; return ["));
    for index in 0..bytes {
        if index != 0 {
            body.write(", ");
        }
        let shift = match hint {
            radix_codegen_shared::hints::EndianHint::Le => index * 8,
            radix_codegen_shared::hints::EndianHint::Be => (bytes - 1 - index) * 8,
        };
        body.write(&format!("UInt8(truncatingIfNeeded: _fabword >> {shift})"));
    }
    body.write("]");
    write_effect_propagating_iife("[UInt8]", &body.finish(), writer);
    Ok(true)
}

/// Decode an exact-width `list<b8>` into a fixed-width numeric Swift carrier.
fn generate_bytes_endian_numeric_conversio(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    target_ty: TypeId,
    params: &[radix_lexer::Symbol],
    recovery: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(hint) = endian_hint(codegen, params) else {
        return Err(crate::types::not_yet(
            "list<b8> endian conversio without Be or Le",
        ));
    };
    let Type::SizedNumeric(kind, width) = codegen.ty(target_ty) else {
        return Err(crate::types::not_yet("list<b8> endian conversio target"));
    };
    let (byte_count, carrier) = match (kind, width) {
        (Primitive::Int, radix_types::NumericWidth::I16) => {
            (2, "Int16(bitPattern: UInt16(truncatingIfNeeded: _fabword))")
        }
        (Primitive::Int, radix_types::NumericWidth::I32) => {
            (4, "Int32(bitPattern: UInt32(truncatingIfNeeded: _fabword))")
        }
        (Primitive::Int, radix_types::NumericWidth::I64) => (8, "Int64(bitPattern: _fabword)"),
        (Primitive::Int, radix_types::NumericWidth::U16) => {
            (2, "UInt16(truncatingIfNeeded: _fabword)")
        }
        (Primitive::Int, radix_types::NumericWidth::U32) => {
            (4, "UInt32(truncatingIfNeeded: _fabword)")
        }
        (Primitive::Int, radix_types::NumericWidth::U64) => (8, "_fabword"),
        (Primitive::Float, radix_types::NumericWidth::F32) => {
            (4, "Float(bitPattern: UInt32(truncatingIfNeeded: _fabword))")
        }
        (Primitive::Float, radix_types::NumericWidth::F64) => (8, "Double(bitPattern: _fabword)"),
        _ => {
            return Err(crate::types::not_yet("list<b8> endian conversio width"));
        }
    };
    let shifts = (0..byte_count)
        .map(|index| {
            let shift = match hint {
                radix_codegen_shared::hints::EndianHint::Le => index * 8,
                radix_codegen_shared::hints::EndianHint::Be => (byte_count - 1 - index) * 8,
            };
            format!("_fabword |= UInt64(_fabbytes[{index}]) << {shift}; ")
        })
        .collect::<Vec<_>>()
        .join("");

    let catchable_failure = codegen.in_call_default.get() || codegen.at_read_try() == "try ";
    if recovery.is_none() {
        if catchable_failure {
            codegen.uses_runtime_error.set(true);
        } else {
            codegen.uses_trap_helpers.set(true);
        }
    }
    // The closure's result is the numeric carrier. An untyped integer fallback
    // lowers to `Int`, which Swift will not unify with `UInt16` (and the rest
    // of the fixed-width carriers).
    let swift_ty = crate::types::sized_numeric_to_swift(*kind, *width)?;
    let mut body = CodeWriter::new();
    body.write("let _fabbytes = ");
    codegen.within_throwing_closure(|| generate_expr(codegen, source, &mut body))?;
    body.write(&format!("; guard _fabbytes.count == {byte_count} else {{ "));
    let mut rec_try = false;
    let mut rec_await = false;
    if let Some(recovery) = recovery {
        body.write("return ");
        let mut recovery_writer = CodeWriter::new();
        codegen
            .within_throwing_closure(|| generate_expr(codegen, recovery, &mut recovery_writer))?;
        let recovery_expr = recovery_writer.finish();
        // The recovery sits inside the `guard ... else { ... }` braces, where
        // the body-wide effect scan (brace_depth == 0) cannot see its
        // try/await; scan the standalone recovery text instead.
        (rec_try, rec_await) = collection::swift_expr_escaping_effects(&recovery_expr);
        if matches!(kind, Primitive::Float) {
            body.write(&format!("{swift_ty}({recovery_expr})"));
        } else {
            body.write(&format!("{swift_ty}(truncatingIfNeeded: {recovery_expr})"));
        }
    } else if catchable_failure {
        body.write("throw FaberRuntimeError.error(\"list<b8> endian width mismatch\")");
    } else {
        body.write("faberFail(\"list<b8> endian width mismatch\", 65)");
    }
    body.write(&format!(
        " }}; var _fabword: UInt64 = 0; {shifts}return {carrier}"
    ));
    let body = body.finish();
    let (expr_try, body_await) = collection::swift_expr_escaping_effects(&body);
    let throws = (recovery.is_none() && catchable_failure) || expr_try || rec_try;
    let has_await = body_await || rec_await;
    if throws && !codegen.in_call_default.get() {
        writer.write("try ");
    }
    if has_await {
        writer.write("await ");
    }
    let async_kw = if has_await { " async" } else { "" };
    let throws_kw = if throws { " throws" } else { "" };
    writer.write(&format!(
        "({{ (){async_kw}{throws_kw} -> {swift_ty} in {body} }})()"
    ));
    Ok(())
}

/// Whether `ty` is `list<b8>`, the `[UInt8]` byte list the retired `bytes`
/// word resolves to.
fn is_byte_element(codegen: &SwiftCodegen<'_>, ty: radix_types::TypeId) -> bool {
    let peeled = codegen.types.peel_access_marker(ty).1;
    matches!(
        codegen.types.get(peeled),
        radix_types::Type::Bits(radix_types::BitsWidth::B8)
            | radix_types::Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::U8)
    )
}

fn bounded_array_parts(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
) -> Option<(radix_types::TypeId, radix_types::IndexId)> {
    let mut ty = source.ty?;
    loop {
        ty = codegen.types.peel_access_marker(ty).1;
        match codegen.ty(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::BoundedArray { element, capacity } => return Some((*element, *capacity)),
            _ => return None,
        }
    }
}

pub(crate) fn write_effect_propagating_iife(return_ty: &str, body: &str, writer: &mut CodeWriter) {
    let (has_try, has_await) = collection::swift_expr_escaping_effects(body);
    if has_try {
        writer.write("try ");
    }
    if has_await {
        writer.write("await ");
    }
    if has_try || has_await {
        let async_kw = if has_await { " async" } else { "" };
        let throws_kw = if has_try { " throws" } else { "" };
        writer.write(&format!(
            "({{ (){async_kw}{throws_kw} -> {return_ty} in {body} }})()"
        ));
    } else {
        writer.write(&format!("({{ {body} }})()"));
    }
}

fn matching_1d_tensor_capacity(
    codegen: &SwiftCodegen<'_>,
    tensor_shape: radix_types::IndexId,
    capacity: radix_types::IndexId,
) -> Option<u64> {
    let radix_types::IndexExpr::Literal(bound) = codegen.types.get_index(capacity) else {
        return None;
    };
    let shape_extent = match codegen.types.get_index(tensor_shape) {
        radix_types::IndexExpr::Literal(n) => Some(*n),
        radix_types::IndexExpr::Tuple(axes) if axes.len() == 1 => {
            match codegen.types.get_index(axes[0]) {
                radix_types::IndexExpr::Literal(n) => Some(*n),
                _ => None,
            }
        }
        _ => None,
    };
    (shape_extent == Some(*bound)).then_some(*bound)
}

fn numeric_zero_literal(
    codegen: &SwiftCodegen<'_>,
    ty: radix_types::TypeId,
) -> Result<&'static str, CodegenError> {
    let mut peeled = ty;
    loop {
        peeled = codegen.types.peel_access_marker(peeled).1;
        match codegen.types.get(peeled) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => peeled = *inner,
            Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
                return Ok("0.0");
            }
            Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _) => {
                return Ok("0");
            }
            _ => return Err(crate::types::not_yet("Tensor")),
        }
    }
}

fn is_b8_list(codegen: &SwiftCodegen<'_>, ty: radix_types::TypeId) -> bool {
    match codegen.types.get(codegen.types.peel_access_marker(ty).1) {
        radix_types::Type::Array(element) | radix_types::Type::BoundedArray { element, .. } => {
            matches!(
                codegen
                    .types
                    .get(codegen.types.peel_access_marker(*element).1),
                radix_types::Type::Bits(radix_types::BitsWidth::B8)
            )
        }
        _ => false,
    }
}

#[cfg(test)]
#[path = "control_test.rs"]
mod tests;

#[cfg(test)]
#[path = "bytes_tensor_emit_test.rs"]
mod bytes_tensor_emit_test;

#[cfg(test)]
#[path = "lockstep_preflight_test.rs"]
mod lockstep_preflight_test;
