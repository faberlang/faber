//! Hoisting nested failable calls out of a Go statement.
//!
//! A failable Faber function lowers to a Go function returning `(T, error)`.
//! Go can unpack that pair only in a few statement shapes (`v, err := f()`,
//! `return f()`, a call statement); anywhere else — a `print` argument, an
//! operand, an argument of another call — the pair either fails to compile or,
//! as the argument of a variadic `fmt.Println`, prints both values. The
//! failure must instead leave the enclosing failable body at that call.
//!
//! A range-checked `↦` (an integer narrowing or a float truncation that can
//! fall outside its target) is a failable operation inside a failure frame:
//! it is hoisted the same way, as `vN, rN := func() (T, error)`,
//! so its failure leaves the frame through the error channel. Outside a frame,
//! or in a position that is not hoisted, it stays a `func() T` that panics,
//! except that an unhoisted decimal-computation store in a failure frame
//! is refused instead.
//!
//! The statement emitters call [`hoist_nested_failable_calls`] before they
//! write a statement's expression. Every failable call in a position that is
//! evaluated unconditionally, once, before the rest of the statement is
//! emitted as its own `vN, rN := call` plus the early return on
//! `rN != nil`, in evaluation order (a call's arguments first). The
//! expression then names the temporary.
//!
//! CONTRACTS
//! =========
//! - Hoisting moves a call ahead of the statement. Any expression the source
//!   evaluates before that call and that this pass leaves behind must be free
//!   of effects, otherwise the order of effects would change; such a statement
//!   fails closed (`go_failable_call_order_unsupported`).
//! - A range-checked `↦` that cannot be hoisted without reordering effects is
//!   not collected. A bare decimal-computation store fails closed in that
//!   position; other range checks retain their loud panic.
//! - Boolean and scalar optional short-circuit operands use conditional
//!   statements in the enclosing failure frame. Other positions may
//!   still be unhoistable; emitting a failable call there
//!   anywhere but a hoisted or raw-unpacked position fails closed through
//!   [`crate::GoCodegen::require_unpacked_failable_call`]
//!   (`go_failable_call_unhoisted`), so no multi-value call reaches Go source.

use crate::GoCodegen;
use crate::expr::{
    generate_expr, generate_loud_parse_conversio_result, generate_range_checked_conversio_result,
    generate_sermo_failure_conversio_result, is_loud_parse_conversio, is_range_checked_conversio,
    is_sermo_failure_conversio, is_statement_form_mutator,
};
use crate::stmt::{
    is_failable_call_expr, write_call_error_propagation_check, write_error_propagation_check,
};
use crate::types::type_to_go;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::HirVisitor;
use radix_hir::{HirArrayElement, HirBinOp, HirCallArg, HirExpression, HirExpressionKind};
use radix_types::TypeId;

/// Hoist the failable calls nested in `root` ahead of the statement that
/// evaluates it.
///
/// `root_is_raw_call` is true when the statement unpacks `root` itself (a
/// local initialiser, a `redde` value or an expression statement that is a
/// failable call): only its arguments are searched.
///
/// # Errors
///
/// Returns [`CodegenError`] when a hoisted call cannot be emitted or when
/// hoisting would reorder effects.
pub(crate) fn hoist_nested_failable_calls(
    codegen: &GoCodegen<'_>,
    root: &HirExpression,
    root_is_raw_call: bool,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if !codegen.in_failable_context() || codegen.unhandled_call_panics() {
        return Ok(());
    }
    let mut collector = Collector {
        codegen,
        items: Vec::new(),
        effects_before: false,
    };
    collector.visit(root, root_is_raw_call)?;
    write_hoist_items(codegen, collector.items, writer, current_return_ty)
}

/// Hoist loop sources together so earlier reads and effects precede failures.
pub(crate) fn hoist_loop_sources(
    codegen: &GoCodegen<'_>,
    sources: &[HirExpression],
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    if !codegen.in_failable_context() || codegen.unhandled_call_panics() {
        return Ok(());
    }
    let mut collector = Collector {
        codegen,
        items: Vec::new(),
        effects_before: false,
    };
    // A written stride is validated before the next range is evaluated. A
    // mixed lockstep walk may also materialize an earlier range at that point.
    // Do not move a later failure across either operation.
    let all_ranges = sources
        .iter()
        .all(|source| matches!(source.kind, HirExpressionKind::Range { .. }));
    for (index, source) in sources.iter().enumerate() {
        if let HirExpressionKind::Range {
            start, end, step, ..
        } = &source.kind
            && (step.is_some()
                || !all_ranges
                || crate::expr::is_inf_expr(codegen, start)
                || crate::expr::is_inf_expr(codegen, end))
            && sources[index + 1..]
                .iter()
                .any(|later| has_hoistable_failure(codegen, later))
        {
            return Err(order_unsupported());
        }
    }
    let mut operands = Vec::new();
    for source in sources {
        if let HirExpressionKind::Range {
            start, end, step, ..
        } = &source.kind
        {
            operands.push(start.as_ref());
            operands.push(end.as_ref());
            if let Some(step) = step {
                operands.push(step.as_ref());
            }
        } else {
            operands.push(source);
        }
    }
    collector.visit_ordered(&operands)?;
    write_hoist_items(codegen, collector.items, writer, current_return_ty)
}

fn write_hoist_items(
    codegen: &GoCodegen<'_>,
    items: Vec<HoistItem<'_>>,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    for item in items {
        match item {
            HoistItem::Region(call) => {
                write_hoisted_region(codegen, call, writer, current_return_ty)?;
            }
            HoistItem::Reduction(expr) => {
                let key = codegen.next_site_key();
                let value = codegen.temp_name('v', key);
                let err = codegen.temp_name('r', key);
                writer.write(&format!("{value}, {err} := "));
                crate::expr::reduction::generate_failable_reduction(codegen, expr, writer)?;
                writer.newline();
                write_error_propagation_check(codegen, current_return_ty, writer, &err)?;
                let kind = if crate::expr::reduction::is_exact_reduction(codegen, expr) {
                    SnapshotKind::ExactInt
                } else {
                    SnapshotKind::Plain
                };
                codegen.record_hoisted_snapshot(expr, value, kind);
            }
            HoistItem::Call(call) => {
                write_hoisted_call(codegen, call, writer, current_return_ty)?;
            }
            HoistItem::Plain(expr, kind) => {
                write_hoisted_plain(codegen, expr, kind, writer)?;
            }
        }
    }
    Ok(())
}

/// A conditional expression must be evaluated in place, not hoisted ahead of
/// its containing statement. Emit its branches in the enclosing scope so
/// failures and source control-flow exits retain their original targets.
fn write_hoisted_region(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let Some(result_ty) = expr.ty else {
        return Err(unhoisted("a valueless conditional failable expression"));
    };
    let go_ty = type_to_go(codegen, result_ty)?;
    if go_ty.is_empty() {
        return Err(unhoisted("a valueless conditional failable expression"));
    }
    let key = codegen.next_site_key();
    let value = codegen.temp_name('v', key);
    writer.write(&format!("var {value} {go_ty}"));
    writer.newline();
    write_region_value(codegen, expr, current_return_ty, &value, writer)?;
    codegen.record_hoisted_failable_call(expr, value);
    Ok(())
}

/// Emit a conditional value into a temporary. The expression's own
/// conditional control flow is made explicit; ordinary subexpressions keep
/// using the existing ordered-call hoister.
fn write_region_value(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    current_return_ty: Option<TypeId>,
    value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Binary(HirBinOp::And | HirBinOp::Or, lhs, rhs) => {
            let left = write_region_temp(codegen, lhs, current_return_ty, writer)?;
            writer.write("if ");
            writer.write(&left);
            let mut result = Ok(());
            if matches!(expr.kind, HirExpressionKind::Binary(HirBinOp::Or, ..)) {
                writer.writeln(" {");
                writer.indented(|writer| {
                    writer.writeln(&format!("{value} = {left}"));
                });
                writer.writeln("} else {");
                writer.indented(|writer| {
                    result = write_region_value(codegen, rhs, current_return_ty, value, writer);
                });
                result?;
                writer.writeln("}");
            } else {
                writer.writeln(" {");
                writer.indented(|writer| {
                    result = write_region_value(codegen, rhs, current_return_ty, value, writer);
                });
                result?;
                writer.writeln("} else {");
                writer.indented(|writer| {
                    writer.writeln(&format!("{value} = false"));
                });
                writer.writeln("}");
            }
            Ok(())
        }
        HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs)
            if is_conditional_region(codegen, expr) =>
        {
            let left = write_region_temp(codegen, lhs, current_return_ty, writer)?;
            writer.write(&format!("if {left} != nil {{ {value} = "));
            if lhs
                .ty
                .is_some_and(|ty| crate::types::is_genus_pointer(codegen, ty))
            {
                writer.write(&left);
            } else {
                writer.write(&format!("*{left}"));
            }
            writer.writeln(" } else {");
            let mut result = Ok(());
            writer.indented(|writer| {
                result = write_region_value(codegen, rhs, current_return_ty, value, writer);
            });
            writer.writeln("}");
            result
        }
        HirExpressionKind::If {
            cond,
            then_block,
            then_catch: None,
            else_block,
        } => {
            let condition = write_region_temp(codegen, cond, current_return_ty, writer)?;
            writer.write("if ");
            writer.write(&condition);
            writer.writeln(" {");
            let mut result = Ok(());
            writer.indented(|writer| {
                result =
                    write_region_block_value(codegen, then_block, current_return_ty, value, writer);
            });
            match result {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
            if let Some(else_block) = else_block {
                writer.writeln("} else {");
                writer.indented(|writer| {
                    result = write_region_block_value(
                        codegen,
                        else_block,
                        current_return_ty,
                        value,
                        writer,
                    );
                });
                match result {
                    Ok(()) => {}
                    Err(error) => return Err(error),
                }
            }
            writer.writeln("}");
            Ok(())
        }
        _ => {
            hoist_nested_failable_calls(codegen, expr, false, writer, current_return_ty)?;
            writer.write(&format!("{value} = "));
            generate_expr(codegen, expr, writer)?;
            writer.newline();
            Ok(())
        }
    }
}

/// Evaluate a child in the current failure context and bind its value.
fn write_region_temp(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    current_return_ty: Option<TypeId>,
    writer: &mut CodeWriter,
) -> Result<String, CodegenError> {
    let Some(result_ty) = expr.ty else {
        return Err(unhoisted("a valueless conditional operand"));
    };
    let go_ty = type_to_go(codegen, result_ty)?;
    let key = codegen.next_site_key();
    let value = codegen.temp_name('v', key);
    if is_conditional_region(codegen, expr) {
        writer.writeln(&format!("var {value} {go_ty}"));
        write_region_value(codegen, expr, current_return_ty, &value, writer)?;
    } else {
        hoist_nested_failable_calls(codegen, expr, false, writer, current_return_ty)?;
        writer.write("var ");
        writer.write(&value);
        writer.write(" ");
        writer.write(&go_ty);
        writer.write(" = ");
        generate_expr(codegen, expr, writer)?;
        writer.newline();
    }
    Ok(value)
}

fn write_region_block_value(
    codegen: &GoCodegen<'_>,
    block: &radix_hir::HirBlock,
    current_return_ty: Option<TypeId>,
    value: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let witnesses = codegen.size_witness_locals.borrow().clone();
    let result = (|| {
        for stmt in &block.statements {
            crate::stmt::generate_stmt(codegen, stmt, writer, current_return_ty)?;
        }
        if let Some(expr) = block.expr.as_deref() {
            write_region_value(codegen, expr, current_return_ty, value, writer)?;
        }
        Ok(())
    })();
    codegen.replace_size_witness_locals(witnesses);
    result
}

fn is_conditional_region(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        // A decimal-computation store on a short-circuit operand cannot move
        // ahead of the guard. Exclude it only here so the bare store stays an
        // expression (refused with E1759); if-branches and loop conditions
        // still see it through the shared finder and hoist normally.
        HirExpressionKind::Binary(HirBinOp::And | HirBinOp::Or, _, rhs) => {
            expression_has_failable_call(codegen, rhs)
                || expression_has_short_circuit_failable_conversion(codegen, rhs)
        }
        HirExpressionKind::Binary(HirBinOp::Coalesce, lhs, rhs) => {
            let payload_matches = lhs.ty.zip(expr.ty).is_some_and(|(left, result)| {
                matches!(
                    crate::expr::normalize_receiver_type(codegen.types.get(left), codegen.types),
                    radix_types::Type::Option(inner) if codegen.types.equals(*inner, result)
                )
            });
            payload_matches
                && (expression_has_failable_call(codegen, rhs)
                    || expression_has_short_circuit_failable_conversion(codegen, rhs))
        }
        HirExpressionKind::If {
            then_catch: None, ..
        } => expr.ty.is_some_and(|ty| {
            type_to_go(codegen, ty).is_ok_and(|go_ty| !go_ty.is_empty())
                && (expression_has_failable_call(codegen, expr)
                    || expression_has_failable_conversion(codegen, expr))
        }),
        _ => false,
    }
}

/// Like [`expression_has_failable_conversion`], but ignores decimal stores so
/// `and` / `or` / `coalesce` do not open a region around them.
fn expression_has_short_circuit_failable_conversion(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
) -> bool {
    struct Finder<'a, 'b> {
        codegen: &'a GoCodegen<'b>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if !crate::expr::is_decimal_store_conversio(self.codegen, expr)
                && (is_range_checked_conversio(self.codegen, expr)
                    || is_sermo_failure_conversio(self.codegen, expr)
                    || is_loud_parse_conversio(self.codegen, expr))
            {
                self.found = true;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    finder.visit_expr(expr);
    finder.found
}

pub(crate) fn expression_has_failable_conversion(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
) -> bool {
    struct Finder<'a, 'b> {
        codegen: &'a GoCodegen<'b>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if is_range_checked_conversio(self.codegen, expr)
                || is_sermo_failure_conversio(self.codegen, expr)
                || is_loud_parse_conversio(self.codegen, expr)
            {
                self.found = true;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    finder.visit_expr(expr);
    finder.found
}

fn expression_has_scalar_conversion(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    struct Finder<'a, 'b> {
        codegen: &'a GoCodegen<'b>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if (is_range_checked_conversio(self.codegen, expr)
                || is_sermo_failure_conversio(self.codegen, expr)
                || is_loud_parse_conversio(self.codegen, expr))
                && expr.ty.is_some_and(|ty| {
                    matches!(
                        crate::expr::normalize_receiver_type(
                            self.codegen.types.get(ty),
                            self.codegen.types
                        ),
                        radix_types::Type::Primitive(_)
                            | radix_types::Type::SizedNumeric(..)
                            | radix_types::Type::RangedInt { .. }
                            | radix_types::Type::WitnessRangedInt { .. }
                            | radix_types::Type::ModularWord(_)
                            | radix_types::Type::SaturatingWord(_)
                            | radix_types::Type::PolicyFloat(..)
                    )
                })
            {
                self.found = true;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    finder.visit_expr(expr);
    finder.found
}

pub(crate) fn expression_has_failable_call(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    struct Finder<'a, 'b> {
        codegen: &'a GoCodegen<'b>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if is_failable_call_expr(self.codegen, expr) {
                self.found = true;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    finder.visit_expr(expr);
    finder.found
}

fn write_hoisted_call(
    codegen: &GoCodegen<'_>,
    call: &HirExpression,
    writer: &mut CodeWriter,
    current_return_ty: Option<TypeId>,
) -> Result<(), CodegenError> {
    let conversion = is_range_checked_conversio(codegen, call);
    let sermo_failure = is_sermo_failure_conversio(codegen, call);
    let loud_parse = !conversion && !sermo_failure && is_loud_parse_conversio(codegen, call);
    let valueless = !conversion
        && !sermo_failure
        && !loud_parse
        && call
            .ty
            .is_some_and(|ty| type_to_go(codegen, ty).is_ok_and(|go_ty| go_ty.is_empty()));
    if valueless {
        return Err(unhoisted(
            "a failable call without a value used as an operand",
        ));
    }
    let key = codegen.next_site_key();
    let value = codegen.temp_name('v', key);
    let err = codegen.temp_name('r', key);
    writer.write(&value);
    writer.write(", ");
    writer.write(&err);
    writer.write(" := ");
    if let Some(yield_ty) = crate::expr::failable_generator_call(codegen, call) {
        crate::expr::write_failable_generator_collect(
            codegen,
            yield_ty,
            writer,
            |codegen, writer| {
                codegen.set_raw_generator_call();
                generate_expr(codegen, call, writer)
            },
        )?;
    } else if conversion {
        generate_range_checked_conversio_result(codegen, call, writer)?;
    } else if sermo_failure {
        generate_sermo_failure_conversio_result(codegen, call, writer)?;
    } else if loud_parse {
        generate_loud_parse_conversio_result(codegen, call, writer)?;
    } else {
        codegen.mark_raw_failable_call(call);
        generate_expr(codegen, call, writer)?;
    }
    writer.newline();
    if conversion || sermo_failure || loud_parse {
        write_error_propagation_check(codegen, current_return_ty, writer, &err)?;
    } else {
        write_call_error_propagation_check(codegen, call, current_return_ty, writer, &err)?;
    }
    codegen.record_hoisted_failable_call(call, value);
    Ok(())
}

fn can_snapshot(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    !matches!(
        expr.kind,
        HirExpressionKind::Literal(_) | HirExpressionKind::Assign(..)
    ) && !is_failable_call_expr(codegen, expr)
        && !is_conditional_region(codegen, expr)
        && expr
            .ty
            .is_some_and(|ty| type_to_go(codegen, ty).is_ok_and(|g| !g.is_empty()))
}

fn reduction_iteration_fails(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Reduction {
        filter,
        body,
        lockstep,
        ..
    } = &expr.kind
    else {
        return false;
    };
    struct Finder<'a, 'b> {
        codegen: &'a GoCodegen<'b>,
        found: bool,
    }
    impl HirVisitor for Finder<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if is_failable_call_expr(self.codegen, expr)
                || is_range_checked_conversio(self.codegen, expr)
                || is_sermo_failure_conversio(self.codegen, expr)
                || is_loud_parse_conversio(self.codegen, expr)
            {
                self.found = true;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder {
        codegen,
        found: false,
    };
    for joined in lockstep {
        finder.visit_expr(&joined.source);
    }
    if let Some(filter) = filter {
        finder.visit_expr(filter);
    }
    if let Some(body) = body {
        finder.visit_block(body);
    }
    finder.found
}

fn has_hoistable_failure(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    if reduction_iteration_fails(codegen, expr)
        || is_failable_call_expr(codegen, expr)
        || is_conditional_region(codegen, expr)
        || is_range_checked_conversio(codegen, expr)
        || is_sermo_failure_conversio(codegen, expr)
        || is_loud_parse_conversio(codegen, expr)
    {
        return true;
    }
    match &expr.kind {
        HirExpressionKind::Call(callee, _, args, _) => {
            (!matches!(callee.kind, HirExpressionKind::Path(_))
                && has_hoistable_failure(codegen, callee))
                || args
                    .iter()
                    .any(|arg| has_hoistable_failure(codegen, &arg.expr))
        }
        HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
            has_hoistable_failure(codegen, receiver)
                || args
                    .iter()
                    .any(|arg| has_hoistable_failure(codegen, &arg.expr))
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            has_hoistable_failure(codegen, lhs)
                || (!matches!(op, HirBinOp::And | HirBinOp::Or | HirBinOp::Coalesce)
                    && has_hoistable_failure(codegen, rhs))
        }
        HirExpressionKind::Unary(_, operand)
        | HirExpressionKind::Field(operand, _)
        | HirExpressionKind::Throw(operand)
        | HirExpressionKind::Widen { operand, .. }
        | HirExpressionKind::Format { value: operand, .. }
        | HirExpressionKind::Conversion {
            source: operand, ..
        }
        | HirExpressionKind::Reduction {
            source: operand, ..
        } => has_hoistable_failure(codegen, operand),
        HirExpressionKind::Index(lhs, rhs)
        | HirExpressionKind::Assign(lhs, rhs)
        | HirExpressionKind::CopyInto {
            target: lhs,
            value: rhs,
        } => has_hoistable_failure(codegen, lhs) || has_hoistable_failure(codegen, rhs),
        HirExpressionKind::Range {
            start, end, step, ..
        } => {
            has_hoistable_failure(codegen, start)
                || has_hoistable_failure(codegen, end)
                || step
                    .as_deref()
                    .is_some_and(|s| has_hoistable_failure(codegen, s))
        }
        HirExpressionKind::Ascribe {
            source, entries, ..
        } => {
            has_hoistable_failure(codegen, source)
                || entries.as_ref().is_some_and(|fields| {
                    fields.iter().any(|field| {
                        field
                            .value
                            .as_ref()
                            .is_some_and(|v| has_hoistable_failure(codegen, v))
                    })
                })
        }
        HirExpressionKind::Tuple(elements, _) | HirExpressionKind::FormatCall(_, elements) => {
            elements.iter().any(|e| has_hoistable_failure(codegen, e))
        }
        HirExpressionKind::Array(elements) => elements.iter().any(|element| match element {
            HirArrayElement::Expr(e) | HirArrayElement::Spread(e) => {
                has_hoistable_failure(codegen, e)
            }
            HirArrayElement::Infer(_) => false,
        }),
        HirExpressionKind::Struct(_, fields) => fields
            .iter()
            .any(|(_, value)| has_hoistable_failure(codegen, value)),
        _ => false,
    }
}

fn has_hoistable_range_or_copy(codegen: &GoCodegen<'_>, expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Range { .. }
        | HirExpressionKind::CopyInto { .. }
        | HirExpressionKind::Reduction { .. } => has_hoistable_failure(codegen, expr),
        HirExpressionKind::Call(callee, _, args, _) => {
            (!matches!(callee.kind, HirExpressionKind::Path(_))
                && has_hoistable_range_or_copy(codegen, callee))
                || args
                    .iter()
                    .any(|arg| has_hoistable_range_or_copy(codegen, &arg.expr))
        }
        HirExpressionKind::MethodCall(receiver, _, _, args, _) => {
            has_hoistable_range_or_copy(codegen, receiver)
                || args
                    .iter()
                    .any(|arg| has_hoistable_range_or_copy(codegen, &arg.expr))
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            has_hoistable_range_or_copy(codegen, lhs)
                || (!matches!(op, HirBinOp::And | HirBinOp::Or | HirBinOp::Coalesce)
                    && has_hoistable_range_or_copy(codegen, rhs))
        }
        HirExpressionKind::Unary(_, operand)
        | HirExpressionKind::Field(operand, _)
        | HirExpressionKind::Throw(operand)
        | HirExpressionKind::Widen { operand, .. }
        | HirExpressionKind::Format { value: operand, .. }
        | HirExpressionKind::Conversion {
            source: operand, ..
        } => has_hoistable_range_or_copy(codegen, operand),
        HirExpressionKind::Index(lhs, rhs) | HirExpressionKind::Assign(lhs, rhs) => {
            has_hoistable_range_or_copy(codegen, lhs) || has_hoistable_range_or_copy(codegen, rhs)
        }
        HirExpressionKind::Ascribe {
            source, entries, ..
        } => {
            has_hoistable_range_or_copy(codegen, source)
                || entries.as_ref().is_some_and(|fields| {
                    fields.iter().any(|field| {
                        field
                            .value
                            .as_ref()
                            .is_some_and(|v| has_hoistable_range_or_copy(codegen, v))
                    })
                })
        }
        HirExpressionKind::Tuple(elements, _) | HirExpressionKind::FormatCall(_, elements) => {
            elements
                .iter()
                .any(|e| has_hoistable_range_or_copy(codegen, e))
        }
        HirExpressionKind::Array(elements) => elements.iter().any(|element| match element {
            HirArrayElement::Expr(e) | HirArrayElement::Spread(e) => {
                has_hoistable_range_or_copy(codegen, e)
            }
            HirArrayElement::Infer(_) => false,
        }),
        HirExpressionKind::Struct(_, fields) => fields
            .iter()
            .any(|(_, value)| has_hoistable_range_or_copy(codegen, value)),
        _ => false,
    }
}

fn write_hoisted_plain(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    kind: SnapshotKind,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let SnapshotKind::CallableField(field) = kind {
        let value = codegen.temp_name('v', codegen.next_site_key());
        writer.write("var ");
        writer.write(&value);
        writer.write(" = ");
        crate::expr::access::generate_field_expr(codegen, expr, expr, field, writer)?;
        writer.newline();
        codegen.record_hoisted_snapshot(expr, value, kind);
        return Ok(());
    }
    if kind == SnapshotKind::Place {
        let key = codegen.next_site_key();
        let value = codegen.temp_name('v', key);
        writer.write("var ");
        writer.write(&value);
        writer.write(" = &(");
        crate::expr::mut_erased::write_place_value(codegen, expr, writer)?;
        writer.writeln(")");
        codegen.record_hoisted_snapshot(expr, value, kind);
        return Ok(());
    }
    if kind == SnapshotKind::WideInt {
        let key = codegen.next_site_key();
        let value = codegen.temp_name('v', key);
        writer.write("var ");
        writer.write(&value);
        writer.write(" = ");
        crate::expr::inf::write_wide_tree(codegen, expr, writer)?;
        writer.newline();
        codegen.record_hoisted_snapshot(expr, value, kind);
        return Ok(());
    }
    let go_ty = match kind {
        SnapshotKind::ExactInt => codegen.rt_helper(&radix_codegen_shared::runtime_api::EXACT_X)?,
        SnapshotKind::ExactDec => {
            codegen.rt_helper(&radix_codegen_shared::runtime_api::DEC_CARRIER)?
        }
        SnapshotKind::Plain | SnapshotKind::Copy => {
            let Some(result_ty) = expr.ty else {
                return Err(unhoisted("a valueless expression"));
            };
            let go_ty = type_to_go(codegen, result_ty)?;
            if go_ty.is_empty() {
                return Err(unhoisted("a valueless expression"));
            }
            go_ty
        }
        // Handled above; the address and wide-int snapshots infer their Go type.
        SnapshotKind::Place | SnapshotKind::CallableField(_) | SnapshotKind::WideInt => {
            String::new()
        }
    };
    let key = codegen.next_site_key();
    let value = codegen.temp_name('v', key);
    writer.write("var ");
    writer.write(&value);
    writer.write(" ");
    writer.write(&go_ty);
    writer.write(" = ");
    match kind {
        SnapshotKind::ExactInt => {
            crate::expr::exact::generate_exact_operand(codegen, expr, writer)?
        }
        SnapshotKind::ExactDec => crate::expr::decimal::write_dec(codegen, expr, writer)?,
        SnapshotKind::Plain => generate_expr(codegen, expr, writer)?,
        SnapshotKind::Copy => {
            let ty = expr
                .ty
                .ok_or_else(|| unhoisted("a valueless copy argument"))?;
            let mut source = CodeWriter::new();
            generate_expr(codegen, expr, &mut source)?;
            let source = source.finish();
            writer.write(&crate::copy_value::copy_expr(codegen, ty, &source)?.unwrap_or(source));
        }
        SnapshotKind::Place | SnapshotKind::CallableField(_) | SnapshotKind::WideInt => {}
    }
    writer.newline();
    codegen.record_hoisted_snapshot(
        expr,
        value,
        if kind == SnapshotKind::Copy {
            SnapshotKind::Plain
        } else {
            kind
        },
    );
    Ok(())
}

fn unhoisted(construct: &str) -> CodegenError {
    CodegenError {
        message: format!("Go cannot unpack {construct}"),
        args: vec![DiagnosticArg::new("issue", "go_failable_call_unhoisted")],
    }
}

fn order_unsupported() -> CodegenError {
    CodegenError::not_yet(
        "a failable call after an expression with effects in the same Go statement \
                  cannot be hoisted without reordering them"
            .to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "go_failable_call_order_unsupported",
        )],
    )
}

impl GoCodegen<'_> {
    /// A failable call emitted as a value must be a raw-unpacked call (its
    /// statement unpacks the pair) or a hoisted one (never reaches here).
    ///
    /// # Errors
    ///
    /// Any other failable call in a failable body fails closed.
    pub(crate) fn require_unpacked_failable_call(
        &self,
        expr: &HirExpression,
    ) -> Result<(), CodegenError> {
        if self.in_failable_context() && !self.is_raw_failable_call(expr) {
            return Err(unhoisted("a failable call in this position"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SnapshotKind {
    Plain,
    Copy,
    CallableField(radix_lexer::Symbol),
    /// The temporary holds a pointer to the expression's caller place, not a
    /// copy of its value. A `mut` argument uses it so a later hoisted call
    /// cannot make the write-back land in a value snapshot instead of the
    /// caller slot.
    Place,
    ExactInt,
    WideInt,
    ExactDec,
}

enum HoistItem<'a> {
    Call(&'a HirExpression),
    Region(&'a HirExpression),
    Reduction(&'a HirExpression),
    Plain(&'a HirExpression, SnapshotKind),
}

fn arg_kinds(args: &[HirCallArg]) -> Vec<(&HirExpression, SnapshotKind)> {
    args.iter()
        .map(|arg| {
            let place = arg.marker == Some(radix_hir::HirArgMarker::Mut)
                && matches!(
                    arg.expr.kind,
                    HirExpressionKind::Path(_)
                        | HirExpressionKind::Field(..)
                        | HirExpressionKind::Index(..)
                );
            (
                &arg.expr,
                if place {
                    SnapshotKind::Place
                } else if arg.marker == Some(radix_hir::HirArgMarker::Copy) {
                    SnapshotKind::Copy
                } else {
                    SnapshotKind::Plain
                },
            )
        })
        .collect()
}

struct Collector<'a, 'b> {
    codegen: &'a GoCodegen<'b>,
    items: Vec<HoistItem<'a>>,
    /// An expression with effects was passed that stays in the statement.
    effects_before: bool,
}

impl<'a> Collector<'a, '_> {
    fn has_planned_item(&self, expr: &HirExpression) -> bool {
        self.items.iter().any(|item| match item {
            HoistItem::Call(e)
            | HoistItem::Region(e)
            | HoistItem::Reduction(e)
            | HoistItem::Plain(e, _) => e.id == expr.id,
        })
    }

    fn visit_ordered(&mut self, exprs: &[&'a HirExpression]) -> Result<(), CodegenError> {
        let with_kinds: Vec<(&'a HirExpression, SnapshotKind)> = exprs
            .iter()
            .map(|&expr| (expr, SnapshotKind::Plain))
            .collect();
        self.visit_ordered_with_kinds(&with_kinds)
    }

    /// Arguments in source order: a `mut` argument that names a place is
    /// snapshotted by address, so a later hoisted call cannot replace the
    /// caller slot with a value copy.
    fn visit_ordered_args(&mut self, args: &'a [HirCallArg]) -> Result<(), CodegenError> {
        let with_kinds: Vec<(&'a HirExpression, SnapshotKind)> = args
            .iter()
            .map(|arg| {
                let place = arg.marker == Some(radix_hir::HirArgMarker::Mut)
                    && matches!(
                        arg.expr.kind,
                        HirExpressionKind::Path(_)
                            | HirExpressionKind::Field(..)
                            | HirExpressionKind::Index(..)
                    );
                (
                    &arg.expr,
                    if place {
                        SnapshotKind::Place
                    } else if arg.marker == Some(radix_hir::HirArgMarker::Copy) {
                        SnapshotKind::Copy
                    } else {
                        SnapshotKind::Plain
                    },
                )
            })
            .collect();
        self.visit_ordered_with_kinds(&with_kinds)
    }

    fn visit_ordered_with_kinds(
        &mut self,
        exprs: &[(&'a HirExpression, SnapshotKind)],
    ) -> Result<(), CodegenError> {
        let last_hoistable = exprs
            .iter()
            .rposition(|(e, _)| has_hoistable_failure(self.codegen, e));
        let Some(last) = last_hoistable else {
            for (e, _) in exprs {
                self.visit(e, false)?;
            }
            return Ok(());
        };
        let last_failable_call = exprs.iter().rposition(|(e, _)| {
            expression_has_failable_call(self.codegen, e)
                || is_conditional_region(self.codegen, e)
                || expression_has_scalar_conversion(self.codegen, e)
        });
        let entry_effects = self.effects_before;
        for (i, (e, kind)) in exprs.iter().enumerate() {
            self.visit(e, false)?;
            if i < last {
                if self.has_planned_item(e) {
                    self.effects_before = entry_effects;
                } else if can_snapshot(self.codegen, e)
                    && (!self.effects_before || last_failable_call.is_some_and(|c| i < c))
                {
                    self.items.push(HoistItem::Plain(e, *kind));
                    self.effects_before = entry_effects;
                }
            }
        }
        Ok(())
    }
    /// Visit `expr` in evaluation order, collecting failable calls post-order.
    fn visit(&mut self, expr: &'a HirExpression, raw_root: bool) -> Result<(), CodegenError> {
        if self.codegen.hoisted_snapshot(expr).is_some() {
            return Ok(());
        }
        if reduction_iteration_fails(self.codegen, expr) {
            if self.effects_before {
                return Err(order_unsupported());
            }
            if let HirExpressionKind::Reduction { source, .. } = &expr.kind {
                self.visit(source, false)?;
            }
            self.items.push(HoistItem::Reduction(expr));
            self.effects_before = true;
            return Ok(());
        }
        if is_conditional_region(self.codegen, expr) {
            if self.effects_before {
                return Err(order_unsupported());
            }
            self.items.push(HoistItem::Region(expr));
            return Ok(());
        }
        match &expr.kind {
            HirExpressionKind::Call(..) | HirExpressionKind::MethodCall(..)
                if self.codegen.hoisted_failable_call(expr).is_some() =>
            {
                // Already hoisted by an enclosing emitter: a plain name now.
                Ok(())
            }
            HirExpressionKind::Call(callee, _, args, _) => {
                let failable = is_failable_call_expr(self.codegen, expr);
                let entry = self.effects_before;
                if matches!(callee.kind, HirExpressionKind::Path(def_id) if self.codegen.function_params(def_id).is_some())
                {
                    self.visit_ordered_args(args)?;
                } else {
                    self.visit(callee, false)?;
                    if self.has_planned_item(callee) {
                        self.visit_ordered_args(args)?;
                    } else {
                        let mut ordered: Vec<(&'a HirExpression, SnapshotKind)> =
                            Vec::with_capacity(args.len() + 1);
                        ordered.push((callee, SnapshotKind::Plain));
                        ordered.extend(arg_kinds(args));
                        self.visit_ordered_with_kinds(&ordered)?;
                    }
                }
                self.finish_call(expr, failable, raw_root, entry)
            }
            HirExpressionKind::MethodCall(receiver, method, _, args, _) => {
                let failable = is_failable_call_expr(self.codegen, expr);
                let entry = self.effects_before;
                let static_struct_receiver = matches!(
                    receiver.kind,
                    HirExpressionKind::Path(def_id) if self.codegen.is_struct_def(def_id)
                );
                let mutator = is_statement_form_mutator(self.codegen.resolve_symbol(*method));
                if static_struct_receiver || mutator {
                    self.visit(receiver, false)?;
                    self.visit_ordered_args(args)?;
                } else {
                    self.visit(receiver, false)?;
                    if self.has_planned_item(receiver) {
                        if crate::expr::mut_erased::needs_callable_field_snapshot(
                            self.codegen,
                            receiver,
                            *method,
                            args,
                        ) {
                            self.items.push(HoistItem::Plain(
                                receiver,
                                SnapshotKind::CallableField(*method),
                            ));
                        }
                        self.visit_ordered_args(args)?;
                    } else {
                        let mut ordered: Vec<(&'a HirExpression, SnapshotKind)> =
                            Vec::with_capacity(args.len() + 1);
                        ordered.push((
                            receiver,
                            if crate::expr::mut_erased::needs_callable_field_snapshot(
                                self.codegen,
                                receiver,
                                *method,
                                args,
                            ) {
                                SnapshotKind::CallableField(*method)
                            } else {
                                SnapshotKind::Plain
                            },
                        ));
                        ordered.extend(arg_kinds(args));
                        self.visit_ordered_with_kinds(&ordered)?;
                    }
                }
                self.finish_call(expr, failable, raw_root, entry)
            }
            HirExpressionKind::Binary(op, lhs, rhs) => {
                if matches!(op, HirBinOp::And | HirBinOp::Or | HirBinOp::Coalesce) {
                    self.visit(lhs, false)?;
                } else {
                    let lhs_kind = if crate::expr::exact::wide_origin_tree(self.codegen, expr)
                        || crate::expr::exact::wide_origin_tree(self.codegen, lhs)
                    {
                        SnapshotKind::WideInt
                    } else if crate::expr::exact::is_exact_binary(self.codegen, expr, *op, lhs, rhs)
                        || crate::expr::exact::is_exact_compare_lhs(self.codegen, *op, lhs, rhs)
                    {
                        SnapshotKind::ExactInt
                    } else if crate::expr::decimal::is_computation(self.codegen, expr)
                        || (crate::expr::decimal::is_decimal(self.codegen, lhs)
                            && crate::expr::decimal::is_decimal(self.codegen, rhs))
                    {
                        SnapshotKind::ExactDec
                    } else {
                        SnapshotKind::Plain
                    };
                    self.visit_ordered_with_kinds(&[
                        (lhs.as_ref(), lhs_kind),
                        (rhs.as_ref(), SnapshotKind::Plain),
                    ])?;
                }
                Ok(())
            }
            HirExpressionKind::Unary(_, operand)
            | HirExpressionKind::Field(operand, _)
            | HirExpressionKind::Throw(operand)
            | HirExpressionKind::Widen { operand, .. } => self.visit(operand, false),
            HirExpressionKind::Format { value, .. } => self.visit(value, false),
            HirExpressionKind::Index(object, index) => self.visit_ordered(&[object, index]),
            HirExpressionKind::Assign(lhs, rhs) => {
                self.visit(lhs, false)?;
                self.visit(rhs, false)?;
                self.effects_before = true;
                Ok(())
            }
            HirExpressionKind::CopyInto { target, value } => {
                self.visit_ordered(&[target, value])?;
                self.effects_before = true;
                Ok(())
            }
            HirExpressionKind::Range {
                start, end, step, ..
            } => {
                let mut bounds: Vec<&'a HirExpression> = vec![start, end];
                if let Some(step) = step {
                    bounds.push(step);
                }
                self.visit_ordered(&bounds)
            }
            HirExpressionKind::Reduction { source, .. } => {
                self.visit(source, false)?;
                self.effects_before = true;
                Ok(())
            }
            HirExpressionKind::Conversion { source, .. }
                if is_range_checked_conversio(self.codegen, expr) =>
            {
                // Moving the conversion ahead of an effect would reorder the
                // trap against it: leave it in place, where it panics.
                self.visit_hoistable_conversion(expr, source)
            }
            HirExpressionKind::Conversion { source, .. }
                if is_sermo_failure_conversio(self.codegen, expr) =>
            {
                // A leaf fault leaves the frame through the channel, so the
                // read runs before the statement, in order.
                self.visit_hoistable_conversion(expr, source)
            }
            HirExpressionKind::Conversion { source, .. }
                if is_loud_parse_conversio(self.codegen, expr) =>
            {
                // A parse failure leaves the frame through the channel, so
                // the parse runs before the statement, in order.
                self.visit_hoistable_conversion(expr, source)
            }
            HirExpressionKind::Conversion { source, .. } => self.visit(source, false),
            HirExpressionKind::Ascribe {
                source, entries, ..
            } => {
                let mut ordered = vec![source.as_ref()];
                if let Some(entries) = entries {
                    for field in entries {
                        if let Some(value) = &field.value {
                            ordered.push(value);
                        }
                    }
                }
                self.visit_ordered(&ordered)
            }
            HirExpressionKind::Tuple(elements, _) => {
                let refs: Vec<&'a HirExpression> = elements.iter().collect();
                self.visit_ordered(&refs)
            }
            HirExpressionKind::SinkInto { sink, item }
                if self.codegen.console_sink(sink).is_some() =>
            {
                self.visit(item, false)?;
                self.effects_before = true;
                Ok(())
            }
            HirExpressionKind::FormatCall(_, elements) => {
                let last_hoistable = elements
                    .iter()
                    .rposition(|e| has_hoistable_failure(self.codegen, e));
                let entry_effects = self.effects_before;
                for (i, element) in elements.iter().enumerate() {
                    self.visit(element, false)?;
                    let later_has_range_or_copy = elements[i + 1..].iter().any(|later| {
                        has_hoistable_range_or_copy(self.codegen, later)
                            || expression_has_scalar_conversion(self.codegen, later)
                    });
                    if last_hoistable.is_some_and(|last| i < last)
                        && (!self.effects_before || later_has_range_or_copy)
                        && !self.has_planned_item(element)
                        && can_snapshot(self.codegen, element)
                    {
                        let kind = if crate::expr::exact::wide_origin_tree(self.codegen, element) {
                            SnapshotKind::WideInt
                        } else if crate::expr::exact::is_exact_node(self.codegen, element) {
                            SnapshotKind::ExactInt
                        } else if crate::expr::decimal::is_computation(self.codegen, element) {
                            SnapshotKind::ExactDec
                        } else {
                            SnapshotKind::Plain
                        };
                        self.items.push(HoistItem::Plain(element, kind));
                        self.effects_before = entry_effects;
                    }
                }
                self.effects_before = true;
                Ok(())
            }
            HirExpressionKind::Array(elements) => {
                let refs: Vec<&'a HirExpression> = elements
                    .iter()
                    .filter_map(|element| match element {
                        HirArrayElement::Expr(e) | HirArrayElement::Spread(e) => Some(e),
                        HirArrayElement::Infer(_) => None,
                    })
                    .collect();
                self.visit_ordered(&refs)
            }
            HirExpressionKind::Struct(_, fields) => {
                let refs: Vec<&'a HirExpression> = fields.iter().map(|(_, v)| v).collect();
                self.visit_ordered(&refs)
            }
            // Leaves, and every construct whose children are conditionally or
            // repeatedly evaluated (`si`, loops, closures, handlers): nothing
            // is hoisted out of them. Their statements hoist on their own.
            _ => Ok(()),
        }
    }

    /// A conversion moves with its source only when no preceding effect stays behind.
    fn visit_hoistable_conversion(
        &mut self,
        expr: &'a HirExpression,
        source: &'a HirExpression,
    ) -> Result<(), CodegenError> {
        let entry = self.effects_before;
        self.visit(source, false)?;
        if !entry {
            self.items.push(HoistItem::Call(expr));
        }
        Ok(())
    }

    fn finish_call(
        &mut self,
        expr: &'a HirExpression,
        failable: bool,
        raw_root: bool,
        entry_effects: bool,
    ) -> Result<(), CodegenError> {
        if failable && !raw_root {
            if entry_effects {
                return Err(order_unsupported());
            }
            // The call's own effects move with it.
            self.effects_before = entry_effects;
            self.items.push(HoistItem::Call(expr));
        } else if !failable {
            self.effects_before = true;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "failable_hoist_test.rs"]
mod failable_hoist_test;
