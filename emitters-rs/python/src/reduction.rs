//! Python lowering for reductions.
//!
//! Scalar integer `sum` over an inline range folds through `_faber_sum`, so
//! each addition observes the exact-carrier overflow check MIR applies. Floating
//! range sums fold in source order and round each f32 addition.
//! Tensor grid reductions in device kernels are evaluated by the configured
//! worker pool in source order. Float `sum` and `product` use the shared
//! device contract: fixed 1,024-lane blocks, a left-to-right fold per block,
//! then a left-to-right fold of the partials. Positional reductions fold
//! per-chunk `(value, index)` partials through the same blocks and combine
//! them in chunk order: strict comparisons keep the lowest index on ties, and
//! NaN never replaces a number (matching the CPU device's lane fold).

use crate::PythonCodegen;
use crate::arith::{is_f32, peel};
use crate::error::{not_yet, unsupported};
use crate::expr::{generate_expr, write_range_call};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirModule, HirReductionOp, HirStatementKind,
};
use radix_types::{IndexExpr, Primitive, Type};

/// The name a hoisted carried reduction helper takes.
pub(crate) fn carried_def_name(id: radix_hir::HirId) -> String {
    format!("__carry_{}", id.0)
}

/// Hoist a carried-state reduction (`reduce <head> carry <init> as <acc> { ... }`)
/// as a local Python function evaluated at the expression's call site.
pub(crate) fn write_hoisted_carried_reduce(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let unsupported = || radix_codegen_shared::carried_reduce_target_unsupported_named("python");
    let HirExpressionKind::CarriedReduce {
        init,
        carry,
        state_ty,
        levels,
        nest,
    } = &expr.kind
    else {
        return Err(unsupported());
    };
    let mut bodies = Vec::new();
    if !carried_bodies(nest, *levels, &mut bodies) {
        return Err(unsupported());
    }
    let suspends = carried_suspends(codegen, init) || carried_suspends(codegen, nest);
    let uses_step_helper = carried_needs_step_helper(nest, *levels);
    let state = codegen.resolve_def(carry.0)?;
    let fn_name = carried_def_name(expr.id);
    if suspends {
        writer.writeln(&format!("async def {fn_name}():"));
    } else {
        writer.writeln(&format!("def {fn_name}():"));
    }
    writer.indent();
    let result = (|| -> Result<(), CodegenError> {
        crate::closure::write_captured_write_decls(codegen, expr, &[carry.0], writer)?;
        crate::closure::hoist(codegen, Some(init.as_ref()), writer)?;
        write_carried_state_store(codegen, state, *state_ty, init, writer)?;
        crate::closure::hoist(codegen, Some(nest.as_ref()), writer)?;
        let saved = codegen.replace_carried_step(Some(crate::CarriedStep {
            carry: carry.0,
            ty: *state_ty,
            bodies,
            active_loop: None,
            in_body: false,
            step_stop_flag: None,
            uses_step_helper,
            suspends,
        }));
        let walk_result = crate::expr::generate_control_stmt(codegen, nest, writer);
        codegen.replace_carried_step(saved);
        walk_result?;
        writer.writeln(&format!("return {state}"));
        Ok(())
    })();
    writer.dedent();
    result
}

/// Emit a carried-state reduction value by calling its hoisted helper.
pub(crate) fn generate_carried_reduce(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let unsupported = || radix_codegen_shared::carried_reduce_target_unsupported_named("python");
    let HirExpressionKind::CarriedReduce { init, nest, .. } = &expr.kind else {
        return Err(unsupported());
    };
    if !codegen.is_hoisted(expr.id) {
        return Err(unsupported());
    }
    if carried_suspends(codegen, init) || carried_suspends(codegen, nest) {
        writer.write("await ");
    }
    writer.write(&format!("{}()", carried_def_name(expr.id)));
    Ok(())
}

/// Write an assignment into the carried state variable, preserving Python's
/// value-copy semantics for vectors and matrices.
pub(crate) fn write_carried_state_store(
    codegen: &PythonCodegen<'_>,
    target: &str,
    state_ty: Option<radix_types::TypeId>,
    value: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let peeled = state_ty.map(|ty| codegen.types.get(peel(codegen, ty)));
    let is_vector = matches!(peeled, Some(Type::Vector(..)));
    let is_matrix = matches!(peeled, Some(Type::Matrix(..)));
    writer.write(target);
    writer.write(" = ");
    if is_matrix {
        writer.write("_faber_matrix_copy(");
    } else if is_vector {
        writer.write("list(");
    }
    generate_expr(codegen, value, writer)?;
    if is_vector || is_matrix {
        writer.write(")");
    }
    writer.newline();
    Ok(())
}

/// Find each innermost loop body of a carried reduction nest, refusing
/// threaded lockstep heads so they never degrade to sequential folds.
fn carried_bodies(
    expr: &HirExpression,
    levels: usize,
    out: &mut Vec<(radix_hir::HirId, radix_diagnostics::Span)>,
) -> bool {
    if levels == 0 {
        return false;
    }
    let descend = |body: &HirBlock, out: &mut Vec<_>| {
        if levels == 1 {
            out.push((expr.id, body.span));
            true
        } else if let Some(radix_hir::HirStatement {
            kind: HirStatementKind::Expr(next),
            ..
        }) = body.statements.last()
        {
            carried_bodies(next, levels - 1, out)
        } else if let Some(next) = body.expr.as_deref() {
            carried_bodies(next, levels - 1, out)
        } else {
            false
        }
    };
    match &expr.kind {
        HirExpressionKind::ForLockstep {
            thread: Some(_), ..
        } => false,
        HirExpressionKind::For { body, .. }
        | HirExpressionKind::ForLockstep { body, .. }
        | HirExpressionKind::ForRange { body, .. } => descend(body, out),
        _ => false,
    }
}

/// Whether `expr` suspends directly in this carried fold (skipping nested
/// closures).
fn carried_suspends(codegen: &PythonCodegen<'_>, expr: &HirExpression) -> bool {
    struct Scanner<'c, 'a> {
        codegen: &'c PythonCodegen<'a>,
        found: bool,
    }
    impl HirVisitor for Scanner<'_, '_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found || matches!(expr.kind, HirExpressionKind::Closure(..)) {
                return;
            }
            match &expr.kind {
                HirExpressionKind::Await(_) | HirExpressionKind::ReturnAwait(_) => {
                    self.found = true;
                    return;
                }
                HirExpressionKind::For { iter, .. }
                    if iter.ty.is_some_and(|ty| {
                        matches!(self.codegen.types.get(ty), Type::AsyncCursor(..))
                    }) =>
                {
                    self.found = true;
                    return;
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut scanner = Scanner {
        codegen,
        found: false,
    };
    scanner.visit_expr(expr);
    scanner.found
}

/// Whether any `ReduceNext` belonging to this carried fold sits inside a
/// nested loop or breakable shell inside the innermost carried body, where a
/// plain Python `continue` would target the inner loop instead of the carried
/// step.
fn carried_needs_step_helper(nest: &HirExpression, levels: usize) -> bool {
    use radix_hir::visit::walk_stmt;
    struct Scanner {
        inner_depth: usize,
        nest_remaining: usize,
        needs_helper: bool,
    }
    impl HirVisitor for Scanner {
        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            if self.needs_helper {
                return;
            }
            if matches!(stmt.kind, HirStatementKind::ReduceNext(_)) && self.inner_depth > 0 {
                self.needs_helper = true;
                return;
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.needs_helper
                || matches!(
                    expr.kind,
                    HirExpressionKind::CarriedReduce { .. } | HirExpressionKind::Closure(..)
                )
            {
                return;
            }
            match &expr.kind {
                HirExpressionKind::For { .. }
                | HirExpressionKind::ForLockstep { .. }
                | HirExpressionKind::ForRange { .. }
                    if self.nest_remaining > 0 =>
                {
                    self.nest_remaining -= 1;
                    walk_expr(self, expr);
                    self.nest_remaining += 1;
                }
                HirExpressionKind::For { .. }
                | HirExpressionKind::ForLockstep { .. }
                | HirExpressionKind::ForRange { .. } => {
                    self.inner_depth += 1;
                    walk_expr(self, expr);
                    self.inner_depth -= 1;
                }
                HirExpressionKind::Block(block) if block.breakable.is_some() => {
                    self.inner_depth += 1;
                    walk_expr(self, expr);
                    self.inner_depth -= 1;
                }
                _ => walk_expr(self, expr),
            }
        }
    }
    let mut scanner = Scanner {
        inner_depth: 0,
        nest_remaining: levels,
        needs_helper: false,
    };
    scanner.visit_expr(nest);
    scanner.needs_helper
}

/// Emit a reduction: an inline-range source takes the exact scalar fold; any
/// other source is a tensor grid reduction.
pub(crate) fn generate_reduction_expr(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if matches!(
        expr.kind,
        HirExpressionKind::Reduction {
            filum: Some(radix_hir::HirFilumDirective::Ordered),
            ..
        }
    ) {
        return Err(not_yet("reduction", "ordered thread reduction"));
    }
    if let HirExpressionKind::Reduction { source, .. } = &expr.kind
        && matches!(source.kind, HirExpressionKind::Range { .. })
    {
        return generate_range_sum_expr(codegen, expr, writer);
    }
    generate_grid_reduction_expr(codegen, expr, writer)
}

/// Emit scalar reductions over an inline range. Bounded integer sums keep the
/// `_faber_sum` fold so every addition observes the existing overflow contract.
fn generate_range_sum_expr(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Reduction {
        op,
        source,
        lockstep,
        coordinates,
        group,
        filum,
        binding,
        filter,
        body,
        identity,
        mutable,
        ..
    } = &expr.kind
    else {
        return Err(unsupported("reduction", "recovery expression"));
    };
    let HirExpressionKind::Range { .. } = &source.kind else {
        return Err(not_yet("reduction", "inline range source"));
    };
    if !coordinates.is_empty() || group.is_some() || filum.is_some() || filter.is_some() || *mutable
    {
        return Err(not_yet("reduction", "inline range reduction clauses"));
    }
    if !lockstep.is_empty() && body.is_none() {
        return Err(not_yet("reduction", "lockstep reduction requires a body"));
    }
    let term = match (binding.as_ref(), body.as_ref()) {
        (Some(_), Some(body)) => reduction_term(body).ok_or_else(|| {
            not_yet(
                "reduction",
                "Python range reduction requires a single expression term",
            )
        })?,
        (None, None)
            if matches!(
                op,
                HirReductionOp::Sum
                    | HirReductionOp::Product
                    | HirReductionOp::Max
                    | HirReductionOp::Min
                    | HirReductionOp::First
                    | HirReductionOp::Count
            ) =>
        {
            source.as_ref()
        }
        _ => return Err(not_yet("reduction", "range reduction body metadata")),
    };
    let term_ty = if body.is_none() {
        let source_ty = source
            .ty
            .ok_or_else(|| not_yet("reduction", "typed inline range source"))?;
        let Type::Range(element, _) = codegen.types.get(peel(codegen, source_ty)) else {
            return Err(not_yet("reduction", "typed inline range source"));
        };
        *element
    } else {
        term.ty
            .ok_or_else(|| not_yet("reduction", "typed scalar range term"))?
    };
    let term_type = codegen.types.get(peel(codegen, term_ty));
    match op {
        HirReductionOp::Sum
        | HirReductionOp::Product
        | HirReductionOp::Max
        | HirReductionOp::Min
            if !is_integer_type(codegen, term_ty) && !is_float(codegen, term_ty) =>
        {
            return Err(not_yet("reduction", "numeric inline range reduction term"));
        }
        HirReductionOp::All
        | HirReductionOp::Any
        | HirReductionOp::Count
        | HirReductionOp::First
            if body.is_some() && !matches!(term_type, Type::Primitive(Primitive::Bool)) =>
        {
            return Err(not_yet("reduction", "boolean inline range reduction term"));
        }
        HirReductionOp::ArgMax | HirReductionOp::ArgMin => {
            return Err(not_yet("reduction", "positional range reduction"));
        }
        _ => {}
    }

    let binder = binding
        .as_ref()
        .map(|(def, _)| codegen.resolve_def(*def))
        .transpose()?;
    let item = format!("__reduce{}_item", expr.id.0);
    let mut names = vec![binder.as_deref().unwrap_or(&item)];
    for extra in lockstep {
        names.push(codegen.resolve_def(extra.binding.0)?);
    }
    let target = if lockstep.is_empty() {
        names[0].to_owned()
    } else {
        format!("({})", names.join(", "))
    };
    let iterable = IterableSource::render(codegen, source, lockstep, expr.id.0)?;
    if *op == HirReductionOp::First {
        if identity.is_some() {
            return Err(not_yet("reduction", "range first identity"));
        }
        iterable.write_open(writer);
        writer.write("_faber_range_first(((");
        let variable = binder.as_deref().unwrap_or(&item);
        writer.write(variable);
        writer.write(", ");
        if body.is_some() {
            generate_expr(codegen, term, writer)?;
        } else {
            writer.write("True");
        }
        writer.write(") for ");
        writer.write(&target);
        writer.write(" in ");
        iterable.write_ref(writer);
        writer.write("))");
        iterable.write_close(writer);
        return Ok(());
    }
    if *op == HirReductionOp::Sum && is_integer_type(codegen, term_ty) {
        iterable.write_open(writer);
        if expr
            .ty
            .is_some_and(|ty| !crate::arith::is_unbounded_type(codegen, ty))
        {
            writer.write("_faber_sum(");
        } else {
            writer.write("__import__(\"builtins\").sum(");
        }
        writer.write("(");
        if binder.is_some() {
            generate_expr(codegen, term, writer)?;
            writer.write(" for ");
            writer.write(&target);
        } else {
            writer.write(&item);
            writer.write(" for ");
            writer.write(&item);
        }
        writer.write(" in ");
        iterable.write_ref(writer);
        writer.write(")");
        if let Some(width) = expr
            .ty
            .and_then(|ty| radix_types::numeric_width::numerus_integer_width(codegen.types, ty))
            .filter(|width| width.is_wide_int())
        {
            writer.write(&format!(
                ", {}, {}",
                width.int_bit_width().unwrap_or_default(),
                if width.is_signed_int() {
                    "True"
                } else {
                    "False"
                }
            ));
        }
        writer.write(")");
        iterable.write_close(writer);
        return Ok(());
    }

    iterable.write_open(writer);
    writer.write("_faber_range_reduce((");
    if binder.is_some() {
        generate_expr(codegen, term, writer)?;
        writer.write(" for ");
        writer.write(&target);
    } else {
        writer.write(if *op == HirReductionOp::Count {
            "True"
        } else {
            &item
        });
        writer.write(" for ");
        writer.write(&item);
    }
    writer.write(" in ");
    iterable.write_ref(writer);
    writer.write("), \"");
    let op_name = match op {
        HirReductionOp::Sum => "sum",
        HirReductionOp::Product => "product",
        HirReductionOp::Max => "max",
        HirReductionOp::Min => "min",
        HirReductionOp::All => "all",
        HirReductionOp::Any => "any",
        HirReductionOp::Count => "count",
        _ => return Err(not_yet("reduction", "inline range reduction operator")),
    };
    writer.write(op_name);
    writer.write("\"");
    if matches!(op, HirReductionOp::Max | HirReductionOp::Min)
        && let Some(identity) = identity
    {
        writer.write(", empty=");
        generate_expr(codegen, identity, writer)?;
        writer.write(", has_empty=True");
    }
    if *op == HirReductionOp::Product
        && expr
            .ty
            .is_none_or(|ty| crate::arith::is_unbounded_type(codegen, ty))
    {
        writer.write(", unbounded=True");
    }
    if *op == HirReductionOp::Product
        && let Some((bits, is_signed)) = expr
            .ty
            .and_then(|ty| radix_types::numeric_width::numerus_integer_width(codegen.types, ty))
            .and_then(|width| {
                width
                    .int_bit_width()
                    .map(|bits| (bits, width.is_signed_int()))
            })
    {
        writer.write(&format!(
            ", bits={bits}, signed={}",
            if is_signed { "True" } else { "False" }
        ));
    }
    if matches!(op, HirReductionOp::Sum | HirReductionOp::Product) && is_float(codegen, term_ty) {
        writer.write(", floating=True");
        if is_f32(codegen, term_ty) {
            writer.write(", narrow=True");
        }
    }
    writer.write(")");
    iterable.write_close(writer);
    Ok(())
}

/// A reduction's iterable sources, rendered once so a walrus temporary can be
/// hoisted out of the comprehension's iterable expression.
///
/// Python forbids an assignment expression anywhere inside a comprehension's
/// iterable expression, but a `mut` argument call spells its writeback as one.
/// When the sources carry a walrus, the sources are evaluated first in the
/// expression's own scope and bound to a temporary; the iterable itself is
/// only that name. The reduction — its term, its identity, every walrus they
/// carry — therefore keeps evaluating in the enclosing scope instead of a
/// wrapper function's.
struct IterableSource {
    text: String,
    hoisted: bool,
    temp: String,
}

impl IterableSource {
    fn render(
        codegen: &PythonCodegen<'_>,
        source: &HirExpression,
        lockstep: &[radix_hir::HirReductionLockstep],
        id: u32,
    ) -> Result<Self, CodegenError> {
        let mut scratch = CodeWriter::new();
        write_reduction_sources(codegen, source, lockstep, &mut scratch)?;
        let text = scratch.finish();
        Ok(Self {
            hoisted: text.contains(":="),
            text,
            temp: format!("__faber_src{id}"),
        })
    }

    fn write_open(&self, writer: &mut CodeWriter) {
        if self.hoisted {
            writer.write("(");
            writer.write(&self.temp);
            writer.write(" := ");
            writer.write(&self.text);
            writer.write(", ");
        }
    }

    fn write_ref(&self, writer: &mut CodeWriter) {
        if self.hoisted {
            writer.write(&self.temp);
        } else {
            writer.write(&self.text);
        }
    }

    fn write_close(&self, writer: &mut CodeWriter) {
        if self.hoisted {
            writer.write(")[1]");
        }
    }
}

fn write_reduction_sources(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    lockstep: &[radix_hir::HirReductionLockstep],
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if !lockstep.is_empty() {
        writer.write("_faber_lockstep(");
    }
    write_range_call(codegen, source, writer)?;
    for extra in lockstep {
        writer.write(", ");
        if matches!(extra.source.kind, HirExpressionKind::Range { .. }) {
            write_range_call(codegen, &extra.source, writer)?;
        } else {
            generate_expr(codegen, &extra.source, writer)?;
        }
    }
    if !lockstep.is_empty() {
        writer.write(")");
    }
    Ok(())
}

fn reduction_term(body: &HirBlock) -> Option<&HirExpression> {
    match (body.statements.as_slice(), body.expr.as_deref()) {
        ([], Some(expr)) => Some(expr),
        ([statement], None) => match &statement.kind {
            HirStatementKind::Return(Some(expr)) => Some(expr),
            _ => None,
        },
        _ => None,
    }
}

fn is_integer_type(codegen: &PythonCodegen<'_>, ty: radix_types::TypeId) -> bool {
    matches!(
        codegen.types.get(crate::arith::peel(codegen, ty)),
        Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
    )
}

/// Whether this module contains a reduction expression which needs the runtime helper.
pub(crate) fn module_uses(hir: &HirModule) -> bool {
    struct Finder(bool);

    impl HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            self.0 |= matches!(expr.kind, HirExpressionKind::Reduction { .. });
            walk_expr(self, expr);
        }
    }

    let mut finder = Finder(false);
    finder.visit_program(hir);
    finder.0
}

/// Emit the ordered, parallel reduction helper when this unit contains a reduction.
pub(crate) fn write_helpers(writer: &mut CodeWriter, used: bool) {
    if !used {
        return;
    }

    writer.writeln("def _faber_reduce_f32(value):");
    writer.indented(|writer| {
        writer.writeln("try:");
        writer.indented(|writer| {
            writer.writeln("return __import__(\"struct\").unpack(\"f\", __import__(\"struct\").pack(\"f\", value))[0]");
        });
        writer.writeln("except OverflowError:");
        writer.indented(|writer| {
            writer.writeln("return float(\"inf\") if value > 0 else float(\"-inf\")");
        });
    });
    writer.newline();
    writer.writeln("def _faber_reduce_int(value, bits=0, signed=False):");
    writer.indented(|writer| {
        writer.writeln(
            "lo = -(1 << (bits - 1)) if bits and signed else (0 if bits else -9223372036854775808)",
        );
        writer.writeln(
            "hi = (1 << (bits - (1 if signed else 0))) - 1 if bits else 18446744073709551615",
        );
        writer.writeln("if value < lo or value > hi:");
        writer.indented(|writer| {
            writer.writeln(&format!(
                "raise FaberTrap(\"integer overflow\", {})",
                crate::trap::program_logic_class()
            ));
        });
        writer.writeln("return value");
    });
    writer.newline();
    writer.writeln("def _faber_range_first(values):");
    writer.indented(|writer| {
        writer.writeln("seen = False");
        writer.writeln("result = None");
        writer.writeln("for value, matches in values:");
        writer.indented(|writer| {
            writer.writeln("if matches and not seen:");
            writer.indented(|writer| {
                writer.writeln("result = value");
                writer.writeln("seen = True");
            });
        });
        writer.writeln("return result");
    });
    writer.newline();
    writer.writeln("def _faber_range_reduce(values, op, floating=False, narrow=False, empty=None, has_empty=False, unbounded=False, bits=0, signed=False):");
    writer.indented(|writer| {
        writer.writeln("seen = False");
        writer.writeln("if op == \"sum\":");
        writer.indented(|writer| writer.writeln("total = 0.0"));
        writer.writeln("elif op == \"product\":");
        writer.indented(|writer| writer.writeln("total = 1.0 if floating else 1"));
        writer.writeln("elif op == \"all\":");
        writer.indented(|writer| writer.writeln("total = True"));
        writer.writeln("elif op == \"any\" or op == \"count\":");
        writer.indented(|writer| writer.writeln("total = False if op == \"any\" else 0"));
        writer.writeln("for value in values:");
        writer.indented(|writer| {
            writer.writeln("if op == \"sum\":");
            writer.indented(|writer| {
                writer.writeln("if narrow:");
                writer.indented(|writer| writer.writeln("value = _faber_reduce_f32(value)"));
                writer.writeln("total = total + value");
                writer.writeln("if narrow:");
                writer.indented(|writer| writer.writeln("total = _faber_reduce_f32(total)"));
            });
            writer.writeln("elif op == \"product\":");
            writer.indented(|writer| {
                writer.writeln("if floating:");
                writer.indented(|writer| {
                    writer.writeln("if narrow:");
                    writer.indented(|writer| writer.writeln("value = _faber_reduce_f32(value)"));
                    writer.writeln("total = total * value");
                    writer.writeln("if narrow:");
                    writer.indented(|writer| writer.writeln("total = _faber_reduce_f32(total)"));
                });
                writer.writeln("elif unbounded:");
                writer.indented(|writer| writer.writeln("total = total * value"));
                writer.writeln("else:");
                writer.indented(|writer| {
                    writer.writeln("total = _faber_reduce_int(total * value, bits, signed)")
                });
            });
            writer.writeln("elif op == \"max\" or op == \"min\":");
            writer.indented(|writer| {
                writer.writeln("if not seen or _faber_arg_takes(value, total, op == \"max\"):");
                writer.indented(|writer| writer.writeln("total = value"));
            });
            writer.writeln("elif op == \"all\":");
            writer.indented(|writer| writer.writeln("total = total and value"));
            writer.writeln("elif op == \"any\":");
            writer.indented(|writer| writer.writeln("total = total or value"));
            writer.writeln("elif op == \"count\" and value:");
            writer.indented(|writer| writer.writeln("total = total + 1"));
            writer.writeln("seen = True");
        });
        writer.writeln("if not seen and (op == \"max\" or op == \"min\"):");
        writer.indented(|writer| writer.writeln("return empty if has_empty else None"));
        writer.writeln("return total");
    });
    writer.newline();
    writer.writeln("def _faber_arg_takes(candidate, best, want_max):");
    writer.indented(|writer| {
        writer.writeln("if candidate != candidate:");
        writer.indented(|writer| writer.writeln("return False"));
        writer
            .writeln("return best != best or (candidate > best if want_max else candidate < best)");
    });
    writer.newline();
    writer.writeln("def _faber_grid_reduce(source, term, op, coordinate_rank=0, floating=False, narrow=False, empty=None, has_empty=False, group_axes=None, group_store=None, bits=0, signed=False):");
    writer.indented(|writer| {
        writer.writeln("if coordinate_rank and hasattr(source, \"_coordinate_items\"):");
        writer.indented(|writer| writer.writeln("items = source._coordinate_items()"));
        writer.writeln("elif coordinate_rank:");
        writer.indented(|writer| {
            writer.writeln("items = (((index,), value) for index, value in enumerate(source))");
        });
        writer.writeln("else:");
        writer.indented(|writer| writer.writeln("items = (((), value) for value in source)"));
        writer.writeln("items = list(items)");
        writer.writeln("if group_axes is not None:");
        writer.indented(|writer| {
            writer.writeln("if not hasattr(source, \"shape\"):");
            // Defensive: the typechecker guarantees a grouped source is a
            // tensor, so this never fires through a checked program — a
            // native failure, not a Faber-raised trap.
            writer.indented(|writer| writer.writeln("raise TypeError(\"grouped reduction requires a tensor source\")"));
            writer.writeln("group_shape = [source.shape[axis] for axis in group_axes]");
            writer.writeln("bucket_count = _FaberTensor._element_count(group_shape)");
            writer.writeln("initial = empty if has_empty else ((1.0 if floating else 1) if op == \"product\" else (0.0 if floating else 0))");
            writer.writeln("values = [initial for _ in range(bucket_count)]");
            writer.writeln("seen = [False for _ in range(bucket_count)]");
            writer.writeln("for coordinate, source_value in items:");
            writer.indented(|writer| {
                writer.writeln("bucket = 0");
                writer.writeln("for axis in group_axes:");
                writer.indented(|writer| {
                    writer.writeln("bucket = bucket * source.shape[axis] + coordinate[axis]");
                });
                writer.writeln("value = term((coordinate, source_value))");
                writer.writeln("if op == \"sum\":");
                writer.indented(|writer| {
                    writer.writeln("if narrow:");
                    writer.indented(|writer| writer.writeln("value = _faber_reduce_f32(value)"));
                    writer.writeln("values[bucket] = values[bucket] + value");
                    writer.writeln("if narrow:");
                    writer.indented(|writer| writer.writeln("values[bucket] = _faber_reduce_f32(values[bucket])"));
                    writer.writeln("elif not floating:");
                    writer.indented(|writer| writer.writeln("values[bucket] = _faber_reduce_int(values[bucket])"));
                });
                writer.writeln("elif op == \"product\":");
                writer.indented(|writer| {
                    writer.writeln("if narrow:");
                    writer.indented(|writer| writer.writeln("value = _faber_reduce_f32(value)"));
                    writer.writeln("values[bucket] = values[bucket] * value");
                    writer.writeln("if narrow:");
                    writer.indented(|writer| writer.writeln("values[bucket] = _faber_reduce_f32(values[bucket])"));
                    writer.writeln("elif not floating:");
                    writer.indented(|writer| writer.writeln("values[bucket] = _faber_reduce_int(values[bucket], bits, signed)"));
                });
                writer.writeln("elif op == \"max\" or op == \"min\":");
                writer.indented(|writer| {
                    writer.writeln("if not seen[bucket] or (op == \"max\" and value > values[bucket]) or (op == \"min\" and value < values[bucket]):");
                    writer.indented(|writer| writer.writeln("values[bucket] = value"));
                });
                writer.writeln("seen[bucket] = True");
            });
            writer.writeln("return _FaberTensor.from_flat(values, group_shape, group_store)");
        });
        writer.writeln("worker_count = globals().get(\"_FABER_WORKER_COUNT\")");
        writer.writeln("if worker_count is None:");
        writer.indented(|writer| {
            writer.writeln("worker_count = max(1, (__import__(\"os\").cpu_count() or 1) // 2)");
        });
        writer.writeln("batch_size = max(1, (len(items) + worker_count * 4 - 1) // (worker_count * 4))");
        writer.writeln("batches = (items[start:start + batch_size] for start in range(0, len(items), batch_size))");
        writer.writeln("with __import__(\"concurrent.futures\").futures.ThreadPoolExecutor(max_workers=worker_count) as workers:");
        writer.indented(|writer| {
            writer.writeln("value_batches = workers.map(lambda batch: [term(item) for item in batch], batches)");
            writer.writeln("values = [value for batch in value_batches for value in batch]");
        });
        writer.writeln("if not values:");
        writer.indented(|writer| {
            writer.writeln("if has_empty:");
            writer.indented(|writer| writer.writeln("return empty"));
            writer.writeln("if op == \"sum\":");
            writer.indented(|writer| writer.writeln("return 0.0 if floating else 0"));
            writer.writeln("if op == \"product\":");
            writer.indented(|writer| writer.writeln("return 1.0 if floating else 1"));
            writer.writeln("if op == \"all\":");
            writer.indented(|writer| writer.writeln("return True"));
            writer.writeln("if op == \"any\":");
            writer.indented(|writer| writer.writeln("return False"));
            writer.writeln("if op == \"count\":");
            writer.indented(|writer| writer.writeln("return 0"));
            writer.writeln("return None");
        });
        writer.writeln("if op == \"sum\" or op == \"product\":");
        writer.indented(|writer| {
            writer.writeln("if floating:");
            writer.indented(|writer| {
                writer.writeln("partials = []");
                writer.writeln("for start in range(0, len(values), 1024):");
                writer.indented(|writer| {
                    writer.writeln("partial = 0.0 if op == \"sum\" else 1.0");
                    writer.writeln("for value in values[start:start + 1024]:");
                    writer.indented(|writer| {
                        writer.writeln("if narrow:");
                        writer.indented(|writer| writer.writeln("value = _faber_reduce_f32(value)"));
                        writer.writeln("if op == \"sum\":");
                        writer.indented(|writer| {
                            writer.writeln("partial = partial + value");
                            writer.writeln("if narrow:");
                            writer.indented(|writer| writer.writeln("partial = _faber_reduce_f32(partial)"));
                        });
                        writer.writeln("else:");
                        writer.indented(|writer| {
                            writer.writeln("partial = partial * value");
                            writer.writeln("if narrow:");
                            writer.indented(|writer| writer.writeln("partial = _faber_reduce_f32(partial)"));
                        });
                    });
                    writer.writeln("partials.append(partial)");
                });
                writer.writeln("total = 0.0 if op == \"sum\" else 1.0");
                writer.writeln("for partial in partials:");
                writer.indented(|writer| {
                    writer.writeln("if op == \"sum\":");
                    writer.indented(|writer| {
                        writer.writeln("total = total + partial");
                        writer.writeln("if narrow:");
                        writer.indented(|writer| writer.writeln("total = _faber_reduce_f32(total)"));
                    });
                    writer.writeln("else:");
                    writer.indented(|writer| {
                        writer.writeln("total = total * partial");
                        writer.writeln("if narrow:");
                        writer.indented(|writer| writer.writeln("total = _faber_reduce_f32(total)"));
                    });
                });
                writer.writeln("return total");
            });
            writer.writeln("total = 0 if op == \"sum\" else 1");
            writer.writeln("for value in values:");
            writer.indented(|writer| {
                writer.writeln("if op == \"sum\":");
                writer.indented(|writer| writer.writeln("total = _faber_reduce_int(total + value)"));
                writer.writeln("else:");
                writer.indented(|writer| writer.writeln("total = _faber_reduce_int(total * value, bits, signed)"));
            });
            writer.writeln("return total");
        });
        writer.writeln("if op == \"max\" or op == \"min\":");
        writer.indented(|writer| {
            writer.writeln("total = values[0]");
            writer.writeln("for value in values[1:]:");
            writer.indented(|writer| {
                writer.writeln("if (op == \"max\" and value > total) or (op == \"min\" and value < total):");
                writer.indented(|writer| writer.writeln("total = value"));
            });
            writer.writeln("return total");
        });
        // Positional reductions: per-chunk (value, index) partials over the
        // same 1,024-lane blocks, then an ordered combine. Strict comparisons
        // keep the earlier index on ties; NaN never replaces a number, and a
        // number replaces NaN — the CPU device's lane-fold rule.
        writer.writeln("if op == \"argmax\" or op == \"argmin\":");
        writer.indented(|writer| {
            writer.writeln("want_max = op == \"argmax\"");
            writer.writeln("partials = []");
            writer.writeln("for start in range(0, len(values), 1024):");
            writer.indented(|writer| {
                writer.writeln("chunk = values[start:start + 1024]");
                writer.writeln("partial = (chunk[0], start)");
                writer.writeln("for offset in range(1, len(chunk)):");
                writer.indented(|writer| {
                    writer.writeln("if _faber_arg_takes(chunk[offset], partial[0], want_max):");
                    writer.indented(|writer| {
                        writer.writeln("partial = (chunk[offset], start + offset)");
                    });
                });
                writer.writeln("partials.append(partial)");
            });
            writer.writeln("total = partials[0]");
            writer.writeln("for partial in partials[1:]:");
            writer.indented(|writer| {
                writer.writeln("if _faber_arg_takes(partial[0], total[0], want_max):");
                writer.indented(|writer| writer.writeln("total = partial"));
            });
            writer.writeln("return total[1]");
        });
        writer.writeln("if op == \"all\":");
        writer.indented(|writer| writer.writeln("return all(values)"));
        writer.writeln("if op == \"any\":");
        writer.indented(|writer| writer.writeln("return any(values)"));
        writer.writeln("if op == \"count\":");
        writer.indented(|writer| writer.writeln("return sum(int(value) for value in values)"));
        // Defensive: codegen only passes operators handled above, so this
        // never fires through a checked program — a native failure, not a
        // Faber-raised trap.
        writer.writeln("raise ValueError(\"unsupported grid reduction operator\")");
    });
    writer.newline();
}

/// Lower a whole-tensor or grouped tensor reduction to the Python helper.
fn generate_grid_reduction_expr(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Reduction {
        op,
        source,
        lockstep,
        coordinates,
        group,
        filum: _,
        binding,
        filter,
        body,
        identity,
        ..
    } = &expr.kind
    else {
        return Err(unsupported("reduction", "recovery expression"));
    };
    if !lockstep.is_empty() {
        return Err(not_yet(
            "reduction",
            "tensor-primary lockstep reduction sources",
        ));
    }
    if filter.is_some() {
        return Err(not_yet(
            "reduction",
            "filtered reductions are not yet supported on Python",
        ));
    }

    let source_ty = source
        .ty
        .map(|ty| peel(codegen, ty))
        .ok_or_else(|| not_yet("reduction", "typed tensor source"))?;
    let Type::Tensor(element, shape) = codegen.types.get(source_ty) else {
        return Err(not_yet("reduction", "tensor source"));
    };
    let rank = match codegen.types.get_index(*shape) {
        IndexExpr::Tuple(axes) => axes.len(),
        _ => 1,
    };
    if !coordinates.is_empty() && coordinates.len() != rank {
        return Err(not_yet("reduction", "coordinate rank"));
    }

    let group_axes = if let Some(group) = group {
        if !matches!(
            op,
            HirReductionOp::Sum
                | HirReductionOp::Product
                | HirReductionOp::Max
                | HirReductionOp::Min
        ) {
            return Err(not_yet("reduction", "grouped grid reduction operator"));
        }
        if coordinates.len() != rank {
            return Err(not_yet("reduction", "grouped grid reduction coordinates"));
        }
        let keys = radix_hir::reduction_group_keys(group);
        if keys.is_empty() {
            return Err(not_yet("reduction", "grouped grid reduction keys"));
        }
        let mut axes = Vec::with_capacity(keys.len());
        for key in keys {
            let HirExpressionKind::Path(def) = &key.kind else {
                return Err(not_yet("reduction", "grouped grid reduction keys"));
            };
            let Some(axis) = coordinates
                .iter()
                .position(|(coordinate, _)| coordinate == def)
            else {
                return Err(not_yet("reduction", "grouped grid reduction keys"));
            };
            if axes.contains(&axis) {
                return Err(not_yet("reduction", "grouped grid reduction keys"));
            }
            axes.push(axis);
        }
        Some(axes)
    } else {
        None
    };
    let op_name = match op {
        HirReductionOp::Sum => "sum",
        HirReductionOp::Product => "product",
        HirReductionOp::Max => "max",
        HirReductionOp::Min => "min",
        HirReductionOp::All => "all",
        HirReductionOp::Any => "any",
        HirReductionOp::Count => "count",
        HirReductionOp::ArgMax => "argmax",
        HirReductionOp::ArgMin => "argmin",
        HirReductionOp::First => return Err(not_yet("reduction", "positional reduction")),
        HirReductionOp::Param(_) => return Err(not_yet("reduction", "parameterized operator")),
    };
    // An arg extremum reports the winning linear index, like the CPU device's
    // lane fold; a higher-rank result is a coordinate tuple, which this emitter
    // does not model.
    if matches!(op, HirReductionOp::ArgMax | HirReductionOp::ArgMin) && rank != 1 {
        return Err(not_yet("reduction", "positional reduction over rank != 1"));
    }

    // No explicit lane read can exist: the `thread lane` directive binds no
    // name, so no body path resolves to one.
    writer.write("_faber_grid_reduce(");
    crate::expr::generate_expr(codegen, source, writer)?;
    writer.write(", ");
    if let (Some((binding_id, _)), Some(body)) = (binding, body) {
        let term = grid_reduction_term(body)?;
        let mapper = format!("__faber_reduce_item_{}", expr.id.0);
        writer.write("lambda ");
        writer.write(&mapper);
        writer.write(": (lambda ");
        let mut names = Vec::with_capacity(coordinates.len() + 1);
        for (coordinate, _) in coordinates {
            names.push(codegen.resolve_def(*coordinate)?.to_owned());
        }
        names.push(codegen.resolve_def(*binding_id)?.to_owned());
        writer.write(&names.join(", "));
        writer.write(": ");
        crate::expr::generate_expr(codegen, term, writer)?;
        writer.write(")(*(");
        writer.write(&mapper);
        writer.write("[0] + (");
        writer.write(&mapper);
        writer.write("[1],)))");
    } else {
        writer.write("lambda __faber_reduce_item: __faber_reduce_item[1]");
    }
    writer.write(", \"");
    writer.write(op_name);
    writer.write("\", coordinate_rank=");
    writer.write(&coordinates.len().to_string());
    if let Some(axes) = &group_axes {
        writer.write(", group_axes=[");
        writer.write(
            &axes
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", "),
        );
        writer.write("]");
        if let Some(result_element) =
            expr.ty
                .and_then(|ty| match codegen.types.get(peel(codegen, ty)) {
                    Type::Tensor(element, _) => Some(*element),
                    _ => None,
                })
            && let Some(policy) = crate::store::tensor_store_policy(codegen, result_element)
        {
            writer.write(", group_store=");
            writer.write(&policy);
        }
    }
    if matches!(op, HirReductionOp::Sum | HirReductionOp::Product) {
        let result_element = expr
            .ty
            .and_then(|ty| match codegen.types.get(peel(codegen, ty)) {
                Type::Tensor(element, _) => Some(*element),
                _ => None,
            });
        let term_floating = body
            .as_ref()
            .and_then(|body| reduction_term(body))
            .and_then(|term| term.ty)
            .is_some_and(|ty| is_float(codegen, ty));
        let floating = result_element.is_some_and(|ty| is_float(codegen, ty))
            || term_floating
            || (group_axes.is_none() && expr.ty.is_some_and(|ty| is_float(codegen, ty)))
            || is_float(codegen, *element);
        let narrow = floating
            && result_element
                .or(expr.ty)
                .is_some_and(|ty| is_f32(codegen, ty));
        writer.write(if floating {
            ", floating=True"
        } else {
            ", floating=False"
        });
        if narrow {
            writer.write(", narrow=True");
        }
        if *op == HirReductionOp::Product
            && !floating
            && let Some((bits, is_signed)) = result_element
                .or(expr.ty)
                .and_then(|ty| radix_types::numeric_width::numerus_integer_width(codegen.types, ty))
                .and_then(|width| {
                    width
                        .int_bit_width()
                        .map(|bits| (bits, width.is_signed_int()))
                })
        {
            writer.write(&format!(
                ", bits={bits}, signed={}",
                if is_signed { "True" } else { "False" }
            ));
        }
    }
    if let Some(identity) = identity {
        writer.write(", empty=");
        crate::expr::generate_expr(codegen, identity, writer)?;
        writer.write(", has_empty=True");
    }
    writer.write(")");
    Ok(())
}

fn grid_reduction_term(body: &radix_hir::HirBlock) -> Result<&HirExpression, CodegenError> {
    match (body.statements.as_slice(), body.expr.as_deref()) {
        ([], Some(expr)) => Ok(expr),
        ([statement], None) => match &statement.kind {
            HirStatementKind::Return(Some(expr)) => Ok(expr),
            _ => Err(not_yet("reduction", "statement-bearing reduction term")),
        },
        _ => Err(not_yet("reduction", "statement-bearing reduction term")),
    }
}

fn is_float(codegen: &PythonCodegen<'_>, ty: radix_types::TypeId) -> bool {
    matches!(
        codegen.types.get(peel(codegen, ty)),
        Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, _)
            | Type::PolicyFloat(_, _)
    )
}
