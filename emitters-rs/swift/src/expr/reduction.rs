//! Swift lowering for scalar reductions over written ranges.
//!
//! The source bounds form the iteration sequence before the explicit identity
//! is evaluated. Keeping those values in locals preserves single evaluation
//! and the runner's error ordering; each term runs in a closure so a Faber
//! `return` leaves only that term, not the enclosing Swift function.

use super::control::write_typed_swift_range;
use super::generate_expr;
use crate::SwiftCodegen;
use crate::types::type_to_swift;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirBlock, HirExpression, HirExpressionKind, HirReductionOp, HirStatementKind};
use radix_types::{Primitive, Type, TypeId};

/// A valid feature this crate has not implemented yet.
fn not_yet() -> CodegenError {
    CodegenError::not_yet(
        "Swift reduction lowering currently supports scalar reductions over written ranges"
            .to_owned(),
        vec![DiagnosticArg::new(
            "issue",
            "swift_reduction_source_unsupported",
        )],
    )
}

pub(super) fn term_value(block: &HirBlock) -> Option<&HirExpression> {
    if let Some(tail) = block.expr.as_deref() {
        return Some(tail);
    }
    block.statements.iter().find_map(|statement| {
        if let HirStatementKind::Return(Some(value)) = &statement.kind {
            Some(value)
        } else {
            None
        }
    })
}

fn generate_integer_term_body(
    codegen: &SwiftCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for statement in &block.statements {
        if let HirStatementKind::Return(Some(value)) = &statement.kind {
            writer.write("return ");
            super::exact::generate_exact_operand(codegen, value, writer)?;
            writer.newline();
        } else {
            crate::stmt::generate_stmt(codegen, statement, writer)?;
        }
    }
    if let Some(value) = block.expr.as_deref() {
        writer.write("return ");
        super::exact::generate_exact_operand(codegen, value, writer)?;
        writer.newline();
    }
    Ok(())
}

/// Emit a non-exact term body whose value is the closure's result.
///
/// Swift only infers an implicit return for a single-expression closure, so
/// every term that carries statements needs an explicit `return`, as the
/// exact-integer path already writes.
fn generate_value_term_body(
    codegen: &SwiftCodegen<'_>,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for statement in &block.statements {
        if let HirStatementKind::Return(Some(value)) = &statement.kind {
            writer.write("return ");
            super::generate_expr(codegen, value, writer)?;
            writer.newline();
        } else {
            crate::stmt::generate_stmt(codegen, statement, writer)?;
        }
    }
    if let Some(value) = block.expr.as_deref() {
        writer.write("return ");
        super::generate_expr(codegen, value, writer)?;
        writer.newline();
    }
    Ok(())
}

fn swift_type(codegen: &SwiftCodegen<'_>, ty: TypeId) -> Result<String, CodegenError> {
    type_to_swift(codegen, ty)
}

fn is_bool(codegen: &SwiftCodegen<'_>, ty: TypeId) -> bool {
    matches!(codegen.types.get(ty), Type::Primitive(Primitive::Bool))
}

/// A grouped tensor reduction that drops exactly one source coordinate.
struct TensorAxisReduction<'a> {
    source: &'a HirExpression,
    axis: usize,
    op: HirReductionOp,
    binding: Option<(radix_hir::DefId, radix_lexer::Symbol)>,
    body: Option<&'a HirBlock>,
    identity: Option<&'a HirExpression>,
    source_element: TypeId,
    result_element: TypeId,
}

/// Recognize a grouped tensor `Sum`/`Max`/`Min` that reduces one axis.
///
/// The source coordinates name every input axis; the grouping key keeps all
/// but one of them, so the missing coordinate is the axis reduced away. A
/// body-carrying reduction may change the element family (the dynamic integer
/// `mean` sum converts each term to `fractus`); a body-less one keeps it.
fn tensor_axis_reduction<'a>(
    codegen: &SwiftCodegen<'_>,
    expr: &'a HirExpression,
) -> Option<TensorAxisReduction<'a>> {
    let HirExpressionKind::Reduction {
        op,
        source,
        coordinates,
        group: Some(group),
        filum: None,
        binding,
        filter: None,
        body,
        identity,
        ..
    } = &expr.kind
    else {
        return None;
    };
    if !matches!(
        op,
        HirReductionOp::Sum | HirReductionOp::Max | HirReductionOp::Min
    ) {
        return None;
    }
    let source_element = super::collection::tensor_element_type(codegen, source.ty)?;
    let result_element = super::collection::tensor_element_type(codegen, expr.ty)?;
    let numeric = |ty| {
        matches!(
            crate::types::bare_float(codegen.types.get(ty)),
            Type::Primitive(Primitive::Int | Primitive::Float)
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        )
    };
    if !numeric(source_element) || !numeric(result_element) {
        return None;
    }
    match (binding, body) {
        (None, None) => {
            // A host integer sum widens its result width; every other
            // body-less shape keeps the source element.
            let both_integers = matches!(
                crate::types::bare_float(codegen.types.get(source_element)),
                Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
            ) && matches!(
                crate::types::bare_float(codegen.types.get(result_element)),
                Type::Primitive(Primitive::Int) | Type::SizedNumeric(Primitive::Int, _)
            );
            if source_element != result_element && !(*op == HirReductionOp::Sum && both_integers) {
                return None;
            }
        }
        (Some(_), Some(body)) => {
            let term = term_value(body)?;
            if !term.ty.is_some_and(numeric) {
                return None;
            }
        }
        _ => return None,
    }
    // A one-coordinate grouping key is the bare coordinate, not a one-item
    // array; a wider key keeps its coordinates in source order.
    let keys: Vec<&HirExpression> = match &group.kind {
        HirExpressionKind::Array(items) => items
            .iter()
            .map(|item| match item {
                radix_hir::HirArrayElement::Expr(expr) => Some(expr),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?,
        _ => vec![group],
    };
    if coordinates.len() != keys.len() + 1 {
        return None;
    }
    let mut kept = Vec::with_capacity(keys.len());
    for key in keys {
        let HirExpressionKind::Path(def) = &key.kind else {
            return None;
        };
        let index = coordinates
            .iter()
            .position(|(coordinate, _)| coordinate == def)?;
        if kept.last().is_some_and(|last| *last >= index) {
            return None;
        }
        kept.push(index);
    }
    let mut omitted = None;
    for index in 0..coordinates.len() {
        if !kept.contains(&index) && omitted.replace(index).is_some() {
            return None;
        }
    }
    Some(TensorAxisReduction {
        source,
        axis: omitted?,
        op: *op,
        binding: binding.as_ref().map(|(def, name)| (*def, *name)),
        body: body.as_ref(),
        identity: identity.as_deref(),
        source_element,
        result_element,
    })
}

/// Whether an axis sum folds integer elements through the exact `Int128`
/// carrier before landing at the result element.
pub(crate) fn is_exact_axis_sum(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    tensor_axis_reduction(codegen, expr).is_some_and(|reduction| {
        reduction.op == HirReductionOp::Sum
            && match reduction.body {
                Some(body) => term_value(body)
                    .is_some_and(|term| crate::expr::exact::is_int_operand(codegen, term)),
                None => crate::expr::exact::shape_of_type_id(codegen, reduction.result_element)
                    .is_some(),
            }
    })
}

/// The neutral seed for a grouped extremum whose HIR carries no identity.
fn axis_extremum_seed(
    codegen: &SwiftCodegen<'_>,
    element: TypeId,
    is_max: bool,
) -> Result<String, CodegenError> {
    let typed = swift_type(codegen, element)?;
    if crate::float_display::is_float(codegen, element) {
        return Ok(if is_max {
            format!("-{typed}.infinity")
        } else {
            format!("{typed}.infinity")
        });
    }
    let Some(width) = radix_types::numeric_width::numerus_integer_width(codegen.types, element)
    else {
        return Err(not_yet());
    };
    let Some((minimum, maximum)) = width.integer_range() else {
        return Err(not_yet());
    };
    let value = if is_max { minimum } else { maximum };
    Ok(format!("{typed}({value})"))
}

/// Whether a reduction is the exact integer kernel-tensor sum that needs the
/// exact-integer helper block.
pub(crate) fn is_exact_kernel_sum(codegen: &SwiftCodegen<'_>, expr: &HirExpression) -> bool {
    let HirExpressionKind::Reduction {
        op: HirReductionOp::Sum,
        source,
        filum: Some(radix_hir::HirFilumDirective::Lane),
        filter: None,
        body,
        ..
    } = &expr.kind
    else {
        return false;
    };
    source
        .ty
        .and_then(|ty| super::collection::tensor_type_parts(codegen, ty))
        .is_some()
        && match body {
            Some(body) => term_value(body)
                .is_some_and(|term| crate::expr::exact::is_int_operand(codegen, term)),
            None => source.ty.is_some_and(|ty| {
                super::collection::tensor_type_parts(codegen, ty).is_some_and(|(element, _)| {
                    crate::expr::exact::shape_of_type_id(codegen, element).is_some()
                })
            }),
        }
}

/// Emit a grouped tensor reduction through the runtime `reduceAxis` walk.
fn generate_tensor_axis_reduction(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    reduction: &TensorAxisReduction<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let element_swift = swift_type(codegen, reduction.source_element)?;
    let result_swift = swift_type(codegen, reduction.result_element)?;
    let is_max = reduction.op == HirReductionOp::Max;
    let exact_integer = reduction.op == HirReductionOp::Sum
        && match reduction.body {
            Some(body) => term_value(body)
                .is_some_and(|term| crate::expr::exact::is_int_operand(codegen, term)),
            None => {
                crate::expr::exact::shape_of_type_id(codegen, reduction.result_element).is_some()
            }
        };
    let integer_width = if exact_integer {
        radix_types::numeric_width::numerus_integer_width(codegen.types, reduction.result_element)
    } else {
        None
    };
    let accumulator = if exact_integer {
        "Int128".to_owned()
    } else {
        result_swift.clone()
    };
    let site = expr.id.0;
    let parameter = reduction
        .binding
        .map(|(def, _)| codegen.resolve_def(def).to_string())
        .unwrap_or_else(|| format!("_fabaxisitem{site}"));
    // Only a term body can throw; a body-less fold's closure is non-throwing.
    let throws = reduction.body.is_some()
        && (codegen.handler_depth.get() > 0 || codegen.in_failable_fn.get());
    if throws {
        writer.write("try ");
    }
    writer.write("(");
    generate_expr(codegen, reduction.source, writer)?;
    writer.write(").reduceAxis(axis: ");
    writer.write(&reduction.axis.to_string());
    writer.write(", initial: ");
    if let Some(identity) = reduction.identity {
        if exact_integer {
            writer.write("Int128(");
        }
        generate_expr(codegen, identity, writer)?;
        if exact_integer {
            writer.write(")");
        }
    } else if matches!(reduction.op, HirReductionOp::Max | HirReductionOp::Min) {
        writer.write(&axis_extremum_seed(
            codegen,
            reduction.result_element,
            is_max,
        )?);
    } else if exact_integer {
        writer.write("Int128(0)");
    } else {
        writer.write("0");
    }
    writer.write(", term: { (");
    writer.write(&parameter);
    writer.write(": ");
    writer.write(&element_swift);
    writer.write(")");
    if throws {
        writer.write(" throws");
    }
    writer.write(" -> ");
    writer.write(&accumulator);
    writer.writeln(" in");
    writer.indent();
    if let Some(body) = reduction.body {
        if exact_integer {
            generate_integer_term_body(codegen, body, writer)?;
        } else {
            generate_value_term_body(codegen, body, writer)?;
        }
    } else {
        writer.write("return ");
        if exact_integer {
            writer.write("Int128(");
            writer.write(&parameter);
            writer.write(")");
        } else {
            writer.write(&parameter);
        }
        writer.newline();
    }
    writer.dedent();
    writer.write("}, combine: { (a: ");
    writer.write(&accumulator);
    writer.write(", b: ");
    writer.write(&accumulator);
    writer.write(") -> ");
    writer.write(&accumulator);
    writer.write(" in ");
    match reduction.op {
        HirReductionOp::Sum if exact_integer => writer.write("faberXAdd(a, b)"),
        HirReductionOp::Sum => writer.write("a + b"),
        HirReductionOp::Max | HirReductionOp::Min
            if crate::float_display::is_float(codegen, reduction.result_element) =>
        {
            writer.write(&super::tensor_lift::float_extremum_body(is_max, "a", "b"));
        }
        HirReductionOp::Max => writer.write("a > b ? a : b"),
        HirReductionOp::Min => writer.write("a < b ? a : b"),
        _ => return Err(not_yet()),
    }
    writer.write(" })");
    if exact_integer {
        // The unbounded host carrier lands at the backend's `Int`; a sized
        // result keeps its own width name.
        let width = integer_width.map_or("integer", radix_types::NumericWidth::rust_type);
        writer.write(".mapCells { faberXStore($0, ");
        writer.write(&result_swift);
        writer.write(".self, \"");
        writer.write(width);
        writer.write("\", \"expression result\", \"\") }");
    }
    Ok(())
}

/// Emit a scalar reduction whose input is an inline interval.
pub(super) fn generate(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_with_result(codegen, expr, writer, false)
}

/// Emit an integer reduction without leaving its exact carrier, for an
/// enclosing conversion/store that owns the narrowing policy.
pub(super) fn generate_exact(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if !super::exact::is_exact_reduction(codegen, expr) {
        return Err(not_yet());
    }
    generate_with_result(codegen, expr, writer, true)
}

fn generate_with_result(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
    exact_result: bool,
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
        prelude,
        raw_binding,
        walk_coordinates,
        ..
    } = &expr.kind
    else {
        return Err(not_yet());
    };
    let converted = raw_binding.is_some()
        || !prelude.is_empty()
        || lockstep.iter().any(|joined| joined.raw_binding.is_some());
    let unsupported_conversion =
        || radix_codegen_shared::reduction_binder_conversion_target_unsupported_named("swift");
    if converted {
        // Converted scalar float sums can reuse the sequential fold. Grouped,
        // lane and lockstep emitters cannot consume this prelude.
        let native_float = |ty| {
            matches!(
                codegen.types.get(ty),
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(
                        Primitive::Float,
                        radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64
                    )
            )
        };
        let term_ty = body.as_ref().and_then(term_value).and_then(|term| term.ty);
        if *op != HirReductionOp::Sum
            || !term_ty.is_some_and(native_float)
            || term_ty != expr.ty
            || binding.is_none()
            || raw_binding.is_none()
            || prelude.is_empty()
            || !lockstep.is_empty()
            || !coordinates.is_empty()
            || !walk_coordinates.is_empty()
            || group.is_some()
            || filum.is_some()
            || exact_result
        {
            return Err(unsupported_conversion());
        }
    }
    if *filum == Some(radix_hir::HirFilumDirective::Ordered) {
        return Err(CodegenError::not_yet(
            "ordered thread reduction",
            vec![DiagnosticArg::new("issue", "ordered_thread_reduction")],
        ));
    }
    if matches!(op, HirReductionOp::Param(_)) || (!converted && filter.is_some()) {
        return Err(not_yet());
    }
    if !lockstep.is_empty() {
        let Some((primary, _)) = binding else {
            return Err(not_yet());
        };
        if body.is_none()
            || lockstep.iter().any(|joined| {
                joined.raw_binding.is_some()
                    || joined.binding.0 == *primary
                    || !matches!(joined.source.kind, HirExpressionKind::Range { .. })
            })
            || lockstep.iter().enumerate().any(|(i, joined)| {
                lockstep[..i]
                    .iter()
                    .any(|other| other.binding.0 == joined.binding.0)
            })
        {
            return Err(not_yet());
        }
    }
    if let Some(reduction) = tensor_axis_reduction(codegen, expr) {
        let plain_float_sum = reduction.op == HirReductionOp::Sum
            && reduction.body.is_none()
            && reduction.identity.is_none()
            && reduction.source_element == reduction.result_element
            && crate::float_display::is_float(codegen, reduction.source_element);
        if plain_float_sum {
            generate_expr(codegen, reduction.source, writer)?;
            writer.write(".sum(axis: ");
            writer.write(&reduction.axis.to_string());
            writer.write(")");
        } else {
            generate_tensor_axis_reduction(codegen, expr, &reduction, writer)?;
        }
        return Ok(());
    }
    if filum.is_some() {
        return generate_kernel_tensor_reduction(codegen, expr, writer, exact_result);
    }
    // A body-less scalar float sum traverses tensor storage in row-major
    // order. Keep the native-width accumulator, including for empty tensors.
    if *op == HirReductionOp::Sum
        && coordinates.is_empty()
        && walk_coordinates.is_empty()
        && prelude.is_empty()
        && raw_binding.is_none()
        && group.is_none()
        && lockstep.is_empty()
        && binding.is_none()
        && body.is_none()
        && identity.is_none()
        && let Some(element) = super::collection::tensor_element_type(codegen, source.ty)
        && expr.ty == Some(element)
        && matches!(
            codegen.ty(element),
            Type::Primitive(Primitive::Float)
                | Type::SizedNumeric(
                    Primitive::Float,
                    radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64
                )
        )
    {
        let swift = swift_type(codegen, element)?;
        writer.write("(");
        generate_expr(codegen, source, writer)?;
        writer.write(&format!(").data.reduce({swift}(0), +)"));
        return Ok(());
    }
    if !coordinates.is_empty() || group.is_some() || filum.is_some() {
        return Err(not_yet());
    }
    if matches!(op, HirReductionOp::ArgMax | HirReductionOp::ArgMin) {
        return Err(not_yet());
    }
    let (Some(result_ty), Some(source_ty)) = (expr.ty, source.ty) else {
        return Err(not_yet());
    };
    let (element_ty, written_range) = match (&source.kind, codegen.types.get(source_ty)) {
        (
            HirExpressionKind::Range {
                start,
                end,
                step,
                kind,
                descending,
                ..
            },
            Type::Range(element, _),
        ) => (
            *element,
            Some((
                start.as_ref(),
                end.as_ref(),
                step.as_deref(),
                *kind,
                *descending,
            )),
        ),
        _ if converted => (
            super::collection::tensor_element_type(codegen, source.ty)
                .ok_or_else(unsupported_conversion)?,
            None,
        ),
        _ => return Err(not_yet()),
    };
    let term = match (binding, body) {
        (Some(_), Some(body)) => Some(term_value(body).ok_or_else(not_yet)?),
        (None, None) => None,
        _ => return Err(not_yet()),
    };
    let term_ty = match term {
        Some(term) => term.ty.ok_or_else(not_yet)?,
        None => element_ty,
    };
    let range_name = format!("_fabreduce_range{}", expr.id.0);
    let item_name = raw_binding.as_ref().map_or_else(
        || format!("_fabreduce_item{}", expr.id.0),
        |(def, _)| codegen.reduction_raw_binding_name(*def),
    );
    let term_name = format!("_fabreduce_term{}", expr.id.0);
    let accumulator = format!("_fabreduce_acc{}", expr.id.0);
    let identity_name = format!("_fabreduce_identity{}", expr.id.0);
    let binding_name = binding
        .as_ref()
        .map(|(def, _)| codegen.resolve_def(*def).to_string());
    let element_swift = swift_type(codegen, element_ty)?;
    let term_swift = swift_type(codegen, term_ty)?;
    let result_swift = swift_type(codegen, result_ty)?;
    let throws = codegen.handler_depth.get() > 0 || codegen.in_failable_fn.get();
    let integer_fold = matches!(op, HirReductionOp::Sum | HirReductionOp::Product)
        && term.map_or_else(
            || crate::expr::exact::shape_of_type_id(codegen, term_ty).is_some(),
            |term| crate::expr::exact::is_int_operand(codegen, term),
        );
    let inf_fold = matches!(op, HirReductionOp::Sum | HirReductionOp::Product)
        && super::inf::is_inf_type(codegen, term_ty);
    let decimal_fold = matches!(op, HirReductionOp::Sum | HirReductionOp::Product)
        && term.is_some_and(|term| super::decimal::is_decimal(codegen, term));
    let integer_width = if integer_fold {
        radix_types::numeric_width::numerus_integer_width(codegen.types, result_ty)
    } else {
        None
    };
    if integer_fold && integer_width.is_none_or(radix_types::NumericWidth::is_unbounded) {
        return Err(not_yet());
    }
    let term_result_swift = if integer_fold {
        "Int128"
    } else {
        term_swift.as_str()
    };
    if matches!(
        op,
        HirReductionOp::Count | HirReductionOp::All | HirReductionOp::Any | HirReductionOp::First
    ) && !is_bool(codegen, term_ty)
        && !(term.is_none() && matches!(op, HirReductionOp::Count | HirReductionOp::First))
    {
        return Err(not_yet());
    }
    if matches!(op, HirReductionOp::Max | HirReductionOp::Min)
        && !matches!(
            codegen.types.get(term_ty),
            Type::Primitive(Primitive::Int | Primitive::Float)
                | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
        )
    {
        return Err(not_yet());
    }

    writer.write("(");
    if throws {
        writer.write("try ");
    }
    writer.write("({ ()");
    if throws {
        writer.write(" throws");
    }
    writer.write(" -> ");
    writer.write(if exact_result {
        "Int128"
    } else {
        &result_swift
    });
    writer.writeln(" in");
    writer.indent();
    if !lockstep.is_empty() {
        let mut sources = vec![source.as_ref().clone()];
        sources.extend(lockstep.iter().map(|joined| joined.source.clone()));
        super::lockstep::generate_reduction_ranges(
            codegen,
            &sources,
            expr.id.0,
            &range_name,
            writer,
        )?;
    } else {
        writer.write("let ");
        writer.write(&range_name);
        writer.write(" = ");
        if let Some((start, end, step, kind, descending)) = written_range {
            let inf_range = super::inf::is_inf_type(codegen, element_ty);
            if !inf_range
                && [start, end]
                    .into_iter()
                    .any(|bound| super::inf::is_inf_expr(codegen, bound))
            {
                return Err(super::inf::unsupported(
                    "a range reduction with an inf bound and bounded element",
                ));
            }
            if inf_range || step.is_some_and(|step| super::inf::is_inf_expr(codegen, step)) {
                codegen.uses_trap_helpers.set(true);
                writer.write("({ faberFrom, faberTo, faberStep in if faberStep <= Magnus.zero() { faberFail(\"range step must be positive\", 70) }; ");
                let (first, condition, advance) = match (descending, kind) {
                    (false, radix_hir::HirRangeKind::Exclusive) => {
                        ("faberFrom", "cursor < faberTo", "faberStep")
                    }
                    (false, radix_hir::HirRangeKind::Inclusive) => {
                        ("faberFrom", "cursor <= faberTo", "faberStep")
                    }
                    (true, radix_hir::HirRangeKind::Exclusive) => (
                        "faberTo - Magnus.one()",
                        "cursor >= faberFrom",
                        "(-faberStep)",
                    ),
                    (true, radix_hir::HirRangeKind::Inclusive) => {
                        ("faberTo", "cursor >= faberFrom", "(-faberStep)")
                    }
                };
                // For a bounded element, both endpoints are bounded and every admitted
                // cursor lies between them, so conversion cannot fail.
                let value = if inf_range {
                    "cursor".to_owned()
                } else {
                    let accessor = if element_swift.starts_with("UInt") {
                        "toUInt64"
                    } else {
                        "toInt64"
                    };
                    format!("{element_swift}(cursor.{accessor}()!)")
                };
                writer.write(&format!("return sequence(state: {first}, next: {{ (cursor: inout Magnus) -> {element_swift}? in if !({condition}) {{ return nil }}; let value = {value}; cursor = cursor + {advance}; return value }}) }}("));
                super::inf::write_inf_destination(codegen, start, writer)?;
                writer.write(", ");
                super::inf::write_inf_destination(codegen, end, writer)?;
                writer.write(", ");
                if let Some(step) = step {
                    super::inf::write_inf_destination(codegen, step, writer)?;
                } else {
                    writer.write("Magnus(Int64(1))");
                }
                writer.write("))");
            } else {
                write_typed_swift_range(
                    codegen,
                    start,
                    end,
                    step,
                    kind,
                    descending,
                    Some(element_swift.as_str()),
                    writer,
                )?;
            }
        } else {
            writer.write("(");
            generate_expr(codegen, source, writer)?;
            writer.write(").data");
        }
        writer.newline();
    }

    // The authored identity is eager with respect to the walk, even when the
    // range is nonempty. In particular, a bound failure skips this expression.
    if let Some(identity) = identity {
        writer.write("let ");
        writer.write(&identity_name);
        writer.write(": ");
        writer.write(&term_swift);
        writer.write(" = ");
        generate_expr(codegen, identity, writer)?;
        writer.newline();
    }

    match op {
        HirReductionOp::Param(_) => return Err(not_yet()),
        HirReductionOp::Sum | HirReductionOp::Product if integer_fold => {
            writer.write("var ");
            writer.write(&accumulator);
            writer.write(": Int128 = ");
            writer.writeln(if *op == HirReductionOp::Sum { "0" } else { "1" });
        }
        HirReductionOp::Sum | HirReductionOp::Product => {
            writer.write("var ");
            writer.write(&accumulator);
            writer.write(": ");
            writer.write(if decimal_fold {
                "FaberDec"
            } else {
                &result_swift
            });
            writer.write(" = ");
            if inf_fold {
                writer.writeln(if *op == HirReductionOp::Sum {
                    "Magnus.zero()"
                } else {
                    "Magnus(Int64(1))"
                });
            } else if decimal_fold {
                writer.write("faberDecInt(Int128(");
                writer.write(if *op == HirReductionOp::Sum { "0" } else { "1" });
                writer.writeln("))");
            } else {
                writer.writeln(if *op == HirReductionOp::Sum { "0" } else { "1" });
            }
        }
        HirReductionOp::Count => {
            writer.write("var ");
            writer.write(&accumulator);
            writer.writeln(": Int = 0");
        }
        HirReductionOp::All | HirReductionOp::Any => {
            writer.write("var ");
            writer.write(&accumulator);
            writer.write(" = ");
            writer.writeln(if *op == HirReductionOp::All {
                "true"
            } else {
                "false"
            });
        }
        HirReductionOp::Max | HirReductionOp::Min => {
            writer.write("var ");
            writer.write(&accumulator);
            writer.write(": ");
            writer.write(&term_swift);
            writer.writeln("? = nil");
        }
        HirReductionOp::First => {
            writer.write("var ");
            writer.write(&accumulator);
            writer.write(": ");
            writer.write(&element_swift);
            writer.writeln("? = nil");
        }
        HirReductionOp::ArgMax | HirReductionOp::ArgMin => {
            return Err(not_yet());
        }
    }

    writer.write("for ");
    writer.write(&item_name);
    writer.write(" in ");
    writer.write(&range_name);
    writer.writeln(" {");
    writer.indent();
    // Range extents were checked before the iterators were created.
    for (index, joined) in lockstep.iter().enumerate() {
        writer.writeln(&format!(
            "let {} = _fabreduce_join{}_{}.next()!",
            codegen.resolve_def(joined.binding.0),
            expr.id.0,
            index
        ));
    }
    // The hidden raw member feeds the typed conversion statement. A failed
    // conversion cannot be hidden by the filter, and a filtered term never runs.
    if let Some((def, _)) = raw_binding {
        let saved = codegen
            .reduction_raw_binding
            .replace(Some((*def, item_name.clone())));
        let result = prelude
            .iter()
            .try_for_each(|statement| crate::stmt::generate_stmt(codegen, statement, writer));
        codegen.reduction_raw_binding.replace(saved);
        result?;
    }
    if let Some(filter) = filter {
        writer.write("if !(");
        generate_expr(codegen, filter, writer)?;
        writer.writeln(") { continue }");
    }
    writer.write("let ");
    writer.write(&term_name);
    writer.write(": ");
    writer.write(term_result_swift);
    writer.write(" = ");
    if let (Some(body), Some(binding_name)) = (body, binding_name) {
        writer.write("(");
        if throws {
            writer.write("try ");
        }
        writer.write("({ (");
        if !converted {
            writer.write(&binding_name);
            writer.write(": ");
            writer.write(&element_swift);
        }
        writer.write(")");
        if throws {
            writer.write(" throws");
        }
        writer.write(" -> ");
        writer.write(term_result_swift);
        writer.writeln(" in");
        writer.indent();
        if integer_fold {
            generate_integer_term_body(codegen, body, writer)?;
        } else if converted {
            generate_value_term_body(codegen, body, writer)?;
        } else {
            crate::stmt::generate_block_stmts(codegen, body, writer)?;
        }
        writer.dedent();
        writer.write("})(");
        if !converted {
            writer.write(&item_name);
        }
        writer.writeln("))");
    } else if integer_fold {
        writer.write("Int128(");
        writer.write(&item_name);
        writer.writeln(")");
    } else {
        writer.writeln(&item_name);
    }
    match op {
        HirReductionOp::Param(_) => return Err(not_yet()),
        HirReductionOp::Sum if integer_fold => {
            writer.write(&accumulator);
            writer.write(" = faberXAdd(");
            writer.write(&accumulator);
            writer.write(", Int128(");
            writer.write(&term_name);
            writer.writeln("))");
        }
        HirReductionOp::Product if integer_fold => {
            writer.write(&accumulator);
            writer.write(" = faberXMul(");
            writer.write(&accumulator);
            writer.write(", Int128(");
            writer.write(&term_name);
            writer.writeln("))");
        }
        HirReductionOp::Sum | HirReductionOp::Product if inf_fold => {
            writer.write(&accumulator);
            writer.write(" = ");
            writer.write(&accumulator);
            writer.write(if *op == HirReductionOp::Sum {
                " + "
            } else {
                " * "
            });
            writer.writeln(&term_name);
        }
        HirReductionOp::Sum | HirReductionOp::Product if decimal_fold => {
            writer.write(&accumulator);
            writer.write(" = faberDec");
            writer.write(if *op == HirReductionOp::Sum {
                "Add("
            } else {
                "Mul("
            });
            writer.write(&accumulator);
            writer.write(", faberDecOf(Int64(");
            writer.write(&term_name);
            writer.writeln(")))");
        }
        HirReductionOp::Sum | HirReductionOp::Product => {
            writer.write(&accumulator);
            writer.write(if *op == HirReductionOp::Sum {
                " += "
            } else {
                " *= "
            });
            writer.writeln(&term_name);
        }
        HirReductionOp::Count => {
            if term.is_some() {
                writer.write("if ");
                writer.write(&term_name);
                writer.write(" { ");
            }
            writer.write(&accumulator);
            writer.write(" += 1");
            writer.writeln(if term.is_some() { " }" } else { "" });
        }
        HirReductionOp::All => {
            writer.write(&accumulator);
            writer.write(" = ");
            writer.write(&accumulator);
            writer.write(" && ");
            writer.writeln(&term_name);
        }
        HirReductionOp::Any => {
            writer.write(&accumulator);
            writer.write(" = ");
            writer.write(&accumulator);
            writer.write(" || ");
            writer.writeln(&term_name);
        }
        HirReductionOp::Max | HirReductionOp::Min => {
            let comparison = if *op == HirReductionOp::Max { ">" } else { "<" };
            writer.write("if let _fabreduce_current = ");
            writer.write(&accumulator);
            writer.writeln(" {");
            writer.indent();
            writer.write("if ");
            if crate::float_display::is_float(codegen, term_ty) {
                writer.write("(_fabreduce_current.isNaN && !");
                writer.write(&term_name);
                writer.write(".isNaN) || ");
            }
            writer.write(&term_name);
            writer.write(" ");
            writer.write(comparison);
            writer.writeln(" _fabreduce_current {");
            writer.indent();
            writer.write(&accumulator);
            writer.write(" = ");
            writer.writeln(&term_name);
            writer.dedent();
            writer.writeln("}");
            writer.dedent();
            writer.writeln("} else {");
            writer.indent();
            writer.write(&accumulator);
            writer.write(" = ");
            writer.writeln(&term_name);
            writer.dedent();
            writer.writeln("}");
        }
        HirReductionOp::First => {
            writer.write("if ");
            if term.is_some() {
                writer.write(&term_name);
                writer.write(" && ");
            }
            writer.write(&accumulator);
            writer.write(" == nil { ");
            writer.write(&accumulator);
            writer.write(" = ");
            writer.write(&item_name);
            writer.writeln(" }");
        }
        HirReductionOp::ArgMax | HirReductionOp::ArgMin => {
            return Err(not_yet());
        }
    }
    writer.dedent();
    writer.writeln("}");

    if integer_fold {
        if exact_result {
            writer.write("return ");
            writer.write(&accumulator);
        } else {
            let Some(width) = integer_width else {
                return Err(not_yet());
            };
            writer.write("return faberXStore(");
            writer.write(&accumulator);
            writer.write(", ");
            writer.write(&result_swift);
            writer.write(".self, \"");
            writer.write(width.rust_type());
            writer.write("\", \"expression result\", \"\")");
        }
    } else if decimal_fold {
        writer.write("return faberDecStore(");
        writer.write(&accumulator);
        writer.write(", \"expression result\", \"\")");
    } else {
        match op {
            HirReductionOp::Max | HirReductionOp::Min => {
                if identity.is_some() {
                    writer.write("return ");
                    writer.write(&accumulator);
                    writer.write(" ?? ");
                    writer.write(&identity_name);
                } else if matches!(codegen.types.get(result_ty), Type::Option(_)) {
                    writer.write("return ");
                    writer.write(&accumulator);
                } else {
                    writer.write("return ");
                    writer.write(&accumulator);
                    writer.write("!");
                }
            }
            _ => {
                writer.write("return ");
                writer.write(&accumulator);
            }
        }
    }
    writer.newline();
    writer.dedent();
    writer.write("})()");
    writer.write(")");
    Ok(())
}

/// A `thread` (`filum`) reduction over a tensor source inside a kernel body.
///
/// The launch schedules one lane per 1,024-element block. Each lane folds its
/// own block left to right into one partial; the partials are then folded left
/// to right in block order, which is the CPU device's canonical order and keeps
/// the float result byte-identical at every worker count. Extrema prefer a
/// number to NaN and keep the earlier winner on ties, so an arg-extremum keeps
/// the lowest row-major index.
fn generate_kernel_tensor_reduction(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
    exact_result: bool,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Reduction {
        op,
        source,
        coordinates,
        group,
        filum,
        binding,
        filter,
        body,
        identity,
        ..
    } = &expr.kind
    else {
        return Err(not_yet());
    };
    if filter.is_some() {
        return Err(not_yet());
    }
    let op = *op;
    if *filum != Some(radix_hir::HirFilumDirective::Lane)
        || codegen.current_kernel().is_none()
        || group.is_some()
    {
        return Err(not_yet());
    }
    if !matches!(
        op,
        HirReductionOp::Sum
            | HirReductionOp::Min
            | HirReductionOp::Max
            | HirReductionOp::ArgMin
            | HirReductionOp::ArgMax
    ) {
        return Err(not_yet());
    }
    let Some(source_ty) = source.ty else {
        return Err(not_yet());
    };
    let Some((element_ty, shape)) = super::collection::tensor_type_parts(codegen, source_ty) else {
        return Err(not_yet());
    };
    let axes = match codegen.types.get_index(shape) {
        radix_types::IndexExpr::Tuple(dims) => dims.len(),
        radix_types::IndexExpr::Literal(_) => 1,
        _ => return Err(not_yet()),
    };
    if coordinates.len() != axes || axes == 0 {
        return Err(not_yet());
    }
    let Some(result_ty) = expr.ty else {
        return Err(not_yet());
    };
    let term = match body {
        Some(body) => Some(term_value(body).ok_or_else(not_yet)?),
        None => None,
    };
    if body.is_some() && binding.is_none() {
        return Err(not_yet());
    }
    let term_ty = term.and_then(|term| term.ty).unwrap_or(element_ty);
    let element_swift = swift_type(codegen, element_ty)?;
    let term_swift = swift_type(codegen, term_ty)?;
    let result_swift = swift_type(codegen, result_ty)?;
    let result_value_ty = match codegen.types.get(result_ty) {
        Type::Option(inner) => *inner,
        _ => result_ty,
    };
    let index_swift = swift_type(codegen, result_value_ty)?;
    let integer_fold = op == HirReductionOp::Sum
        && match term {
            Some(term) => crate::expr::exact::is_int_operand(codegen, term),
            None => crate::expr::exact::shape_of_type_id(codegen, element_ty).is_some(),
        };
    let float_term = crate::float_display::is_float(codegen, term_ty);
    if op == HirReductionOp::Sum && !integer_fold {
        // A float sum folds at its result width; a decimal or mixed-width
        // carrier has no admitted block form here.
        if !float_term || term_swift != result_swift {
            return Err(not_yet());
        }
    }
    let integer_width = if integer_fold {
        radix_types::numeric_width::numerus_integer_width(codegen.types, result_ty)
    } else {
        None
    };
    if integer_fold && integer_width.is_none_or(radix_types::NumericWidth::is_unbounded) {
        return Err(not_yet());
    }
    if matches!(
        op,
        HirReductionOp::Min | HirReductionOp::Max | HirReductionOp::ArgMin | HirReductionOp::ArgMax
    ) && !matches!(
        codegen.types.get(term_ty),
        Type::Primitive(Primitive::Int | Primitive::Float)
            | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
    ) {
        return Err(not_yet());
    }
    let value_swift = if integer_fold {
        "Int128".to_owned()
    } else if matches!(op, HirReductionOp::ArgMin | HirReductionOp::ArgMax) {
        format!("({term_swift}, Int)")
    } else if op == HirReductionOp::Sum {
        result_swift.clone()
    } else {
        term_swift.clone()
    };

    let site = expr.id.0;
    let src = format!("_fabredsrc{site}");
    let data = format!("_fabreddata{site}");
    let tensor_shape = format!("_fabredshape{site}");
    let blocks = format!("_fabredblocks{site}");
    let parts = format!("_fabredpart{site}");
    let chunks = format!("_fabredchunks{site}");
    let block = format!("_fabredblock{site}");
    let writes = format!("_fabredwrites{site}");
    let start = format!("_fabredstart{site}");
    let end = format!("_fabredend{site}");
    let pos = format!("_fabredpos{site}");
    let quotient = format!("_fabredq{site}");
    let term_name = format!("_fabredterm{site}");
    let acc = format!("_fabredacc{site}");
    let pick = format!("_fabredpick{site}");
    let pick_index = format!("_fabredindex{site}");
    let identity_name = format!("_fabredidentity{site}");
    let total = format!("_fabredtotal{site}");
    let best = format!("_fabredbest{site}");
    let best_index = format!("_fabredbestindex{site}");
    let launch = format!("_fablaunch{site}");
    let fault = format!("_fabfault{site}");
    let overlap = format!("_faboverlap{site}");
    let throws = codegen.handler_depth.get() > 0 || codegen.in_failable_fn.get();
    let is_arg = matches!(op, HirReductionOp::ArgMin | HirReductionOp::ArgMax);

    codegen.uses_trap_helpers.set(true);
    codegen.uses_runtime_error.set(true);

    // The closure catches its own launch fault, but a failable kernel or
    // handler rethrows it, so the closure is throwing and its call needs
    // `try` here rather than the statement form's enclosing function.
    if throws {
        writer.write("try ");
    }
    writer.write("({ ()");
    if throws {
        writer.write(" throws");
    }
    writer.write(" -> ");
    writer.write(if exact_result {
        "Int128"
    } else {
        &result_swift
    });
    writer.writeln(" in");
    let mut emitted: Result<(), CodegenError> = Ok(());
    writer.indented(|writer| {
        emitted = (|| -> Result<(), CodegenError> {
            writer.write("let ");
            writer.write(&src);
            writer.write(" = ");
            generate_expr(codegen, source, writer)?;
            writer.newline();
            writer.write("let ");
            writer.write(&data);
            writer.write(" = ");
            writer.write(&src);
            writer.writeln(".data");
            writer.write("let ");
            writer.write(&tensor_shape);
            writer.write(" = ");
            writer.write(&src);
            writer.writeln(".shape");
            // The authored identity is evaluated eagerly even when the source is
            // nonempty, matching the sequential reduction's order.
            if let Some(identity) = identity {
                writer.write("let ");
                writer.write(&identity_name);
                writer.write(": ");
                writer.write(if is_arg { &index_swift } else { &term_swift });
                writer.write(" = ");
                generate_expr(codegen, identity, writer)?;
                writer.newline();
            }
            writer.write("let ");
            writer.write(&blocks);
            writer.write(" = (");
            writer.write(&data);
            writer.writeln(".count + 1023) / 1024");
            writer.write("var ");
            writer.write(&parts);
            writer.write(": [");
            writer.write(&value_swift);
            writer.write("?] = [");
            writer.write(&value_swift);
            writer.write("?](repeating: nil, count: ");
            writer.write(&blocks);
            writer.writeln(")");
            writer.writeln("do {");
            let mut folded: Result<(), CodegenError> = Ok(());
            writer.indented(|writer| {
                folded = (|| -> Result<(), CodegenError> {
                    writer.write("let ");
                    writer.write(&chunks);
                    writer.write(" = try FaberLaneLaunch.run(lanes: ");
                    writer.write(&blocks);
                    writer.write(", workers: FaberGeneratedWorkerBudget.count) { (");
                    writer.write(&block);
                    writer.write(": Int, ");
                    writer.write(&writes);
                    writer.write(": inout FaberLaneWrites<");
                    writer.write(&value_swift);
                    if throws {
                        writer.writeln(">) throws -> Void in");
                    } else {
                        writer.writeln(">) -> Void in");
                    }
                    let mut lane_body: Result<(), CodegenError> = Ok(());
                    writer.indented(|writer| {
                        writer.write("let ");
                        writer.write(&start);
                        writer.write(" = ");
                        writer.write(&block);
                        writer.writeln(" * 1024");
                        writer.write("let ");
                        writer.write(&end);
                        writer.write(" = min(");
                        writer.write(&start);
                        writer.write(" + 1024, ");
                        writer.write(&data);
                        writer.writeln(".count)");
                        if integer_fold {
                            writer.write("var ");
                            writer.write(&acc);
                            writer.writeln(": Int128 = 0");
                        } else if op == HirReductionOp::Sum {
                            writer.write("var ");
                            writer.write(&acc);
                            writer.write(": ");
                            writer.write(&result_swift);
                            writer.writeln("? = nil");
                        } else if is_arg {
                            writer.write("var ");
                            writer.write(&pick);
                            writer.write(": ");
                            writer.write(&term_swift);
                            writer.writeln("? = nil");
                            writer.write("var ");
                            writer.write(&pick_index);
                            writer.writeln(": Int = 0");
                        } else {
                            writer.write("var ");
                            writer.write(&acc);
                            writer.write(": ");
                            writer.write(&term_swift);
                            writer.writeln("? = nil");
                        }
                        writer.write("for ");
                        writer.write(&pos);
                        writer.write(" in ");
                        writer.write(&start);
                        writer.write(" ..< ");
                        writer.write(&end);
                        writer.writeln(" {");
                        writer.indented(|writer| {
                            // Row-major coordinate decode: axis 0 is the remaining
                            // quotient, so the term sees the same coordinates the
                            // sequential walk would.
                            writer.write("var ");
                            writer.write(&quotient);
                            writer.write(" = ");
                            writer.write(&pos);
                            writer.newline();
                            for axis in (1..axes).rev() {
                                let name = codegen.resolve_def(coordinates[axis].0);
                                writer.write("let ");
                                writer.write(name.as_ref());
                                writer.write(" = ");
                                writer.write(&quotient);
                                writer.write(" % ");
                                writer.write(&tensor_shape);
                                writer.write(&format!("[{axis}]"));
                                writer.newline();
                                writer.write(&quotient);
                                writer.write(" /= ");
                                writer.write(&tensor_shape);
                                writer.write(&format!("[{axis}]"));
                                writer.newline();
                            }
                            let first = codegen.resolve_def(coordinates[0].0);
                            writer.write("let ");
                            writer.write(first.as_ref());
                            writer.write(" = ");
                            writer.write(&quotient);
                            writer.newline();
                            writer.write("let ");
                            writer.write(&term_name);
                            writer.write(": ");
                            writer.write(&term_swift);
                            writer.write(" = ");
                            if let (Some(body), Some((binding_def, _))) =
                                (body.as_ref(), binding.as_ref())
                            {
                                let binding_name = codegen.resolve_def(*binding_def);
                                if throws {
                                    writer.write("try ");
                                }
                                writer.write("({ (");
                                writer.write(binding_name.as_ref());
                                writer.write(": ");
                                writer.write(&element_swift);
                                writer.write(")");
                                if throws {
                                    writer.write(" throws");
                                }
                                writer.write(" -> ");
                                writer.write(&term_swift);
                                writer.writeln(" in");
                                writer.indented(|writer| {
                                    lane_body =
                                        crate::stmt::generate_block_stmts(codegen, body, writer);
                                });
                                writer.write("})(");
                                writer.write(&data);
                                writer.write("[");
                                writer.write(&pos);
                                writer.writeln("])");
                            } else {
                                writer.write(&data);
                                writer.write("[");
                                writer.write(&pos);
                                writer.writeln("]");
                            }
                            if integer_fold {
                                writer.write(&acc);
                                writer.write(" = faberXAdd(");
                                writer.write(&acc);
                                writer.write(", Int128(");
                                writer.write(&term_name);
                                writer.writeln("))");
                            } else if op == HirReductionOp::Sum {
                                writer.write("if let _fabredcur");
                                writer.write(&site.to_string());
                                writer.write(" = ");
                                writer.write(&acc);
                                writer.writeln(" {");
                                writer.indented(|writer| {
                                    writer.write(&acc);
                                    writer.write(" = _fabredcur");
                                    writer.write(&site.to_string());
                                    writer.write(" + ");
                                    writer.write(&term_name);
                                    writer.newline();
                                });
                                writer.writeln("} else {");
                                writer.indented(|writer| {
                                    writer.write(&acc);
                                    writer.write(" = ");
                                    writer.write(&term_name);
                                    writer.newline();
                                });
                                writer.writeln("}");
                            } else {
                                let comparison =
                                    if matches!(op, HirReductionOp::Max | HirReductionOp::ArgMax) {
                                        ">"
                                    } else {
                                        "<"
                                    };
                                let current = if is_arg { &pick } else { &acc };
                                writer.write("if let _fabredcur");
                                writer.write(&site.to_string());
                                writer.write(" = ");
                                writer.write(current);
                                writer.writeln(" {");
                                writer.indented(|writer| {
                                    writer.write("if ");
                                    if float_term {
                                        writer.write("(_fabredcur");
                                        writer.write(&site.to_string());
                                        writer.write(".isNaN && !");
                                        writer.write(&term_name);
                                        writer.write(".isNaN) || ");
                                    }
                                    writer.write(&term_name);
                                    writer.write(&format!(" {comparison} "));
                                    writer.write("_fabredcur");
                                    writer.write(&site.to_string());
                                    writer.writeln(" {");
                                    writer.indented(|writer| {
                                        writer.write(current);
                                        writer.write(" = ");
                                        writer.write(&term_name);
                                        if is_arg {
                                            writer.write("; ");
                                            writer.write(&pick_index);
                                            writer.write(" = ");
                                            writer.write(&pos);
                                        }
                                        writer.newline();
                                    });
                                    writer.writeln("}");
                                });
                                writer.writeln("} else {");
                                writer.indented(|writer| {
                                    writer.write(current);
                                    writer.write(" = ");
                                    writer.write(&term_name);
                                    if is_arg {
                                        writer.write("; ");
                                        writer.write(&pick_index);
                                        writer.write(" = ");
                                        writer.write(&pos);
                                    }
                                    writer.newline();
                                });
                                writer.writeln("}");
                            }
                        });
                        writer.writeln("}");
                        writer.write(&writes);
                        writer.write(".append(buffer: 0, index: ");
                        writer.write(&block);
                        writer.write(", value: ");
                        match op {
                            HirReductionOp::Sum if integer_fold => writer.write(&acc),
                            HirReductionOp::Sum => {
                                writer.write(&acc);
                                writer.write("!");
                            }
                            HirReductionOp::ArgMin | HirReductionOp::ArgMax => {
                                writer.write("(");
                                writer.write(&pick);
                                writer.write("!, ");
                                writer.write(&pick_index);
                                writer.write(")");
                            }
                            _ => {
                                writer.write(&acc);
                                writer.write("!");
                            }
                        }
                        writer.writeln(")");
                    });
                    lane_body?;
                    writer.writeln("}");
                    writer.write("for _fabredchunk");
                    writer.write(&site.to_string());
                    writer.write(" in ");
                    writer.write(&chunks);
                    writer.writeln(" {");
                    writer.indented(|writer| {
                        writer.write("for _fabrede");
                        writer.write(&site.to_string());
                        writer.write(" in _fabredchunk");
                        writer.write(&site.to_string());
                        writer.writeln(".entries(for: 0) {");
                        writer.indented(|writer| {
                            writer.write(&parts);
                            writer.write("[_fabrede");
                            writer.write(&site.to_string());
                            writer.write(".index] = _fabrede");
                            writer.write(&site.to_string());
                            writer.writeln(".value");
                        });
                        writer.writeln("}");
                    });
                    writer.writeln("}");
                    let compare = if matches!(op, HirReductionOp::Max | HirReductionOp::ArgMax) {
                        ">"
                    } else {
                        "<"
                    };
                    if op == HirReductionOp::Sum {
                        writer.write("var ");
                        writer.write(&total);
                        writer.write(": ");
                        writer.write(if integer_fold {
                            "Int128"
                        } else {
                            &result_swift
                        });
                        writer.writeln(if integer_fold { " = 0" } else { "? = nil" });
                        writer.write("for _fabredi");
                        writer.write(&site.to_string());
                        writer.write(" in 0 ..< ");
                        writer.write(&blocks);
                        writer.writeln(" {");
                        writer.indented(|writer| {
                            writer.write("if let _fabredp");
                            writer.write(&site.to_string());
                            writer.write(" = ");
                            writer.write(&parts);
                            writer.write("[_fabredi");
                            writer.write(&site.to_string());
                            writer.writeln("] {");
                            writer.indented(|writer| {
                                if integer_fold {
                                    writer.write(&total);
                                    writer.write(" = faberXAdd(");
                                    writer.write(&total);
                                    writer.write(", _fabredp");
                                    writer.write(&site.to_string());
                                    writer.writeln(")");
                                } else {
                                    writer.write("if let _fabredcur");
                                    writer.write(&site.to_string());
                                    writer.write(" = ");
                                    writer.write(&total);
                                    writer.writeln(" {");
                                    writer.indented(|writer| {
                                        writer.write(&total);
                                        writer.write(" = _fabredcur");
                                        writer.write(&site.to_string());
                                        writer.write(" + _fabredp");
                                        writer.write(&site.to_string());
                                        writer.newline();
                                    });
                                    writer.writeln("} else {");
                                    writer.indented(|writer| {
                                        writer.write(&total);
                                        writer.write(" = _fabredp");
                                        writer.write(&site.to_string());
                                        writer.newline();
                                    });
                                    writer.writeln("}");
                                }
                            });
                            writer.writeln("}");
                        });
                        writer.writeln("}");
                    } else {
                        writer.write("var ");
                        writer.write(if is_arg { &best } else { &total });
                        writer.write(": ");
                        writer.write(&term_swift);
                        writer.writeln("? = nil");
                        if is_arg {
                            writer.write("var ");
                            writer.write(&best_index);
                            writer.writeln(": Int = 0");
                        }
                        writer.write("for _fabredi");
                        writer.write(&site.to_string());
                        writer.write(" in 0 ..< ");
                        writer.write(&blocks);
                        writer.writeln(" {");
                        writer.indented(|writer| {
                            writer.write("if let _fabredp");
                            writer.write(&site.to_string());
                            writer.write(" = ");
                            writer.write(&parts);
                            writer.write("[_fabredi");
                            writer.write(&site.to_string());
                            writer.writeln("] {");
                            writer.indented(|writer| {
                                let current = if is_arg { &best } else { &total };
                                let part_value = if is_arg {
                                    format!("_fabredp{site}.0")
                                } else {
                                    format!("_fabredp{site}")
                                };
                                writer.write("if let _fabredcur");
                                writer.write(&site.to_string());
                                writer.write(" = ");
                                writer.write(current);
                                writer.writeln(" {");
                                writer.indented(|writer| {
                                    writer.write("if ");
                                    if float_term {
                                        writer.write("(_fabredcur");
                                        writer.write(&site.to_string());
                                        writer.write(".isNaN && !");
                                        writer.write(&part_value);
                                        writer.write(".isNaN) || ");
                                    }
                                    writer.write(&part_value);
                                    writer.write(&format!(" {compare} "));
                                    writer.write("_fabredcur");
                                    writer.write(&site.to_string());
                                    writer.writeln(" {");
                                    writer.indented(|writer| {
                                        writer.write(current);
                                        writer.write(" = ");
                                        writer.write(&part_value);
                                        if is_arg {
                                            writer.write("; ");
                                            writer.write(&best_index);
                                            writer.write(" = _fabredp");
                                            writer.write(&site.to_string());
                                            writer.write(".1");
                                        }
                                        writer.newline();
                                    });
                                    writer.writeln("}");
                                });
                                writer.writeln("} else {");
                                writer.indented(|writer| {
                                    writer.write(current);
                                    writer.write(" = ");
                                    writer.write(&part_value);
                                    if is_arg {
                                        writer.write("; ");
                                        writer.write(&best_index);
                                        writer.write(" = _fabredp");
                                        writer.write(&site.to_string());
                                        writer.write(".1");
                                    }
                                    writer.newline();
                                });
                                writer.writeln("}");
                            });
                            writer.writeln("}");
                        });
                        writer.writeln("}");
                    }
                    // The folded result, with the sequential reduction's empty-source
                    // fallback and extrema identity.
                    if op == HirReductionOp::Sum {
                        if integer_fold {
                            if exact_result {
                                writer.write("return ");
                                writer.write(&total);
                            } else {
                                let Some(width) = integer_width else {
                                    return Err(not_yet());
                                };
                                writer.write("return faberXStore(");
                                writer.write(&total);
                                writer.write(", ");
                                writer.write(&result_swift);
                                writer.write(".self, \"");
                                writer.write(width.rust_type());
                                writer.write("\", \"expression result\", \"\")");
                            }
                        } else {
                            writer.write("return ");
                            writer.write(&total);
                            writer.write(" ?? 0");
                        }
                    } else if is_arg {
                        writer.write("if ");
                        writer.write(&best);
                        writer.writeln(" != nil {");
                        writer.indented(|writer| {
                            writer.write("return ");
                            writer.write(&index_swift);
                            writer.write("(");
                            writer.write(&best_index);
                            writer.writeln(")");
                        });
                        writer.writeln("}");
                        if identity.is_some() {
                            writer.write("return ");
                            writer.write(&identity_name);
                        } else if matches!(codegen.types.get(result_ty), Type::Option(_)) {
                            writer.write("return nil");
                        } else {
                            writer.write("_ = ");
                            writer.write(&best);
                            writer.writeln("!");
                            writer.write("return ");
                            writer.write(&index_swift);
                            writer.write("(");
                            writer.write(&best_index);
                            writer.write(")");
                        }
                    } else if identity.is_some() {
                        writer.write("return ");
                        writer.write(&total);
                        writer.write(" ?? ");
                        writer.write(&identity_name);
                    } else if matches!(codegen.types.get(result_ty), Type::Option(_)) {
                        writer.write("return ");
                        writer.write(&total);
                    } else {
                        writer.write("return ");
                        writer.write(&total);
                        writer.write("!");
                    }
                    writer.newline();
                    Ok(())
                })();
            });
            folded?;
            writer.write("} catch let ");
            writer.write(&launch);
            writer.write(" as FaberLaneLaunchError<");
            writer.write(&value_swift);
            writer.writeln("> {");
            writer.indented(|writer| {
                writer.write("switch ");
                writer.write(&launch);
                writer.writeln(" {");
                writer.indented(|writer| {
                    writer.write("case .fault(_, let ");
                    writer.write(&fault);
                    writer.writeln(", _):");
                    writer.indented(|writer| {
                        if codegen.in_failable_fn.get() {
                            writer.write("throw ");
                            writer.write(&fault);
                        } else {
                            writer.write("faberFail(FaberRuntimeError.message(from: ");
                            writer.write(&fault);
                            writer.write("), 70)");
                        }
                        writer.newline();
                    });
                    writer.write("case .overlap(let ");
                    writer.write(&overlap);
                    writer.writeln("):");
                    writer.indented(|writer| {
                        writer.write("faberFail(");
                        writer.write(&overlap);
                        writer.write(", 70)");
                        writer.newline();
                    });
                });
                writer.writeln("}");
            });
            writer.writeln("}");
            // Swift needs the `do` to be exhaustive: the typed clause above
            // owns a launch fault, so the last arm carries an error a lane
            // body threw, which a failable kernel propagates.
            writer.writeln(" catch {");
            writer.indented(|writer| {
                if codegen.in_failable_fn.get() {
                    writer.write("throw error");
                } else {
                    writer.write("faberFail(FaberRuntimeError.message(from: error), 70)");
                }
                writer.newline();
            });
            writer.writeln("}");
            Ok(())
        })();
    });
    emitted?;
    writer.write("})()");
    Ok(())
}

#[cfg(test)]
#[path = "reduction_axis_identity_test.rs"]
mod axis_identity_tests;

/// The range a Swift exact operator checks before a value leaves `Int128`.
const CHECKED_MIN: i128 = -9_223_372_036_854_775_808;
const CHECKED_MAX: i128 = 18_446_744_073_709_551_615;

/// A printed product fold over a constant implied range whose proven exact
/// product leaves the checked `Int128` carrier.
///
/// The checker declares an inferred wide fold in the native width on Swift,
/// so the emitter cannot read that width off the type. It proves the term's
/// exact interval at every index of a constant range instead: when a term or
/// the running product leaves `[-2^63, 2^64 - 1]`, the fold computes in the
/// runtime's exact `Magnus` carrier. A fold it cannot prove (a dynamic bound,
/// a non-arithmetic term, a filter, a wide index element) keeps the checked
/// path, so a genuine overflow still traps there.
pub(crate) struct PrintedProduct<'a> {
    source: &'a HirExpression,
    binding: (radix_hir::DefId, radix_lexer::Symbol),
    term: &'a HirExpression,
}

/// The checked path would trap on `interval`, which the proof shows exact.
fn leaves_carrier(interval: (i128, i128)) -> bool {
    interval.0 < CHECKED_MIN || interval.1 > CHECKED_MAX
}

/// The exact interval of a term that is literal, index and `+ - *` arithmetic.
fn term_interval(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    binding: radix_hir::DefId,
    index: i128,
) -> Option<(i128, i128)> {
    match &expr.kind {
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => {
            let value = i128::from(*value);
            Some((value, value))
        }
        HirExpressionKind::Path(def) if *def == binding => Some((index, index)),
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, operand) => {
            let (lo, hi) = term_interval(codegen, operand, binding, index)?;
            Some((hi.checked_neg()?, lo.checked_neg()?))
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            let (a, b) = term_interval(codegen, lhs, binding, index)?;
            let (c, d) = term_interval(codegen, rhs, binding, index)?;
            let products = [
                a.checked_mul(c)?,
                a.checked_mul(d)?,
                b.checked_mul(c)?,
                b.checked_mul(d)?,
            ];
            match op {
                radix_hir::HirBinOp::Add => Some((a.checked_add(c)?, b.checked_add(d)?)),
                radix_hir::HirBinOp::Sub => Some((a.checked_sub(d)?, b.checked_sub(c)?)),
                radix_hir::HirBinOp::Mul => {
                    Some((*products.iter().min()?, *products.iter().max()?))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether `expr` is a product fold over a constant implied `numerus` range
/// whose term or product the checked path would trap on although the exact
/// value is proven.
pub(crate) fn printed_product<'a>(
    codegen: &SwiftCodegen<'_>,
    expr: &'a HirExpression,
) -> Option<PrintedProduct<'a>> {
    let HirExpressionKind::Reduction {
        op: HirReductionOp::Product,
        source,
        lockstep,
        coordinates,
        group,
        binding,
        filter,
        body,
        identity,
        prelude,
        raw_binding,
        ..
    } = &expr.kind
    else {
        return None;
    };
    let (binding, body) = (binding.as_ref()?, body.as_ref()?);
    if filter.is_some()
        || !prelude.is_empty()
        || raw_binding.is_some()
        || identity.is_some()
        || !lockstep.is_empty()
        || !coordinates.is_empty()
        || group.is_some()
    {
        return None;
    }
    let term = term_value(body)?;
    let sole_return = body.expr.is_some() && body.statements.is_empty()
        || body.statements.len() == 1
            && matches!(&body.statements[0].kind, HirStatementKind::Return(Some(_)));
    if !sole_return {
        return None;
    }
    let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        implied_start: true,
        ..
    } = &source.kind
    else {
        return None;
    };
    if step.is_some() {
        return None;
    }
    let (
        Type::Range(element, _),
        radix_hir::HirRangeKind::Exclusive | radix_hir::HirRangeKind::Inclusive,
    ) = (codegen.types.get(source.ty?), *kind)
    else {
        return None;
    };
    if !matches!(codegen.types.get(*element), Type::Primitive(Primitive::Int)) {
        return None;
    }
    let HirExpressionKind::Literal(radix_hir::HirLiteral::Int(end)) = &end.kind else {
        return None;
    };
    let inclusive = matches!(kind, radix_hir::HirRangeKind::Inclusive);
    let count = i128::from(*end).checked_add(i128::from(inclusive))?;
    if !(1..=1024).contains(&count) || !matches!(&start.kind, HirExpressionKind::Literal(_)) {
        return None;
    }
    // The term must evaluate in Magnus without a narrowing conversion
    // (`l_k` is the bare index; every literal fits `u64`).
    let mut wide = false;
    let mut product: Option<(i128, i128)> = Some((1, 1));
    for index in 0..count {
        let interval = term_interval(codegen, term, binding.0, index)?;
        wide |= leaves_carrier(interval);
        let (a, b) = product?;
        let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
            a.checked_mul(interval.0),
            a.checked_mul(interval.1),
            b.checked_mul(interval.0),
            b.checked_mul(interval.1),
        ) else {
            // A running product past `i128` certainly leaves the carrier.
            wide = true;
            break;
        };
        let next = (p0.min(p1).min(p2).min(p3), p0.max(p1).max(p2).max(p3));
        wide |= leaves_carrier(next);
        product = Some(next);
    }
    wide.then_some(PrintedProduct {
        source,
        binding: *binding,
        term,
    })
}

/// Write the exact `Magnus` operand of a proven term leaf.
fn write_magnus_term(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    binding: radix_hir::DefId,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &expr.kind {
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(value)) => {
            let carrier = if *value > i64::MAX as u64 {
                "UInt64"
            } else {
                "Int64"
            };
            writer.write(&format!("Magnus({carrier}({value}))"));
        }
        HirExpressionKind::Path(def) if *def == binding => {
            writer.write("Magnus(Int64(");
            writer.write(&codegen.resolve_def(*def).to_string());
            writer.write("))");
        }
        HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, operand) => {
            writer.write("(-(");
            write_magnus_term(codegen, operand, binding, writer)?;
            writer.write("))");
        }
        HirExpressionKind::Binary(op, lhs, rhs) => {
            writer.write("(");
            write_magnus_term(codegen, lhs, binding, writer)?;
            writer.write(match op {
                radix_hir::HirBinOp::Add => " + ",
                radix_hir::HirBinOp::Sub => " - ",
                _ => " * ",
            });
            write_magnus_term(codegen, rhs, binding, writer)?;
            writer.write(")");
        }
        _ => return Err(not_yet()),
    }
    Ok(())
}

/// Emit a proven wide product fold as a `Magnus`.
pub(crate) fn generate_printed_product(
    codegen: &SwiftCodegen<'_>,
    product: &PrintedProduct<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Range {
        start,
        end,
        step,
        kind,
        descending,
        ..
    } = &product.source.kind
    else {
        return Err(not_yet());
    };
    codegen.uses_magnus.set(true);
    let range = format!("_fabreduce_wide{}", product.source.id.0);
    let item = format!("{range}_item");
    let accumulator = format!("{range}_acc");
    let binding_name = codegen.resolve_def(product.binding.0).to_string();
    writer.write("({ () -> Magnus in");
    writer.newline();
    writer.indent();
    writer.write("let ");
    writer.write(&range);
    writer.write(" = ");
    write_typed_swift_range(
        codegen,
        start,
        end,
        step.as_deref(),
        *kind,
        *descending,
        Some("Int"),
        writer,
    )?;
    writer.newline();
    writer.write("var ");
    writer.write(&accumulator);
    writer.writeln(": Magnus = Magnus(Int64(1))");
    writer.write("for ");
    writer.write(&item);
    writer.write(" in ");
    writer.write(&range);
    writer.writeln(" {");
    writer.indent();
    writer.write(&accumulator);
    writer.write(" = ");
    writer.write(&accumulator);
    writer.write(" * ({ (");
    writer.write(&binding_name);
    writer.write(": Int) -> Magnus in return ");
    write_magnus_term(codegen, product.term, product.binding.0, writer)?;
    writer.write(" })(");
    writer.write(&item);
    writer.writeln(")");
    writer.dedent();
    writer.writeln("}");
    writer.write("return ");
    writer.writeln(&accumulator);
    writer.dedent();
    writer.write("})()");
    Ok(())
}

/// Emit a carried-state reduction (`reduce <head> carry <init> as <acc> { ... }`)
/// as an immediately invoked Swift closure over the lowered loop nest.
pub(super) fn generate_carried(
    codegen: &SwiftCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let unsupported = || radix_codegen_shared::carried_reduce_target_unsupported_named("swift");
    let HirExpressionKind::CarriedReduce {
        init,
        carry,
        state_ty: Some(state_ty),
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
    let uses_next = scan_carried_uses_next(nest);
    let swift_ty = type_to_swift(codegen, *state_ty)?;
    let name = codegen.resolve_def(carry.0);
    let mut body_writer = CodeWriter::new();
    body_writer.write(&format!("var {name}: {swift_ty} = "));
    super::generate_expr_for_dest(codegen, init, Some(*state_ty), &mut body_writer)?;
    body_writer.newline();
    let saved = codegen.replace_carried_step(Some(crate::CarriedStep {
        carry: carry.0,
        ty: *state_ty,
        bodies,
        active_loop: None,
        in_body: false,
        next_label: None,
        uses_next,
    }));
    let result = super::generate_slot_expr(codegen, nest, &mut body_writer);
    codegen.replace_carried_step(saved);
    result?;
    body_writer.ensure_line_start();
    body_writer.writeln(&format!("return {name}"));
    let body = body_writer.finish();
    let (has_try, has_await) = super::collection::swift_expr_escaping_effects(&body);
    writer.write("(");
    if has_try {
        writer.write("try ");
    }
    if has_await {
        writer.write("await ");
    }
    let async_kw = if has_await { " async" } else { "" };
    let throws_kw = if has_try { " throws" } else { "" };
    writer.write(&format!(
        "({{ (){async_kw}{throws_kw} -> {swift_ty} in\n{body}}})())"
    ));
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
    let descend = |body: &radix_hir::HirBlock, out: &mut Vec<_>| {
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
        HirExpressionKind::ForFields {
            steps,
            authored_body,
            ..
        } => {
            if steps.is_empty() {
                descend(authored_body, out)
            } else {
                steps.iter().all(|step| descend(&step.body, out))
            }
        }
        _ => false,
    }
}

/// Whether the carried reduction nest contains any `ReduceNext` belonging to
/// this fold (skipping nested carried folds and closures).
fn scan_carried_uses_next(nest: &HirExpression) -> bool {
    use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
    struct Scanner(bool);
    impl HirVisitor for Scanner {
        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            if matches!(stmt.kind, HirStatementKind::ReduceNext(_)) {
                self.0 = true;
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.0
                || matches!(
                    expr.kind,
                    HirExpressionKind::CarriedReduce { .. } | HirExpressionKind::Closure(..)
                )
            {
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut scanner = Scanner(false);
    scanner.visit_expr(nest);
    scanner.0
}
