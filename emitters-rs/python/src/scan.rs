//! Python prefix scans over rank-one tensor carriers.
//!
//! A scan in a kernel is a whole-call expression, matching the CPU device's `CpuLanePlan::Call`: it
//! is emitted once in the kernel body rather than split across the lane chunks, so no chunk runs a
//! partial prefix walk. The kernel body runs in the calling thread outside `_faber_lane_launch`,
//! which is the chunk that owns lane zero; a scan before a lane region is part of that launch's
//! snapshot, and one after it reads the published cells. Lane-independence analysis already refuses
//! a scan nested inside a lane loop, so every admitted scan has this whole-call position.
//!
//! The source-language backend starts with expression-only terms and scalar results. Grouped scans
//! use a sparse dictionary keyed by the proven finite integer key values; tensor rank and
//! statement-bearing terms have separate lowering requirements and are refused here. The result
//! shape comes from the analyzed rank-one type, because a rank-one tensor rides either the list or
//! the `_FaberTensor` carrier and only the latter has `.shape`.

use crate::PythonCodegen;
use crate::error::{not_yet, unsupported};
use crate::expr::generate_expr;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirReductionOp, HirScanTotal, HirSortDirection,
    HirStatementKind,
};
use radix_types::{IndexExpr, Primitive, Type, TypeId};

/// Emit an ordered rank-one scan as a `_FaberTensor` over `itertools.accumulate`.
///
/// # Errors
/// Returns a named Python-floor refusal for unsupported scan operators, invalid groups, ranks, or terms.
pub(crate) fn generate_scan_expr(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Scan {
        op,
        total,
        source,
        coordinates,
        group,
        group_domain,
        order,
        directive,
        binding,
        body,
        ..
    } = &expr.kind
    else {
        return Err(unsupported("scan", "recovery expression"));
    };

    if *directive == radix_hir::HirFilumDirective::Ordered {
        return Err(not_yet(
            "ordered thread scan",
            "fixed prefix and carry schedule",
        ));
    }
    if matches!(order, HirSortDirection::Param(_)) {
        return Err(not_yet("scan", "parameterized scan order"));
    }
    let source_element = rank_one_tensor_element(codegen, source.ty)
        .ok_or_else(|| not_yet("scan", "rank-one tensor source"))?;
    let result_element = rank_one_tensor_element(codegen, expr.ty)
        .ok_or_else(|| not_yet("scan", "rank-one tensor result"))?;
    let result_shape = rank_one_tensor_shape(codegen, expr.ty)
        .ok_or_else(|| not_yet("scan", "rank-one tensor result"))?;
    if coordinates.len() > 1 {
        return Err(not_yet("scan", "multiple tensor coordinates"));
    }
    if !matches!(
        codegen
            .types
            .get(crate::arith::peel(codegen, source_element)),
        Type::Primitive(_) | Type::SizedNumeric(_, _) | Type::PolicyFloat(_, _)
    ) {
        return Err(not_yet("scan", "non-scalar tensor element"));
    }

    let term = scan_term(body)?;
    if term
        .ty
        .is_none_or(|ty| !term_type_supported(codegen, *op, ty))
        || !result_type_supported(codegen, *op, result_element)
    {
        return Err(not_yet("scan", "operator scalar carrier"));
    }

    // No thread-lane reference can exist: the `thread lane` directive binds
    // no name, so no body path resolves to one.
    let operator = scan_operator(*op, *total, codegen, result_element)?;
    let descending = *order == HirSortDirection::Descending;
    writer.write("_FaberTensor.from_flat(");
    if let Some(group) = group {
        let group_domain = group_domain
            .as_ref()
            .ok_or_else(|| not_yet("scan", "finite grouped key domain"))?;
        let keys = radix_hir::reduction_group_keys(group);
        if keys.is_empty() || keys.len() != group_domain.key_domains.len() {
            return Err(not_yet("scan", "finite grouped key domain"));
        }
        write_grouped_scan_expr(
            codegen,
            expr,
            source,
            coordinates,
            *binding,
            term,
            &keys,
            *op,
            *total,
            result_element,
            operator,
            descending,
            writer,
        )?;
        writer.write(", ");
        crate::tensor::write_shape_literal(codegen, result_shape, writer)?;
        writer.write(")");
        return Ok(());
    }
    if descending {
        writer.write("list(reversed(");
    }
    writer.write("list(__import__(\"itertools\").accumulate(");
    write_scan_terms(
        codegen,
        expr,
        &ScanTerms {
            source,
            coordinates,
            binding: *binding,
            term,
            op: *op,
            descending,
        },
        writer,
    )?;
    writer.write(", ");
    write_fold_function(
        codegen,
        expr.id.0,
        *op,
        result_element,
        operator.function,
        writer,
    );
    if let Some(identity) = operator.initial {
        writer.write(", initial=");
        writer.write(identity);
    }
    writer.write("))");

    match operator.trim {
        Trim::None => {}
        Trim::Initial => writer.write("[1:]"),
        Trim::Final => writer.write("[:-1]"),
    }
    if descending {
        writer.write("))");
    }
    writer.write(", ");
    crate::tensor::write_shape_literal(codegen, result_shape, writer)?;
    writer.write(")");
    Ok(())
}

/// Emit a grouped scan as a source-ordered list comprehension over a sparse key dictionary.
///
/// The finite domain admits the grouping, but it is not a dense allocation recipe: actual key
/// values (including negative or offset values) select dictionary entries. Each item carries its
/// term and key together so neither expression is evaluated twice. Descending traversal reverses
/// the input visits and then reverses the emitted prefixes back to source positions.
#[allow(clippy::too_many_arguments)]
fn write_grouped_scan_expr(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    source: &HirExpression,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: (DefId, radix_lexer::Symbol),
    term: &HirExpression,
    keys: &[&HirExpression],
    op: HirReductionOp,
    total: HirScanTotal,
    result_element: TypeId,
    operator: Operator,
    descending: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let groups = format!("__scan{}_groups", expr.id.0);
    let item = format!("__scan{}_item", expr.id.0);
    let pair = format!("__scan{}_pair", expr.id.0);
    let key = format!("__scan{}_key", expr.id.0);
    let value = format!("__scan{}_value", expr.id.0);
    let previous = format!("__scan{}_previous", expr.id.0);

    if descending {
        writer.write("list(reversed(");
    }
    writer.write("(lambda ");
    writer.write(&groups);
    writer.write(": [(lambda ");
    writer.write(&pair);
    writer.write(": (lambda ");
    writer.write(&key);
    writer.write(", ");
    writer.write(&value);
    writer.write(": (lambda ");
    writer.write(&previous);
    writer.write(": (");
    writer.write(&groups);
    writer.write(".__setitem__(");
    writer.write(&key);
    writer.write(", ");
    if operator.initial.is_none() {
        writer.write(&value);
        writer.write(" if ");
        writer.write(&previous);
        writer.write(" is None else (");
    } else {
        writer.write("(");
    }
    write_fold_function(
        codegen,
        expr.id.0,
        op,
        result_element,
        operator.function,
        writer,
    );
    writer.write(")(");
    writer.write(&previous);
    writer.write(", ");
    writer.write(&value);
    writer.write(")), ");
    if total == HirScanTotal::Exclusive {
        writer.write(&previous);
    } else {
        writer.write(&groups);
        writer.write("[");
        writer.write(&key);
        writer.write("]");
    }
    writer.write(")[1])(");
    writer.write(&groups);
    writer.write(".get(");
    writer.write(&key);
    writer.write(", ");
    writer.write(operator.initial.unwrap_or("None"));
    writer.write(")))(");
    writer.write(&pair);
    writer.write("[1], ");
    writer.write(&pair);
    writer.write("[0]))((lambda ");
    if let Some((coordinate, _)) = coordinates.first() {
        writer.write(codegen.resolve_def(*coordinate)?);
        writer.write(", ");
    }
    writer.write(codegen.resolve_def(binding.0)?);
    writer.write(": (");
    if op == HirReductionOp::Count {
        writer.write("int(");
    }
    generate_expr(codegen, term, writer)?;
    if op == HirReductionOp::Count {
        writer.write(")");
    }
    writer.write(", ");
    if keys.len() == 1 {
        generate_expr(codegen, keys[0], writer)?;
    } else {
        writer.write("(");
        for (index, key_expr) in keys.iter().enumerate() {
            if index > 0 {
                writer.write(", ");
            }
            generate_expr(codegen, key_expr, writer)?;
        }
        writer.write(")");
    }
    writer.write("))(");
    if coordinates.is_empty() {
        writer.write(&item);
    } else {
        writer.write("*");
        writer.write(&item);
    }
    writer.write(")) for ");
    writer.write(&item);
    writer.write(" in ");
    if descending {
        writer.write("reversed(list(");
    }
    if coordinates.is_empty() {
        generate_expr(codegen, source, writer)?;
    } else {
        writer.write("enumerate(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
    }
    if descending {
        writer.write("))");
    }
    writer.write("])({})");
    if descending {
        writer.write("))");
    }
    Ok(())
}

fn write_fold_function(
    codegen: &PythonCodegen<'_>,
    id: u32,
    op: HirReductionOp,
    result_element: TypeId,
    fallback: &str,
    writer: &mut CodeWriter,
) {
    let integer_checked = matches!(
        codegen
            .types
            .get(crate::arith::peel(codegen, result_element)),
        Type::Primitive(Primitive::Int)
    ) && matches!(
        op,
        HirReductionOp::Sum | HirReductionOp::Product | HirReductionOp::Count
    );
    let f32_fold = matches!(op, HirReductionOp::Sum | HirReductionOp::Product)
        && matches!(
            codegen
                .types
                .get(crate::arith::peel(codegen, result_element)),
            Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::F32)
                | Type::PolicyFloat(_, radix_types::NumericWidth::F32)
        );
    let symbol = match op {
        HirReductionOp::Sum | HirReductionOp::Count => "+",
        HirReductionOp::Product => "*",
        _ => {
            writer.write(fallback);
            return;
        }
    };
    if !integer_checked && !f32_fold {
        writer.write(fallback);
        return;
    }
    let accumulator = format!("__scan{id}_acc");
    let item = format!("__scan{id}_term");
    writer.write("lambda ");
    writer.write(&accumulator);
    writer.write(", ");
    writer.write(&item);
    writer.write(": ");
    if integer_checked {
        writer.write("_faber_int(");
    } else {
        writer.write("_faber_f32(");
    }
    writer.write(&accumulator);
    writer.write(" ");
    writer.write(symbol);
    writer.write(" ");
    writer.write(&item);
    writer.write(")");
}

fn scan_term(body: &radix_hir::HirBlock) -> Result<&HirExpression, CodegenError> {
    match (body.statements.as_slice(), body.expr.as_deref()) {
        ([], Some(expr)) => Ok(expr),
        ([statement], None) => match &statement.kind {
            HirStatementKind::Return(Some(expr)) => Ok(expr),
            _ => Err(not_yet("scan", "statement-bearing scan term")),
        },
        _ => Err(not_yet("scan", "statement-bearing scan term")),
    }
}

/// Find the shape of a statically rank-one tensor carrier.
fn rank_one_tensor_shape(
    codegen: &PythonCodegen<'_>,
    ty: Option<TypeId>,
) -> Option<radix_types::IndexId> {
    let ty = crate::arith::peel(codegen, ty?);
    match codegen.types.get(ty) {
        Type::Tensor(_, shape) if matches!(codegen.types.get_index(*shape), IndexExpr::Tuple(axes) if axes.len() == 1) => {
            Some(*shape)
        }
        _ => None,
    }
}

/// Find the scalar element type of a statically rank-one tensor carrier.
pub(crate) fn rank_one_tensor_element(
    codegen: &PythonCodegen<'_>,
    ty: Option<TypeId>,
) -> Option<TypeId> {
    let ty = crate::arith::peel(codegen, ty?);
    match codegen.types.get(ty) {
        Type::Tensor(element, shape) if matches!(codegen.types.get_index(*shape), IndexExpr::Tuple(axes) if axes.len() == 1) => {
            Some(*element)
        }
        _ => None,
    }
}

/// Map an operation to the Python fold and its exclusive identity.
fn scan_operator(
    op: HirReductionOp,
    total: HirScanTotal,
    codegen: &PythonCodegen<'_>,
    result_element: TypeId,
) -> Result<Operator, CodegenError> {
    let exclusive = total == HirScanTotal::Exclusive;
    let floating = matches!(
        codegen
            .types
            .get(crate::arith::peel(codegen, result_element)),
        Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, _)
            | Type::PolicyFloat(_, _)
    );
    let operator = match op {
        HirReductionOp::Sum => Operator {
            function: "__import__(\"operator\").add",
            initial: exclusive.then_some(if floating { "0.0" } else { "0" }),
            trim: if exclusive { Trim::Final } else { Trim::None },
        },
        HirReductionOp::Product => Operator {
            function: "__import__(\"operator\").mul",
            initial: exclusive.then_some(if floating { "1.0" } else { "1" }),
            trim: if exclusive { Trim::Final } else { Trim::None },
        },
        HirReductionOp::Max if !exclusive => Operator {
            function: "max",
            initial: None,
            trim: Trim::None,
        },
        HirReductionOp::Min if !exclusive => Operator {
            function: "min",
            initial: None,
            trim: Trim::None,
        },
        HirReductionOp::Max | HirReductionOp::Min => {
            return Err(not_yet("scan", "exclusive extremum scan"));
        }
        HirReductionOp::All => Operator {
            function: "__import__(\"operator\").and_",
            initial: exclusive.then_some("True"),
            trim: if exclusive { Trim::Final } else { Trim::None },
        },
        HirReductionOp::Any => Operator {
            function: "__import__(\"operator\").or_",
            initial: exclusive.then_some("False"),
            trim: if exclusive { Trim::Final } else { Trim::None },
        },
        HirReductionOp::Count => Operator {
            function: "__import__(\"operator\").add",
            // Count has an integer carrier even when its first term is False.
            initial: Some("0"),
            trim: if exclusive {
                Trim::Final
            } else {
                Trim::Initial
            },
        },
        HirReductionOp::ArgMax
        | HirReductionOp::ArgMin
        | HirReductionOp::First
        | HirReductionOp::Param(_) => {
            return Err(not_yet("scan", "operator without a scalar prefix fold"));
        }
    };
    Ok(operator)
}

/// Emit a mapped term stream, using source indices only when the scan authored `at [i]`.
/// The parts of a scan that shape its mapped term stream.
struct ScanTerms<'a> {
    source: &'a HirExpression,
    coordinates: &'a [(DefId, radix_lexer::Symbol)],
    binding: (DefId, radix_lexer::Symbol),
    term: &'a HirExpression,
    op: HirReductionOp,
    descending: bool,
}

fn write_scan_terms(
    codegen: &PythonCodegen<'_>,
    expr: &HirExpression,
    scan: &ScanTerms<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ScanTerms {
        source,
        coordinates,
        binding,
        term,
        op,
        descending,
    } = *scan;
    let item = format!("__scan{}_item", expr.id.0);
    writer.write("map(lambda ");
    writer.write(&item);
    writer.write(": (lambda ");
    if let Some((coordinate, _)) = coordinates.first() {
        writer.write(codegen.resolve_def(*coordinate)?);
        writer.write(", ");
    }
    writer.write(codegen.resolve_def(binding.0)?);
    writer.write(": ");
    if op == HirReductionOp::Count {
        writer.write("int(");
    }
    generate_expr(codegen, term, writer)?;
    if op == HirReductionOp::Count {
        writer.write(")");
    }
    writer.write(")(");
    if coordinates.is_empty() {
        writer.write(&item);
    } else {
        writer.write("*");
        writer.write(&item);
    }
    writer.write("), ");

    if descending {
        writer.write("reversed(");
        if !coordinates.is_empty() {
            writer.write("list(");
        }
    }
    if coordinates.is_empty() {
        generate_expr(codegen, source, writer)?;
    } else {
        writer.write("enumerate(");
        generate_expr(codegen, source, writer)?;
        writer.write(")");
    }
    if descending {
        if !coordinates.is_empty() {
            writer.write(")");
        }
        writer.write(")");
    }
    writer.write(")");
    Ok(())
}

/// Scan accumulators use language-level scalar carriers, never Python's bool-as-int inheritance.
fn term_type_supported(codegen: &PythonCodegen<'_>, op: HirReductionOp, ty: TypeId) -> bool {
    let ty = codegen.types.get(crate::arith::peel(codegen, ty));
    match op {
        HirReductionOp::All | HirReductionOp::Any | HirReductionOp::Count => {
            matches!(ty, Type::Primitive(Primitive::Bool))
        }
        HirReductionOp::Sum
        | HirReductionOp::Product
        | HirReductionOp::Max
        | HirReductionOp::Min => is_supported_numeric_scalar(ty),
        HirReductionOp::ArgMax
        | HirReductionOp::ArgMin
        | HirReductionOp::First
        | HirReductionOp::Param(_) => false,
    }
}

fn result_type_supported(codegen: &PythonCodegen<'_>, op: HirReductionOp, ty: TypeId) -> bool {
    let ty = codegen.types.get(crate::arith::peel(codegen, ty));
    match op {
        HirReductionOp::All | HirReductionOp::Any => {
            matches!(ty, Type::Primitive(Primitive::Bool))
        }
        HirReductionOp::Count => matches!(ty, Type::Primitive(Primitive::Int)),
        HirReductionOp::Sum
        | HirReductionOp::Product
        | HirReductionOp::Max
        | HirReductionOp::Min => is_supported_numeric_scalar(ty),
        HirReductionOp::ArgMax
        | HirReductionOp::ArgMin
        | HirReductionOp::First
        | HirReductionOp::Param(_) => false,
    }
}

fn is_supported_numeric_scalar(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Int | Primitive::Float)
            | Type::SizedNumeric(Primitive::Int, radix_types::NumericWidth::Inf)
            | Type::SizedNumeric(
                Primitive::Float,
                radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64
            )
            | Type::PolicyFloat(
                _,
                radix_types::NumericWidth::F32 | radix_types::NumericWidth::F64
            )
    )
}

#[derive(Clone, Copy)]
struct Operator {
    function: &'static str,
    initial: Option<&'static str>,
    trim: Trim,
}

#[derive(Clone, Copy)]
enum Trim {
    None,
    Initial,
    Final,
}

#[cfg(test)]
#[path = "scan_test.rs"]
mod tests;
