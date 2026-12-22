//! TypeScript ordered scans over shaped tensor carriers.
//!
//! Scan expressions use the same fixed 1,024-element blocked order as the
//! reference runner: each block is scanned locally, block totals are folded
//! left into exclusive offsets, then each local prefix receives its offset.
//! Keeping the three phases explicit makes the arithmetic order independent of
//! the executor's chunking and preserves source positions for reverse scans.

use super::{generate_expr, normalize_receiver_type};
use crate::module::TsCodegen;
use crate::stmt;
use crate::types::type_to_ts;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::HirVisitor;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirReductionOp, HirScanKeyDomain, HirScanTotal,
    HirSortDirection, HirStatementKind,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId};

const BLOCK_SIZE: usize = 1024;

fn refusal() -> CodegenError {
    CodegenError::not_yet(
        "scan expression source, operator, or term is not lowered for the ts target".to_owned(),
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "ts_scan_expression_unsupported",
        )],
    )
}

struct TermType(Option<TypeId>);

impl HirVisitor for TermType {
    fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
        if let HirStatementKind::Return(Some(value)) = &stmt.kind {
            self.0 = value.ty;
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }
}

fn term_type(body: &HirBlock) -> Option<TypeId> {
    if let Some(tail) = &body.expr {
        return tail.ty;
    }
    let mut scan = TermType(None);
    scan.visit_block(body);
    scan.0
}

fn float_width(codegen: &TsCodegen<'_>, ty: TypeId) -> Option<NumericWidth> {
    match normalize_receiver_type(codegen.types.get(ty), codegen) {
        Type::Primitive(Primitive::Float) => Some(NumericWidth::F64),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32 | NumericWidth::F64) => {
            match normalize_receiver_type(codegen.types.get(ty), codegen) {
                Type::SizedNumeric(_, width) => Some(*width),
                Type::Primitive(_) => Some(NumericWidth::F64),
                _ => None,
            }
        }
        _ => None,
    }
}

fn rank_of(codegen: &TsCodegen<'_>, shape: radix_types::IndexId) -> usize {
    match codegen.types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims.len(),
        _ => 1,
    }
}

fn bounds(domain: &HirScanKeyDomain) -> Option<(i128, i128)> {
    match domain {
        HirScanKeyDomain::IntegerRange { min, max } => Some((*min, *max)),
        HirScanKeyDomain::IntegerWidth(width) => width.integer_range(),
    }
}

/// Emit a floating-point sum scan with local block scans, exclusive carries,
/// and a final offset application. Unsupported scan families fail closed.
pub(super) fn write_scan_expr(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Scan {
        directive,
        op,
        total,
        source,
        coordinates,
        group,
        group_domain,
        order,
        binding,
        body,
        ..
    } = &expr.kind
    else {
        return Err(refusal());
    };
    if *directive == radix_hir::HirFilumDirective::Ordered {
        return Err(CodegenError::not_yet(
            "ordered thread scan",
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "ordered_thread_scan",
            )],
        ));
    }
    if *op != HirReductionOp::Sum {
        return Err(refusal());
    }
    let (Some(result_type), Some(source_type)) = (expr.ty, source.ty) else {
        return Err(refusal());
    };
    let (source_element, source_shape, source_is_matrix) =
        match normalize_receiver_type(codegen.types.get(source_type), codegen) {
            Type::Tensor(element, shape) => (*element, *shape, false),
            Type::Matrix(element, shape) => (*element, *shape, true),
            _ => return Err(refusal()),
        };
    let result_element = match normalize_receiver_type(codegen.types.get(result_type), codegen) {
        Type::Tensor(element, _) => (*element, false),
        Type::Matrix(element, _) => (*element, true),
        _ => return Err(refusal()),
    };
    if source_element != result_element.0
        || source_is_matrix != result_element.1
        || coordinates.len() != rank_of(codegen, source_shape)
        || !matches!(total, HirScanTotal::Inclusive | HirScanTotal::Exclusive)
    {
        return Err(refusal());
    }
    let result_element = result_element.0;
    let width = float_width(codegen, result_element).ok_or_else(refusal)?;
    if float_width(codegen, source_element) != Some(width)
        || term_type(body).is_none_or(|ty| float_width(codegen, ty) != Some(width))
    {
        return Err(refusal());
    }

    let keys = group
        .as_deref()
        .map(radix_hir::reduction_group_keys)
        .unwrap_or_default();
    let group_bounds = if group.is_some() {
        let domains = &group_domain.as_ref().ok_or_else(refusal)?.key_domains;
        if keys.is_empty() || keys.len() != domains.len() {
            return Err(refusal());
        }
        Some(
            domains
                .iter()
                .map(bounds)
                .map(|range| {
                    range.filter(|(min, max)| {
                        min.unsigned_abs() < (1_u128 << 53) && max.unsigned_abs() < (1_u128 << 53)
                    })
                })
                .collect::<Option<Vec<_>>>()
                .ok_or_else(refusal)?,
        )
    } else {
        None
    };
    let carrier = if source_is_matrix {
        codegen.runtime_helper(&radix_codegen_shared::runtime_api::MATRIX_MATRIX)
    } else {
        codegen.runtime_helper(&radix_codegen_shared::runtime_api::TENSOR_TENSOR)
    };
    let round = width == NumericWidth::F32;
    let combine = if round {
        "Math.fround({left} + {right})".to_owned()
    } else {
        "{left} + {right}".to_owned()
    };

    let source_name = codegen.temp_name('s', expr.id.0);
    let data_name = codegen.temp_name('d', expr.id.0);
    let output_name = codegen.temp_name('o', expr.id.0);
    let key_array = codegen.temp_name('k', expr.id.0);
    let totals = codegen.temp_name('t', expr.id.0);
    let prefixes = codegen.temp_name('p', expr.id.0);
    let offsets = codegen.temp_name('c', expr.id.0);
    let block_start = codegen.temp_name('b', expr.id.0);
    let block_end = codegen.temp_name('e', expr.id.0);
    let walk = codegen.temp_name('w', expr.id.0);
    let index = codegen.temp_name('j', expr.id.0);
    let states = codegen.temp_name('m', expr.id.0);
    let key = codegen.temp_name('g', expr.id.0);
    let term = codegen.temp_name('v', expr.id.0);
    let raw_term = codegen.temp_name('u', expr.id.0);
    let previous = codegen.temp_name('a', expr.id.0);
    let next = codegen.temp_name('n', expr.id.0);
    let rest = codegen.temp_name('r', expr.id.0);
    let block = codegen.temp_name('q', expr.id.0);
    let source_data = codegen.temp_name('x', expr.id.0);
    let tensor_carrier = type_to_ts(codegen, result_element)?;
    let index_name = match order {
        HirSortDirection::Ascending => walk.clone(),
        HirSortDirection::Descending => format!("{data_name}.length - {walk} - 1"),
        HirSortDirection::Param(_) => return Err(refusal()),
    };

    writer.write("(() => { const ");
    writer.write(&source_name);
    writer.write(" = ");
    generate_expr(codegen, source, writer)?;
    writer.write(&format!(
        "; const {data_name} = {source_name}.data; const {output_name}: {tensor_carrier}[] = new Array({data_name}.length); \
         const {key_array}: string[] = new Array({data_name}.length); const {totals}: Map<string, {tensor_carrier}>[] = []; \
         const {source_data} = {data_name}.length; const {block_start} = {BLOCK_SIZE}; "
    ));
    // `source_data` carries the element count after the source payload has been
    // captured; its intentionally separate name avoids evaluating the source.
    writer.write(&format!(
        "for (let {block} = 0; {block} < {source_data}; {block} += {block_start}) {{ \
         const {states} = new Map<string, {tensor_carrier}>(); \
         const {block_end} = Math.min({source_data}, {block} + {block_start}); \
         for (let {walk} = {block}; {walk} < {block_end}; {walk}++) {{ const {index} = {index_name}; "
    ));
    writer.write(&format!("let {rest} = {index}; "));
    for (axis, (def_id, _)) in coordinates.iter().enumerate() {
        let name = codegen.resolve_def(*def_id);
        writer.write(&format!(
            "const {name} = {rest} % {source_name}.shape[{axis}]; {rest} = Math.floor({rest} / {source_name}.shape[{axis}]); "
        ));
    }
    let (binding_id, _) = binding;
    let binding_name = codegen.resolve_def(*binding_id);
    writer.write(&format!(
        "const {binding_name} = {data_name}[{index}]; const {raw_term} = (() => "
    ));
    codegen.transfers.region(
        codegen,
        crate::block_transfer::Destination::Function,
        writer,
        |writer| stmt::generate_inline_block(codegen, body, writer),
    )?;
    writer.write(" )(); ");
    if round {
        writer.write(&format!("const {term} = Math.fround({raw_term}); "));
    } else {
        writer.write(&format!("const {term} = {raw_term}; "));
    }
    match group_bounds.as_deref() {
        None => writer.write(&format!("const {key} = \"\"; ")),
        Some(ranges) => {
            let mut components = Vec::with_capacity(keys.len());
            for (axis, (key_expr, (min, max))) in keys.iter().zip(ranges).enumerate() {
                let axis_offset = u32::try_from(axis).map_err(|_| refusal())?;
                let component_key = expr.id.0.checked_add(axis_offset).ok_or_else(refusal)?;
                let component = codegen.temp_name('A', component_key);
                writer.write(&format!("const {component} = "));
                generate_expr(codegen, key_expr, writer)?;
                writer.write(&format!(
                    "; if (!Number.isSafeInteger(Number({component})) || Number({component}) < {min} || Number({component}) > {max}) {{ throw __faberRaise(\"tensor get invalid index\",70,false); }} "
                ));
                components.push(format!("String({component})"));
            }
            writer.write(&format!(
                "const {key} = [{}].join(\",\"); ",
                components.join(", ")
            ));
        }
    }
    let local_combine = combine
        .replace("{left}", &previous)
        .replace("{right}", &term);
    writer.write(&format!(
        "{key_array}[{index}] = {key}; const {previous} = {states}.get({key}) ?? 0; const {next} = {local_combine}; "
    ));
    if *total == HirScanTotal::Exclusive {
        writer.write(&format!("{output_name}[{index}] = {previous}; "));
    } else {
        writer.write(&format!("{output_name}[{index}] = {next}; "));
    }
    writer.write(&format!(
        "{states}.set({key}, {next}); }} {totals}.push({states}); }} "
    ));

    // Fold block summaries from left to right. Each block snapshots the prefix
    // before adding its own totals, so the following pass has exclusive carries.
    let carry_combine = combine.replace("{left}", &term).replace("{right}", &next);
    writer.write(&format!(
        "const {prefixes} = new Map<string, {tensor_carrier}>(); const {offsets}: Map<string, {tensor_carrier}>[] = []; \
         for (const {states} of {totals}) {{ const {key} = new Map<string, {tensor_carrier}>(); \
         for (const {previous} of {states}.keys()) {{ if ({prefixes}.has({previous})) {key}.set({previous}, {prefixes}.get({previous})!); }} \
         for (const [{previous}, {next}] of {states}) {{ const {term} = {prefixes}.get({previous}) ?? 0; {prefixes}.set({previous}, {carry_combine}); }} \
         {offsets}.push({key}); }} "
    ));

    // Apply carries only after every local block scan is complete. The carry is
    // the left operand, preserving the selected fold order for non-associative
    // floating arithmetic.
    let offset_combine = combine
        .replace("{left}", &previous)
        .replace("{right}", &format!("{output_name}[{index}]"));
    writer.write(&format!(
        "for (let {walk} = 0; {walk} < {source_data}; {walk}++) {{ const {index} = {index_name}; \
         const {block} = Math.floor({walk} / {block_start}); const {key} = {key_array}[{index}]; \
         const {states} = {offsets}[{block}]; if ({states}.has({key})) {{ const {previous} = {states}.get({key})!; \
         {output_name}[{index}] = {offset_combine}; }} }} \
         return new {carrier}<{tensor_carrier}>({output_name}, {source_name}.shape); }})()"
    ));
    Ok(())
}
