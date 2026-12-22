//! Ordered sum scans over the Go tensor carrier.
//!
//! Scan expressions use the same fixed 1,024-element blocked order as the
//! reference runner: each block is scanned locally, block totals are folded
//! left into exclusive offsets, then each local prefix receives its offset.
//! Keeping the three phases explicit makes floating-point rounding independent
//! of worker scheduling and preserves source positions for reverse scans.
//! Inside kernels, the local block scan and offset-add phases dispatch over
//! `rt.KernelLaunch` using `faberGeneratedWorkerCount`.
//!
//! This Go lowering handles floating-point sum scans on rank-one tensors,
//! including finite one-key groups and reverse traversal. Unsupported operators,
//! shapes, policy parameters, and group domains fail closed instead of
//! producing partial code.

use super::{generate_expr, normalize_receiver_type};
use crate::GoCodegen;
use crate::types::type_to_go;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::HirVisitor;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirReductionOp, HirScanKeyDomain,
    HirScanTotal, HirSortDirection, HirStatementKind,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

const BLOCK_SIZE: usize = 1024;

/// Named refusal for scan forms the Go target does not lower.
pub(crate) fn scan_refusal() -> CodegenError {
    CodegenError::not_yet(
        "scan expression form is not lowered for the Go target".to_owned(),
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "go_scan_expression_unsupported",
        )],
    )
}

fn float_go_type(types: &TypeTable, ty: TypeId) -> Option<&'static str> {
    match normalize_receiver_type(types.get(ty), types) {
        Type::Primitive(Primitive::Float)
        | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => Some("float64"),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => Some("float32"),
        _ => None,
    }
}

fn source_rank(types: &TypeTable, shape: radix_types::IndexId) -> usize {
    match types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims.len(),
        _ => 1,
    }
}

fn group_bounds(domain: &HirScanKeyDomain) -> Option<(i128, i128)> {
    match domain {
        HirScanKeyDomain::IntegerRange { min, max } => Some((*min, *max)),
        HirScanKeyDomain::IntegerWidth(width) => width.integer_range(),
    }
}

struct TermReturns<'a> {
    types: &'a TypeTable,
    expected_go: &'static str,
    matched: Option<TypeId>,
    invalid: bool,
}

impl TermReturns<'_> {
    fn record(&mut self, ty: Option<TypeId>) {
        match ty.filter(|ty| float_go_type(self.types, *ty) == Some(self.expected_go)) {
            Some(ty) => {
                if self.matched.is_none() {
                    self.matched = Some(ty);
                }
            }
            None => self.invalid = true,
        }
    }
}

impl HirVisitor for TermReturns<'_> {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if matches!(
            expr.kind,
            HirExpressionKind::Closure(..)
                | HirExpressionKind::Scan { .. }
                | HirExpressionKind::Reduction { .. }
        ) {
            return;
        }
        radix_hir::visit::walk_expr(self, expr);
    }

    fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
        if let HirStatementKind::Return(value) = &stmt.kind {
            self.record(value.as_ref().and_then(|expr| expr.ty));
            return;
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }
}

fn term_type(body: &HirBlock, types: &TypeTable, expected_go: &'static str) -> Option<TypeId> {
    let mut returns = TermReturns {
        types,
        expected_go,
        matched: None,
        invalid: false,
    };
    for stmt in &body.statements {
        returns.visit_stmt(stmt);
    }
    if let Some(tail) = &body.expr {
        returns.record(tail.ty);
    }
    (!returns.invalid).then_some(returns.matched).flatten()
}

struct SupportedScan<'a> {
    total: HirScanTotal,
    order: HirSortDirection,
    source: &'a HirExpression,
    coordinate_def: DefId,
    binding_def: DefId,
    body: &'a HirBlock,
    result_type: TypeId,
    term_type: TypeId,
    element_type: &'static str,
    group: Option<(&'a HirExpression, i64, i64)>,
}

fn analyze_scan<'a>(expr: &'a HirExpression, types: &TypeTable) -> Option<SupportedScan<'a>> {
    let HirExpressionKind::Scan {
        op,
        total,
        source,
        coordinates,
        group,
        group_domain,
        directive,
        order,
        binding,
        body,
        ..
    } = &expr.kind
    else {
        return None;
    };
    if *directive == radix_hir::HirFilumDirective::Ordered
        || *op != HirReductionOp::Sum
        || matches!(order, HirSortDirection::Param(_))
        || !matches!(total, HirScanTotal::Inclusive | HirScanTotal::Exclusive)
    {
        return None;
    }
    let (Some(result_type), Some(source_type)) = (expr.ty, source.ty) else {
        return None;
    };
    let Type::Tensor(result_element, _) = normalize_receiver_type(types.get(result_type), types)
    else {
        return None;
    };
    let Type::Tensor(source_element, source_shape) =
        normalize_receiver_type(types.get(source_type), types)
    else {
        return None;
    };
    if source_rank(types, *source_shape) != 1 || coordinates.len() != 1 {
        return None;
    }
    let element_type = float_go_type(types, *result_element)?;
    if float_go_type(types, *source_element) != Some(element_type) {
        return None;
    }
    let term_type = term_type(body, types, element_type)?;
    let group_keys = group
        .as_deref()
        .map(radix_hir::reduction_group_keys)
        .unwrap_or_default();
    let group = if group.is_some() {
        if group_keys.len() != 1 {
            return None;
        }
        let domain = group_domain.as_ref()?;
        if domain.key_domains.len() != 1 {
            return None;
        }
        let (min, max) = group_bounds(&domain.key_domains[0])?;
        let min = i64::try_from(min).ok()?;
        let max = i64::try_from(max).ok()?;
        Some((group_keys[0], min, max))
    } else {
        None
    };

    Some(SupportedScan {
        total: *total,
        order: *order,
        source,
        coordinate_def: coordinates[0].0,
        binding_def: binding.0,
        body,
        result_type,
        term_type,
        element_type,
        group,
    })
}

/// Whether `expr` is a scan form lowered by the Go target.
///
/// Kernel admission shares this check with expression emission so unsupported
/// scan forms are refused before any kernel signature is written.
pub(crate) fn is_supported_scan(expr: &HirExpression, types: &TypeTable) -> bool {
    analyze_scan(expr, types).is_some()
}

struct ScanNames {
    src: String,
    dims: String,
    data: String,
    output: String,
    blocks: String,
    totals: String,
    offsets: String,
    block: String,
    start: String,
    end: String,
    walk: String,
    index: String,
    value: String,
    next: String,
    acc: String,
    prefix: String,
    carry: String,
    keys: String,
    key: String,
    states: String,
    prefixes: String,
    block_offsets: String,
    prev: String,
    total: String,
    launch_err: String,
}

impl ScanNames {
    fn new(codegen: &GoCodegen<'_>) -> Self {
        let site = codegen.next_site_key();
        Self {
            src: codegen.temp_name('s', site),
            dims: codegen.temp_name('d', site),
            data: codegen.temp_name('x', site),
            output: codegen.temp_name('o', site),
            blocks: codegen.temp_name('b', site),
            totals: codegen.temp_name('t', site),
            offsets: codegen.temp_name('c', site),
            block: codegen.temp_name('q', site),
            start: codegen.temp_name('l', site),
            end: codegen.temp_name('r', site),
            walk: codegen.temp_name('w', site),
            index: codegen.temp_name('i', site),
            value: codegen.temp_name('v', site),
            next: codegen.temp_name('n', site),
            acc: codegen.temp_name('a', site),
            prefix: codegen.temp_name('f', site),
            carry: codegen.temp_name('y', site),
            keys: codegen.temp_name('k', site),
            key: codegen.temp_name('g', site),
            states: codegen.temp_name('m', site),
            prefixes: codegen.temp_name('p', site),
            block_offsets: codegen.temp_name('u', site),
            prev: codegen.temp_name('e', site),
            total: codegen.temp_name('h', site),
            launch_err: codegen.temp_name('z', site),
        }
    }
}

fn float_add(element_type: &str, left: &str, right: &str) -> String {
    format!("{element_type}({element_type}({left}) + {element_type}({right}))")
}

fn index_expr(order: HirSortDirection, data: &str, walk: &str) -> String {
    if order == HirSortDirection::Descending {
        format!("len({data}) - {walk} - 1")
    } else {
        walk.to_owned()
    }
}

fn write_phase_one(
    codegen: &GoCodegen<'_>,
    scan: &SupportedScan<'_>,
    names: &ScanNames,
    kernel_parallel: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let element_type = scan.element_type;
    let index_source = index_expr(scan.order, &names.data, &names.walk);
    if scan.group.is_some() {
        writer.write(&format!(
            "{} := make([]int64, len({})); {} := make([]map[int64]{element_type}, {}); ",
            names.keys, names.data, names.totals, names.blocks
        ));
    } else {
        writer.write(&format!(
            "{} := make([]{element_type}, {}); ",
            names.totals, names.blocks
        ));
    }
    if kernel_parallel {
        writer.write(&format!(
            "if {} := rt.KernelLaunch({}, faberGeneratedWorkerCount, func(_ int, lo, hi int) *rt.LaneFault {{ for {} := lo; {} < hi; {}++ {{ ",
            names.launch_err, names.blocks, names.block, names.block, names.block
        ));
    } else {
        writer.write(&format!(
            "for {} := 0; {} < {}; {}++ {{ ",
            names.block, names.block, names.blocks, names.block
        ));
    }
    writer.write(&format!(
        "{} := {} * {BLOCK_SIZE}; {} := {} + {BLOCK_SIZE}; if {} > len({}) {{ {} = len({}) }}; ",
        names.start,
        names.block,
        names.end,
        names.start,
        names.end,
        names.data,
        names.end,
        names.data
    ));
    if scan.group.is_some() {
        writer.write(&format!(
            "{} := make(map[int64]{element_type}); ",
            names.states
        ));
    } else {
        writer.write(&format!("var {} {element_type}; ", names.acc));
    }
    writer.write(&format!(
        "for {} := {}; {} < {}; {}++ {{ {} := {index_source}; ",
        names.walk, names.start, names.walk, names.end, names.walk, names.index
    ));
    if codegen.is_used(scan.coordinate_def) {
        let coordinate = codegen.resolve_def(scan.coordinate_def);
        if kernel_parallel {
            writer.write(&format!("{coordinate} := int32({}); ", names.index));
        } else {
            writer.write(&format!("{coordinate} := {}; ", names.index));
        }
    }
    if codegen.is_used(scan.binding_def) {
        let binding_name = codegen.resolve_def(scan.binding_def);
        writer.write(&format!(
            "{binding_name} := {}[{}]; ",
            names.data, names.index
        ));
    }
    writer.write(&format!("{} := func() {element_type} ", names.value));
    crate::stmt::write_value_block(codegen, scan.body, scan.term_type, writer)?;
    writer.write("(); ");

    if let Some((key_expr, min, max)) = scan.group {
        let trap_fail = codegen.rt_helper(&radix_codegen_shared::runtime_api::TRAP_FAIL)?;
        writer.write(&format!("{} := int64(", names.key));
        generate_expr(codegen, key_expr, writer)?;
        writer.write(&format!(
            "); if {} < {min} || {} > {max} {{ panic({trap_fail}(\"tensor set invalid index\")) }}; {}[{}] = {}; {} := {}[{}]; {} := {}; ",
            names.key,
            names.key,
            names.keys,
            names.index,
            names.key,
            names.prev,
            names.states,
            names.key,
            names.next,
            float_add(element_type, &names.prev, &names.value)
        ));
        let stored = if scan.total == HirScanTotal::Exclusive {
            &names.prev
        } else {
            &names.next
        };
        writer.write(&format!(
            "{}[{}] = {stored}; {}[{}] = {}; ",
            names.output, names.index, names.states, names.key, names.next
        ));
    } else {
        writer.write(&format!(
            "{} := {}; ",
            names.next,
            float_add(element_type, &names.acc, &names.value)
        ));
        let stored = if scan.total == HirScanTotal::Exclusive {
            &names.acc
        } else {
            &names.next
        };
        writer.write(&format!(
            "{}[{}] = {stored}; {} = {}; ",
            names.output, names.index, names.acc, names.next
        ));
    }
    if scan.group.is_some() {
        writer.write(&format!(
            "}}; {}[{}] = {}; ",
            names.totals, names.block, names.states
        ));
    } else {
        writer.write(&format!(
            "}}; {}[{}] = {}; ",
            names.totals, names.block, names.acc
        ));
    }
    if kernel_parallel {
        writer.write(&format!(
            "}}; return nil }}); {} != nil {{ panic({}) }}; ",
            names.launch_err, names.launch_err
        ));
    } else {
        writer.write("}; ");
    }
    Ok(())
}

fn write_phase_two(scan: &SupportedScan<'_>, names: &ScanNames, writer: &mut CodeWriter) {
    let element_type = scan.element_type;
    if scan.group.is_some() {
        let prefix_slot = format!("{}[{}]", names.prefixes, names.key);
        writer.write(&format!(
            "{} := make(map[int64]{element_type}); {} := make([]map[int64]{element_type}, {}); \
             for {} := 0; {} < {}; {}++ {{ {} := make(map[int64]{element_type}); \
             for {}, {} := range {}[{}] {{ if {}, ok := {}; ok {{ {}[{}] = {} }}; {} = {} }}; \
             {}[{}] = {} }}; ",
            names.prefixes,
            names.offsets,
            names.blocks,
            names.block,
            names.block,
            names.blocks,
            names.block,
            names.block_offsets,
            names.key,
            names.total,
            names.totals,
            names.block,
            names.prev,
            prefix_slot,
            names.block_offsets,
            names.key,
            names.prev,
            prefix_slot,
            float_add(element_type, &prefix_slot, &names.total),
            names.offsets,
            names.block,
            names.block_offsets
        ));
    } else {
        let total_slot = format!("{}[{}]", names.totals, names.block);
        writer.write(&format!(
            "{} := make([]{element_type}, {}); var {} {element_type}; \
             for {} := 0; {} < {}; {}++ {{ {}[{}] = {}; {} = {} }}; ",
            names.offsets,
            names.blocks,
            names.prefix,
            names.block,
            names.block,
            names.blocks,
            names.block,
            names.offsets,
            names.block,
            names.prefix,
            names.prefix,
            float_add(element_type, &names.prefix, &total_slot)
        ));
    }
}

fn write_phase_three(
    scan: &SupportedScan<'_>,
    names: &ScanNames,
    kernel_parallel: bool,
    writer: &mut CodeWriter,
) {
    let element_type = scan.element_type;
    let index_source = index_expr(scan.order, &names.data, &names.walk);
    let output_slot = format!("{}[{}]", names.output, names.index);
    if kernel_parallel {
        writer.write(&format!(
            "if {} > 1 {{ if {} := rt.KernelLaunch({} - 1, faberGeneratedWorkerCount, func(_ int, lo, hi int) *rt.LaneFault {{ for {} := lo + 1; {} < hi + 1; {}++ {{ ",
            names.blocks, names.launch_err, names.blocks, names.block, names.block, names.block
        ));
    } else {
        writer.write(&format!(
            "for {} := 1; {} < {}; {}++ {{ ",
            names.block, names.block, names.blocks, names.block
        ));
    }
    if scan.group.is_some() {
        writer.write(&format!(
            "{} := {}[{}]; if len({}) > 0 {{ {} := {} * {BLOCK_SIZE}; {} := {} + {BLOCK_SIZE}; \
             if {} > len({}) {{ {} = len({}) }}; for {} := {}; {} < {}; {}++ {{ {} := {index_source}; \
             if {}, ok := {}[{}[{}]]; ok {{ {output_slot} = {} }} }} }} ",
            names.block_offsets,
            names.offsets,
            names.block,
            names.block_offsets,
            names.start,
            names.block,
            names.end,
            names.start,
            names.end,
            names.data,
            names.end,
            names.data,
            names.walk,
            names.start,
            names.walk,
            names.end,
            names.walk,
            names.index,
            names.carry,
            names.block_offsets,
            names.keys,
            names.index,
            float_add(element_type, &names.carry, &output_slot)
        ));
    } else {
        writer.write(&format!(
            "{} := {}[{}]; {} := {} * {BLOCK_SIZE}; {} := {} + {BLOCK_SIZE}; \
             if {} > len({}) {{ {} = len({}) }}; for {} := {}; {} < {}; {}++ {{ {} := {index_source}; \
             {output_slot} = {} }} ",
            names.carry,
            names.offsets,
            names.block,
            names.start,
            names.block,
            names.end,
            names.start,
            names.end,
            names.data,
            names.end,
            names.data,
            names.walk,
            names.start,
            names.walk,
            names.end,
            names.walk,
            names.index,
            float_add(element_type, &names.carry, &output_slot)
        ));
    }
    if kernel_parallel {
        writer.write(&format!(
            "}}; return nil }}); {} != nil {{ panic({}) }} }}; ",
            names.launch_err, names.launch_err
        ));
    } else {
        writer.write("}; ");
    }
}

/// Emit a floating-point sum scan for a rank-one tensor in the fixed
/// 1,024-element three-phase blocked order.
pub(super) fn generate_scan_expr(
    codegen: &GoCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let scan = analyze_scan(expr, codegen.types).ok_or_else(scan_refusal)?;
    let tensor_type = type_to_go(codegen, scan.result_type)?;
    let names = ScanNames::new(codegen);
    let kernel_parallel = codegen.current_kernel_name().is_some();

    writer.write(&format!("func() {tensor_type} {{ {} := ", names.src));
    generate_expr(codegen, scan.source, writer)?;
    writer.write(&format!(
        "; {} := {}.Magnitudines(); {} := {}.Planata(); {} := make([]{}, len({})); \
         if len({}) == 0 {{ return {tensor_type}{{}}.Strue({}, {}) }}; \
         {} := len({}) / {BLOCK_SIZE}; if len({}) % {BLOCK_SIZE} != 0 {{ {}++ }}; ",
        names.dims,
        names.src,
        names.data,
        names.src,
        names.output,
        scan.element_type,
        names.data,
        names.data,
        names.output,
        names.dims,
        names.blocks,
        names.data,
        names.data,
        names.blocks
    ));
    write_phase_one(codegen, &scan, &names, kernel_parallel, writer)?;
    write_phase_two(&scan, &names, writer);
    write_phase_three(&scan, &names, kernel_parallel, writer);
    writer.write(&format!(
        "return {tensor_type}{{}}.Strue({}, {}) }}()",
        names.output, names.dims
    ));
    Ok(())
}
