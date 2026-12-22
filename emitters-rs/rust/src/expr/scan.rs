//! Ordered source-shaped scans for host Rust. Scans walk logical tensor cells
//! in source order (or the specified reverse order), evaluate each term once,
//! and store each prefix back at that cell's original row-major position.

use super::ExprEmitter;
use super::reduction::{term_body, write_term};
use crate::runtime_spelling::runtime_helper;
use crate::scratch::Scratch;
use crate::type_shape::type_from_id;
use crate::types::type_to_rust;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::runtime_api::{
    EXACT_ADD, EXACT_FIT, EXACT_MUL, TRAP_FAIL, TRAP_OK_STATIC,
};
use radix_hir::visit::HirVisitor;
use radix_hir::{
    HirExpression, HirExpressionKind, HirReductionOp as Op, HirScanKeyDomain, HirScanTotal,
    HirSortDirection,
};
use radix_types::{Type, TypeId};

const INTEGER_SCALARS: [&str; 8] = ["i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64"];

fn refusal() -> CodegenError {
    CodegenError::not_yet(
        "scan expression source, operator, or term is not lowered for the rust target".to_owned(),
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "rust_scan_expression_reached_codegen",
        )],
    )
}

/// Emit an ordered scan as a host loop over the source's logical flat data.
pub(super) fn generate_scan_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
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
    let (Some(result_ty), Some(source_ty)) = (expr.ty, source.ty) else {
        return Err(refusal());
    };
    let Type::Tensor(result_element, _) = type_from_id(result_ty, emitter.types) else {
        return Err(refusal());
    };
    let source_payload = type_from_id(source_ty, emitter.types);
    let (source_element, shape) = match source_payload {
        Type::Tensor(element, shape) => (Some(element), shape),
        Type::Matrix(_, shape) => (None, shape),
        _ => return Err(refusal()),
    };
    let rank = match emitter.types.get_index(shape) {
        radix_types::IndexExpr::Tuple(dims) => dims.len(),
        _ => 1,
    };
    if coordinates.len() != rank {
        return Err(refusal());
    }
    let term = term_body(body).ok_or_else(refusal)?;
    let acc_rust = type_to_rust(emitter.codegen, result_element, emitter.types);
    let term_rust = term
        .value
        .ty
        .map(|ty| type_to_rust(emitter.codegen, ty, emitter.types))
        .ok_or_else(refusal)?;
    let is_float = acc_rust == "f32" || acc_rust == "f64";
    let is_integer = INTEGER_SCALARS.contains(&acc_rust.as_str());
    let is_boolean = acc_rust == "bool";
    let state_rust = if is_integer {
        if matches!(op, Op::Count) || !term_rust.starts_with('u') {
            "i64".to_owned()
        } else {
            "u64".to_owned()
        }
    } else {
        acc_rust.clone()
    };
    match op {
        Op::Sum | Op::Product | Op::Max | Op::Min if is_float || is_integer => {}
        Op::Count if is_integer && term_rust == "bool" => {}
        Op::All | Op::Any if is_boolean && term_rust == "bool" => {}
        _ => return Err(refusal()),
    }
    if matches!(total, HirScanTotal::Exclusive) && matches!(op, Op::Max | Op::Min) {
        return Err(refusal());
    }
    if matches!(op, Op::Sum | Op::Product | Op::Max | Op::Min)
        && !(term_rust == "f32"
            || term_rust == "f64"
            || INTEGER_SCALARS.contains(&term_rust.as_str()))
    {
        return Err(refusal());
    }

    let group_keys = group
        .as_deref()
        .map(radix_hir::reduction_group_keys)
        .unwrap_or_default();
    let group_bounds = if group.is_some() {
        let domain = group_domain.as_ref().ok_or_else(refusal)?;
        if domain.key_domains.len() != group_keys.len() {
            return Err(refusal());
        }
        Some(
            domain
                .key_domains
                .iter()
                .map(group_key_bounds)
                .collect::<Option<Vec<_>>>()
                .ok_or_else(refusal)?,
        )
    } else {
        None
    };
    let has_identity = matches!(op, Op::Sum | Op::Product | Op::Count | Op::All | Op::Any);
    let identity = match op {
        Op::Sum => {
            if is_float {
                "0.0"
            } else {
                "0"
            }
        }
        Op::Count | Op::Any => "0",
        Op::Product => {
            if is_float {
                "1.0"
            } else {
                "1"
            }
        }
        Op::All => "true",
        Op::Max | Op::Min => "",
        _ => return Err(refusal()),
    };

    let src = emitter.codegen.scratch(Scratch::ScanSource);
    let data = emitter.codegen.scratch(Scratch::ScanData);
    let output = emitter.codegen.scratch(Scratch::ScanOutput);
    let dims = emitter.codegen.scratch(Scratch::ScanDims);
    let position = emitter.codegen.scratch(Scratch::ScanPosition);
    let index = emitter.codegen.scratch(Scratch::ScanIndex);
    let rest = emitter.codegen.scratch(Scratch::ScanRest);
    let element = emitter.codegen.scratch(Scratch::ScanElement);
    let value = emitter.codegen.scratch(Scratch::ScanValue);
    let acc = emitter.codegen.scratch(Scratch::ScanAcc);
    let groups = emitter.codegen.scratch(Scratch::ScanGroups);
    let key = emitter.codegen.scratch(Scratch::ScanKey);
    let current = emitter.codegen.scratch(Scratch::ScanCurrent);
    let next = emitter.codegen.scratch(Scratch::ScanNext);
    let coord_names: Vec<_> = coordinates
        .iter()
        .map(|(def_id, _)| emitter.codegen.resolve_def(*def_id).to_owned())
        .collect();

    emitter.writer.write("({ let ");
    emitter.writer.write(&src);
    emitter.writer.write(" = &");
    emitter.generate_narrowed_use(source)?;
    emitter.writer.write("; let ");
    emitter.writer.write(&data);
    emitter.writer.write(" = ");
    emitter.writer.write(&runtime_helper(&TRAP_OK_STATIC));
    emitter.writer.write("(");
    emitter.writer.write(&src);
    let flat_method = source_element.map_or_else(
        || ".planata()".to_owned(),
        |element| crate::types::packed_planata(element, emitter.types),
    );
    emitter.writer.write(&flat_method);
    emitter.writer.write("); let ");
    emitter.writer.write(&dims);
    emitter.writer.write(" = ");
    emitter.writer.write(&src);
    emitter.writer.write(".magnitudines(); let mut ");
    emitter.writer.write(&output);
    emitter.writer.write(&format!(
        ": Vec<{acc_rust}> = vec![Default::default(); {data}.len()]; "
    ));
    if group_bounds.is_some() {
        emitter.writer.write(&format!(
            "let mut {groups}: std::collections::HashMap<Vec<i128>, {state_rust}> = std::collections::HashMap::new(); "
        ));
        emitter.writer.write(&format!(
            "for {position} in 0..{data}.len() {{ let {index} = {} ; let {element} = {data}[{index}].clone(); ",
            index_expression(*order, &position, &data)?
        ));
    } else {
        emitter
            .writer
            .write(&format!("let mut {acc}: Option<{state_rust}> = None; "));
        emitter.writer.write(&format!(
            "for {position} in 0..{data}.len() {{ let {index} = {} ; let {element} = {data}[{index}].clone(); ",
            index_expression(*order, &position, &data)?
        ));
    }
    write_coordinates(
        emitter,
        &coord_names,
        coordinates,
        body,
        &group_keys,
        &index,
        &dims,
        &rest,
    );
    let (def_id, _) = binding;
    emitter.writer.write("let ");
    emitter.writer.write(emitter.codegen.resolve_def(*def_id));
    emitter.writer.write(" = ");
    emitter.writer.write(&element);
    emitter.writer.write("; ");
    emitter.writer.write("let ");
    emitter.writer.write(&value);
    emitter.writer.write(" = ");
    write_term(emitter, &term)?;
    emitter.writer.write("; ");

    if let Some(bounds) = &group_bounds {
        let fail = runtime_helper(&TRAP_FAIL);
        emitter
            .writer
            .write(&format!("let {key}: Vec<i128> = vec!["));
        for (axis, key_expr) in group_keys.iter().enumerate() {
            if axis > 0 {
                emitter.writer.write(", ");
            }
            let (min, max) = bounds[axis];
            emitter.writer.write(&format!("{{ let {key}: i128 = ("));
            emitter.expr(key_expr)?;
            emitter.writer.write(&format!(
                ") as i128; if {key} < {min}i128 || {key} > {max}i128 {{ {fail}(\"tensor get invalid index\"); }} {key} }}"
            ));
        }
        emitter.writer.write("]; ");
        emitter
            .writer
            .write(&format!("let {current} = {groups}.get(&{key}).copied(); "));
    } else {
        emitter.writer.write(&format!("let {current} = {acc}; "));
    }

    if matches!(total, HirScanTotal::Exclusive) {
        if !has_identity {
            return Err(refusal());
        }
        write_prefix_store(
            emitter,
            &output,
            &index,
            &format!("{current}.unwrap_or({identity})"),
            &state_rust,
            &acc_rust,
        )?;
    }
    write_next(
        emitter,
        *op,
        is_float,
        &state_rust,
        &current,
        &value,
        &next,
        has_identity,
    )?;
    if matches!(total, HirScanTotal::Inclusive) {
        write_prefix_store(emitter, &output, &index, &next, &state_rust, &acc_rust)?;
    }
    if group_bounds.is_some() {
        emitter
            .writer
            .write(&format!("{groups}.insert({key}, {next}); "));
    } else {
        emitter.writer.write(&format!("{acc} = Some({next}); "));
    }
    emitter.writer.write("} ");
    emitter.writer.write(&runtime_helper(&TRAP_OK_STATIC));
    if let Some((bits, carrier)) =
        crate::types::packed_tensor_element_width(result_element, emitter.types)
    {
        emitter.writer.write(&format!(
            "(faber::TensorPacked::from_flat::<{carrier}>({bits}_u8, &{output}, &{dims}))"
        ));
    } else {
        emitter.writer.write(&format!(
            "(faber::Tensor::<{acc_rust}>::structa({output}, &{dims}))"
        ));
    }
    emitter.writer.write(" })");
    Ok(())
}

fn write_prefix_store(
    emitter: &mut ExprEmitter<'_, '_>,
    output: &str,
    index: &str,
    value: &str,
    state_rust: &str,
    result_rust: &str,
) -> Result<(), CodegenError> {
    let value = if state_rust == result_rust {
        value.to_owned()
    } else {
        let fit = crate::expr::exact_int::helper(&EXACT_FIT)?;
        format!("{fit}::<{result_rust}>(({value}) as i128)")
    };
    emitter
        .writer
        .write(&format!("{output}[{index}] = {value}; "));
    Ok(())
}

fn index_expression(
    order: HirSortDirection,
    position: &str,
    data: &str,
) -> Result<String, CodegenError> {
    Ok(match order {
        HirSortDirection::Ascending => position.to_owned(),
        HirSortDirection::Descending => format!("{data}.len() - {position} - 1"),
        HirSortDirection::Param(_) => return Err(refusal()),
    })
}

fn group_key_bounds(domain: &HirScanKeyDomain) -> Option<(i128, i128)> {
    match domain {
        HirScanKeyDomain::IntegerRange { min, max } => Some((*min, *max)),
        HirScanKeyDomain::IntegerWidth(width) => width.integer_range(),
    }
}

fn write_coordinates(
    emitter: &mut ExprEmitter<'_, '_>,
    coord_names: &[String],
    coordinates: &[(radix_hir::DefId, radix_lexer::Symbol)],
    body: &radix_hir::HirBlock,
    group_keys: &[&HirExpression],
    index: &str,
    dims: &str,
    rest: &str,
) {
    if coord_names.len() == 1 {
        let rust_ty = coordinate_rust_type(
            coordinates[0].0,
            body,
            group_keys,
            emitter.types,
            emitter.codegen,
        );
        emitter.writer.write(&format!(
            "let {}: {rust_ty} = ({index} as i64) as {rust_ty}; ",
            coord_names[0]
        ));
    } else if !coord_names.is_empty() {
        emitter
            .writer
            .write(&format!("let mut {rest} = {index} as i64; "));
        for axis in (0..coord_names.len()).rev() {
            let rust_ty = coordinate_rust_type(
                coordinates[axis].0,
                body,
                group_keys,
                emitter.types,
                emitter.codegen,
            );
            emitter.writer.write(&format!(
                "let {}: {rust_ty} = (({rest} % {dims}[{axis}]) as {rust_ty}); ",
                coord_names[axis]
            ));
            if axis != 0 {
                emitter.writer.write(&format!("{rest} /= {dims}[{axis}]; "));
            }
        }
    }
}

fn coordinate_rust_type(
    id: radix_hir::DefId,
    body: &radix_hir::HirBlock,
    group_keys: &[&HirExpression],
    types: &radix_types::TypeTable,
    codegen: &crate::module::RustCodegen<'_>,
) -> String {
    struct FindCoordinateType {
        id: radix_hir::DefId,
        ty: Option<TypeId>,
    }
    impl HirVisitor for FindCoordinateType {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(expr.kind, HirExpressionKind::Path(id) if id == self.id) {
                self.ty = expr.ty;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut visitor = FindCoordinateType { id, ty: None };
    visitor.visit_block(body);
    for key in group_keys {
        visitor.visit_expr(key);
    }
    visitor
        .ty
        .map_or_else(|| "i64".to_owned(), |ty| type_to_rust(codegen, ty, types))
}

#[allow(clippy::too_many_arguments)]
fn write_next(
    emitter: &mut ExprEmitter<'_, '_>,
    op: Op,
    is_float: bool,
    acc_rust: &str,
    current: &str,
    value: &str,
    next: &str,
    has_identity: bool,
) -> Result<(), CodegenError> {
    emitter.writer.write(&format!("let {next}: {acc_rust} = "));
    if has_identity {
        emitter.writer.write(&format!(
            "{{ let previous = {current}.unwrap_or({}); ",
            match op {
                Op::Sum =>
                    if is_float {
                        "0.0"
                    } else {
                        "0"
                    },
                Op::Count | Op::Any => "0",
                Op::Product =>
                    if is_float {
                        "1.0"
                    } else {
                        "1"
                    },
                Op::All => "true",
                _ => return Err(refusal()),
            }
        ));
        write_combine(emitter, op, is_float, acc_rust, "previous", value)?;
        emitter.writer.write(" }");
    } else {
        let comparison = match op {
            Op::Max => ">",
            Op::Min => "<",
            _ => return Err(refusal()),
        };
        let value_as_acc = format!("({value} as {acc_rust})");
        emitter.writer.write(&format!(
            "match {current} {{ Some(previous) => {{ let candidate: {acc_rust} = {value_as_acc}; if candidate {comparison} previous"
        ));
        if is_float {
            emitter
                .writer
                .write(" || (previous.is_nan() && !candidate.is_nan())");
        }
        emitter
            .writer
            .write(" { candidate } else { previous } }, None => ");
        emitter.writer.write(&value_as_acc);
        emitter.writer.write(" }");
    }
    emitter.writer.write("; ");
    Ok(())
}

fn write_combine(
    emitter: &mut ExprEmitter<'_, '_>,
    op: Op,
    is_float: bool,
    acc_rust: &str,
    previous: &str,
    value: &str,
) -> Result<(), CodegenError> {
    match op {
        Op::Sum | Op::Product if is_float => {
            let operator = if op == Op::Sum { "+" } else { "*" };
            emitter
                .writer
                .write(&format!("{previous} {operator} ({value} as {acc_rust})"));
        }
        Op::Sum | Op::Product | Op::Count => {
            let exact_op = if op == Op::Product {
                &EXACT_MUL
            } else {
                &EXACT_ADD
            };
            let exact = crate::expr::exact_int::helper(exact_op)?;
            let fit = crate::expr::exact_int::helper(&EXACT_FIT)?;
            let rhs = if op == Op::Count {
                format!("if {value} {{ 1_i128 }} else {{ 0_i128 }}")
            } else {
                format!("({value}) as i128")
            };
            emitter.writer.write(&format!(
                "{fit}::<{acc_rust}>({exact}(({previous}) as i128, {rhs}))"
            ));
        }
        Op::All => emitter.writer.write(&format!("{previous} && {value}")),
        Op::Any => emitter.writer.write(&format!("{previous} || {value}")),
        Op::Max | Op::Min => {
            let comparison = if op == Op::Max { ">" } else { "<" };
            let candidate = format!("({value} as {acc_rust})");
            emitter.writer.write(&format!(
                "{{ let candidate: {acc_rust} = {candidate}; if candidate {comparison} {previous}"
            ));
            if is_float {
                emitter
                    .writer
                    .write(&format!(" || ({previous}.is_nan() && !candidate.is_nan())"));
            }
            emitter
                .writer
                .write(&format!(" {{ candidate }} else {{ {previous} }} }}"));
        }
        _ => return Err(refusal()),
    }
    Ok(())
}
