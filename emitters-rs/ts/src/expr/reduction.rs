//! `reducta` reduction expressions on the TypeScript backend.
//!
//! A reduction lowers to one immediately-invoked arrow function that walks the
//! source tensor or matrix in row-major order — or, for a written range
//! (`reduce … from a ‥ b let k { … }`), the values the runtime `Intervallum`
//! walk yields — filters each bound element before folding its term into per-bucket
//! state, mirroring the MIR fold (`lower_reduction_expr`): sum/product/all/any/
//! count accumulate, first keeps the first element whose predicate held (the
//! predicate still runs for every element) or `null`, max/min/argmax/argmin keep a running winner (the first
//! winner wins ties, NaN is replaced by the first number), and an empty max/min
//! falls to the `vel` identity (or `none`). The `pro` group key (or the keys of a
//! `per [i, j]` list, flattened row-major over the result dims) selects one of
//! the result tensor's buckets; an out-of-range key traps. The term body is a
//! closure whose `redde` yields the term, so it has no loop control of its own.

#[allow(clippy::wildcard_imports)]
use super::*;
use radix_hir::HirReductionOp as Op;

fn parameter_refusal() -> CodegenError {
    CodegenError::not_yet(
        "parameterized reduction operator is not lowered for the ts target",
        vec![DiagnosticArg::new(
            "issue",
            "ts_reduction_operator_unsupported",
        )],
    )
}

fn decline(message: &str, issue: &str) -> CodegenError {
    CodegenError {
        message: message.to_owned(),
        args: vec![DiagnosticArg::new("issue", issue)],
    }
}

/// Type of the valued `redde` in a term body, and whether that value is a
/// product or shift that widens past its operands' own 64-bit widths.
struct TermType<'a> {
    ty: Option<TypeId>,
    widening: bool,
    types: &'a TypeTable,
}

impl HirVisitor for TermType<'_> {
    fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
        if let radix_hir::HirStatementKind::Return(Some(value)) = &stmt.kind {
            self.ty = value.ty;
            self.widening |= widening_term(value, self.types);
        }
        radix_hir::visit::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if !matches!(
            expr.kind,
            HirExpressionKind::Closure(..)
                | HirExpressionKind::Reduction { .. }
                | HirExpressionKind::CarriedReduction { .. }
        ) {
            radix_hir::visit::walk_expr(self, expr);
        }
    }
}

/// Whether semantic analysis inferred a term wider than the checked 64-bit carrier.
fn widening_term(value: &HirExpression, types: &TypeTable) -> bool {
    value
        .ty
        .and_then(|ty| super::exact::shape_of_type_id(types, ty))
        .and_then(|shape| shape.width.int_bit_width())
        .is_some_and(|bits| bits > 64)
}

/// Emit a reduction term body, marking a widening product term so its `redde`
/// value is written on the exact `bigint` carrier.
fn write_term_body(
    codegen: &TsCodegen<'_>,
    body: &radix_hir::HirBlock,
    widening: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let was = codegen.replace_wide_int_value(widening);
    let result = super::in_body_closure(codegen, || {
        stmt::generate_function_block(codegen, body, writer)
    });
    codegen.replace_wide_int_value(was);
    result
}

/// Number of coordinates a reduction walks: the source's shape rank.
fn source_rank(codegen: &TsCodegen<'_>, shape: radix_types::IndexId) -> usize {
    match codegen.types.get_index(shape) {
        IndexExpr::Tuple(dims) => dims.len(),
        _ => 1,
    }
}

/// Bound extents of a grouped reduction's result tensor, one per group key.
fn bucket_dims(codegen: &TsCodegen<'_>, result: Option<TypeId>) -> Option<Vec<String>> {
    let Type::Tensor(_, shape) = normalize_receiver_type(codegen.types.get(result?), codegen)
    else {
        return None;
    };
    let literal = |index| match codegen.types.get_index(index) {
        IndexExpr::Literal(n) => i64::try_from(*n).ok().map(|n| n.to_string()),
        IndexExpr::Param(name) => codegen.size_binding(*name),
        _ => None,
    };
    match codegen.types.get_index(*shape) {
        IndexExpr::Tuple(dims) => dims.iter().map(|&dim| literal(dim)).collect(),
        _ => Some(vec![literal(*shape)?]),
    }
}

/// Emit a `reducta` expression as an immediately-invoked arrow function.
pub(super) fn write_reduction_expr(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Reduction {
        filum,
        op,
        source,
        lockstep,
        coordinates,
        group,
        binding,
        prelude,
        raw_binding,
        filter,
        body,
        identity,
        ..
    } = &expr.kind
    else {
        return Err(decline(
            "write_reduction_expr was called for a node that is not Reduction",
            "ts_reduction_wrong_node",
        ));
    };
    if *filum == Some(radix_hir::HirFilumDirective::Ordered) {
        return Err(CodegenError::not_yet(
            "ordered thread reduction",
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "ordered_thread_reduction",
            )],
        ));
    }
    // Do not silently drop malformed conversion preludes.
    let has_raw = raw_binding.is_some() || lockstep.iter().any(|item| item.raw_binding.is_some());
    if prelude.is_empty() == has_raw {
        return Err(
            radix_codegen_shared::reduction_binder_conversion_target_unsupported_named("ts"),
        );
    }
    let op = *op;
    if matches!(op, Op::Param(_)) {
        return Err(parameter_refusal());
    }
    let (element, shape) = reduction_source(
        codegen,
        op,
        source,
        coordinates,
        body.as_ref(),
        group.is_some(),
    )?;
    // A written range has one axis and no shape to read; every clause that
    // would need a rank beyond it refused in `reduction_source`.
    let rank = shape.map_or(1, |shape| source_rank(codegen, shape));
    // One key expression and one result extent per grouped axis.
    let keys = group
        .as_deref()
        .map(radix_hir::reduction_group_keys)
        .unwrap_or_default();
    let dims = reduction_bucket_dims(codegen, expr.ty, group.is_some(), keys.len())?;
    let buckets = if dims.is_empty() {
        "1".to_string()
    } else {
        dims.join(" * ")
    };

    let (term_carrier, acc_ts, initial, score_zero, widening_term) =
        reduction_carriers(codegen, op, element, body.as_ref(), shape.is_none())?;
    let base = codegen.temp_name('r', expr.id.0);
    let (src, acc, score, seen, win) = (
        format!("{base}_s"),
        format!("{base}_a"),
        format!("{base}_c"),
        format!("{base}_n"),
        format!("{base}_w"),
    );
    let acc_array = format!("Array<{acc_ts}>");
    let term_array = format!("Array<{term_carrier}>");
    let acc_array = if acc_ts == "number | bigint" {
        acc_array
    } else {
        format!("{acc_ts}[]")
    };
    let term_array = if term_carrier == "number | bigint" {
        term_array
    } else {
        format!("{term_carrier}[]")
    };
    let term = format!("{base}_v");
    let key = format!("{base}_k");
    let coord = |axis: usize| -> String {
        coordinates.get(axis).map_or_else(
            || format!("{base}_i{axis}"),
            |(id, _)| codegen.resolve_def(*id).to_owned(),
        )
    };
    let element_name = raw_binding.as_ref().or(binding.as_ref()).map_or_else(
        || format!("{base}_e"),
        |&(id, _)| codegen.resolve_def(id).to_owned(),
    );

    writer.write("(() => { ");
    let members = if lockstep.is_empty() {
        writer.write("const ");
        writer.write(&src);
        writer.write(" = ");
        generate_expr(codegen, source, writer)?;
        None
    } else {
        let Some((primary, _)) = binding else {
            return Err(decline(
                "lockstep reduction sources must be bound written ranges",
                "ts_reduction_source_unsupported",
            ));
        };
        if shape.is_some() {
            return Err(decline(
                "lockstep reduction sources must be bound written ranges",
                "ts_reduction_source_unsupported",
            ));
        }
        let mut members = vec![(source.as_ref(), element_name.clone(), primary.0)];
        members.extend(lockstep.iter().map(|joined| {
            (
                &joined.source,
                codegen
                    .resolve_def(joined.raw_binding.as_ref().unwrap_or(&joined.binding).0)
                    .to_owned(),
                joined.binding.0.0,
            )
        }));
        Some(members)
    };
    let walk = if let Some(members) = &members {
        Some(super::write_lockstep_range_setup(codegen, members, writer)?)
    } else {
        None
    };
    writer.write(&format!(
        "; const {acc}: {acc_array} = new Array({buckets}).fill({initial}); \
         const {score}: {term_array} = new Array({buckets}).fill({score_zero}); \
         const {seen}: boolean[] = new Array({buckets}).fill(false); \
         const {win}: number[][] = Array.from({{ length: {buckets} }}, () => new Array({rank}).fill(0)); "
    ));
    let loop_names = ReductionLoopNames {
        op,
        src: &src,
        element_name: &element_name,
        term: &term,
        term_carrier: &term_carrier,
        widening_term,
        prelude,
    };
    let indices = match shape {
        Some(shape) => write_reduction_loop(
            codegen,
            source_rank(codegen, shape),
            &coord,
            &loop_names,
            filter.as_deref(),
            body.as_ref(),
            writer,
        )?,
        None => {
            if let (Some(walk), Some(members)) = (&walk, &members) {
                super::write_lockstep_range_loop(
                    walk,
                    members,
                    &format!("{base}_i"),
                    false,
                    writer,
                );
            } else {
                writer.write(&format!(
                    "for (const {element_name} of {src}.toArray()) {{ "
                ));
            }
            write_range_reduction_loop(
                codegen,
                &loop_names,
                filter.as_deref(),
                body.as_ref(),
                writer,
            )?
        }
    };
    write_bucket_key(codegen, &keys, &dims, &key, &buckets, writer)?;
    let names = ReductionNames {
        acc: &acc,
        score: &score,
        seen: &seen,
        win: &win,
        term: &term,
        key: &key,
    };
    if acc_ts == "number | bigint" && matches!(op, Op::Sum | Op::Product) {
        let helper = if op == Op::Sum {
            &radix_codegen_shared::runtime_api::EXACT_ADD
        } else {
            &radix_codegen_shared::runtime_api::EXACT_MUL
        };
        writer.write(&format!(
            "{acc}[{key}] = {}({acc}[{key}], {term}); ",
            codegen.runtime_helper(helper)
        ));
    } else {
        write_fold(op, &names, &element_name, &indices, writer)?;
    }
    for _ in 0..rank {
        writer.write("} ");
    }

    write_reduction_result(
        codegen,
        expr,
        op,
        &names,
        &ReductionResultShape {
            dims: &dims,
            acc_ts: &acc_ts,
            rank,
            buckets: &buckets,
            grouped: group.is_some(),
        },
        identity.as_deref(),
        writer,
    )?;
    Ok(())
}

/// Validate a reduction term and source before choosing its carriers.
///
/// Returns the element type and, for tensor and matrix sources, the walked
/// shape. A written range (`reduce … from a ‥ b let k { … }`) returns `None`
/// for the shape: it has one axis and walks the runtime `Intervallum` the
/// range expression builds, with the same direction, inclusivity and stride
/// as `for range`. The clauses a range cannot carry (coordinates, group keys,
/// argmax/argmin) refuse here, mirroring the Rust target's gate.
fn reduction_source(
    codegen: &TsCodegen<'_>,
    op: Op,
    source: &HirExpression,
    coordinates: &[(DefId, Symbol)],
    body: Option<&HirBlock>,
    grouped: bool,
) -> Result<(TypeId, Option<radix_types::IndexId>), CodegenError> {
    if body.is_some_and(radix_codegen_shared::breakable::is_breakable) {
        return Err(decline(
            "reduction term bodies with loop control are not lowered for the ts target",
            "ts_reduction_body_loop_control_unsupported",
        ));
    }
    if grouped && matches!(op, Op::ArgMax | Op::ArgMin | Op::First) {
        return Err(decline(
            "grouped argmax/argmin/first reductions are not lowered for the ts target",
            "ts_reduction_grouped_arg_unsupported",
        ));
    }
    let Some(source_ty) = source.ty else {
        return Err(decline(
            "reduction source has no type",
            "ts_reduction_source_unsupported",
        ));
    };
    if matches!(source.kind, HirExpressionKind::Range { .. }) {
        if !coordinates.is_empty() || grouped || matches!(op, Op::ArgMax | Op::ArgMin) {
            return Err(decline(
                "range-source reductions with coordinates, group keys or argmax/argmin are not lowered for the ts target",
                "ts_reduction_source_unsupported",
            ));
        }
        return match normalize_receiver_type(codegen.types.get(source_ty), codegen) {
            Type::Range(element, _) => Ok((*element, None)),
            _ => Err(decline(
                "reduction sources other than tensors, matrices and ranges are not lowered for the ts target",
                "ts_reduction_source_unsupported",
            )),
        };
    }
    let (element, shape) = match normalize_receiver_type(codegen.types.get(source_ty), codegen) {
        Type::Tensor(element, shape) | Type::Matrix(element, shape) => (*element, *shape),
        _ => {
            return Err(decline(
                "reduction sources other than tensors, matrices and ranges are not lowered for the ts target",
                "ts_reduction_source_unsupported",
            ));
        }
    };
    Ok((element, Some(shape)))
}

/// Select the term and accumulator carriers and their initial values.
///
/// A bodyless `count`/`first` on a written range matches every value the walk
/// yields (a constant `true`), mirroring the MIR range fold. A bodyless one on
/// a tensor or matrix source counts the element itself as the predicate term.
fn reduction_carriers(
    codegen: &TsCodegen<'_>,
    op: Op,
    element: TypeId,
    body: Option<&HirBlock>,
    range: bool,
) -> Result<(String, String, &'static str, &'static str, bool), CodegenError> {
    let (term_carrier, widening_term) =
        if body.is_none() && range && matches!(op, Op::Count | Op::First) {
            ("boolean".to_owned(), false)
        } else {
            let (term_ty, widening) = match body {
                Some(body) => {
                    let mut term = TermType {
                        ty: None,
                        widening: false,
                        types: codegen.types,
                    };
                    term.visit_block(body);
                    (
                        term.ty.ok_or_else(|| {
                            decline(
                                "reduction term body has no valued redde",
                                "ts_reduction_term_unsupported",
                            )
                        })?,
                        term.widening,
                    )
                }
                None => (element, false),
            };
            (types::type_to_ts(codegen, term_ty)?, widening)
        };
    // A product's widening term rides the exact `bigint` carrier: its
    // inferred width outgrows the checked 64-bit cell, so a `number | bigint`
    // accumulator would trap on a product the reference path keeps exact.
    let widening_term = widening_term && op == Op::Product;
    let term_carrier = if widening_term {
        "bigint".to_owned()
    } else {
        term_carrier
    };
    let acc_ts = match op {
        Op::Count => "number".to_owned(),
        Op::All | Op::Any => "boolean".to_owned(),
        // The accumulator holds the selected element, not the predicate term.
        Op::First => types::type_to_ts(codegen, element)?,
        _ => {
            if widening_term {
                "bigint".to_owned()
            } else {
                term_carrier.clone()
            }
        }
    };
    let initial = match acc_ts.as_str() {
        "number" | "number | bigint" => {
            if op == Op::Product {
                "1"
            } else {
                "0"
            }
        }
        // An exact `bigint` accumulator starts from its own literal, never a
        // `number` that the first fold would refuse to mix.
        "bigint" => {
            if op == Op::Product {
                "1n"
            } else {
                "0n"
            }
        }
        "boolean" => {
            if op == Op::All {
                "true"
            } else {
                "false"
            }
        }
        _ => {
            return Err(decline(
                "reduction terms other than number and boolean are not lowered for the ts target",
                "ts_reduction_term_unsupported",
            ));
        }
    };
    let score_zero = if term_carrier == "boolean" {
        "false"
    } else if term_carrier == "bigint" {
        "0n"
    } else {
        "0"
    };
    Ok((term_carrier, acc_ts, initial, score_zero, widening_term))
}

/// Emit and bounds-check the row-major result bucket key.
fn write_bucket_key(
    codegen: &TsCodegen<'_>,
    keys: &[&HirExpression],
    dims: &[String],
    key: &str,
    buckets: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let trap = |name: &str, limit: &str| {
        format!(
            "; if (!Number.isInteger({name}) || {name} < 0 || {name} >= {limit}) {{ throw __faberRaise(\"tensor set invalid index\",70,false); }} "
        )
    };
    match keys {
        [] => writer.write(&format!("const {key} = 0; ")),
        [only] => {
            writer.write(&format!("const {key}: number = "));
            write_array_index(codegen, only, writer)?;
            writer.write(&trap(key, buckets));
        }
        many => {
            // Each key is checked against its own extent, then the bucket is the
            // row-major flat index over the result dims.
            for (axis, (group_key, dim)) in many.iter().zip(dims).enumerate() {
                let name = format!("{key}{axis}");
                writer.write(&format!("const {name}: number = "));
                write_array_index(codegen, group_key, writer)?;
                writer.write(&trap(&name, dim));
            }
            // Folds left as `(k0 * d1 + k1) * d2 + k2`: the parentheses keep
            // `*` from binding to the last key alone once there are 3+ keys.
            let mut flat = format!("{key}0");
            for (axis, dim) in dims.iter().enumerate().skip(1) {
                let head = if axis == 1 { flat } else { format!("({flat})") };
                flat = format!("{head} * {dim} + {key}{axis}");
            }
            writer.write(&format!("const {key}: number = {flat}; "));
        }
    }
    Ok(())
}

/// Names of the per-bucket fold state and the current term.
struct ReductionNames<'a> {
    acc: &'a str,
    score: &'a str,
    seen: &'a str,
    win: &'a str,
    term: &'a str,
    key: &'a str,
}

/// Fold one term into its selected bucket, preserving first-winner ties.
fn write_fold(
    op: Op,
    names: &ReductionNames<'_>,
    element_name: &str,
    indices: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ReductionNames {
        acc,
        score,
        seen,
        win,
        term,
        key,
    } = names;
    let slot = format!("{acc}[{key}]");
    match op {
        Op::Param(_) => {
            return Err(parameter_refusal());
        }
        Op::Sum => writer.write(&format!("{slot} += {term}; ")),
        Op::Product => writer.write(&format!("{slot} *= {term}; ")),
        Op::All => writer.write(&format!("{slot} = {slot} && {term}; ")),
        Op::Any => writer.write(&format!("{slot} = {slot} || {term}; ")),
        Op::Count => writer.write(&format!("if ({term}) {{ {slot} += 1; }} ")),
        // First live element: the predicate ran for every element; once seen,
        // later live elements never store.
        Op::First => writer.write(&format!(
            "if (!{seen}[{key}] && {term}) {{ {slot} = {element_name}; {seen}[{key}] = true; }} "
        )),
        Op::Max | Op::Min | Op::ArgMax | Op::ArgMin => {
            let better = if matches!(op, Op::Max | Op::ArgMax) {
                ">"
            } else {
                "<"
            };
            writer.write(&format!(
                "if (!{seen}[{key}] || {term} {better} {score}[{key}] || ({score}[{key}] !== {score}[{key}] && {term} === {term})) {{ \
                 {score}[{key}] = {term}; {slot} = {term}; {win}[{key}] = [{indices}]; {seen}[{key}] = true; }} "
            ));
        }
    }
    Ok(())
}

/// Shape and carrier of the result produced from the accumulated buckets.
struct ReductionResultShape<'a> {
    dims: &'a [String],
    acc_ts: &'a str,
    rank: usize,
    buckets: &'a str,
    grouped: bool,
}

/// Finish the grouped tensor or scalar/coordinate reduction result.
fn write_reduction_result(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    op: Op,
    names: &ReductionNames<'_>,
    shape: &ReductionResultShape<'_>,
    identity: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ReductionNames {
        acc,
        seen,
        win,
        key,
        ..
    } = names;
    let ReductionResultShape {
        dims,
        acc_ts,
        rank,
        buckets,
        grouped,
    } = *shape;
    let is_pick = matches!(op, Op::Max | Op::Min | Op::ArgMax | Op::ArgMin | Op::First);
    if grouped {
        if matches!(op, Op::Max | Op::Min) {
            let Some(identity) = identity else {
                return Err(decline(
                    "grouped max/min reductions need a vel identity on the ts target",
                    "ts_reduction_term_unsupported",
                ));
            };
            writer.write(&format!(
                "for (let {key} = 0; {key} < {buckets}; {key}++) {{ if (!{seen}[{key}]) {{ {acc}[{key}] = "
            ));
            generate_expr_bare(codegen, identity, writer)?;
            writer.write("; } } ");
        }
        let shape = dims.join(", ");
        writer.write(&format!(
            "return new {}<{acc_ts}>({acc}, [{shape}]); }})()",
            codegen.runtime_helper(&radix_codegen_shared::runtime_api::TENSOR_TENSOR)
        ));
        return Ok(());
    }
    let value = if matches!(op, Op::ArgMax | Op::ArgMin) {
        if rank == 1 {
            format!("{win}[0][0]")
        } else {
            format!(
                "[{}]",
                (0..rank)
                    .map(|axis| format!("{win}[0][{axis}]"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
    } else {
        format!("{acc}[0]")
    };
    // An empty max/min/arg result is the `vel` identity, or `none` when the
    // reduction's type is optional; a non-optional result without an identity
    // is the plain winner (the source has literal non-empty extents).
    let optional = expr
        .ty
        .is_some_and(|ty| matches!(codegen.types.get(ty), Type::Option(_)));
    if is_pick && (identity.is_some() || optional) {
        writer.write(&format!("return {seen}[0] ? {value} : "));
        match identity {
            Some(identity) => generate_expr_bare(codegen, identity, writer)?,
            None => writer.write("null"),
        }
        writer.write("; })()");
    } else {
        writer.write(&format!("return {value}; }})()"));
    }
    Ok(())
}

/// Names used while walking the source and evaluating one reduction term.
struct ReductionLoopNames<'a> {
    op: Op,
    src: &'a str,
    element_name: &'a str,
    term: &'a str,
    term_carrier: &'a str,
    /// Whether the term rides the exact `bigint` carrier, emitted as one exact
    /// integer operator tree.
    widening_term: bool,
    prelude: &'a [radix_hir::HirStatement],
}

/// Evaluate one term inside the already-open written-range loop.
///
/// The binder observes each value the runtime `Intervallum` walk yields, with
/// the same direction, inclusivity and stride as a `for range` statement. The
/// returned index text is the dead winner slot: the arg operators that would
/// read it refused in `reduction_source`, so the fold's winner store writes a
/// constant and nothing reads it.
fn write_range_reduction_loop(
    codegen: &TsCodegen<'_>,
    names: &ReductionLoopNames<'_>,
    filter: Option<&HirExpression>,
    body: Option<&HirBlock>,
    writer: &mut CodeWriter,
) -> Result<String, CodegenError> {
    let ReductionLoopNames {
        op,
        element_name,
        term,
        term_carrier,
        widening_term,
        ..
    } = names;
    for statement in names.prelude {
        stmt::generate_stmt(codegen, statement, writer)?;
    }
    write_reduction_filter(codegen, filter, writer)?;
    match body {
        Some(body) => {
            writer.write(&format!("const {term}: {term_carrier} = (() => "));
            write_term_body(codegen, body, *widening_term, writer)?;
            writer.write(")(); ");
        }
        None if matches!(op, Op::Count | Op::First) => {
            writer.write(&format!("const {term}: {term_carrier} = true; "))
        }
        None => writer.write(&format!("const {term}: {term_carrier} = {element_name}; ")),
    }
    Ok("0".to_owned())
}

/// Open the source's row-major loops and evaluate the term inside them.
fn write_reduction_loop(
    codegen: &TsCodegen<'_>,
    rank: usize,
    coord: &dyn Fn(usize) -> String,
    names: &ReductionLoopNames<'_>,
    filter: Option<&HirExpression>,
    body: Option<&HirBlock>,
    writer: &mut CodeWriter,
) -> Result<String, CodegenError> {
    let ReductionLoopNames {
        src,
        element_name,
        term,
        term_carrier,
        widening_term,
        ..
    } = names;
    for axis in 0..rank {
        let name = coord(axis);
        writer.write(&format!(
            "for (let {name} = 0; {name} < {src}.shape[{axis}]; {name}++) {{ "
        ));
    }
    let indices = (0..rank).map(coord).collect::<Vec<_>>().join(", ");
    writer.write(&format!(
        "const {element_name} = {src}.accipe([{indices}])!; "
    ));
    for statement in names.prelude {
        stmt::generate_stmt(codegen, statement, writer)?;
    }
    write_reduction_filter(codegen, filter, writer)?;
    match body {
        Some(body) => {
            writer.write(&format!("const {term}: {term_carrier} = (() => "));
            write_term_body(codegen, body, *widening_term, writer)?;
            writer.write(")(); ");
        }
        // The bodyless term of a tensor/matrix source is its element: a count
        // tallies the true ones and a first takes the first true predicate.
        None => writer.write(&format!("const {term}: {term_carrier} = {element_name}; ")),
    }
    Ok(indices)
}

/// Emit the loop-head filter after binding the current element and before
/// evaluating its term. The surrounding parentheses preserve the guard's
/// expression precedence, and `continue` leaves all fold state untouched.
fn write_reduction_filter(
    codegen: &TsCodegen<'_>,
    filter: Option<&HirExpression>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(filter) = filter {
        writer.write("if (!(");
        generate_expr(codegen, filter, writer)?;
        writer.write(")) { continue; } ");
    }
    Ok(())
}

/// Require a bound result extent for each group key, or one scalar bucket.
fn reduction_bucket_dims(
    codegen: &TsCodegen<'_>,
    result: Option<TypeId>,
    grouped: bool,
    key_count: usize,
) -> Result<Vec<String>, CodegenError> {
    let dims = if grouped {
        bucket_dims(codegen, result)
            .filter(|dims| dims.len() == key_count)
            .ok_or_else(|| {
                decline(
                    "grouped reductions need a literal or size-bound result extent per group key on the ts target",
                    "ts_reduction_group_extent_unsupported",
                )
            })?
    } else {
        vec!["1".to_string()]
    };
    Ok(dims)
}

/// Emit a carried-state reduction (`reduce <head> carry <init> as <acc> { ... }`)
/// as an inline walk inside a value IIFE.
pub(super) fn write_carried_reduce_expr(
    codegen: &TsCodegen<'_>,
    expr: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let unsupported = || radix_codegen_shared::carried_reduce_target_unsupported_named("ts");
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
    let suspends = super::expr_suspends(init, codegen) || super::expr_suspends(nest, codegen);
    let name = codegen.resolve_def(carry.0);
    if suspends {
        writer.write("await (async () => { let ");
    } else {
        writer.write("(() => { let ");
    }
    writer.write(name);
    writer.write(": ");
    writer.write(&types::type_to_ts(codegen, *state_ty)?);
    writer.write(" = ");
    if !super::inf::write_stored_inf(codegen, *state_ty, init, writer)? {
        generate_expr(codegen, init, writer)?;
    }
    writer.writeln(";");
    let saved = codegen.replace_carried_step(Some(crate::module::CarriedStep {
        carry: carry.0,
        state_ty: *state_ty,
        bodies,
        active_loop: None,
        in_body: false,
        next_label: None,
        uses_next,
    }));
    let result = crate::stmt::write_loop_stmt(codegen, nest, writer);
    codegen.replace_carried_step(saved);
    let emitted = result?;
    if !emitted {
        return Err(unsupported());
    }
    writer.write("return ");
    writer.write(name);
    writer.write("; })()");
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
            kind: radix_hir::HirStatementKind::Expr(next),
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
            if matches!(stmt.kind, radix_hir::HirStatementKind::ReduceNext(_)) {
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
