//! `reducta` reductions for Rust.
//!
//! A reduction is one block expression: it flattens the tensor row-major,
//! derives each coordinate from the flat position, evaluates the term (local
//! statements, then the single `redde`), and folds it into an accumulator that
//! starts at the operator's identity. A grouped (`pro`) reduction keeps one accumulator per bucket of
//! the result tensor's literal extent and traps when a group key is out of
//! range; an arg-extremum reduction keeps the winner's coordinates and yields
//! the index (rank 1) or the coordinate tuple. `filum` is a permission for
//! parallel evaluation whose sequential meaning is the plain fold, so it is not
//! read here. An optional `max`/`min`/`argmax`/`argmin` yields `None` for an
//! empty source; a following `coalesce` is the ordinary operator on it.
//! Grouped `first`, other sources and accumulators outside the plain Rust
//! scalars keep the named refusal. The winner is the first one on ties and a NaN winner is replaced by
//! the first number, mirroring the MIR fold.

use super::ExprEmitter;
use crate::runtime_spelling::runtime_helper;
use crate::scratch::Scratch;
use crate::type_shape::type_from_id;
use crate::types::type_to_rust;
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::runtime_api::{
    EXACT_ADD, EXACT_ADD_WIDE, EXACT_FIT, EXACT_MUL, EXACT_MUL_WIDE, TRAP_FAIL, TRAP_OK_STATIC,
};
use radix_hir::{
    HirExpression, HirExpressionKind, HirRangeKind, HirReductionOp as Op, HirStatementKind,
};
use radix_types::{IndexExpr, Type, TypeId};

const SCALARS: [&str; 13] = [
    "i8", "i16", "i32", "i64", "isize", "u8", "u16", "u32", "u64", "usize", "f32", "f64", "bool",
];

fn refusal() -> CodegenError {
    CodegenError::not_yet(
        "reduction expressions are not lowered for the rust target".to_owned(),
        vec![radix_diagnostics::DiagnosticArg::new(
            "issue",
            "rust_reduction_expression_reached_codegen",
        )],
    )
}

/// Rust integer carriers a written range step can bind in its own resolved
/// type at reduction entry. Non-integer steps keep the inline construction
/// emission (their interval carriers are not emitted as integer walks here).
fn integer_step_carrier(rust: &str) -> bool {
    matches!(
        rust,
        "i8" | "i16"
            | "i32"
            | "i64"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "usize"
            | "i128"
            | "u128"
    )
}

/// The Rust integer carriers whose exact arithmetic folds in the `i128` ether
/// (ruling 17): the accumulator set of the emitted exact fold and the element
/// set of the runtime's `Tensor::dense_sum_exact` (its `SummaExacta` impls).
fn exact_int_carrier(rust: &str) -> bool {
    matches!(
        rust,
        "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64"
    )
}

/// A reduction term body: the statements that run before the term and the
/// single valued `redde` (or tail expression) that yields it.
pub(super) struct Term<'a> {
    pub(super) stmts: &'a [radix_hir::HirStatement],
    pub(super) value: &'a HirExpression,
}

pub(super) fn term_body(body: &radix_hir::HirBlock) -> Option<Term<'_>> {
    match (body.statements.as_slice(), body.expr.as_deref()) {
        (stmts, Some(tail)) => Some(Term { stmts, value: tail }),
        ([stmts @ .., last], None) => match &last.kind {
            HirStatementKind::Return(Some(value)) => Some(Term { stmts, value }),
            _ => stmts
                .iter()
                .position(|stmt| matches!(&stmt.kind, HirStatementKind::Return(Some(_))))
                .and_then(|index| match &stmts[index].kind {
                    // Statements after a `redde` cannot run (the analysis admits
                    // them as unreachable); the term ends at the first one.
                    HirStatementKind::Return(Some(value)) => Some(Term {
                        stmts: &stmts[..index],
                        value,
                    }),
                    _ => None,
                }),
        },
        _ => None,
    }
}

/// Literal extent of a one-dimensional (or first-axis) index expression.
fn literal_extent(emitter: &ExprEmitter<'_, '_>, index: radix_types::IndexId) -> Option<usize> {
    match emitter.types.get_index(index) {
        IndexExpr::Literal(n) => usize::try_from(*n).ok(),
        _ => None,
    }
}

/// Element type and literal bucket extents of a grouped reduction's result
/// tensor: one extent per group key (the first axis only for a single key).
fn result_buckets(
    emitter: &ExprEmitter<'_, '_>,
    result: TypeId,
    key_count: usize,
) -> Option<(TypeId, Vec<usize>)> {
    let Type::Tensor(element, shape) = type_from_id(result, emitter.types) else {
        return None;
    };
    let extents = match emitter.types.get_index(shape) {
        IndexExpr::Tuple(dims) if key_count == 1 => {
            vec![literal_extent(emitter, *dims.first()?)?]
        }
        IndexExpr::Tuple(dims) if dims.len() == key_count => dims
            .iter()
            .map(|dim| literal_extent(emitter, *dim))
            .collect::<Option<Vec<_>>>()?,
        IndexExpr::Tuple(_) => return None,
        _ if key_count == 1 => vec![literal_extent(emitter, shape)?],
        _ => return None,
    };
    Some((element, extents))
}

/// The Rust store type a reduction's scalar result lands in: the declared
/// result type peeled of its optional marker, when it is a bounded integer.
/// `None` for a non-integer, an unbounded (`inf`) or a compound result.
pub(super) fn result_store_width(
    emitter: &ExprEmitter<'_, '_>,
    result_ty: TypeId,
) -> Option<&'static str> {
    let value =
        crate::type_shape::optional_value_type(result_ty, emitter.types).unwrap_or(result_ty);
    let width = radix_types::numeric_width::numerus_integer_width(emitter.types, value)?;
    (!width.is_unbounded()).then(|| width.rust_type())
}

/// Emit a term: the bare value expression, or a block that runs the body's
/// local statements first and yields the `redde` value.
pub(super) fn write_term(
    emitter: &mut ExprEmitter<'_, '_>,
    term: &Term<'_>,
) -> Result<(), CodegenError> {
    if term.stmts.is_empty() {
        return emitter.expr(term.value);
    }
    let hygiene = crate::stmt::LocalUseFacts::collect(term.stmts, Some(term.value), emitter.types);
    emitter.writer.write("{ ");
    for stmt in term.stmts {
        crate::stmt::generate_stmt_with_policy_and_hygiene(
            emitter.codegen,
            stmt,
            emitter.types,
            emitter.writer,
            emitter.policy,
            &hygiene,
        )?;
    }
    emitter.expr(term.value)?;
    emitter.writer.write(" }");
    Ok(())
}

/// Emit the flat row-major bucket index of a multi-key group: every key is
/// evaluated, each is range-checked against its own extent (trapping like the
/// single-key path), and the index folds left as `(k0 * d1 + k1) * d2 + k2`.
fn write_multi_key_bucket(
    emitter: &mut ExprEmitter<'_, '_>,
    keys: &[&HirExpression],
    extents: &[usize],
    key: &str,
) -> Result<(), CodegenError> {
    let fail = runtime_helper(&TRAP_FAIL);
    emitter.writer.write(&format!("let {key}: i64 = {{ "));
    for (axis, expr) in keys.iter().enumerate() {
        emitter.writer.write(&format!("let {key}_{axis}: i64 = "));
        emitter.expr(expr)?;
        emitter.writer.write("; ");
    }
    let checks = extents
        .iter()
        .enumerate()
        .map(|(axis, extent)| format!("{key}_{axis} < 0 || {key}_{axis} >= {extent}"))
        .collect::<Vec<_>>()
        .join(" || ");
    let mut index = format!("{key}_0");
    for (axis, extent) in extents.iter().enumerate().skip(1) {
        let head = if axis == 1 {
            index
        } else {
            format!("({index})")
        };
        index = format!("{head} * {extent} + {key}_{axis}");
    }
    emitter.writer.write(&format!(
        "if {checks} {{ {fail}(\"tensor set invalid index\"); }} {index} }}; "
    ));
    Ok(())
}

/// Identify the sole source axis omitted from a coordinate-keyed group.
fn grouped_arg_axis(
    group_keys: &[&HirExpression],
    coordinates: &[(radix_types::DefId, radix_lexer::Symbol)],
) -> Option<usize> {
    if coordinates.len() == 1 {
        return Some(0);
    }
    if group_keys.len() + 1 != coordinates.len() {
        return None;
    }
    let mut keyed = vec![false; coordinates.len()];
    for key in group_keys {
        let HirExpressionKind::Path(id) = &key.kind else {
            return None;
        };
        let axis = coordinates
            .iter()
            .position(|(coordinate, _)| coordinate == id)?;
        if std::mem::replace(&mut keyed[axis], true) {
            return None;
        }
    }
    keyed.iter().position(|present| !present)
}

/// Emit a `Reduction` expression as a Rust block expression.
///
/// `wide` is set only by the exact-integer consumer path
/// ([`super::exact_int::write_exact`]): a scalar integer `summa` then yields
/// its raw `i128` accumulator instead of narrowing it with `exact::fit`, so an
/// enclosing store or print applies its own policy once. Grouped buckets keep
/// their per-bucket fit — a tensor cell store is a real store.
#[allow(clippy::too_many_lines)]
pub(super) fn generate_reduction_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
    wide: bool,
) -> Result<(), CodegenError> {
    let HirExpressionKind::Reduction {
        filum,
        op,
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
        return Err(refusal());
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
    if !lockstep.is_empty() {
        return super::reduction_lockstep::generate_lockstep_reduction_expr(emitter, expr, wide);
    }
    let valid_prelude = match (prelude.as_slice(), raw_binding, binding) {
        ([], None, _) => true,
        ([stmt], Some((raw, _)), Some((bound, _))) if raw != bound => {
            matches!(&stmt.kind, HirStatementKind::Local(local)
                if local.def_id == *bound && !local.is_await && !local.runtime_provided
                && matches!(&local.init, Some(HirExpression {
                    kind: HirExpressionKind::Conversion { source, .. }, ..
                }) if matches!(source.kind, HirExpressionKind::Path(id) if id == *raw)))
        }
        _ => false,
    };
    if !valid_prelude || (!prelude.is_empty() && *op == Op::First) {
        return Err(CodegenError::not_yet(
            "reduction binder conversion is not lowered for the rust target",
            vec![radix_diagnostics::DiagnosticArg::new(
                "issue",
                "rust_reduction_prelude_unsupported",
            )],
        ));
    }
    let op = *op;
    if matches!(op, Op::Param(_)) {
        return Err(refusal());
    }
    let (Some(result_ty), Some(source_ty)) = (expr.ty, source.ty) else {
        return Err(refusal());
    };
    let is_arg = matches!(op, Op::ArgMax | Op::ArgMin);
    if group.is_some() && op == Op::First {
        return Err(refusal());
    }
    // A matrix is a rank-two tensor family member: its reduction folds the
    // same row-major flat walk, but its Rust carrier is the nested array
    // rather than the runtime `Tensor`, so the fold iterates
    // `iter().flatten()` and reads the literal shape instead of `planata`
    // and `magnitudines`. Parametric matrix shapes lower as `Vec<Vec<_>>`
    // with no static extents, so they keep the refusal.
    // A written range (`reduce … from a ‥ b let k { … }`) walks the runtime
    // `Intervallum` the range expression builds, with the same direction,
    // inclusivity and stride as `for range`. It has one axis and no
    // coordinates; the checker refuses the clauses a range cannot carry.
    let range_source = matches!(source.kind, HirExpressionKind::Range { .. });
    let implied_range = matches!(
        source.kind,
        HirExpressionKind::Range {
            implied_start: true,
            ..
        }
    );
    // A written step carries its classified magnitude: direct-walk entry
    // traps `RangeStep` before any interval value exists, so a folded
    // nonpositive step never constructs one and an unknown one is tested in
    // its own resolved type before conversion (see `step_entry` below).
    let step_entry = match &source.kind {
        HirExpressionKind::Range {
            start,
            end,
            step: Some(step),
            step_fact,
            kind,
            descending,
            ..
        } => step
            .ty
            .and_then(|ty| {
                let rust = type_to_rust(emitter.codegen, ty, emitter.types);
                integer_step_carrier(&rust).then_some(rust)
            })
            .map(|step_rust| {
                (
                    start.as_ref(),
                    end.as_ref(),
                    step.as_ref(),
                    *step_fact,
                    *kind,
                    *descending,
                    step_rust,
                )
            }),
        _ => None,
    };
    // Unit reverse heads iterate the written interval from its upper end.
    // Guard forward walks against the runtime carrier's implicit descent.
    let range_head = match &source.kind {
        HirExpressionKind::Range {
            kind, descending, ..
        } => Some((*kind, *descending)),
        _ => None,
    };
    if range_source && (!coordinates.is_empty() || group.is_some() || is_arg) {
        return Err(refusal());
    }
    let (element, shape, matrix_extents) = match type_from_id(source_ty, emitter.types) {
        Type::Range(element, _) if range_source => (element, None, None),
        Type::Tensor(element, shape) => (element, Some(shape), None),
        Type::Matrix(element, shape) => {
            let extents = crate::matrix_shape::literal_matrix_shape(shape, emitter.types);
            if extents.is_none() {
                return Err(refusal());
            }
            (element, Some(shape), extents)
        }
        _ => return Err(refusal()),
    };
    let matrix = matrix_extents.is_some();
    let rank = match shape.map(|shape| emitter.types.get_index(shape)) {
        Some(IndexExpr::Tuple(dims)) => dims.len(),
        _ => 1,
    };
    if !coordinates.is_empty() && coordinates.len() != rank {
        return Err(refusal());
    }
    if is_arg && coordinates.is_empty() && rank != 1 {
        return Err(refusal());
    }
    let optional = crate::type_shape::optional_value_type(result_ty, emitter.types).is_some();
    let term = match body {
        Some(body) => Some(term_body(body).ok_or_else(refusal)?),
        None => None,
    };
    // Grouped: one accumulator per bucket of the result tensor, whose element
    // type is the accumulator's. Otherwise one scalar accumulator.
    let group_keys = group
        .as_deref()
        .map(radix_hir::reduction_group_keys)
        .unwrap_or_default();
    let grouped_arg_axis = if group.is_some() && is_arg {
        Some(grouped_arg_axis(&group_keys, coordinates).ok_or_else(refusal)?)
    } else {
        None
    };
    let term_score_ty = term
        .as_ref()
        .and_then(|term| term.value.ty)
        .unwrap_or(element);
    let (acc_ty, bucket_cell_ty, extents) = match group {
        Some(_) => {
            let (cell_ty, extents) =
                result_buckets(emitter, result_ty, group_keys.len()).ok_or_else(refusal)?;
            let acc_ty = if is_arg { term_score_ty } else { cell_ty };
            (acc_ty, Some(cell_ty), extents)
        }
        // The accumulator holds the selected element, not the predicate term.
        None if op == Op::First => (element, None, vec![1]),
        None if is_arg => (term_score_ty, None, vec![1]),
        // An optional `max`/`min` (a source not proven non-empty) folds its payload and
        // yields `None` when no element was seen.
        None => (
            crate::type_shape::optional_value_type(result_ty, emitter.types).unwrap_or(result_ty),
            None,
            vec![1],
        ),
    };
    let buckets: usize = extents.iter().product();
    let acc_rust = type_to_rust(emitter.codegen, acc_ty, emitter.types);
    // Inferred wide range terms need a wide fold even when their bounds use
    // the default integer carrier. Keep other wide source families unchanged.
    let wide_range_acc = range_source && acc_rust == "i128" && matches!(op, Op::Sum | Op::Product);
    if !SCALARS.contains(&acc_rust.as_str())
        && !wide_range_acc
        && !(acc_rust == "i128" && range_source && optional && matches!(op, Op::Min | Op::Max))
    {
        return Err(refusal());
    }
    if let Some(cell_ty) = bucket_cell_ty
        && is_arg
    {
        let cell_inner =
            crate::type_shape::optional_value_type(cell_ty, emitter.types).unwrap_or(cell_ty);
        let cell_inner_rust = type_to_rust(emitter.codegen, cell_inner, emitter.types);
        if !SCALARS.contains(&cell_inner_rust.as_str()) {
            return Err(refusal());
        }
    }
    let grouped = group.is_some();
    let is_float = acc_rust.starts_with('f');
    // An integer sum or product folds exactly in `i128` (ruling 17): the
    // element width applies only at the store, so `+=`/`*=` in the
    // accumulator's own type is not the ether fold. Floats, bools and every
    // other operator keep the old emit.
    let is_exact_int = exact_int_carrier(&acc_rust) || wide_range_acc;
    let exact_fold = matches!(op, Op::Sum | Op::Product) && is_exact_int;
    let is_pick = matches!(op, Op::Max | Op::Min | Op::ArgMax | Op::ArgMin | Op::First);
    // PERF (n2-4): an ungrouped integer `sum` whose fold value is exactly the
    // bound element folds inside the runtime — `Tensor::dense_sum_exact`
    // walks the storage once under a single lock instead of staging a full
    // `planata` `Vec` copy (alloc + memcpy + dealloc, 10% of the benchmark
    // `total`'s samples, n2-6). The identity term is: no body at all, or a
    // body whose single value is the bare element binding (an empty statement
    // list returning the binding, `let value { return value }`). Everything
    // else — floats, products, extrema, counts, group keys, explicit term
    // expressions, non-integer element types — keeps the emitted loop below.
    let identity_term = match (&term, binding) {
        (None, _) => true,
        (Some(term), Some((binding_id, _))) => {
            term.stmts.is_empty()
                && matches!(&term.value.kind, HirExpressionKind::Path(id) if *id == *binding_id)
        }
        (Some(_), None) => false,
    };
    let element_rust = type_to_rust(emitter.codegen, element, emitter.types);
    // `Tensor::dense_sum_exact` is a runtime-Tensor call; a matrix source
    // folds through the emitted exact loop below instead.
    let dense_sum = op == Op::Sum
        && exact_fold
        && !grouped
        && identity_term
        && filter.is_none()
        && exact_int_carrier(&element_rust)
        && !matrix
        && !range_source
        && prelude.is_empty();

    let src = emitter.codegen.scratch(Scratch::ReduceSource);
    let acc = emitter.codegen.scratch(Scratch::ReduceAcc);
    let seen = emitter.codegen.scratch(Scratch::ReduceSeen);
    let pos = emitter.codegen.scratch(Scratch::ReducePosition);
    let elem = emitter.codegen.scratch(Scratch::ReduceElement);
    let dims = emitter.codegen.scratch(Scratch::ReduceDims);
    let rest = emitter.codegen.scratch(Scratch::ReduceRest);
    let value = emitter.codegen.scratch(Scratch::ReduceTerm);
    let key = emitter.codegen.scratch(Scratch::ReduceKey);
    let win = emitter.codegen.scratch(Scratch::ReduceWinner);
    let coord_names: Vec<String> = coordinates
        .iter()
        .map(|(def_id, _)| emitter.codegen.resolve_def(*def_id).to_owned())
        .collect();
    // The accumulator and seen flag a fold step reads and updates.
    let (slot, seen_slot) = if grouped {
        (
            format!("{acc}[{key} as usize]"),
            format!("{seen}[{key} as usize]"),
        )
    } else {
        (acc.clone(), seen.clone())
    };

    let widened_range = step_entry.is_some();
    if matches!(&source.kind, HirExpressionKind::Range { step: Some(_), .. }) && !widened_range {
        return Err(refusal());
    }
    if widened_range && !integer_step_carrier(&element_rust) {
        return Err(refusal());
    }
    emitter.writer.write("({ ");
    let ruled_walk = if let Some(entry) = step_entry {
        // A folded nonpositive step ends the block in the diverging trap.
        // A `!` tail has no methods, so the never value is stored into a
        // binding of the reduction's own result type first: the block then
        // has the type every use of the reduction expects.
        let diverging = entry.3 == radix_hir::HirRangeStepFact::KnownNonpositive;
        if diverging {
            let result_rust = type_to_rust(emitter.codegen, result_ty, emitter.types);
            let diverge = emitter.codegen.scratch(Scratch::ReduceTerm);
            emitter
                .writer
                .write(&format!("let {diverge}: {result_rust} = ({{ "));
            super::reduction_range::emit_stepped_range_entry(emitter, entry, &element_rust)?;
            emitter.writer.write(&format!("; {diverge} }})"));
            return Ok(());
        }
        match super::reduction_range::emit_stepped_range_entry(emitter, entry, &element_rust)? {
            Some(walk) => Some(walk),
            None => return Ok(()),
        }
    } else {
        emitter.writer.write(&format!("let {src} = &"));
        emitter.generate_narrowed_use(source)?;
        emitter.writer.write("; ");
        None
    };
    let zero = if is_float { "0.0" } else { "0" };
    let one = if is_float { "1.0" } else { "1" };
    // An exact fold starts at its operator's identity: `0` for a sum, `1` for
    // a product.
    let fold_identity = if matches!(op, Op::Product) { one } else { zero };
    if grouped {
        let (acc_decl, init) = match op {
            Op::Sum | Op::Product if exact_fold => ("i128", fold_identity),
            Op::Sum => (acc_rust.as_str(), zero),
            Op::Product => (acc_rust.as_str(), one),
            Op::Count => ("i64", "0"),
            Op::All => ("bool", "true"),
            Op::Any => ("bool", "false"),
            _ => (acc_rust.as_str(), "Default::default()"),
        };
        emitter.writer.write(&format!(
            "let mut {acc}: Vec<{acc_decl}> = vec![{init}; {buckets}]; "
        ));
        if is_pick {
            emitter.writer.write(&format!(
                "let mut {seen}: Vec<bool> = vec![false; {buckets}]; "
            ));
        }
    } else {
        match op {
            // PERF (n2-4): the runtime fold IS the loop: the accumulator is
            // its raw `i128` result, and the tail below stores it through the
            // same chain the emitted accumulator used.
            Op::Sum if dense_sum => emitter.writer.write(&format!(
                "let {acc}: i128 = {}({src}.dense_sum_exact()); ",
                runtime_helper(&TRAP_OK_STATIC)
            )),
            Op::Sum | Op::Product if exact_fold => emitter
                .writer
                .write(&format!("let mut {acc}: i128 = {fold_identity}; ")),
            Op::Sum => emitter
                .writer
                .write(&format!("let mut {acc}: {acc_rust} = {zero}; ")),
            Op::Product => emitter
                .writer
                .write(&format!("let mut {acc}: {acc_rust} = {one}; ")),
            Op::Count => emitter.writer.write(&format!("let mut {acc}: i64 = 0; ")),
            Op::All => emitter.writer.write(&format!("let mut {acc} = true; ")),
            Op::Any => emitter.writer.write(&format!("let mut {acc} = false; ")),
            _ => emitter
                .writer
                .write(&format!("let mut {acc}: {acc_rust} = Default::default(); ")),
        }
        if is_pick {
            emitter.writer.write(&format!("let mut {seen} = false; "));
        }
    }
    if is_arg {
        if grouped {
            emitter
                .writer
                .write(&format!("let mut {win}: Vec<i64> = vec![0; {buckets}]; "));
        } else {
            emitter
                .writer
                .write(&format!("let mut {win}: [i64; {rank}] = [0; {rank}]; "));
        }
    }
    if coordinates.len() > 1 && !dense_sum {
        if let Some((rows, columns)) = matrix_extents {
            emitter
                .writer
                .write(&format!("let {dims} = [{rows}i64, {columns}i64]; "));
        } else {
            emitter
                .writer
                .write(&format!("let {dims} = {src}.magnitudines(); "));
        }
    }
    if !dense_sum {
        // The matrix carrier is the nested array: its row-major flat walk is
        // `iter().flatten()`, with owned elements like `planata` produces.
        let (flat, into_iter) = if range_source {
            let walker = if let Some(walk) = ruled_walk.as_deref() {
                walk.to_owned()
            } else if let Some((kind, true)) = range_head {
                let op = if kind == HirRangeKind::Inclusive {
                    "..="
                } else {
                    ".."
                };
                format!("({src}.initium{op}{src}.finis).rev()")
            } else {
                let witness = emitter.codegen.temp_name('u', source.id.0);
                let admission = if range_head == Some((HirRangeKind::Inclusive, false)) {
                    "<="
                } else {
                    "<"
                };
                format!("{src}.ambula().take_while(|{witness}| *{witness} {admission} {src}.finis)")
            };
            (walker, "")
        } else if matrix {
            let copy = if SCALARS.contains(&element_rust.as_str()) {
                "copied"
            } else {
                "cloned"
            };
            (format!("{src}.iter().flatten().{copy}()"), "")
        } else {
            (
                format!(
                    "{}({src}{})",
                    runtime_helper(&TRAP_OK_STATIC),
                    crate::types::packed_planata(element, emitter.types)
                ),
                ".into_iter()",
            )
        };
        if implied_range && ruled_walk.is_none() {
            // The step was already validated at entry; only the ascending
            // admission of an implied-zero source remains here. A ruled walk
            // carries its own admission comparison against the written bound.
            emitter.writer.write(&format!("if {src}.finis >= 0 {{ "));
        }
        emitter.writer.write(&format!(
            "for ({pos}, {elem}) in {flat}{into_iter}.enumerate() {{ "
        ));
        if widened_range {
            emitter.writer.write(&format!(
                "let {elem}: {element_rust} = {elem} as {element_rust}; "
            ));
        }
        if let [name] = coord_names.as_slice() {
            emitter
                .writer
                .write(&format!("let {name}: i64 = {pos} as i64; "));
        } else if !coord_names.is_empty() {
            emitter
                .writer
                .write(&format!("let mut {rest} = {pos} as i64; "));
            for (axis, name) in coord_names.iter().enumerate().rev() {
                emitter
                    .writer
                    .write(&format!("let {name}: i64 = {rest} % {dims}[{axis}]; "));
                if axis != 0 {
                    emitter.writer.write(&format!("{rest} /= {dims}[{axis}]; "));
                }
            }
        }
        let bound = binding.map(|(def_id, _)| emitter.codegen.resolve_def(def_id).to_owned());
        if let Some((raw, _)) = raw_binding {
            let name = emitter.codegen.resolve_def(*raw);
            emitter.writer.write(&format!("let {name} = {elem}; "));
            for stmt in prelude {
                crate::stmt::generate_handled_stmt(
                    emitter.codegen,
                    stmt,
                    emitter.types,
                    emitter.writer,
                    emitter.policy,
                )?;
            }
        } else if let Some(name) = &bound {
            emitter.writer.write(&format!("let {name} = {elem}; "));
        }
        if let Some(filter) = filter {
            emitter.writer.write("if !(");
            emitter.expr(filter)?;
            emitter.writer.write(") { continue; } ");
        }
        emitter.writer.write(&format!("let {value} = "));
        match (term, &bound) {
            (Some(term), _) => write_term(emitter, &term)?,
            (None, _) if range_source && matches!(op, Op::First | Op::Count) => {
                emitter.writer.write("true")
            }
            (None, Some(name)) => emitter.writer.write(name),
            (None, None) => emitter.writer.write(&elem),
        }
        emitter.writer.write("; ");
        if let [only] = group_keys.as_slice() {
            let fail = runtime_helper(&TRAP_FAIL);
            emitter.writer.write(&format!("let {key}: i64 = "));
            emitter.expr(only)?;
            emitter.writer.write(&format!(
                "; if {key} < 0 || {key} >= {buckets} {{ {fail}(\"tensor set invalid index\"); }} "
            ));
        } else if !group_keys.is_empty() {
            write_multi_key_bucket(emitter, &group_keys, &extents, &key)?;
        }
        match op {
            Op::Param(_) => return Err(refusal()),
            Op::Sum | Op::Product if exact_fold => {
                let fold = match (op, wide_range_acc) {
                    (Op::Sum, true) => super::exact_int::helper(&EXACT_ADD_WIDE)?,
                    (Op::Sum, false) => super::exact_int::helper(&EXACT_ADD)?,
                    (_, true) => super::exact_int::helper(&EXACT_MUL_WIDE)?,
                    (_, false) => super::exact_int::helper(&EXACT_MUL)?,
                };
                emitter
                    .writer
                    .write(&format!("{slot} = {fold}({slot}, ({value}) as i128); "));
            }
            Op::Sum => emitter.writer.write(&format!("{slot} += {value}; ")),
            Op::Product => emitter.writer.write(&format!("{slot} *= {value}; ")),
            Op::Count => emitter
                .writer
                .write(&format!("if {value} {{ {slot} += 1; }} ")),
            Op::All => emitter
                .writer
                .write(&format!("if !{value} {{ {slot} = false; }} ")),
            Op::Any => emitter
                .writer
                .write(&format!("if {value} {{ {slot} = true; }} ")),
            // First live element: the predicate ran for every element; once `seen`,
            // later live elements never store.
            Op::First => emitter.writer.write(&format!(
                "if !{seen_slot} && {value} {{ {slot} = {elem}; {seen_slot} = true; }} "
            )),
            Op::Max | Op::Min | Op::ArgMax | Op::ArgMin => {
                let cmp = if matches!(op, Op::Max | Op::ArgMax) {
                    ">"
                } else {
                    "<"
                };
                let nan = if is_float {
                    format!(" || ({slot}.is_nan() && !{value}.is_nan())")
                } else {
                    String::new()
                };
                emitter.writer.write(&format!(
                    "if !{seen_slot} || {value} {cmp} {slot}{nan} {{ {slot} = {value}; "
                ));
                if is_arg {
                    if grouped {
                        let winner_coord = grouped_arg_axis
                            .and_then(|axis| coord_names.get(axis))
                            .cloned()
                            .unwrap_or_else(|| format!("{pos} as i64"));
                        emitter
                            .writer
                            .write(&format!("{win}[{key} as usize] = {winner_coord}; "));
                    } else {
                        let coords = if coord_names.is_empty() {
                            vec![format!("{pos} as i64")]
                        } else {
                            coord_names.clone()
                        };
                        emitter
                            .writer
                            .write(&format!("{win} = [{}]; ", coords.join(", ")));
                    }
                }
                emitter.writer.write(&format!("{seen_slot} = true; }} "));
            }
        }
        emitter.writer.write("} ");
        if implied_range && ruled_walk.is_none() {
            emitter.writer.write("} ");
        }
    }
    if grouped {
        if is_arg {
            let cell_ty = bucket_cell_ty.ok_or_else(refusal)?;
            let cell_rust = type_to_rust(emitter.codegen, cell_ty, emitter.types);
            let cell_optional =
                crate::type_shape::optional_value_type(cell_ty, emitter.types).is_some();
            let cell_inner =
                crate::type_shape::optional_value_type(cell_ty, emitter.types).unwrap_or(cell_ty);
            let winner_expr = match result_store_width(emitter, cell_inner) {
                Some(width) if width != "i64" => {
                    let fit = super::exact_int::helper(&EXACT_FIT)?;
                    format!("{fit}::<{width}>(({win}[{key}]) as i128)")
                }
                _ => format!("{win}[{key}]"),
            };
            let (some_open, some_close) = if cell_optional {
                ("Some(", ")")
            } else {
                ("", "")
            };
            if let Some(identity) = identity.as_deref() {
                emitter.writer.write(&format!(
                    "let mut {win}_out: Vec<{cell_rust}> = Vec::with_capacity({buckets}); for {key} in 0..{buckets} {{ if {seen}[{key}] {{ {win}_out.push({some_open}{winner_expr}{some_close}); }} else {{ {win}_out.push({some_open}"
                ));
                emitter.expr(identity)?;
                emitter.writer.write(&format!("{some_close}); }} }} "));
            } else {
                emitter.writer.write(&format!(
                    "let {win}_out: Vec<{cell_rust}> = (0..{buckets}).map(|{key}| if {seen}[{key}] {{ Some({winner_expr}) }} else {{ None }}).collect(); "
                ));
            }
            emitter.writer.write(&format!(
                "{}(faber::Tensor::<{cell_rust}>::structa({win}_out, &[{}])) }})",
                runtime_helper(&TRAP_OK_STATIC),
                extents
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
            return Ok(());
        }
        if is_pick && let Some(identity) = identity.as_deref() {
            emitter.writer.write(&format!(
                "for {key} in 0..{buckets} {{ if !{seen}[{key}] {{ {acc}[{key}] = "
            ));
            emitter.expr(identity)?;
            emitter.writer.write("; } } ");
        }
        let acc_elem = type_to_rust(emitter.codegen, acc_ty, emitter.types);
        let buckets_rust = if exact_fold {
            let fit = super::exact_int::helper(&EXACT_FIT)?;
            format!("{acc}.into_iter().map(|__v| {fit}::<{acc_elem}>(__v)).collect::<Vec<_>>()")
        } else {
            acc.clone()
        };
        emitter.writer.write(&format!(
            "{}(faber::Tensor::<{acc_elem}>::structa({buckets_rust}, &[{}])) }})",
            runtime_helper(&TRAP_OK_STATIC),
            extents
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ));
        return Ok(());
    }
    let result = if is_arg {
        match rank {
            1 => format!("{win}[0]"),
            _ => format!(
                "({})",
                (0..rank)
                    .map(|axis| format!("{win}[{axis}]"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    } else if exact_fold && !wide {
        let fit = super::exact_int::helper(&EXACT_FIT)?;
        format!("{fit}::<{acc_rust}>({acc})")
    } else {
        acc.clone()
    };
    // A winner coordinate and a count fold live in an `i64` carrier. The
    // declared result type is the store: a narrower one applies its width
    // limit there, once, through the checked conversion the exact sum uses, so
    // an out-of-range value traps instead of wrapping (numeric law).
    let result = if is_arg || matches!(op, Op::Count) {
        match result_store_width(emitter, result_ty) {
            Some(width) if width != "i64" => {
                let fit = super::exact_int::helper(&EXACT_FIT)?;
                format!("{fit}::<{width}>(({result}) as i128)")
            }
            _ => result,
        }
    } else {
        result
    };
    // The selected element keeps the source element's width; the optional
    // result may widen it (an `f32` lane selected as `fractus`), converted once
    // at the store.
    let result = match crate::type_shape::optional_value_type(result_ty, emitter.types) {
        Some(payload) if op == Op::First => {
            let payload_rust = type_to_rust(emitter.codegen, payload, emitter.types);
            if payload_rust == acc_rust {
                result
            } else {
                format!("({result}) as {payload_rust}")
            }
        }
        _ => result,
    };
    let (some_open, some_close) = if optional { ("Some(", ")") } else { ("", "") };
    if is_pick && let Some(identity) = identity.as_deref() {
        emitter.writer.write(&format!("if !{seen} {{ {some_open}"));
        emitter.expr(identity)?;
        emitter.writer.write(&format!(
            "{some_close} }} else {{ {some_open}{result}{some_close} }} }})"
        ));
    } else if is_pick && optional {
        emitter.writer.write(&format!(
            "if !{seen} {{ None }} else {{ Some({result}) }} }})"
        ));
    } else {
        emitter.writer.write(&format!("{result} }})"));
    }
    Ok(())
}

/// Emit a carried-state reduction (`reduce <head> carry <init> as <acc> { ... }`)
/// as a block expression over the lowered loop nest.
pub(super) fn generate_carried_reduce_expr(
    emitter: &mut ExprEmitter<'_, '_>,
    expr: &HirExpression,
) -> Result<(), CodegenError> {
    let unsupported = || radix_codegen_shared::carried_reduce_target_unsupported_named("HirRust");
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
    let (uses_next, uses_stop) = scan_carried_exits(nest);
    let stop_label =
        uses_stop.then(|| format!("__carry_stop_{}", emitter.codegen.next_carried_id()));
    let state_rust_ty = crate::types::type_to_rust(emitter.codegen, *state_ty, emitter.types);
    let name = emitter.codegen.resolve_def(carry.0).to_owned();

    emitter.writer.writeln("{");
    emitter.writer.indent();
    emitter.writer.write("let mut ");
    emitter.writer.write(&name);
    emitter.writer.write(": ");
    emitter.writer.write(&state_rust_ty);
    emitter.writer.write(" = ");
    emit_carried_state_value(emitter, init, *state_ty)?;
    emitter.writer.writeln(";");
    if let Some(label) = &stop_label {
        emitter.writer.writeln(&format!("'{label}: {{"));
        emitter.writer.indent();
    }
    let saved = emitter
        .codegen
        .replace_carried_step(Some(crate::module::CarriedStep {
            carry: carry.0,
            ty: *state_ty,
            bodies,
            active_loop: None,
            in_body: false,
            next_label: None,
            stop_label: stop_label.clone(),
            uses_next,
        }));
    let result = emitter.expr(nest);
    emitter.codegen.replace_carried_step(saved);
    result?;
    emitter.writer.ensure_line_start();
    if stop_label.is_some() {
        emitter.writer.dedent();
        emitter.writer.writeln("}");
    }
    emitter.writer.writeln(&name);
    emitter.writer.dedent();
    emitter.writer.write("}");
    Ok(())
}

/// Emit a carried-reduction state initializer or replacement value, wrapping
/// into `Option<T>` when the carried state is optional.
pub(crate) fn emit_carried_state_value(
    emitter: &mut ExprEmitter<'_, '_>,
    value: &HirExpression,
    state_ty: TypeId,
) -> Result<(), CodegenError> {
    if let Some(inner_ty) = crate::type_shape::optional_value_type(state_ty, emitter.types) {
        emitter.expr_as_optional_target(value, inner_ty)
    } else {
        emitter.expr_as_type(value, state_ty)
    }
}

/// Collect each innermost loop body of a carried reduction nest, refusing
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
        _ => false,
    }
}

/// Scan a carried reduction nest for `ReduceNext` / `ReduceStop` belonging to
/// this fold (skipping nested carried folds and closures).
fn scan_carried_exits(nest: &HirExpression) -> (bool, bool) {
    use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
    struct Scanner {
        uses_next: bool,
        uses_stop: bool,
    }
    impl HirVisitor for Scanner {
        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            match &stmt.kind {
                HirStatementKind::ReduceNext(_) => self.uses_next = true,
                HirStatementKind::ReduceStop => self.uses_stop = true,
                _ => {}
            }
            walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                expr.kind,
                HirExpressionKind::CarriedReduce { .. } | HirExpressionKind::Closure(..)
            ) {
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut scanner = Scanner {
        uses_next: false,
        uses_stop: false,
    };
    scanner.visit_expr(nest);
    (scanner.uses_next, scanner.uses_stop)
}
