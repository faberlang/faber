//! Conservative admission of two ordinary interior ranges over a tensor pair.
//!
//! Unlike coordinate lane loops, scalar bounds carry no shape identity. Every
//! admitted range therefore proves both endpoints against the runtime shape
//! before any body effects, and declines to the original loops on failure.

use super::*;
use radix_hir::{HirId, HirRangeKind};

struct RangePlan<'a> {
    starts: [i64; 2],
    ends: [&'a HirExpression; 2],
    coordinates: [(DefId, radix_lexer::Symbol); 2],
    body: &'a HirBlock,
    source: HirExpression,
    destination: HirExpression,
    bindings: TensorLoopAccessBindings,
    /// Which source row offsets the admitted body reads: index 0/1/2 is row
    /// offset -1/0/+1. Destination accesses are own-cell stores only, so they
    /// need no row slices beyond the one `out` slice.
    source_rows: [bool; 3],
    /// Whether any admitted read shifts a coordinate by ±1. Those reads need
    /// both endpoints strictly inside the shape; an own-coordinate loop only
    /// needs `end <= extent`.
    offset_reads: bool,
}

struct RangeFacts<'a> {
    coordinates: &'a [(DefId, radix_lexer::Symbol)],
    source: Option<HirExpression>,
    destination: Option<HirExpression>,
    element: Option<TypeId>,
    writes: FxHashSet<DefId>,
    indices: Vec<(HirId, TensorLoopIndexProof)>,
    /// Which source row offsets occur among the admitted reads: index
    /// 0/1/2 is row offset -1/0/+1.
    source_rows: [bool; 3],
    /// Whether any admitted read shifts a coordinate by ±1.
    offset_reads: bool,
}

/// Only `0 .. end` or `1 .. end`, exclusive and unstepped. Endpoints are pure
/// scalar values independent of both coordinates and every scalar written by
/// the body. A zero start admits an own-coordinate loop (every index exactly
/// the loop coordinates); a shifted read keeps the one-based interior form so
/// its ±1 neighbours stay in bounds.
fn range_bounds<'a>(
    emitter: &ExprEmitter<'_, '_>,
    range: &'a HirExpression,
    reads: &mut FxHashSet<DefId>,
) -> Option<(i64, &'a HirExpression)> {
    let HirExpressionKind::Range {
        start,
        end,
        step: None,
        kind: HirRangeKind::Exclusive,
        ..
    } = &range.kind
    else {
        return None;
    };
    // The slice guard uses a fallible machine-integer conversion. Magnus
    // endpoints have no such conversion and stay on the exact fallback.
    if end.ty.is_some_and(|ty| {
        crate::types::type_to_rust(emitter.codegen, ty, emitter.types) == "faber::Magnus"
    }) {
        return None;
    }
    let start = i64::try_from(int_literal_value(start)?).ok()?;
    if !matches!(start, 0 | 1) || !stable_endpoint(emitter, end, reads) {
        return None;
    }
    Some((start, end))
}

fn stable_endpoint(
    emitter: &ExprEmitter<'_, '_>,
    expression: &HirExpression,
    reads: &mut FxHashSet<DefId>,
) -> bool {
    match &expression.kind {
        HirExpressionKind::Literal(HirLiteral::Int(_)) => true,
        HirExpressionKind::Path(def) if scalar_numeric_type(emitter.types, expression.ty) => {
            reads.insert(emitter.codegen.alias_bind_root(*def));
            true
        }
        HirExpressionKind::Binary(HirBinOp::Sub, lhs, rhs) => {
            matches!(lhs.kind, HirExpressionKind::Path(_))
                && int_literal_value(rhs) == Some(1)
                && stable_endpoint(emitter, lhs, reads)
        }
        _ => false,
    }
}

fn plan_ranges<'a>(
    emitter: &ExprEmitter<'_, '_>,
    binding: DefId,
    iter: &'a HirExpression,
    block: &'a HirBlock,
) -> Option<RangePlan<'a>> {
    if block.breakable.is_some() || block.expr.is_some() || block.statements.len() != 1 {
        return None;
    }
    let HirStatementKind::Expr(inner) = &block.statements[0].kind else {
        return None;
    };
    let HirExpressionKind::For {
        mode: HirForMode::Range,
        coordinates,
        filum: None,
        binding: column,
        binding_name,
        iter: inner_iter,
        guard: None,
        filter: None,
        body,
        mutable: false,
        ..
    } = &inner.kind
    else {
        return None;
    };
    if !coordinates.is_empty()
        || binding == *column
        || body.breakable.is_some()
        || body.expr.is_some()
    {
        return None;
    }
    // Only the DefIds matter to index recognition; the outer name is already
    // resolved by codegen, so its symbol is not needed here.
    let coordinates = [(binding, *binding_name), (*column, *binding_name)];
    // The shape guard proves bounds for the i64 walk. A narrower binder can
    // wrap when the ordinary walker converts an item, invalidating that proof.
    if coordinates.iter().any(|(def, _)| {
        !emitter.codegen.binding_type(*def).is_some_and(|ty| {
            matches!(
                crate::types::type_to_rust(emitter.codegen, ty, emitter.types).as_str(),
                "i64" | "i128" | "u64" | "u128"
            )
        })
    }) {
        return None;
    }
    let mut bound_reads = FxHashSet::default();
    let bounds = [
        range_bounds(emitter, iter, &mut bound_reads)?,
        range_bounds(emitter, inner_iter, &mut bound_reads)?,
    ];
    let starts = [bounds[0].0, bounds[1].0];
    let ends = [bounds[0].1, bounds[1].1];
    if coordinates.iter().any(|(def, _)| bound_reads.contains(def)) {
        return None;
    }
    let mut facts = RangeFacts {
        coordinates: &coordinates,
        source: None,
        destination: None,
        element: None,
        writes: FxHashSet::default(),
        indices: Vec::new(),
        source_rows: [false; 3],
        offset_reads: false,
    };
    if !body
        .statements
        .iter()
        .all(|statement| supported_range_statement(emitter, statement, &mut facts))
        || facts
            .writes
            .iter()
            .any(|def| bound_reads.contains(def) || coordinates.iter().any(|(axis, _)| axis == def))
    {
        return None;
    }
    if starts.contains(&0) && facts.offset_reads {
        return None;
    }
    let source = facts.source?;
    let destination = facts.destination?;
    let source_root = direct_tensor_root(emitter, &source)?;
    let destination_root = direct_tensor_root(emitter, &destination)?;
    if source_root == destination_root {
        return None;
    }
    let mut bindings = TensorLoopAccessBindings::new_pair(
        emitter.codegen.temp_name('a', iter.id.0),
        source_root,
        destination_root,
    );
    bindings.proven_indices = facts.indices;
    Some(RangePlan {
        starts,
        ends,
        coordinates,
        body,
        source,
        destination,
        bindings,
        source_rows: facts.source_rows,
        offset_reads: facts.offset_reads,
    })
}

fn supported_range_statement(
    emitter: &ExprEmitter<'_, '_>,
    statement: &HirStatement,
    facts: &mut RangeFacts<'_>,
) -> bool {
    match &statement.kind {
        HirStatementKind::Local(local) => {
            !local.is_await
                && !local.runtime_provided
                && local.await_store.is_none()
                && scalar_type(
                    emitter.types,
                    local
                        .ty
                        .or_else(|| local.init.as_ref().and_then(|init| init.ty)),
                )
                && local
                    .init
                    .as_ref()
                    .is_some_and(|init| supported_range_value(emitter, init, facts))
        }
        HirStatementKind::Expr(expression) => {
            if let HirExpressionKind::Assign(target, value) = &expression.kind {
                let target_supported = match &target.kind {
                    HirExpressionKind::Index(object, index) => {
                        range_tensor_access(emitter, object, index, true, facts)
                    }
                    HirExpressionKind::Path(def) if scalar_type(emitter.types, target.ty) => {
                        facts.writes.insert(emitter.codegen.alias_bind_root(*def));
                        true
                    }
                    _ => false,
                };
                target_supported && supported_range_value(emitter, value, facts)
            } else {
                supported_range_value(emitter, expression, facts)
            }
        }
        HirStatementKind::Pass => true,
        _ => false,
    }
}

fn supported_range_value(
    emitter: &ExprEmitter<'_, '_>,
    expression: &HirExpression,
    facts: &mut RangeFacts<'_>,
) -> bool {
    match &expression.kind {
        HirExpressionKind::Literal(_) => {
            scalar_type(emitter.types, expression.ty) || expression.ty.is_none()
        }
        HirExpressionKind::Path(_) => scalar_type(emitter.types, expression.ty),
        HirExpressionKind::Binary(_, lhs, rhs) => {
            scalar_type(emitter.types, expression.ty)
                && supported_range_value(emitter, lhs, facts)
                && supported_range_value(emitter, rhs, facts)
        }
        HirExpressionKind::Unary(_, value) => {
            scalar_type(emitter.types, expression.ty)
                && supported_range_value(emitter, value, facts)
        }
        HirExpressionKind::Index(object, index) => {
            range_tensor_access(emitter, object, index, false, facts)
        }
        HirExpressionKind::Conversion {
            source,
            target: HirConversionTarget::Type(target),
            params,
            recovery: None,
            route: None,
            ..
        } => {
            params.is_empty()
                && scalar_numeric_type(emitter.types, Some(*target))
                && supported_range_value(emitter, source, facts)
        }
        _ => false,
    }
}

fn range_tensor_access(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
    store: bool,
    facts: &mut RangeFacts<'_>,
) -> bool {
    let Some(root) = direct_tensor_root(emitter, object) else {
        return false;
    };
    let Some((element, shape)) = tensor_parts(object.ty, emitter.types) else {
        return false;
    };
    if !scalar_type(emitter.types, Some(element))
        || !matches!(emitter.types.get_index(shape), IndexExpr::Tuple(dims) if dims.len() == 2)
        || facts.element.is_some_and(|previous| previous != element)
    {
        return false;
    }
    facts.element = Some(element);
    // Tensor indices acquire implicit int stores during type checking. The
    // shape guard below proves each coordinate and its neighbour fit the i64
    // index carrier, so those stores cannot trap on the admitted path.
    let mut normalized = index.clone();
    if let HirExpressionKind::Array(elements) = &mut normalized.kind {
        for element in elements {
            if let HirArrayElement::Expr(expression) = element
                && let HirExpressionKind::Conversion {
                    source,
                    target: HirConversionTarget::Type(target),
                    params,
                    recovery: None,
                    route: None,
                    implicit:
                        Some(HirStoreSite {
                            kind: HirStoreKind::Element,
                            ..
                        }),
                } = &expression.kind
                && params.is_empty()
                && matches!(emitter.types.get(*target), Type::Primitive(Primitive::Int))
            {
                *expression = (**source).clone();
            }
        }
    }
    let exact = matches!(&normalized.kind, HirExpressionKind::Array(elements)
        if elements.len() == 2 && elements.iter().zip(facts.coordinates).all(|(element, (coordinate, _))|
            matches!(element, HirArrayElement::Expr(expression) if is_coordinate_path(expression, emitter.codegen, *coordinate))));
    let offset = affine_neighbor_axis(emitter.codegen, &normalized, facts.coordinates);
    if !exact && (store || offset.is_none()) {
        return false;
    }
    if offset.is_some() {
        facts.offset_reads = true;
    }
    let slot = if store {
        &mut facts.destination
    } else {
        &mut facts.source
    };
    if slot
        .as_ref()
        .is_some_and(|previous| direct_tensor_root(emitter, previous) != Some(root))
    {
        return false;
    }
    slot.get_or_insert_with(|| object.clone());
    if !store {
        facts.source_rows[match offset {
            Some((0, step)) => (step + 1) as usize,
            _ => 1,
        }] = true;
    }
    facts.indices.push((
        index.id,
        TensorLoopIndexProof {
            coordinates: facts.coordinates.iter().map(|(def, _)| *def).collect(),
            offset,
        },
    ));
    true
}

/// Prove the entire rectangle before the first body effect. A declined storage
/// admission or shape proof leaves `complete` false and runs the original
/// checked loops, including their descending-range and completed-prefix laws.
pub(in crate::expr::control) fn try_emit_nested_range_access(
    emitter: &mut ExprEmitter<'_, '_>,
    mode: ForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    thread_lane: bool,
    iter: &HirExpression,
    block: &HirBlock,
    catch: Option<&HirCatch>,
) -> Result<bool, CodegenError> {
    if mode != HirForMode::Range || !coordinates.is_empty() || thread_lane || catch.is_some() {
        return Ok(false);
    }
    let Some(mut plan) = plan_ranges(emitter, binding, iter, block) else {
        return Ok(false);
    };
    let access = plan.bindings.access_name().to_owned();
    let complete = emitter.codegen.temp_name('b', iter.id.0);
    let row_end = emitter.codegen.temp_name('e', iter.id.0);
    let column_end = emitter.codegen.temp_name('f', iter.id.0);
    emitter.writer.write(&format!(
        "{{ let mut {complete} = false; if let Ok({row_end}) = i64::try_from("
    ));
    emitter.expr_unwrapped(plan.ends[0])?;
    // Do not evaluate an inner endpoint when the outer range is empty or
    // descending. In the latter case only the checked fallback may walk it.
    // An empty or descending range skips the fast path; `start + 1` is the
    // first exclusive end with at least one iteration.
    let row_guard = plan.starts[0] + 1;
    let column_guard = plan.starts[1] + 1;
    emitter.writer.write(&format!(
        ") {{ if {row_end} > {row_guard} {{ if let Ok({column_end}) = i64::try_from("
    ));
    emitter.expr_unwrapped(plan.ends[1])?;
    emitter.writer.write(&format!(
        ") {{ if {column_end} > {column_guard} {{ let _ = faber::tensor::TensorLoopAccess::try_with("
    ));
    write_source_borrow(emitter, &plan.source)?;
    emitter.writer.write(", ");
    write_destination_borrow(emitter, &plan.destination)?;
    emitter
        .writer
        .write(&format!(", |{access}| {{ if {access}.shape().len() == 2"));
    // A shifted read may reach `end` on its +1 side, so both endpoints must be
    // strictly inside the shape. An own-coordinate loop reads only below its
    // exclusive end, so `end == extent` is admitted too.
    let relation = if plan.offset_reads { "<" } else { "<=" };
    for (axis, end) in [&row_end, &column_end].iter().enumerate() {
        emitter.writer.write(&format!(
            " && usize::try_from({end}).ok().is_some_and(|end| end {relation} {access}.shape()[{axis}])"
        ));
    }
    emitter.writer.write(" { ");
    // The row loop header is written separately from the column loop header
    // so the per-row slices sit between them: one `split_rank_two` before the
    // loops, then each used source row and the mutable destination row
    // borrowed once per row. Admission proves every read is an own-cell or
    // ±1-neighbour source read and every store is an own-cell destination
    // store, so no other accessor call can collide with these borrows.
    let src = emitter.codegen.temp_name('s', iter.id.0);
    let dst = emitter.codegen.temp_name('d', iter.id.0);
    let width = emitter.codegen.temp_name('w', iter.id.0);
    let row = emitter.codegen.resolve_def(plan.coordinates[0].0);
    let column = emitter.codegen.resolve_def(plan.coordinates[1].0);
    let row_start = plan.starts[0];
    let column_start = plan.starts[1];
    let up = plan.source_rows[0].then(|| emitter.codegen.temp_name('u', iter.id.0));
    let mid = plan.source_rows[1].then(|| emitter.codegen.temp_name('m', iter.id.0));
    let down = plan.source_rows[2].then(|| emitter.codegen.temp_name('n', iter.id.0));
    let out = emitter.codegen.temp_name('o', iter.id.0);
    emitter.writer.write(&format!(
        "let ({src}, {dst}, {width}) = {access}.split_rank_two(); for {row} in {row_start}i64..{row_end} {{ "
    ));
    iteration::write_range_binder_value_conversion(emitter, plan.coordinates[0].0);
    if let Some(up) = &up {
        emitter.writer.write(&format!(
            "let {up} = &{src}[({row} as usize - 1) * {width}..][..{width}]; "
        ));
    }
    if let Some(mid) = &mid {
        emitter.writer.write(&format!(
            "let {mid} = &{src}[{row} as usize * {width}..][..{width}]; "
        ));
    }
    if let Some(down) = &down {
        emitter.writer.write(&format!(
            "let {down} = &{src}[({row} as usize + 1) * {width}..][..{width}]; "
        ));
    }
    emitter.writer.write(&format!(
        "let {out} = &mut {dst}[{row} as usize * {width}..][..{width}]; "
    ));
    emitter.writer.write(&format!(
        "for {column} in {column_start}i64..{column_end} {{ "
    ));
    iteration::write_range_binder_value_conversion(emitter, plan.coordinates[1].0);
    plan.bindings.addressing = SliceAddressing::Rows(RowSlices {
        up,
        mid,
        down,
        out,
        column: column.to_owned(),
    });
    let previous = emitter
        .codegen
        .replace_tensor_loop_access_bindings(Some(plan.bindings));
    let result = emit_fast_block(emitter, plan.body);
    emitter
        .codegen
        .replace_tensor_loop_access_bindings(previous);
    result?;
    emitter.writer.write(&format!(
        " }} }} {complete} = true; }} }}); }} }} }} }} if !{complete} {{ "
    ));
    iteration::generate_for_expr_without_nested_access(
        emitter,
        mode,
        coordinates,
        binding,
        false,
        thread_lane,
        iter,
        block,
        catch,
    )?;
    emitter.writer.write(" } }");
    Ok(true)
}

/// A nested chain of proven host ranges of any rank over one dense
/// source/destination pair whose body touches only own-coordinate tensor
/// elements. The pair entry holds every storage lock once for the whole chain
/// and the body addresses both slices through one row-major linear offset
/// computed once per innermost iteration.
struct PlainRangePlan<'a> {
    /// Outer-to-inner `(start, end, coordinate)` for each admitted level.
    ranges: Vec<(i64, &'a HirExpression, DefId)>,
    body: &'a HirBlock,
    source: HirExpression,
    destination: HirExpression,
    /// Per-axis extent, literal when the tensor type carries it, so the linear
    /// binding can inline the stride.
    axes: Vec<Option<i64>>,
    bindings: TensorLoopAccessBindings,
}

struct PlainRangeFacts<'a> {
    coordinates: &'a [(DefId, radix_lexer::Symbol)],
    source: Option<HirExpression>,
    destination: Option<HirExpression>,
    element: Option<TypeId>,
    axes: Option<Vec<Option<i64>>>,
    writes: FxHashSet<DefId>,
    indices: Vec<(HirId, TensorLoopIndexProof)>,
}

/// Walk the nested range levels below the outer one, pushing each proven
/// level's coordinate, and return the innermost body. A level must be a lone
/// nested `for range` statement; anything else makes the enclosing block the
/// innermost body, where the fact check decides admission.
fn walk_plain_levels<'a>(
    emitter: &ExprEmitter<'_, '_>,
    block: &'a HirBlock,
    ranges: &mut Vec<(i64, &'a HirExpression, DefId)>,
    bound_reads: &mut FxHashSet<DefId>,
) -> Option<&'a HirBlock> {
    if block.breakable.is_some() || block.expr.is_some() {
        return None;
    }
    if let [statement] = &block.statements[..]
        && let HirStatementKind::Expr(inner) = &statement.kind
        && let HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates,
            filum: None,
            binding,
            iter: inner_iter,
            guard: None,
            filter: None,
            body,
            mutable: false,
            ..
        } = &inner.kind
        && coordinates.is_empty()
    {
        let (start, end) = range_bounds(emitter, inner_iter, bound_reads)?;
        ranges.push((start, end, *binding));
        return walk_plain_levels(emitter, body, ranges, bound_reads);
    }
    Some(block)
}

fn plan_plain_ranges<'a>(
    emitter: &ExprEmitter<'_, '_>,
    binding: DefId,
    iter: &'a HirExpression,
    block: &'a HirBlock,
) -> Option<PlainRangePlan<'a>> {
    let mut ranges = Vec::new();
    let mut bound_reads = FxHashSet::default();
    let (start, end) = range_bounds(emitter, iter, &mut bound_reads)?;
    ranges.push((start, end, binding));
    let body = walk_plain_levels(emitter, block, &mut ranges, &mut bound_reads)?;
    // Rank two keeps its admitted per-row slice form; this form is the rank
    // three and higher generalization.
    if ranges.len() < 3 {
        return None;
    }
    // The endpoints are hoisted above every loop header, so an inner endpoint
    // that reads one of the chain's own coordinates would be emitted out of
    // scope. Only endpoints reading outer, non-coordinate scalars admit.
    if ranges
        .iter()
        .any(|(_, _, coordinate)| bound_reads.contains(coordinate))
    {
        return None;
    }
    // Only the DefIds participate in lowering; no rule reads the symbol here.
    let coordinates: Vec<(DefId, radix_lexer::Symbol)> = ranges
        .iter()
        .map(|(_, _, coordinate)| (*coordinate, radix_lexer::Symbol(0)))
        .collect();
    let mut facts = PlainRangeFacts {
        coordinates: &coordinates,
        source: None,
        destination: None,
        element: None,
        axes: None,
        writes: FxHashSet::default(),
        indices: Vec::new(),
    };
    if !body
        .statements
        .iter()
        .all(|statement| plain_range_statement(emitter, statement, &mut facts))
        || facts.writes.iter().any(|def| {
            bound_reads.contains(def) || ranges.iter().any(|(_, _, coordinate)| coordinate == def)
        })
    {
        return None;
    }
    let source = facts.source?;
    let destination = facts.destination?;
    let source_root = direct_tensor_root(emitter, &source)?;
    let destination_root = direct_tensor_root(emitter, &destination)?;
    if source_root == destination_root {
        return None;
    }
    let axes = facts.axes?;
    let mut bindings = TensorLoopAccessBindings::new_pair(
        emitter.codegen.temp_name('a', iter.id.0),
        source_root,
        destination_root,
    );
    bindings.proven_indices = facts.indices;
    Some(PlainRangePlan {
        ranges,
        body,
        source,
        destination,
        axes,
        bindings,
    })
}

fn plain_range_statement(
    emitter: &ExprEmitter<'_, '_>,
    statement: &HirStatement,
    facts: &mut PlainRangeFacts<'_>,
) -> bool {
    match &statement.kind {
        HirStatementKind::Local(local) => {
            !local.is_await
                && !local.runtime_provided
                && local.await_store.is_none()
                && scalar_type(
                    emitter.types,
                    local
                        .ty
                        .or_else(|| local.init.as_ref().and_then(|init| init.ty)),
                )
                && local
                    .init
                    .as_ref()
                    .is_some_and(|init| plain_range_value(emitter, init, facts))
        }
        HirStatementKind::Expr(expression) => {
            if let HirExpressionKind::Assign(target, value) = &expression.kind {
                let target_supported = match &target.kind {
                    HirExpressionKind::Index(object, index) => {
                        plain_range_access(emitter, object, index, true, facts)
                    }
                    HirExpressionKind::Path(def) if scalar_type(emitter.types, target.ty) => {
                        facts.writes.insert(emitter.codegen.alias_bind_root(*def));
                        true
                    }
                    _ => false,
                };
                target_supported && plain_range_value(emitter, value, facts)
            } else {
                plain_range_value(emitter, expression, facts)
            }
        }
        HirStatementKind::Pass => true,
        _ => false,
    }
}

fn plain_range_value(
    emitter: &ExprEmitter<'_, '_>,
    expression: &HirExpression,
    facts: &mut PlainRangeFacts<'_>,
) -> bool {
    match &expression.kind {
        HirExpressionKind::Literal(_) => {
            scalar_type(emitter.types, expression.ty) || expression.ty.is_none()
        }
        HirExpressionKind::Path(_) => scalar_type(emitter.types, expression.ty),
        HirExpressionKind::Binary(_, lhs, rhs) => {
            scalar_type(emitter.types, expression.ty)
                && plain_range_value(emitter, lhs, facts)
                && plain_range_value(emitter, rhs, facts)
        }
        HirExpressionKind::Unary(_, value) => {
            scalar_type(emitter.types, expression.ty) && plain_range_value(emitter, value, facts)
        }
        HirExpressionKind::Index(object, index) => {
            plain_range_access(emitter, object, index, false, facts)
        }
        HirExpressionKind::Conversion {
            source,
            target: HirConversionTarget::Type(target),
            params,
            recovery: None,
            route: None,
            ..
        } => {
            params.is_empty()
                && scalar_numeric_type(emitter.types, Some(*target))
                && plain_range_value(emitter, source, facts)
        }
        _ => false,
    }
}

fn plain_range_access(
    emitter: &ExprEmitter<'_, '_>,
    object: &HirExpression,
    index: &HirExpression,
    store: bool,
    facts: &mut PlainRangeFacts<'_>,
) -> bool {
    let Some(root) = direct_tensor_root(emitter, object) else {
        return false;
    };
    let Some((element, shape)) = tensor_parts(object.ty, emitter.types) else {
        return false;
    };
    let IndexExpr::Tuple(dims) = emitter.types.get_index(shape) else {
        return false;
    };
    if dims.len() != facts.coordinates.len()
        || !scalar_type(emitter.types, Some(element))
        || facts.element.is_some_and(|previous| previous != element)
        || !exact_coordinate_index(emitter, index, facts.coordinates)
    {
        return false;
    }
    let axes = dims
        .iter()
        .map(|dim| match emitter.types.get_index(*dim) {
            IndexExpr::Literal(extent) => i64::try_from(*extent).ok(),
            _ => None,
        })
        .collect::<Vec<_>>();
    if facts
        .axes
        .as_ref()
        .is_some_and(|previous| previous != &axes)
    {
        return false;
    }
    facts.element = Some(element);
    facts.axes.get_or_insert(axes);
    let slot = if store {
        &mut facts.destination
    } else {
        &mut facts.source
    };
    if slot
        .as_ref()
        .is_some_and(|previous| direct_tensor_root(emitter, previous) != Some(root))
    {
        return false;
    }
    slot.get_or_insert_with(|| object.clone());
    facts.indices.push((
        index.id,
        TensorLoopIndexProof {
            coordinates: facts.coordinates.iter().map(|(def, _)| *def).collect(),
            offset: None,
        },
    ));
    true
}

/// Admit a rank-three-or-higher chain of proven ranges over one dense pair and
/// lower the body to the plain-slice linear form: every own-coordinate access
/// becomes a `lane_at`/`set_lane_at` over the pair's guarded storage, with the
/// row-major offset computed once per innermost iteration. Any unproven access
/// declines, so the checked fallback keeps the Faber trap.
pub(in crate::expr::control) fn try_emit_plain_range_access(
    emitter: &mut ExprEmitter<'_, '_>,
    mode: ForMode,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
    thread_lane: bool,
    iter: &HirExpression,
    block: &HirBlock,
    catch: Option<&HirCatch>,
) -> Result<bool, CodegenError> {
    if mode != HirForMode::Range || !coordinates.is_empty() || thread_lane || catch.is_some() {
        return Ok(false);
    }
    let Some(mut plan) = plan_plain_ranges(emitter, binding, iter, block) else {
        return Ok(false);
    };
    let access = plan.bindings.access_name().to_owned();
    let complete = emitter.codegen.temp_name('b', iter.id.0);
    let linear = emitter.codegen.temp_name('x', iter.id.0);
    let rank = plan.ranges.len();
    let end_names: Vec<String> = (0..rank)
        .map(|depth| {
            let kind = b"efghijklmnopqrstuvwxyz"[depth];
            emitter.codegen.temp_name(char::from(kind), iter.id.0)
        })
        .collect();
    emitter
        .writer
        .write(&format!("{{ let mut {complete} = false; "));
    // Endpoints are evaluated outer to inner so an empty or descending outer
    // range never evaluates an inner one; the checked fallback then walks the
    // whole chain's own semantics.
    for (depth, (start, end, _)) in plan.ranges.iter().enumerate() {
        emitter
            .writer
            .write(&format!("if let Ok({}) = i64::try_from(", end_names[depth]));
        emitter.expr_unwrapped(end)?;
        emitter
            .writer
            .write(&format!(") {{ if {} > {} {{ ", end_names[depth], start + 1));
    }
    emitter
        .writer
        .write("let _ = faber::tensor::TensorLoopAccess::try_with(");
    write_source_borrow(emitter, &plan.source)?;
    emitter.writer.write(", ");
    write_destination_borrow(emitter, &plan.destination)?;
    emitter.writer.write(&format!(
        ", |{access}| {{ if {access}.shape().len() == {rank}"
    ));
    // Own-coordinate reads stay below their exclusive end, so `end <= extent`
    // proves every index the chain visits.
    for (axis, end) in end_names.iter().enumerate() {
        emitter.writer.write(&format!(
            " && usize::try_from({end}).ok().is_some_and(|end| end <= {access}.shape()[{axis}])"
        ));
    }
    emitter.writer.write(" { ");
    for (depth, (start, _, coordinate)) in plan.ranges.iter().enumerate() {
        emitter.writer.write("for ");
        emitter
            .writer
            .write(emitter.codegen.resolve_def(*coordinate));
        emitter
            .writer
            .write(&format!(" in {start}i64..{}", end_names[depth]));
        emitter.writer.write(" { ");
    }
    let coordinate_ids: Vec<(DefId, radix_lexer::Symbol)> = plan
        .ranges
        .iter()
        .map(|(_, _, coordinate)| (*coordinate, radix_lexer::Symbol(0)))
        .collect();
    write_plain_linear_binding(emitter, &access, &coordinate_ids, &plan.axes, &linear);
    plan.bindings.addressing = SliceAddressing::PlainLinear(linear);
    let previous = emitter
        .codegen
        .replace_tensor_loop_access_bindings(Some(plan.bindings));
    let result = emit_fast_block(emitter, plan.body);
    emitter
        .codegen
        .replace_tensor_loop_access_bindings(previous);
    result?;
    for _ in 0..rank {
        emitter.writer.write(" }");
    }
    emitter
        .writer
        .write(&format!(" {complete} = true; }} }}); "));
    for _ in 0..rank {
        emitter.writer.write(" } }");
    }
    emitter.writer.write(&format!(" if !{complete} {{ "));
    iteration::generate_for_expr_without_nested_access(
        emitter,
        mode,
        coordinates,
        binding,
        false,
        thread_lane,
        iter,
        block,
        catch,
    )?;
    emitter.writer.write(" } }");
    Ok(true)
}
